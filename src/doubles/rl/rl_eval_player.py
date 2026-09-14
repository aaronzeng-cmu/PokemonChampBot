"""TransformerPlayer bridge for RL eval: 1:1 Showdown decision ↔ Gym step via queues."""

from __future__ import annotations

import asyncio
import queue
from collections import deque
from typing import Any

import numpy as np
from poke_env.battle.double_battle import DoubleBattle
from poke_env.player.battle_order import (
    BattleOrder,
    DefaultBattleOrder,
    ForfeitBattleOrder,
)

from src.doubles.battle.canonical_inference import canonical_indices_to_battle_order
from src.doubles.battle.move_order import format_live_canonical_action
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.doubles.players.transformer_player import TransformerPlayer
from src.doubles.rl.rewards import RewardConfig, BattleSnapshot, calc_step_reward


class RLEvalPlayer(TransformerPlayer):
    """
    Proven TransformerPlayer observation/mask path; RL policy supplies actions via queues.

    Each ``choose_move`` call enqueues (obs, mask, reward) and blocks until the Gym env
    supplies a canonical (slot0, slot1) action pair.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.capture_rl_decisions = bool(kwargs.pop("capture_rl_decisions", False))
        max_battle_turns = kwargs.pop("max_battle_turns", None)
        reward_mode = kwargs.pop("reward_mode", "legacy_dense")
        reward_gamma = kwargs.pop("reward_gamma", 0.99)
        cycle_penalty = kwargs.pop("cycle_penalty", 0.0)
        cycle_window = kwargs.pop("cycle_window", 4)
        timeout_penalty = kwargs.pop("timeout_penalty", 0.0)
        self.max_battle_turns = (
            None if max_battle_turns is None else int(max_battle_turns)
        )
        if self.max_battle_turns is not None and self.max_battle_turns <= 0:
            raise ValueError("max_battle_turns must be positive or None")
        kwargs.setdefault("log_illegal_top1", False)
        kwargs.setdefault("trace_inference", False)
        super().__init__(**kwargs)
        self.reward_config = RewardConfig(
            mode=str(reward_mode),
            gamma=float(reward_gamma),
            cycle_penalty=float(cycle_penalty),
            cycle_window=int(cycle_window),
            timeout_penalty=float(timeout_penalty),
        )
        self.reward_contract = self.reward_config.contract_payload()
        self.reward_contract_hash = self.reward_config.contract_hash()
        self.obs_queue: queue.Queue[
            tuple[np.ndarray, np.ndarray, float, bool, dict[str, Any]]
        ] = queue.Queue()
        self.action_queue: queue.Queue[np.ndarray | None] = queue.Queue()
        self._last_reward_snap: BattleSnapshot | None = None
        self._reward_fingerprints: deque[tuple[object, ...]] = deque(
            maxlen=self.reward_config.cycle_window
        )
        self._timeout_pending = False
        self._rl_decisions: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def _remaining_mon_count(team: Any) -> int | None:
        """Count non-fainted team members for evaluation stratum diagnostics.

        Poke-env may expose a mapping or an iterable here.  An unrevealed
        Pokémon can have ``hp=None``; it is still treated as alive unless the
        simulator explicitly marks it fainted.  Returning ``None`` for an
        unavailable team keeps the endgame label conservative.
        """
        if team is None:
            return None
        try:
            members = team.values() if hasattr(team, "values") else team
            count = 0
            for mon in members:
                if bool(getattr(mon, "fainted", False)):
                    continue
                hp = getattr(mon, "hp", None)
                if hp is not None and int(hp) <= 0:
                    continue
                count += 1
            return count
        except (TypeError, ValueError):
            return None

    def _record_rl_decision(
        self,
        battle: DoubleBattle,
        *,
        obs: np.ndarray,
        mask: np.ndarray,
        action: np.ndarray,
        sample_kind: str,
    ) -> None:
        if not getattr(self, "capture_rl_decisions", False):
            return
        pair = np.asarray(action, dtype=np.int64).reshape(2)
        remaining_team = self._remaining_mon_count(getattr(battle, "team", None))
        remaining_opponent_team = self._remaining_mon_count(
            getattr(battle, "opponent_team", None)
        )
        self._rl_decisions.setdefault(battle.battle_tag, []).append(
            {
                "turn": int(battle.turn),
                "player_role": getattr(battle, "player_role", None),
                "sample_kind": sample_kind,
                "active_species": [
                    getattr(mon, "species", None)
                    for mon in getattr(battle, "active_pokemon", [])
                ],
                "opponent_active_species": [
                    getattr(mon, "species", None)
                    for mon in getattr(battle, "opponent_active_pokemon", [])
                ],
                "team_species": [
                    getattr(mon, "species", None)
                    for mon in getattr(battle, "team", {}).values()
                ],
                "opponent_team_species": [
                    getattr(mon, "species", None)
                    for mon in getattr(battle, "opponent_team", {}).values()
                ],
                "force_switch": list(getattr(battle, "force_switch", []) or []),
                "forced_switch": any(getattr(battle, "force_switch", []) or []),
                "remaining_team_count": remaining_team,
                "remaining_opponent_team_count": remaining_opponent_team,
                "endgame": bool(
                    remaining_team is not None
                    and remaining_opponent_team is not None
                    and remaining_team > 0
                    and remaining_opponent_team > 0
                    and min(remaining_team, remaining_opponent_team) <= 2
                ),
                "obs": np.asarray(obs).copy(),
                "mask": np.asarray(mask, dtype=bool).copy(),
                "action": pair.copy(),
                "action_labels": [
                    format_live_canonical_action(battle, slot, int(pair[slot]))
                    for slot in range(2)
                ],
            }
        )

    def pop_rl_decisions(self, battle_tag: str) -> list[dict[str, Any]]:
        """Drain captured Gym/direct parity records for one battle."""
        return self._rl_decisions.pop(battle_tag, [])

    def reset_rl_state(self) -> None:
        """Clear per-episode reward bookkeeping (call on env reset)."""
        self._last_reward_snap = None
        self._reward_fingerprints.clear()
        self._timeout_pending = False

    def _calculate_reward(
        self,
        battle: DoubleBattle,
        *,
        timeout: bool = False,
        observation: np.ndarray | None = None,
    ) -> tuple[float, BattleSnapshot]:
        current_snapshot = BattleSnapshot.from_battle(battle)
        current_fingerprint = current_snapshot.fingerprint(observation)
        reward, snapshot = calc_step_reward(
            self._last_reward_snap,
            battle,
            self.reward_config,
            cycle_seen=current_fingerprint in self._reward_fingerprints,
            timeout=timeout,
        )
        self._reward_fingerprints.append(current_fingerprint)
        return reward, snapshot

    def release_action_wait(self) -> None:
        """Unblock a pending Gym action wait without submitting a battle order."""
        self.action_queue.put(None)

    def _turn_limit_reached(self, battle: DoubleBattle) -> bool:
        max_battle_turns = getattr(self, "max_battle_turns", None)
        return (
            max_battle_turns is not None
            and int(battle.turn) >= max_battle_turns
        )

    def _build_rl_packet(
        self, battle: DoubleBattle
    ) -> tuple[np.ndarray, np.ndarray, float, dict[str, Any], np.ndarray]:
        """Mirror TransformerPlayer inputs without running BC inference."""
        x, _, view, sample_kind, snapshot = self._stacked_input(battle)
        obs = x.squeeze(0).detach().cpu().numpy().astype(np.float32)

        mask0 = self._canonical_mask(battle, 0, view=view, sample_kind=sample_kind)
        mask1 = self._canonical_mask(battle, 1, view=view, sample_kind=sample_kind)
        mask = np.concatenate(
            [mask0.detach().cpu().numpy().astype(bool), mask1.detach().cpu().numpy().astype(bool)]
        )
        if not mask.any():
            mask[0] = True

        reward, self._last_reward_snap = self._calculate_reward(
            battle, observation=obs
        )
        info = {
            "battle_turn": int(battle.turn),
            "battle_won": False,
            "battle_lost": False,
            "player_role": getattr(battle, "player_role", None),
            "force_switch": list(battle.force_switch),
            "reward_mode": self.reward_config.mode,
            "reward_contract": self.reward_contract,
            "reward_contract_hash": self.reward_contract_hash,
        }
        return obs, mask, reward, info, snapshot

    async def choose_move(self, battle: DoubleBattle) -> BattleOrder:
        if self._turn_limit_reached(battle):
            self._timeout_pending = True
            self._turn_limit_hits.add(battle.battle_tag)
            return ForfeitBattleOrder()
        if battle.wait and not any(battle.force_switch):
            return DefaultBattleOrder()

        obs, mask, reward, info, snapshot = self._build_rl_packet(battle)
        sample_kind = "force_switch" if any(battle.force_switch) else "turn"
        self.obs_queue.put((obs, mask, reward, False, info))

        loop = asyncio.get_running_loop()
        rl_action = await loop.run_in_executor(None, self.action_queue.get)
        if rl_action is None:
            return DefaultBattleOrder()
        pair = np.asarray(rl_action, dtype=np.int64).reshape(2)
        ca0, ca1 = int(pair[0]), int(pair[1])
        self._record_rl_decision(
            battle,
            obs=obs,
            mask=mask,
            action=pair,
            sample_kind=sample_kind,
        )

        order = canonical_indices_to_battle_order(battle, ca0, ca1)
        if not isinstance(order, DefaultBattleOrder) and not any(battle.force_switch):
            self._commit_trajectory(battle, snapshot)
        return order

    def _battle_finished_callback(self, battle: DoubleBattle) -> None:
        super()._battle_finished_callback(battle)
        timed_out = bool(self._timeout_pending)
        try:
            x, _, _, _, _ = self._stacked_input(battle)
            obs = x.squeeze(0).detach().cpu().numpy().astype(np.float32)
        except Exception:
            obs = np.zeros((STACKED_N_TOKENS, N_FIELDS), dtype=np.float32)
        reward, self._last_reward_snap = self._calculate_reward(
            battle, timeout=timed_out, observation=obs
        )
        self._timeout_pending = False
        mask = np.ones(ACTION_SIZE * 2, dtype=bool)
        self.obs_queue.put(
            (
                obs,
                mask,
                reward,
                True,
                {
                    "battle_won": bool(battle.won),
                    "battle_lost": bool(battle.lost),
                    "battle_turn": int(battle.turn),
                    "player_role": getattr(battle, "player_role", None),
                    "reward_mode": self.reward_config.mode,
                    "timeout": timed_out,
                    "turn_limit_hit": bool(
                        battle.battle_tag in self._turn_limit_hits
                    ),
                    "same_turn_limit_hit": bool(
                        battle.battle_tag in self._same_turn_limit_hits
                    ),
                    "reward_contract": self.reward_contract,
                    "reward_contract_hash": self.reward_contract_hash,
                },
            )
        )
