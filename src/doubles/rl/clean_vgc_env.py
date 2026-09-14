"""Gymnasium env backed by RLEvalPlayer — one step per Showdown decision."""

from __future__ import annotations

import asyncio
import queue
import random
import threading
import time
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, MultiDiscrete
from poke_env.ps_client.account_configuration import AccountConfiguration

from config.settings import BATTLE_FORMAT, USE_OPPONENT_TEAM_POOL
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.doubles.players.max_damage_player import MaxDamagePlayer
from src.doubles.players.preview_orchestrator import (
    CoveragePreviewOrchestrator,
    FixedPreviewOrchestrator,
)
from src.doubles.rl.rl_eval_player import RLEvalPlayer
from src.doubles.rl.transition_dataset import transition_contract_hash
from src.doubles.teams.team_pool import load_agent_team, load_opponent_team_builder

QUEUE_TIMEOUT_S = 300.0
CLOSE_LISTEN_TIMEOUT_S = 5.0


def _close_player_connections(players: Iterable[Any]) -> None:
    """Close each distinct poke-env Showdown client before interpreter exit."""
    unique_players = list({id(player): player for player in players}.values())

    async def _stop_one(player: Any) -> BaseException | None:
        try:
            await asyncio.wait_for(
                player.ps_client.stop_listening(), timeout=CLOSE_LISTEN_TIMEOUT_S
            )
        except Exception as exc:
            return exc
        return None

    async def _close_all() -> list[BaseException | None]:
        return await asyncio.gather(*(_stop_one(player) for player in unique_players))

    if not unique_players:
        return
    for result in asyncio.run(_close_all()):
        if isinstance(result, BaseException):
            # poke-env creates the websocket lazily; an intentionally tiny
            # startup-timeout can reach cleanup before that attribute exists.
            if isinstance(result, AttributeError) and "websocket" in str(result):
                continue
            warnings.warn(
                f"Failed to close a poke-env Showdown client: {result}",
                RuntimeWarning,
                stacklevel=2,
            )


class CleanVGCRLEnv(gym.Env):
    """
    Pure gymnasium.Env: steps only when Showdown calls RLEvalPlayer.choose_move.

    No poke-env DoublesEnv / legacy Gym wrappers.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        battle_format: str = BATTLE_FORMAT,
        device: str = "cpu",
        use_opponent_pool: bool = USE_OPPONENT_TEAM_POOL,
        league_opponents: Any | None = None,
        fixed_opponent_id: str | None = None,
        alternate_candidate_challenger: bool = False,
        model_path: str | Path | None = None,
        max_battle_turns: int | None = None,
        max_same_turn_decisions: int | None = None,
        preview_mode: str = "model",
        agent_team: str | None = None,
        reward_mode: str = "legacy_dense",
        reward_gamma: float = 0.99,
        cycle_penalty: float = 0.0,
        cycle_window: int = 4,
        timeout_penalty: float = 0.0,
        capture_transitions: bool = False,
        capture_transition_observations: bool = False,
        team_scheduler: Any | None = None,
        learner_policy_id: str | None = None,
        learner_policy_kind: str | None = "ppo",
        balance_opponent_policy_types: bool = False,
    ) -> None:
        super().__init__()
        self.observation_space = Box(
            low=-np.inf,
            high=np.inf,
            shape=(STACKED_N_TOKENS, N_FIELDS),
            dtype=np.float32,
        )
        self.action_space = MultiDiscrete([ACTION_SIZE, ACTION_SIZE])

        agent_team = agent_team if agent_team is not None else load_agent_team()
        opponent_team = load_opponent_team_builder(use_pool=use_opponent_pool)
        self._league_opponents = league_opponents
        # Optional symmetric general-team scheduler.  When present it owns
        # both rosters and orientation for each reset; the legacy fixed-team
        # behavior remains unchanged when it is omitted.
        self.team_scheduler = team_scheduler
        self.learner_policy_id = learner_policy_id
        self.learner_policy_kind = learner_policy_kind
        self.balance_opponent_policy_types = bool(balance_opponent_policy_types)
        self.capture_transitions = bool(capture_transitions)
        self.capture_transition_observations = bool(capture_transition_observations)
        self._episode_transitions: list[dict[str, Any]] = []
        self._transition_index = 0
        self._last_obs: np.ndarray | None = None
        self._current_team_assignment: Any | None = None
        self._episode_metadata: dict[str, Any] = {}
        self._last_rollout_seed: int | None = None
        self._seed_control = {
            "policy_rng": True,
            "preview_rng": True,
            # poke-env's normal /challenge protocol does not carry a simulator
            # seed.  Keep this explicit so a schedule seed is never mistaken
            # for exact Showdown trajectory reproducibility.
            "showdown_rng": False,
            "mode": "policy_preview_only",
        }
        self._fixed_opponent_id = fixed_opponent_id
        self._opponent_id = "max_damage"
        self._candidate_challenges = True
        if preview_mode not in {"model", "fixed", "coverage"}:
            raise ValueError("preview_mode must be 'model', 'fixed', or 'coverage'")
        self.preview_mode = preview_mode
        self._alternate_candidate_challenger = bool(alternate_candidate_challenger)
        self._next_candidate_challenges = True

        self.player = RLEvalPlayer(
            battle_format=battle_format,
            team=agent_team,
            device=device,
            model_path=model_path,
            max_concurrent_battles=1,
            start_listening=True,
            max_battle_turns=max_battle_turns,
            max_same_turn_decisions=max_same_turn_decisions,
            reward_mode=reward_mode,
            reward_gamma=reward_gamma,
            cycle_penalty=cycle_penalty,
            cycle_window=cycle_window,
            timeout_penalty=timeout_penalty,
            account_configuration=AccountConfiguration.generate("RLEvalAgent", rand=True),
        )
        self.reward_contract = dict(self.player.reward_contract)
        self.reward_contract_hash = str(self.player.reward_contract_hash)
        self.transition_contract_hash = transition_contract_hash(
            self.reward_contract
        )
        if self.preview_mode != "model":
            self.player.preview = (
                FixedPreviewOrchestrator()
                if self.preview_mode == "fixed"
                else CoveragePreviewOrchestrator()
            )
        if league_opponents is None:
            self.opponent = MaxDamagePlayer(
                battle_format=battle_format,
                team=opponent_team,
                max_concurrent_battles=1,
                start_listening=True,
                account_configuration=AccountConfiguration.generate("RLEvalOpp", rand=True),
            )
            if self.preview_mode != "model":
                preview = (
                    FixedPreviewOrchestrator()
                    if self.preview_mode == "fixed"
                    else CoveragePreviewOrchestrator()
                )
                self.opponent._preview_orchestrator = preview
                self.opponent.teampreview = preview.teampreview
        else:
            self.opponent = None

        self._last_mask = np.ones(ACTION_SIZE * 2, dtype=bool)
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._battle_future: Any = None
        self._start_async_loop()

    def _select_opponent(self) -> None:
        if self._league_opponents is None:
            return
        if self._fixed_opponent_id is None:
            member_id, opponent = self._league_opponents.select()
        else:
            member_id, opponent = self._league_opponents.fixed(
                self._fixed_opponent_id
            )
        self._opponent_id = member_id
        self.opponent = opponent

    def set_fixed_opponent(self, member_id: str | None) -> None:
        """Select a named league member for subsequent resets (None restores sampling)."""
        if self._league_opponents is None:
            raise RuntimeError("Fixed opponent selection requires a league opponent pool")
        self._await_battle_done()
        if member_id is not None:
            self._league_opponents.manifest.member(member_id)
        self._fixed_opponent_id = member_id

    def set_candidate_challenges(self, candidate_challenges: bool) -> None:
        """Choose which player initiates subsequent battles for side-balanced eval."""
        self._await_battle_done()
        self._candidate_challenges = bool(candidate_challenges)
        self._next_candidate_challenges = self._candidate_challenges

    def _select_candidate_challenger(self) -> bool:
        """Resolve and advance the candidate's challenger role for one reset."""
        if getattr(self, "_current_team_assignment", None) is not None:
            self._candidate_challenges = bool(
                self._current_team_assignment.candidate_challenges
            )
            self._next_candidate_challenges = not self._candidate_challenges
            return self._candidate_challenges
        if self._alternate_candidate_challenger:
            self._candidate_challenges = self._next_candidate_challenges
            self._next_candidate_challenges = not self._candidate_challenges
        return self._candidate_challenges

    @staticmethod
    def _seed_player_rng(player: Any, seed: int) -> None:
        """Apply a deterministic per-rollout RNG to policy/preview adapters.

        This controls random team previews and heuristic policy choices without
        touching Python's process-global RNG.  The Showdown server RNG remains
        external to poke-env's ordinary challenge protocol and is reported as
        uncontrolled in episode provenance.
        """

        if player is None:
            return
        if hasattr(player, "_rng"):
            player._rng = random.Random(int(seed))
        team_builder = getattr(player, "_team", None)
        if hasattr(team_builder, "_rng"):
            team_builder._rng = random.Random(int(seed))
        preview = getattr(player, "preview", None)
        if isinstance(preview, CoveragePreviewOrchestrator):
            player.preview = CoveragePreviewOrchestrator(seed=int(seed))
        elif isinstance(preview, FixedPreviewOrchestrator):
            pass
        elif preview is not None and hasattr(preview, "_rng"):
            preview._rng = random.Random(int(seed))
        elif hasattr(player, "_preview_orchestrator"):
            orchestrator = getattr(player, "_preview_orchestrator")
            if isinstance(orchestrator, CoveragePreviewOrchestrator):
                orchestrator = CoveragePreviewOrchestrator(seed=int(seed))
                player._preview_orchestrator = orchestrator
                player.teampreview = orchestrator.teampreview
            elif hasattr(orchestrator, "_rng"):
                orchestrator._rng = random.Random(int(seed))
        elif not hasattr(player, "preview") and hasattr(player, "teampreview"):
            # League heuristic players can have a bound preview method rather
            # than the TransformerPlayer ``preview`` attribute.
            replacement = CoveragePreviewOrchestrator(seed=int(seed))
            if getattr(player, "_uses_coverage_preview", False):
                player.teampreview = replacement.teampreview

    def _apply_rollout_seed(self, seed: int | None) -> None:
        if seed is None:
            self._last_rollout_seed = None
            return
        rollout_seed = int(seed)
        self._last_rollout_seed = rollout_seed
        self._seed_player_rng(self.player, rollout_seed)
        self._seed_player_rng(self.opponent, rollout_seed)

    def _await_battle_done(self) -> None:
        if self._battle_future is None:
            return
        try:
            self._battle_future.result(timeout=QUEUE_TIMEOUT_S)
        except Exception:
            pass
        self._battle_future = None

    def _start_async_loop(self) -> None:
        def _run() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            try:
                loop.run_forever()
            finally:
                # choose_move waits on action_queue through this loop's default
                # executor. Shut the executor down explicitly so its non-daemon
                # worker cannot keep Python alive after a completed training run.
                loop.run_until_complete(loop.shutdown_asyncgens())
                loop.run_until_complete(loop.shutdown_default_executor())
                loop.close()

        self._thread = threading.Thread(target=_run, daemon=True, name="CleanVGCRLEnv")
        self._thread.start()
        while self._loop is None:
            time.sleep(0.01)

    def _drain_queues(self) -> None:
        for q in (self.player.obs_queue, self.player.action_queue):
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break

    def action_masks(self) -> np.ndarray:
        return self._last_mask

    def pop_episode_transitions(self) -> list[dict[str, Any]]:
        """Return and clear the exact transition records for the last episode."""

        records = self._episode_transitions
        self._episode_transitions = []
        return records

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        del options
        self._await_battle_done()
        self._drain_queues()
        self.player.reset_battles()
        self._episode_transitions = []
        self._transition_index = 0
        self._last_obs = None
        self._current_team_assignment = None
        if self.team_scheduler is not None:
            assignment = self.team_scheduler.next_assignment()
            self._current_team_assignment = assignment
            self.player.update_team(assignment.learner_team)
        self._select_opponent()
        if self.opponent is None:
            raise RuntimeError("No league opponent was selected")
        if self._current_team_assignment is not None:
            # League policy identity is selected independently of the roster;
            # overwrite the selected player's teambuilder for this episode.
            self.opponent.update_team(self._current_team_assignment.opponent_team)
        self.opponent.reset_battles()
        scheduled_seed = (
            int(self._current_team_assignment.rollout_seed)
            if self._current_team_assignment is not None
            else seed
        )
        self._apply_rollout_seed(scheduled_seed)
        self.player.reset_rl_state()
        candidate_challenges = self._select_candidate_challenger()

        assert self._loop is not None
        challenger, challenged = (
            (self.player, self.opponent)
            if candidate_challenges
            else (self.opponent, self.player)
        )
        self._battle_future = asyncio.run_coroutine_threadsafe(
            challenger.battle_against(challenged, n_battles=1), self._loop
        )

        obs, mask, _reward, done, info = self.player.obs_queue.get(timeout=QUEUE_TIMEOUT_S)
        if done:
            raise RuntimeError("Battle finished before the first RL decision")
        self._last_obs = np.asarray(obs, dtype=np.float32).copy()
        self._last_mask = np.asarray(mask, dtype=bool).copy()
        info = dict(info)
        info["opponent_id"] = self._opponent_id
        info["candidate_challenges"] = candidate_challenges
        info.update(self._episode_info())
        return obs, info

    def _episode_info(self) -> dict[str, Any]:
        """Return immutable per-rollout team/policy provenance."""
        base = {
            "rollout_seed_applied": self._last_rollout_seed,
            "seed_control": dict(self._seed_control),
            "reward_contract": dict(getattr(self, "reward_contract", {})),
            "reward_contract_hash": getattr(self, "reward_contract_hash", None),
            "transition_contract_hash": getattr(
                self, "transition_contract_hash", None
            ),
        }
        if self._current_team_assignment is None:
            return base
        opponent_policy_kind = None
        if self._league_opponents is not None:
            opponent_policy_kind = self._league_opponents.manifest.member(
                self._opponent_id
            ).kind
        assignment = self._current_team_assignment.as_dict(
            learner_policy_id=self.learner_policy_id,
            learner_policy_kind=self.learner_policy_kind,
            opponent_policy_id=self._opponent_id,
            opponent_policy_kind=opponent_policy_kind,
        )
        return {
            "team_assignment": assignment,
            "learner_team_id": assignment["learner"]["team_id"],
            "learner_family_id": assignment["learner"]["family_id"],
            "opponent_team_id": assignment["opponent"]["team_id"],
            "opponent_family_id": assignment["opponent"]["family_id"],
            "learner_policy_id": self.learner_policy_id,
            "learner_policy_kind": self.learner_policy_kind,
            "opponent_policy_id": self._opponent_id,
            "opponent_policy_kind": opponent_policy_kind,
            "rollout_seed": assignment["rollout_seed"],
            "orientation": assignment["orientation"],
            **base,
        }

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_array = np.asarray(action, dtype=np.int64).reshape(2).copy()
        previous_obs = (
            None if self._last_obs is None else np.asarray(self._last_obs).copy()
        )
        previous_mask = np.asarray(self._last_mask, dtype=bool).copy()
        self.player.action_queue.put(action_array)
        obs, mask, reward, done, info = self.player.obs_queue.get(timeout=QUEUE_TIMEOUT_S)
        next_obs = np.asarray(obs, dtype=np.float32).copy()
        next_mask = np.asarray(mask, dtype=bool).copy()
        self._last_obs = next_obs
        self._last_mask = next_mask
        info = dict(info)
        info["action_masks"] = next_mask
        info["opponent_id"] = self._opponent_id
        info["candidate_challenges"] = self._candidate_challenges
        info.update(self._episode_info())
        truncated = bool(
            done
            and (
                info.get("timeout")
                or info.get("turn_limit_hit")
                or info.get("same_turn_limit_hit")
            )
        )
        terminated = bool(done and not truncated)
        info["terminated"] = terminated
        info["truncated"] = truncated
        info["discount"] = (
            0.0
            if terminated or truncated
            else float(self.player.reward_config.gamma)
        )
        if self.capture_transitions:
            if previous_obs is None:
                raise RuntimeError("transition capture missing the previous observation")
            record: dict[str, Any] = {
                "transition_index": int(self._transition_index),
                "action": action_array,
                "reward": float(reward),
                "terminated": terminated,
                "truncated": truncated,
                "discount": float(info["discount"]),
                "reward_contract_hash": self.reward_contract_hash,
                "transition_contract_hash": self.transition_contract_hash,
                "rollout_seed": info.get("rollout_seed"),
                "rollout_seed_applied": info.get("rollout_seed_applied"),
                "learner_team_id": info.get("learner_team_id"),
                "learner_family_id": info.get("learner_family_id"),
                "opponent_team_id": info.get("opponent_team_id"),
                "opponent_family_id": info.get("opponent_family_id"),
                "opponent_id": info.get("opponent_id"),
                "orientation": info.get("orientation"),
                "team_assignment": info.get("team_assignment"),
            }
            if self.capture_transition_observations:
                record.update(
                    {
                        "observation": previous_obs,
                        "action_mask": previous_mask,
                        "next_observation": next_obs,
                        "next_action_mask": next_mask,
                    }
                )
            self._episode_transitions.append(record)
            self._transition_index += 1
        if done:
            info["battle_won"] = bool(info.get("battle_won"))
            info["battle_lost"] = bool(info.get("battle_lost"))
            if self.capture_transitions:
                info["transition_records"] = list(self._episode_transitions)
        return next_obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        # A rollout normally ends mid-battle. Release any choose_move call that
        # is blocked in run_in_executor(action_queue.get) before cancelling the
        # battle and shutting down the loop's executor.
        release_action_wait = getattr(self.player, "release_action_wait", None)
        if release_action_wait is None:
            self.player.action_queue.put(None)
        else:
            release_action_wait()

        if self._battle_future is not None:
            self._battle_future.cancel()
            try:
                self._battle_future.result(timeout=5.0)
            except Exception:
                pass
            self._battle_future = None

        players = [self.player]
        if self._league_opponents is None:
            if self.opponent is not None:
                players.append(self.opponent)
        else:
            players.extend(self._league_opponents.instantiated_players())
        _close_player_connections(players)

        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5.0)
