"""Record Showdown HTML replays using a trained MaskablePPO policy."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import torch
from poke_env.battle.double_battle import DoubleBattle
from poke_env.player.battle_order import (
    BattleOrder,
    DefaultBattleOrder,
    ForfeitBattleOrder,
)
from sb3_contrib import MaskablePPO

from src.doubles.battle.canonical_inference import canonical_indices_to_battle_order
from src.doubles.battle.joint_action_scorer import (
    JointActionSelection,
    rank_autoregressive_legal_joint_actions,
)
from src.doubles.battle.move_order import apply_joint_slot1_mask_torch
from src.doubles.evaluation.battle_inference_trace import (
    format_live_battle_brief,
    summarize_server_request,
)
from src.doubles.rl.rl_eval_player import RLEvalPlayer
from src.doubles.planning.bounded_lookahead import (
    BoundedLookaheadConfig,
    find_legal_damage_escape,
    joint_order_is_all_status_or_pass,
    rerank_with_bounded_lookahead,
)


class RLReplayPlayer(RLEvalPlayer):
    """
    TransformerPlayer observation/mask path with MaskablePPO inference.

    Used for HTML replay recording and live inference traces (no Gym queues).
    """

    def __init__(
        self,
        rl_model: MaskablePPO,
        *,
        deterministic: bool = True,
        lookahead_config: BoundedLookaheadConfig | None = None,
        max_same_turn_decisions: int | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("log_illegal_top1", False)
        kwargs.setdefault("trace_inference", False)
        # The bridge also owns a TransformerPlayer-compatible encoder for
        # protocol observations.  Reuse the PPO policy's embedded BC trunk so
        # typed/mechanics checkpoints do not silently fall back to the global
        # live checkpoint.
        kwargs.setdefault(
            "model_path",
            getattr(getattr(rl_model, "policy", None), "_bc_model_path", None),
        )
        super().__init__(**kwargs)
        self._rl_model = rl_model
        self._deterministic = deterministic
        self.lookahead_config = lookahead_config or BoundedLookaheadConfig()
        self._lookahead_no_progress: dict[str, int] = {}
        self._lookahead_traces: dict[str, list[dict[str, object]]] = {}
        self.max_same_turn_decisions = max_same_turn_decisions
        self._same_turn_decisions: dict[str, tuple[int, int]] = {}
        self._same_turn_limit_hits: set[str] = set()

    def drain_lookahead_trace(self, battle_tag: str) -> list[dict[str, object]]:
        return self._lookahead_traces.pop(battle_tag, [])

    def pop_same_turn_limit_hit(self, battle_tag: str) -> bool:
        hit = battle_tag in self._same_turn_limit_hits
        self._same_turn_limit_hits.discard(battle_tag)
        return hit

    def reset_battles(self) -> None:
        tags = tuple(self._battles)
        super().reset_battles()
        for tag in tags:
            self._lookahead_no_progress.pop(tag, None)
            self._lookahead_traces.pop(tag, None)
            self._same_turn_decisions.pop(tag, None)
            self._same_turn_limit_hits.discard(tag)

    def _rl_slot_logits(
        self, obs: np.ndarray, *, selected_a0: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        policy = self._rl_model.policy
        obs_t = torch.as_tensor(
            obs, dtype=torch.float32, device=policy.device
        ).unsqueeze(0)
        with torch.no_grad():
            features = policy.extract_features(obs_t)
            latent_pi, _ = policy.mlp_extractor(features)
            cloner = policy.features_extractor.cloner
            logits0 = cloner.slot0_logits_from_pooled(latent_pi)
            selected = torch.as_tensor(
                [selected_a0], dtype=torch.long, device=latent_pi.device
            )
            logits1 = cloner.slot1_logits_from_pooled(latent_pi, selected)
            return logits0[0], logits1[0]

    def _rl_joint_logits(self, obs: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """Return slot-A and all conditioned slot-B logits for top-K search."""
        policy = self._rl_model.policy
        obs_t = torch.as_tensor(
            obs, dtype=torch.float32, device=policy.device
        ).unsqueeze(0)
        with torch.no_grad():
            features = policy.extract_features(obs_t)
            latent_pi, _ = policy.mlp_extractor(features)
            cloner = policy.features_extractor.cloner
            logits0 = cloner.slot0_logits_from_pooled(latent_pi)
            if bool(cloner.config.slot1_conditioned):
                logits1 = cloner.all_conditioned_slot1_logits(latent_pi)
            else:
                base = cloner.slot1_logits_from_pooled(latent_pi)
                logits1 = base[:, None, :].expand(-1, logits0.shape[1], -1)
        return logits0[0], logits1[0]

    async def choose_move(self, battle: DoubleBattle) -> BattleOrder:
        if self._turn_limit_reached(battle):
            self._turn_limit_hits.add(battle.battle_tag)
            return ForfeitBattleOrder()
        same_turn_limit = getattr(self, "max_same_turn_decisions", None)
        if same_turn_limit is not None:
            tag = battle.battle_tag
            turn = int(battle.turn)
            previous_turn, previous_count = self._same_turn_decisions.get(
                tag, (-1, 0)
            )
            count = previous_count + 1 if previous_turn == turn else 1
            self._same_turn_decisions[tag] = (turn, count)
            if count > same_turn_limit:
                self._same_turn_limit_hits.add(tag)
                return ForfeitBattleOrder()
        if battle.wait and not any(battle.force_switch):
            if self.trace_inference:
                tag = battle.battle_tag
                idx = self._decision_counters.get(tag, 0) + 1
                self._decision_counters[tag] = idx
                self._inference_traces.setdefault(tag, []).append(
                    {
                        "decision_index": idx,
                        "kind": "wait",
                        "battle_tag": tag,
                        "turn": int(battle.turn),
                        "state_text": format_live_battle_brief(battle),
                        "server_request": summarize_server_request(battle),
                        "battle_events_since_last": self._events_since_last_decision(
                            battle
                        ),
                    }
                )
            return DefaultBattleOrder()

        x, trajectory_frames, view, sample_kind, snapshot = self._stacked_input(battle)
        obs = x.squeeze(0).detach().cpu().numpy().astype(np.float32)

        mask0 = self._canonical_mask(battle, 0, view=view, sample_kind=sample_kind)
        mask1 = self._canonical_mask(battle, 1, view=view, sample_kind=sample_kind)
        mask = np.concatenate(
            [
                mask0.detach().cpu().numpy().astype(bool),
                mask1.detach().cpu().numpy().astype(bool),
            ]
        )
        if not mask.any():
            mask[0] = True

        action, _ = self._rl_model.predict(
            obs,
            deterministic=self._deterministic,
            action_masks=mask,
        )
        pair = np.asarray(action, dtype=np.int64).reshape(2)
        ca0, ca1 = int(pair[0]), int(pair[1])
        lookahead_config = getattr(self, "lookahead_config", None)
        if (
            lookahead_config is not None
            and lookahead_config.enabled
            and self._deterministic
        ):
            lookahead_started = time.perf_counter()
            logits0, conditioned_logits1 = self._rl_joint_logits(obs)
            mask0_t = torch.as_tensor(mask0, dtype=torch.bool, device=logits0.device)
            mask1_t = torch.as_tensor(mask1, dtype=torch.bool, device=logits0.device)
            force = any(battle.force_switch)
            tag = battle.battle_tag
            no_progress_streak = self._lookahead_no_progress.get(tag, 0)
            ranking_k = (
                lookahead_config.escape_top_k
                if no_progress_streak >= lookahead_config.activate_after_no_progress
                else lookahead_config.top_k
            )
            candidates = rank_autoregressive_legal_joint_actions(
                logits0,
                lambda candidate_a0: conditioned_logits1[candidate_a0],
                mask0_t,
                lambda candidate_a0: apply_joint_slot1_mask_torch(
                    mask1_t,
                    a0_canonical=candidate_a0,
                    force_switch=force,
                ),
                top_k=ranking_k,
            )
            if no_progress_streak >= lookahead_config.activate_after_no_progress:
                escape = find_legal_damage_escape(
                    battle,
                    mask0_t,
                    lambda candidate_a0: apply_joint_slot1_mask_torch(
                        mask1_t,
                        a0_canonical=candidate_a0,
                        force_switch=force,
                    ),
                )
                if escape is not None and all(
                    row.actions != escape for row in candidates
                ):
                    floor_score = candidates[-1].score if candidates else -100.0
                    candidates.append(
                        JointActionSelection(
                            escape[0],
                            escape[1],
                            floor_score - 20.0,
                            candidates[0].legal_pair_count if candidates else 0,
                        )
                    )
            decision = rerank_with_bounded_lookahead(
                battle,
                candidates,
                config=lookahead_config,
                no_progress_streak=no_progress_streak,
            )
            ca0, ca1 = decision.selected
            pair = np.asarray([ca0, ca1], dtype=np.int64)
            trace = decision.as_dict()
            trace.update(
                {
                    "turn": int(battle.turn),
                    "battle_tag": tag,
                    "elapsed_ms": (time.perf_counter() - lookahead_started) * 1000.0,
                }
            )
            self._lookahead_traces.setdefault(tag, []).append(trace)

            selected_order = canonical_indices_to_battle_order(battle, ca0, ca1)
            if isinstance(selected_order, DefaultBattleOrder):
                self._lookahead_no_progress[tag] = 0
            elif joint_order_is_all_status_or_pass(selected_order):
                self._lookahead_no_progress[tag] = self._lookahead_no_progress.get(tag, 0) + 1
            else:
                self._lookahead_no_progress[tag] = 0
        self._record_rl_decision(
            battle,
            obs=obs,
            mask=mask,
            action=pair,
            sample_kind=sample_kind,
        )

        if self.trace_inference:
            logits0, logits1 = self._rl_slot_logits(obs, selected_a0=ca0)
            raw0 = int(logits0.argmax().item())
            raw1 = int(logits1.argmax().item())
            self._record_inference_trace(
                battle,
                logits0=logits0.detach().cpu(),
                logits1=logits1.detach().cpu(),
                mask0=mask0,
                mask1=mask1,
                ca0=ca0,
                ca1=ca1,
                raw0=raw0,
                raw1=raw1,
                trajectory_frames=trajectory_frames,
                observation=obs,
            )

        order = canonical_indices_to_battle_order(battle, ca0, ca1)
        if not isinstance(order, DefaultBattleOrder) and not any(battle.force_switch):
            self._commit_trajectory(battle, snapshot)
        return order
