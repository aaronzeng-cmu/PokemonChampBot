"""Transformer BC player: TeamPreviewModel at Turn 0 + neural net from Turn 1."""

from __future__ import annotations

import json
import logging
import traceback
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
from poke_env.battle.double_battle import DoubleBattle
from poke_env.player.battle_order import (
    BattleOrder,
    DefaultBattleOrder,
    ForfeitBattleOrder,
)
from poke_env.player.player import Player

from config.settings import BATTLE_FORMAT, BC_MODEL_PATH, TEAM_PATH
from src.doubles.battle.canonical_inference import (
    canonical_indices_to_battle_order,
    pick_masked_canonical_indices,
    submission_debug,
)
from src.doubles.battle.move_order import (
    apply_joint_slot1_mask_numpy,
    classify_action_correction,
    format_live_canonical_action,
    is_true_fallback,
)
from src.doubles.data.live_log_bridge import (
    encode_live_as_log,
    model_action_outputs,
    pick_masked_dual_force_actions,
    pick_masked_live_log_actions,
    slot_mask_for_live,
)
from src.core.data.state_tokenizer import (
    N_FIELDS,
    N_TOKENS,
    TRAJECTORY_DEPTH,
    encode_battle,
    push_trajectory,
    stack_trajectory,
    trajectory_frame_fingerprints,
)
from src.doubles.planning.meta_database import MetaDatabase
from src.doubles.evaluation.battle_inference_trace import (
    action_record,
    encode_request_protocol_line,
    format_live_battle_brief,
    format_battle_timeline,
    summarize_protocol_lines,
    summarize_server_request,
    topk_live_choices,
)
from src.core.model.transformer_bot import (
    assert_runtime_feature_contract,
    load_model,
)
from src.doubles.players.preview_orchestrator import PreviewOrchestrator

_logger = logging.getLogger(__name__)


def _legal_pair_for_masks(
    pair: tuple[int, int],
    masks: dict[str, np.ndarray],
    force_switch: bool,
) -> bool:
    """Validate an action-reranker result against canonical joint masks."""

    try:
        a0, a1 = int(pair[0]), int(pair[1])
        mask_a = np.asarray(masks["slot_a"], dtype=bool).reshape(-1)
        mask_b = np.asarray(masks["slot_b"], dtype=bool).reshape(-1)
    except (KeyError, TypeError, ValueError, IndexError):
        return False
    if mask_a.ndim != 1 or mask_b.ndim != 1:
        return False
    if not (0 <= a0 < mask_a.size and 0 <= a1 < mask_b.size and mask_a[a0]):
        return False
    legal_b = apply_joint_slot1_mask_numpy(
        mask_b,
        a0_canonical=a0,
        force_switch=bool(force_switch),
    )
    return bool(legal_b[a1])


class TransformerPlayer(Player):
    def __init__(
        self,
        *,
        model_path: Path | str | None = None,
        battle_format: str = BATTLE_FORMAT,
        team: Optional[str] = None,
        device: str = "cpu",
        preview: PreviewOrchestrator | None = None,
        log_illegal_top1: bool = True,
        trace_inference: bool = False,
        trace_top_k: int = 5,
        capture_input_packets: bool = False,
        capture_battle_log: bool = True,
        max_same_turn_decisions: int | None = None,
        max_battle_turns: int | None = None,
        action_reranker: object | None = None,
        rerank_policy: object | None = None,
        **kwargs,
    ):
        if team is None:
            team = TEAM_PATH.read_text(encoding="utf-8")
        super().__init__(battle_format=battle_format, team=team, **kwargs)
        self.device = device
        path = Path(model_path or BC_MODEL_PATH)
        if path.is_file():
            self.model = load_model(path, device=device)
            # A typed/mechanics checkpoint must be run with the same tokenizer
            # settings that produced it. Contractless historical checkpoints
            # remain supported by the compatibility loader.
            assert_runtime_feature_contract(
                self.model,
                context=f"live checkpoint {path}",
            )
        else:
            from src.core.model.transformer_bot import VGCBehaviorCloner

            self.model = VGCBehaviorCloner().to(device)
            self.model.eval()
        self.preview = preview or PreviewOrchestrator()
        self._trajectory_history: dict[str, deque[np.ndarray]] = {}
        self.log_illegal_top1 = log_illegal_top1
        self.illegal_top1_events: list[dict] = []
        self.trace_inference = trace_inference
        self.trace_top_k = trace_top_k
        # Packet capture is an explicit diagnostic because a full battle trace
        # can contain hundreds of (39, 25) tensors.  When enabled, each
        # inference record carries the exact observation and canonical masks so
        # another policy can be evaluated offline on the same packet.
        self.capture_input_packets = bool(capture_input_packets)
        # Protocol capture is part of the authoritative model input, not merely
        # optional observability. Disabling it silently switches _stacked_input
        # to the less-complete encode_battle fallback and changes legality masks.
        if not capture_battle_log:
            _logger.warning(
                "capture_battle_log=False is deprecated; protocol capture remains "
                "enabled because inference depends on it"
            )
        self.capture_battle_log = True
        self._inference_traces: dict[str, list[dict]] = {}
        self._protocol_logs: dict[str, list[str]] = {}
        self._protocol_cursor: dict[str, int] = {}
        self._teampreview_cmds: dict[str, str] = {}
        self._decision_counters: dict[str, int] = {}
        self._last_trajectory_push_turn: dict[str, int] = {}
        self._pending_snapshot: dict[str, np.ndarray] = {}
        self._meta_db = MetaDatabase(live_fetch=False)
        self._log_views: dict[str, object] = {}
        self.max_same_turn_decisions = max_same_turn_decisions
        self.max_battle_turns = (
            None if max_battle_turns is None else int(max_battle_turns)
        )
        if self.max_battle_turns is not None and self.max_battle_turns <= 0:
            raise ValueError("max_battle_turns must be positive or None")
        self._same_turn_decisions: dict[str, tuple[int, int]] = {}
        self._same_turn_limit_hits: set[str] = set()
        self._turn_limit_hits: set[str] = set()
        # Optional simulator-only decision hook.  It receives the exact
        # V3a baseline action plus the same packet/masks used for inference
        # and may return a replacement action and an audit trace.  The hook is
        # intentionally opt-in so ordinary BC and CV execution remain
        # unchanged; live tap code never sets it.
        self.action_reranker = action_reranker
        self.rerank_policy = rerank_policy

    def pop_same_turn_limit_hit(self, battle_tag: str) -> bool:
        hit = battle_tag in self._same_turn_limit_hits
        self._same_turn_limit_hits.discard(battle_tag)
        return hit

    def pop_turn_limit_hit(self, battle_tag: str) -> bool:
        """Return and clear whether this player forfeited at its turn cap."""

        hit = battle_tag in self._turn_limit_hits
        self._turn_limit_hits.discard(battle_tag)
        return hit

    def teampreview(self, battle: DoubleBattle) -> str:
        cmd = self.preview.teampreview(battle)
        if self.trace_inference:
            self._teampreview_cmds[battle.battle_tag] = cmd
        return cmd

    def _log_crash(self, battle: DoubleBattle, where: str, exc: Exception) -> None:
        """Append a full traceback to a crash file so a forfeit-avoiding random
        fallback can still be debugged offline. Never raises."""
        try:
            from config.settings import ROOT_DIR

            crash_dir = Path(ROOT_DIR) / "logs" / "crashes"
            crash_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            tag = getattr(battle, "battle_tag", "unknown")
            turn = getattr(battle, "turn", "?")
            path = crash_dir / f"crash_{stamp}_{where}.log"
            with path.open("a", encoding="utf-8") as fh:
                fh.write(
                    f"=== {datetime.now(timezone.utc).isoformat()} "
                    f"site={where} battle={tag} turn={turn} ===\n"
                )
                fh.write("".join(traceback.format_exception(exc)))
                fh.write("\n")
            _logger.error("TransformerPlayer crash at %s (battle=%s): %s", where, tag, exc)
        except Exception:
            # Logging must never be the thing that crashes the battle.
            _logger.exception("Failed to write crash log for %s", where)

    def drain_illegal_top1_events(self) -> list[dict]:
        """Return and clear logged illegal raw top-1 decisions."""
        out = list(self.illegal_top1_events)
        self.illegal_top1_events.clear()
        return out

    def drain_inference_trace(self, battle_tag: str) -> dict:
        """Return full inference + protocol trace for one battle."""
        log = self._protocol_logs.get(battle_tag, [])
        cursor = self._protocol_cursor.get(battle_tag, 0)
        if cursor < len(log):
            tail = summarize_protocol_lines(log[cursor:])
            if tail and self._inference_traces.get(battle_tag):
                self._inference_traces[battle_tag][-1]["battle_events_since_last"] = (
                    self._inference_traces[battle_tag][-1].get(
                        "battle_events_since_last", []
                    )
                    + tail
                )
            self._protocol_cursor[battle_tag] = len(log)

        all_events = summarize_protocol_lines(log)
        return {
            "battle_tag": battle_tag,
            "teampreview": self._teampreview_cmds.pop(battle_tag, None),
            "decisions": self._inference_traces.pop(battle_tag, []),
            "protocol_log": self._protocol_logs.pop(battle_tag, []),
            "battle_timeline": format_battle_timeline(all_events),
            "battle_events": all_events,
        }

    def pop_all_inference_traces(self) -> list[dict]:
        """Drain traces for all battles seen this session."""
        tags = set(self._inference_traces) | set(self._protocol_logs) | set(
            self._teampreview_cmds
        )
        out = [self.drain_inference_trace(tag) for tag in sorted(tags)]
        self._decision_counters.clear()
        self._protocol_cursor.clear()
        self._last_trajectory_push_turn.clear()
        self._pending_snapshot.clear()
        return out

    def reset_battles(self) -> None:
        """Clear finished poke-env battles and their protocol/input caches."""
        tags = tuple(self._battles)
        super().reset_battles()
        for tag in tags:
            self._trajectory_history.pop(tag, None)
            self._inference_traces.pop(tag, None)
            self._protocol_logs.pop(tag, None)
            self._protocol_cursor.pop(tag, None)
            self._teampreview_cmds.pop(tag, None)
            self._decision_counters.pop(tag, None)
            self._last_trajectory_push_turn.pop(tag, None)
            self._pending_snapshot.pop(tag, None)
            self._log_views.pop(tag, None)
            self._same_turn_decisions.pop(tag, None)
            self._same_turn_limit_hits.discard(tag)
            self._turn_limit_hits.discard(tag)

    def _events_since_last_decision(self, battle: DoubleBattle) -> list[str]:
        tag = battle.battle_tag
        log = self._protocol_logs.get(tag, [])
        cursor = self._protocol_cursor.get(tag, 0)
        events = summarize_protocol_lines(log[cursor:])
        self._protocol_cursor[tag] = len(log)
        return events

    async def _handle_battle_message(self, split_messages):
        await super()._handle_battle_message(split_messages)
        if not self.capture_battle_log:
            return
        try:
            battle = await self._get_battle(split_messages[0][0])
            tag = battle.battle_tag
            log = self._protocol_logs.setdefault(tag, [])
            for split_message in split_messages[1:]:
                if not split_message:
                    continue
                if len(split_message) >= 2 and split_message[1] in ("", "request"):
                    if split_message[1] == "":
                        log.append("|" + "|".join(split_message[1:]))
                    elif split_message[1] == "request":
                        if len(split_message) >= 3 and split_message[2]:
                            try:
                                request = json.loads(split_message[2])
                                log.append(encode_request_protocol_line(request))
                            except json.JSONDecodeError:
                                log.append("|request|...")
                        else:
                            log.append("|request|...")
                elif len(split_message) >= 2:
                    log.append("|" + "|".join(split_message[1:]))
        except Exception:
            pass

    def _history_for(self, battle: DoubleBattle) -> deque[np.ndarray]:
        tag = battle.battle_tag
        if tag not in self._trajectory_history:
            self._trajectory_history[tag] = deque(maxlen=TRAJECTORY_DEPTH)
        return self._trajectory_history[tag]

    @staticmethod
    def _protocol_side(battle: DoubleBattle) -> str:
        """Return this client's actual Showdown side for global protocol logs."""
        role = getattr(battle, "player_role", None)
        return role if role in ("p1", "p2") else "p1"

    def _commit_trajectory(self, battle: DoubleBattle, snapshot: np.ndarray) -> None:
        if any(battle.force_switch):
            return
        tag = battle.battle_tag
        turn = int(battle.turn)
        if self._last_trajectory_push_turn.get(tag) == turn:
            return
        dq = self._history_for(battle)
        history_list = list(dq)
        push_trajectory(
            history_list,
            snapshot,
            depth=TRAJECTORY_DEPTH,
            maxlen=TRAJECTORY_DEPTH,
        )
        dq.clear()
        dq.extend(history_list)
        self._last_trajectory_push_turn[tag] = turn

    def _stacked_input(
        self, battle: DoubleBattle
    ) -> tuple[torch.Tensor, list[str], object | None, str, np.ndarray]:
        tag = battle.battle_tag
        protocol = self._protocol_logs.get(tag, [])
        side = self._protocol_side(battle)
        encoded = encode_live_as_log(
            battle,
            protocol_lines=protocol,
            side=side,
            meta_db=self._meta_db,
        )
        if encoded is not None:
            snapshot, view, sample_kind = encoded
            self._log_views[tag] = view
        else:
            snapshot = encode_battle(battle)
            view = None
            sample_kind = "turn"
            self._log_views.pop(tag, None)

        self._pending_snapshot[tag] = snapshot
        dq = self._history_for(battle)
        history_list = list(dq)
        force = any(battle.force_switch)
        turn = int(battle.turn)
        if force:
            # Parser emits mid-turn force_switch before the turn snapshot is pushed.
            if self._last_trajectory_push_turn.get(tag) == turn and history_list:
                history_list = history_list[:-1]
        stacked = stack_trajectory(history_list, snapshot, depth=TRAJECTORY_DEPTH)
        fingerprints = trajectory_frame_fingerprints(stacked)
        self._last_sample_kind = sample_kind
        return (
            torch.as_tensor(stacked, dtype=torch.long, device=self.device).unsqueeze(0),
            fingerprints,
            view,
            sample_kind,
            snapshot,
        )

    def _canonical_mask(
        self,
        battle: DoubleBattle,
        pos: int,
        *,
        view: object | None,
        sample_kind: str,
        slot0_pred: int | None = None,
    ) -> torch.Tensor:
        if view is None:
            from src.doubles.battle.move_order import (
                canonical_force_switch_mask,
                pokeenv_action_mask_to_canonical,
            )
            from poke_env.environment.doubles_env import DoublesEnv

            if any(battle.force_switch):
                mask = canonical_force_switch_mask(battle, pos)
            else:
                pe = DoublesEnv.get_action_mask_individual(battle, pos)
                mask = pokeenv_action_mask_to_canonical(battle, pos, pe)
            return torch.as_tensor(mask, dtype=torch.bool, device=self.device)

        suffix = "a" if pos == 0 else "b"
        mask = slot_mask_for_live(
            battle,
            view,
            side=self._protocol_side(battle),
            sample_kind=sample_kind,
            slot_suffix=suffix,
            slot0_pred=slot0_pred,
        )
        return torch.as_tensor(mask, dtype=torch.bool, device=self.device)

    @staticmethod
    def _battle_roster_fallback(
        battle: DoubleBattle,
        side: str,
    ) -> list[str]:
        """Return a stable roster for rerankers when protocol parsing is absent.

        Normal Showdown inference uses ``BattleLogState.team_roster``.  A
        simulator-backed player can reach the same decision before the
        protocol tracker has seen a ``|poke|`` line, so expose poke-env's team
        insertion order as a conservative fallback.  This is used only for
        semantic switch identity; ordinary move candidates do not depend on
        the opponent roster.
        """

        team = getattr(battle, "team", None) if side == "p1" else None
        if side != getattr(battle, "player_role", None):
            team = getattr(battle, "opponent_team", None)
        if not isinstance(team, dict):
            return []
        species: list[str] = []
        for mon in team.values():
            value = getattr(mon, "species", None) or getattr(mon, "_species", None)
            if value:
                species.append(str(value))
        return species

    def _reranker_state(
        self,
        battle: DoubleBattle,
        view: object | None,
    ) -> object:
        """Give an optional action reranker the same roster context as CV."""

        if view is not None and hasattr(view, "team_roster"):
            return view
        side = self._protocol_side(battle)
        other = "p2" if side == "p1" else "p1"
        return SimpleNamespace(
            team_roster={
                side: self._battle_roster_fallback(battle, side),
                other: self._battle_roster_fallback(battle, other),
            }
        )

    def _apply_action_reranker(
        self,
        battle: DoubleBattle,
        *,
        baseline: tuple[int, int],
        obs: np.ndarray,
        mask0: torch.Tensor,
        mask1: torch.Tensor,
        view: object | None,
    ) -> tuple[tuple[int, int], dict[str, object] | None]:
        """Apply the opt-in simulator hook, always failing back to V3a.

        This boundary deliberately catches adapter errors.  A research
        canary must never turn a candidate-generation problem into a battle
        forfeit, and the ordinary ``TransformerPlayer`` path has no hook at
        all.  The returned trace is embedded in the inference packet so battle
        reports can count overrides and inspect every score.
        """

        reranker = self.action_reranker
        if reranker is None:
            return baseline, None
        trace: dict[str, object]
        masks = {
            "slot_a": mask0.detach().cpu().numpy().astype(bool),
            "slot_b": mask1.detach().cpu().numpy().astype(bool),
        }
        policy = self.rerank_policy or self
        try:
            result = reranker.rerank(
                baseline,
                policy,
                np.asarray(obs),
                masks,
                self._reranker_state(battle, view),
                player_side=self._protocol_side(battle),
                force_switch=bool(any(battle.force_switch)),
                # Some simulator/test battle doubles do not expose a tag.  A
                # missing tag must not turn an otherwise valid reranker call
                # into a fail-closed fallback; the adapter will use its
                # deterministic default battle key in that case.
                perception_belief={
                    "battle_tag": getattr(battle, "battle_tag", None)
                    or getattr(battle, "battle_id", None)
                },
            )
            if not isinstance(result, tuple) or len(result) != 2:
                raise ValueError("action reranker must return (action, trace)")
            selected, raw_trace = result
            if not isinstance(selected, tuple) or len(selected) != 2:
                raise ValueError(f"action reranker returned invalid action: {selected!r}")
            selected_pair = (int(selected[0]), int(selected[1]))
            if not _legal_pair_for_masks(selected_pair, masks, bool(any(battle.force_switch))):
                raise ValueError(f"action reranker returned illegal action: {selected_pair!r}")
            trace = dict(raw_trace) if isinstance(raw_trace, dict) else {}
            trace.setdefault("baseline", list(baseline))
            trace.setdefault("selected", list(selected_pair))
            trace.setdefault("selected_action", list(selected_pair))
            try:
                def _showdown_choice(pair: object) -> str | None:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        return None
                    try:
                        order = canonical_indices_to_battle_order(
                            battle, int(pair[0]), int(pair[1])
                        )
                        choice = str(order).strip()
                        # poke-env's order string is a websocket command,
                        # whereas the pinned state-fork bridge accepts the
                        # choice payload after ``/choose``.  Keep the exact
                        # payload in traces so queued override events can be
                        # passed directly to CounterfactualCandidate.
                        if choice.lower().startswith("/choose "):
                            choice = choice[len("/choose ") :].strip()
                        return choice
                    except Exception:
                        return None

                baseline_choice = _showdown_choice(baseline)
                selected_choice = _showdown_choice(selected_pair)
                if baseline_choice:
                    trace.setdefault("baseline_showdown_choice", baseline_choice)
                if selected_choice:
                    trace.setdefault("selected_showdown_choice", selected_choice)
                trace.setdefault(
                    "baseline_readable",
                    [
                        format_live_canonical_action(battle, 0, baseline[0]),
                        format_live_canonical_action(battle, 1, baseline[1]),
                    ],
                )
                trace.setdefault(
                    "selected_readable",
                    [
                        format_live_canonical_action(battle, 0, selected_pair[0]),
                        format_live_canonical_action(battle, 1, selected_pair[1]),
                    ],
                )
                ungated = trace.get("ungated_selected")
                if isinstance(ungated, (list, tuple)) and len(ungated) == 2:
                    trace.setdefault(
                        "ungated_selected_readable",
                        [
                            format_live_canonical_action(battle, 0, int(ungated[0])),
                            format_live_canonical_action(battle, 1, int(ungated[1])),
                        ],
                    )
                    ungated_choice = _showdown_choice(ungated)
                    if ungated_choice:
                        trace.setdefault("ungated_showdown_choice", ungated_choice)
                for candidate in trace.get("candidates", []) or []:
                    if not isinstance(candidate, dict):
                        continue
                    if "action0" in candidate and "action1" in candidate:
                        candidate_choice = _showdown_choice(
                            [candidate["action0"], candidate["action1"]]
                        )
                        if candidate_choice:
                            candidate.setdefault("showdown_choice", candidate_choice)
                        candidate.setdefault(
                            "readable",
                            [
                                format_live_canonical_action(
                                    battle, 0, int(candidate["action0"])
                                ),
                                format_live_canonical_action(
                                    battle, 1, int(candidate["action1"])
                                ),
                            ],
                        )
            except Exception:
                # Readable labels are diagnostic only; a formatter mismatch
                # must never change the selected legal action.
                pass
            return selected_pair, trace
        except Exception as exc:  # noqa: BLE001 - safety boundary for research hook
            trace = {
                "activated": False,
                "changed": False,
                "baseline": list(baseline),
                "selected": list(baseline),
                "reason": "reranker_error",
                "error": repr(exc),
            }
            return baseline, trace

    def _log_illegal_top1(
        self,
        battle: DoubleBattle,
        *,
        slot: int,
        raw_top1: int,
        picked: int,
        mask: torch.Tensor,
    ) -> None:
        if not self.log_illegal_top1:
            return
        if 0 <= raw_top1 < mask.shape[0] and bool(mask[raw_top1].item()):
            return
        force = any(battle.force_switch)
        correction = classify_action_correction(
            battle, slot, raw_top1, picked, force_switch=force
        )
        self.illegal_top1_events.append(
            {
                "battle_tag": battle.battle_tag,
                "turn": int(battle.turn),
                "force_switch": list(battle.force_switch),
                "slot": slot,
                "raw_top1_index": raw_top1,
                "raw_top1_label": format_live_canonical_action(battle, slot, raw_top1),
                "picked_index": picked,
                "picked_label": format_live_canonical_action(battle, slot, picked),
                "correction_kind": correction,
                "fallback_used": correction == "semantic",
            }
        )

    def _record_inference_trace(
        self,
        battle: DoubleBattle,
        *,
        logits0: torch.Tensor,
        logits1: torch.Tensor,
        mask0: torch.Tensor,
        mask1: torch.Tensor,
        ca0: int,
        ca1: int,
        raw0: int,
        raw1: int,
        trajectory_frames: list[str] | None = None,
        observation: np.ndarray | None = None,
        shadow_adapter: dict[str, object] | None = None,
    ) -> None:
        tag = battle.battle_tag
        idx = self._decision_counters.get(tag, 0) + 1
        self._decision_counters[tag] = idx

        force = any(battle.force_switch)

        def _slot(
            pos: int,
            logits: torch.Tensor,
            mask: torch.Tensor,
            raw: int,
            picked: int,
        ) -> dict:
            sub = submission_debug(battle, pos, picked)
            return {
                "raw_top1": action_record(
                    battle, pos, index=raw,
                    legal=0 <= raw < mask.shape[0] and bool(mask[raw].item()),
                ),
                "picked": action_record(battle, pos, index=picked),
                "submission": sub,
                "correction_kind": classify_action_correction(
                    battle, pos, raw, picked, force_switch=force
                ),
                "topk_legal": topk_live_choices(
                    logits, mask, battle, pos, k=self.trace_top_k, legal_only=True
                ),
            }

        true_fb0 = is_true_fallback(battle, 0, raw0, ca0, force_switch=force)
        true_fb1 = is_true_fallback(battle, 1, raw1, ca1, force_switch=force)

        record = {
                "decision_index": idx,
                "kind": "inference",
                "battle_tag": tag,
                "turn": int(battle.turn),
                "wait": bool(battle.wait),
                "force_switch": list(battle.force_switch),
                "trajectory_depth": len(self._history_for(battle)),
                "trajectory_frames": trajectory_frames or [],
                "state_text": format_live_battle_brief(battle),
                "server_request": summarize_server_request(battle),
                "battle_events_since_last": self._events_since_last_decision(battle),
                "slot0": _slot(0, logits0, mask0, raw0, ca0),
                "slot1": _slot(1, logits1, mask1, raw1, ca1),
                "any_fallback": true_fb0 or true_fb1,
                "any_correction": raw0 != ca0 or raw1 != ca1,
            }
        if self.capture_input_packets and observation is not None:
            record["packet"] = {
                "observation": np.asarray(observation).tolist(),
                "mask": np.concatenate(
                    [
                        mask0.detach().cpu().numpy().astype(bool),
                        mask1.detach().cpu().numpy().astype(bool),
                    ]
                ).tolist(),
                "action": [int(ca0), int(ca1)],
            }
        if shadow_adapter is not None:
            # Keep simulator canary traces separate from the BC logits.  The
            # adapter's candidate rows are already JSON-safe and are copied by
            # the caller before persistence.
            record["shadow_adapter"] = json.loads(
                json.dumps(shadow_adapter, default=str)
            )
        self._inference_traces.setdefault(tag, []).append(record)

    def choose_move(self, battle: DoubleBattle) -> BattleOrder:
        if (
            self.max_battle_turns is not None
            and int(battle.turn) >= self.max_battle_turns
        ):
            self._turn_limit_hits.add(battle.battle_tag)
            return ForfeitBattleOrder()
        if self.max_same_turn_decisions is not None:
            tag = battle.battle_tag
            turn = int(battle.turn)
            previous_turn, previous_count = self._same_turn_decisions.get(
                tag, (-1, 0)
            )
            count = previous_count + 1 if previous_turn == turn else 1
            self._same_turn_decisions[tag] = (turn, count)
            if count > self.max_same_turn_decisions:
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
                        "battle_events_since_last": self._events_since_last_decision(battle),
                    }
                )
            return DefaultBattleOrder()

        # Production safety net: a crash here means a forfeit in a live match, so
        # never let an exception (PyTorch, parsing, out-of-bounds, off-meta data)
        # escape. Log it for offline debugging and fall back to a legal random move.
        try:
            return self._choose_move_impl(battle)
        except Exception as exc:  # noqa: BLE001 - intentional catch-all
            self._log_crash(battle, "choose_move", exc)
            try:
                return self.choose_random_move(battle)
            except Exception as fallback_exc:  # noqa: BLE001
                self._log_crash(battle, "choose_random_move_fallback", fallback_exc)
                return DefaultBattleOrder()

    def _choose_move_impl(self, battle: DoubleBattle) -> BattleOrder:
        x, trajectory_frames, view, sample_kind, snapshot = self._stacked_input(battle)
        side = self._protocol_side(battle)
        logits0, logits1, conditional_logits1 = model_action_outputs(
            self.model, x, view=view, side=side
        )

        row0 = logits0[0]
        row1 = logits1[0]
        raw0 = int(row0.argmax().item())

        fs = list(battle.force_switch)
        dual_force = len(fs) >= 2 and fs[0] and fs[1]
        if dual_force and view is not None:
            ca0, ca1 = pick_masked_dual_force_actions(
                self.model,
                battle=battle,
                protocol_lines=self._protocol_logs.get(battle.battle_tag, []),
                side=side,
                meta_db=self._meta_db,
                history=list(self._history_for(battle)),
                last_push_turn=self._last_trajectory_push_turn.get(battle.battle_tag),
                device=self.device,
            )
        elif view is not None:
            ca0, ca1 = pick_masked_live_log_actions(
                row0,
                row1,
                battle=battle,
                view=view,
                side=side,
                sample_kind=sample_kind,
                conditional_logits1=(
                    conditional_logits1[0]
                    if conditional_logits1 is not None
                    else None
                ),
            )
        else:
            ca0, ca1 = pick_masked_canonical_indices(
                battle,
                row0,
                row1,
                conditional_logits1=(
                    conditional_logits1[0]
                    if conditional_logits1 is not None
                    else None
                ),
            )

        if conditional_logits1 is not None:
            row1 = conditional_logits1[0, ca0]
        raw1 = int(row1.argmax().item())

        mask0 = self._canonical_mask(battle, 0, view=view, sample_kind=sample_kind)
        mask1 = self._canonical_mask(
            battle, 1, view=view, sample_kind=sample_kind, slot0_pred=ca0
        )

        shadow_adapter_trace: dict[str, object] | None = None
        if self.action_reranker is not None:
            baseline_action = (int(ca0), int(ca1))
            # ``mask1`` above is conditioned on the selected slot-A action for
            # submission diagnostics.  Candidate generation must see the raw
            # slot-B legality mask so the reranker can apply the joint mask to
            # every alternative slot-A candidate.
            rerank_mask1 = self._canonical_mask(
                battle, 1, view=view, sample_kind=sample_kind
            )
            reranked_action, shadow_adapter_trace = self._apply_action_reranker(
                battle,
                baseline=baseline_action,
                obs=x.squeeze(0).detach().cpu().numpy(),
                mask0=mask0,
                mask1=rerank_mask1,
                view=view,
            )
            ca0, ca1 = reranked_action

        self._log_illegal_top1(
            battle, slot=0, raw_top1=raw0, picked=ca0, mask=mask0
        )
        self._log_illegal_top1(
            battle, slot=1, raw_top1=raw1, picked=ca1, mask=mask1
        )

        if self.trace_inference:
            self._record_inference_trace(
                battle,
                logits0=row0,
                logits1=row1,
                mask0=mask0,
                mask1=mask1,
                ca0=ca0,
                ca1=ca1,
                raw0=raw0,
                raw1=raw1,
                trajectory_frames=trajectory_frames,
                observation=x.squeeze(0).detach().cpu().numpy(),
                shadow_adapter=shadow_adapter_trace,
            )

        order = canonical_indices_to_battle_order(battle, ca0, ca1)
        if not isinstance(order, DefaultBattleOrder) and not any(battle.force_switch):
            self._commit_trajectory(battle, snapshot)
        return order
