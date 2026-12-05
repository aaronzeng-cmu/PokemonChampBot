"""Shadow loop: observe a live Champions battle and track state from the screen.

This runs alongside a real game (LDPlayer via ADB). Every frame it OCRs the
bottom battle-log box to capture stat changes / faints / weather / moves and
feeds them into a :class:`LiveBattleTracker`. On each turn-decision frame it reads
precise HP from the HUD and builds the model observation tensor.

It is a *shadow* loop by default: it prints the state and the action it *would*
take. Pass a ``policy`` callable (and ``execute=True``) to actually tap.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol

import cv2
import numpy as np
from poke_env.data import to_id_str

from src.core.data.roster_profile import roster_species_key
from src.cv_bridge import battle_log_parser
from src.cv_bridge.action_executor import (
    ActionExecutor,
    BattleFormat,
    Tap,
)
from src.cv_bridge.battle_event_pipeline import (
    BattleEventPipeline,
    BattleTextObservation,
    EventContext,
    LocalModelEventFallback,
)
from src.cv_bridge.bc_policy import (
    BCPolicy,
    PPOPolicy,
    PolicyDecisionError,
    PreviewPolicy,
)
from src.cv_bridge.bc_policy import PreviewPolicy as PreviewPolicy_
from src.cv_bridge.model_context_audit import (
    append_context_jsonl,
    build_context_report,
    diff_context_reports,
    format_context_report,
)
from src.cv_bridge.deploy_session import DeploySession
from src.cv_bridge.control_faults import issue_taxonomy
from src.cv_bridge.emulator_bridge import EmulatorBridge
from src.cv_bridge.frame_stream import FrameArchive, FramePacket, SharedFrameSource
from src.cv_bridge.board_reconciliation import BoardReconciler
from src.cv_bridge.temporal_observation import select_evidence
from src.cv_bridge.action_acknowledgement import AcknowledgedActions, ActionAcknowledgementError, ScreenEvidence
from src.cv_bridge.live_shadow_lookahead import (
    LiveLookaheadCanary,
    LiveLookaheadCanaryLimits,
    LiveShadowLookahead,
)
from src.cv_bridge.manual_decision_label import classify_manual_action_events
from src.cv_bridge.marginal_shadow import MarginalShadowAdapter
from src.cv_bridge.direct_backend import (
    DIRECT_PRIMARY_NO_INPUT,
    DIRECT_SHADOW,
    OCR,
    DirectJournalTailer,
    failover_reason_from_row,
    is_placeholder_follow_path,
    more_severe_failover,
    persist_direct_state_on_ocr_rollback,
    production_tracker_source,
    resolve_follow_journal_path,
    resolve_perception_backend,
    taps_authorized_for_backend,
)
from src.cv_bridge.direct_policy_source import (
    DirectPolicySource,
    OCR_DIRECT_CONFLICT,
    direct_decision_blockers,
    ocr_direct_conflicts,
)
from src.cv_bridge.perception import PerceptionModule
from src.cv_bridge.state_tracker import LiveBattleTracker
from src.cv_bridge.team_contract import LiveTeamContract, load_live_team_manifest, load_live_team_pool, match_live_team
from src.doubles.planning.bounded_lookahead import BoundedLookaheadConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SCREENSHOT_DIR = _REPO_ROOT / "logs/cv_bridge/shadow"
_DEFAULT_TEAM_MANIFEST = _REPO_ROOT / "teams/live_team_manifest.json"

# States where the battle-log box is visible (not covered by command/move menus).
_LOG_OCR_STATES = frozenset(
    {"ANIMATION", "UNKNOWN", "LOADING", "TARGET_SELECTION", "COMMUNICATING"}
)
# Post-hit HUD target icons appear during these states after an opponent move.
_OPP_MOVE_TARGET_STATES = frozenset(
    {"ANIMATION", "UNKNOWN", "LOADING", "TARGET_SELECTION", "COMMUNICATING"}
)

# A policy maps (observation, masks) -> a doubles action tuple (ca0, ca1) or a
# singles action index. Returning None means "no decision" (stay in shadow mode).
Policy = Callable[[np.ndarray, dict[str, np.ndarray] | None], Any]

_DEFAULT_BC_MODELS = {
    "singles": "models/singles_bc_transformer_latest.pt",
    "doubles": "models/bc_transformer_latest.pt",
}
_DEFAULT_PREVIEW_MODELS = {
    "singles": "models/singles_preview_model.pt",
    "doubles": "models/preview_model.pt",
}
_LIVE_LOOKAHEAD_CANARY_MODEL_SHA256 = (
    "5d05c8d665632844518031d81252ca0e5d3fbd7a42900c9ae1d55fe598b7dbde"
)
_LIVE_LOOKAHEAD_CANARY_TEAM = _REPO_ROOT / "teams/champions_live_team.json"
_LIVE_LOOKAHEAD_CANARY_PREVIEW = _REPO_ROOT / "models/preview_model.pt"


class _Screen(Protocol):
    def get_screen(self) -> np.ndarray | None: ...


class ShadowLoop:
    def __init__(
        self,
        *,
        bridge: _Screen | None = None,
        perception: PerceptionModule | None = None,
        tracker: LiveBattleTracker | None = None,
        executor: ActionExecutor | None = None,
        battle_format: BattleFormat = "doubles",
        policy: Policy | None = None,
        preview_policy: PreviewPolicy_ | None = None,
        shadow_lookahead: LiveShadowLookahead | None = None,
        live_lookahead_canary: LiveLookaheadCanary | None = None,
        execute_taps: bool = False,
        post_action_delay: float = 3.0,
        poll_interval: float = 0.4,
        tap_delay: float = 1.0,
        submenu_settle: float = 0.6,
        party_settle: float = 1.2,
        popup_settle: float = 0.45,
        save_screenshots: bool = True,
        save_battle_log: bool = False,
        screenshot_dir: Path | str | None = None,
        screenshot_interval: float = 1.0,
        screenshot_keep: int = 300,
        stability_frames: int = 1,
        deploy_session: DeploySession | None = None,
        max_battles: int | None = None,
        event_pipeline: BattleEventPipeline | None = None,
        team_contract: LiveTeamContract | None = None,
        team_pool: tuple[LiveTeamContract, ...] = (),
        frame_archive_dir: Path | str | None = None,
        capture_interval: float = 0.15,
        capture_backend: str = "adb-png",
        frame_buffer_size: int = 32,
        max_frame_age: float = 2.0,
        manual_preview: bool | None = None,
        shadow_observation: bool | None = None,
        temporal_control: bool = False,
        perception_backend: str = "ocr",
    ):
        self.bridge = bridge if bridge is not None else EmulatorBridge(capture_backend=capture_backend)
        self.frame_archive_dir = Path(frame_archive_dir) if frame_archive_dir else None
        self.capture_interval = capture_interval
        self.frame_buffer_size = frame_buffer_size
        self.max_frame_age = max_frame_age
        self._frame_source: SharedFrameSource | None = None
        self._frame_context: dict[str, Any] | None = None
        self.temporal_control = temporal_control
        self._evidence_only = False
        self._board_reconciler = BoardReconciler()
        self._action_fault: dict[str, Any] | None = None
        self._control_read_index = 0
        self._last_evidence_capture_s: float | None = None
        self._ack_actions = AcknowledgedActions(
            read=self._read_control_screen, send=self._send_tap,
            record=lambda row: self._append_battle_log_record({"kind": "action_transaction", **row}),
            tap_delay_s=tap_delay,
        )
        self._manual_preview_override = manual_preview
        self._shadow_observation = shadow_lookahead is not None if shadow_observation is None else shadow_observation
        self.perception = perception or PerceptionModule()
        self.battle_format = battle_format
        self.tracker = tracker or LiveBattleTracker(battle_format=battle_format)
        # Always have an executor so dry-runs can show the taps we *would* send.
        self.executor = executor or ActionExecutor(battle_format=battle_format)
        if shadow_lookahead is not None and execute_taps:
            raise ValueError("shadow lookahead cannot be combined with tap execution")
        if shadow_lookahead is not None and battle_format != "doubles":
            raise ValueError("shadow lookahead is implemented only for doubles")
        if shadow_lookahead is not None and live_lookahead_canary is not None:
            raise ValueError("shadow and live lookahead modes are mutually exclusive")
        if live_lookahead_canary is not None:
            if not execute_taps:
                raise ValueError("live lookahead canary requires tap execution")
            if battle_format != "doubles":
                raise ValueError("live lookahead canary is implemented only for doubles")
            if deploy_session is None:
                raise ValueError("live lookahead canary requires structured deploy logging")
            if max_battles != live_lookahead_canary.session_battles:
                raise ValueError(
                    "live lookahead requires max_battles="
                    f"{live_lookahead_canary.session_battles}"
                )
        self.perception_backend = resolve_perception_backend(perception_backend)
        self.production_tracker_source = production_tracker_source(
            self.perception_backend
        )
        if execute_taps and not taps_authorized_for_backend(self.perception_backend):
            raise ValueError("direct perception backends cannot enable tap execution")
        self._direct_source = None
        self._direct_source_abandoned = None
        self._direct_tailer: DirectJournalTailer | None = None
        self._direct_follow = False
        self._direct_stale_s = 20.0
        self._direct_startup_s = 20.0
        self._direct_failover: dict[str, Any] | None = None
        self._direct_follow_log: Path | None = None
        if self.perception_backend in (DIRECT_SHADOW, DIRECT_PRIMARY_NO_INPUT):
            self._direct_source = DirectPolicySource(clock_mode="replay")
        self.policy = policy
        self.preview_policy = preview_policy
        self.shadow_lookahead = shadow_lookahead
        self.live_lookahead_canary = live_lookahead_canary
        self.execute_taps = execute_taps
        self.post_action_delay = post_action_delay
        self.poll_interval = poll_interval
        # Inter-tap pacing. A submenu-opening tap (Fight / switch menu) needs the
        # list to animate in before the next tap, or that tap is swallowed.
        self.tap_delay = tap_delay
        self.submenu_settle = submenu_settle
        # The party screen slides in slower than a normal submenu; give it extra
        # time before we re-capture to read the (reordered) party sprites, or the
        # capture lands on the still-animating / previous screen.
        self.party_settle = party_settle
        # Wait for the Switch in / Cancel popup before confirming.  The fourth
        # (last brought) row still opens downward; only lower six-mon rows flip.
        self.popup_settle = popup_settle
        # One row tap sometimes fails to open Switch in / Cancel; retap until the
        # popup is visible (or we exhaust attempts) before confirming Switch in.
        self.popup_select_attempts = 3

        # Recovery: re-tap the move when the move list is still open (the initial
        # move tap was lost to the menu transition).
        self._pending_move_taps: list[Any] = []
        self._move_recover_attempts = 0
        self._max_move_recover_attempts = 4
        self._target_recover_attempts = 0
        self._max_target_recover_attempts = 4

        # Forced replacement after a faint: re-tap until the party screen clears.
        self._force_switch_attempts = 0
        self._shadow_force_switch_observed = False
        # Rows that failed to open the Switch in popup during the current forced
        # replacement.  A stale active-species read can make an on-field row look
        # benchable; retrying that same rejected row burns the entire timer.
        self._force_switch_rejected_rows: set[int] = set()
        # Three full confirmation cycles already consume nearly the entire
        # Champions replacement timer. A fourth cannot complete before auto-pick.
        self._max_force_switch_attempts = 3
        self._force_switch_timeout_recorded = False
        self._dual_force_switch = False
        self._dual_force_selected_species: set[str] = set()
        self._dual_force_selected_rows: set[int] = set()
        self._party_dismiss_attempts = 0
        # True while a voluntary switch sequence owns the party screen — the main
        # loop must not treat it as stale and tap Back (that cancels the switch).
        self._switch_in_progress = False

        # Recovery: the command/switch menu is still up after we acted, so the
        # action was lost (timing/coords). Re-issue the full turn plan a few
        # times, then re-arm the gate for a fresh decision -- otherwise the loop
        # sits on the menu until the in-game move timer expires (timeout).
        self._pending_turn_plan: Any | None = None
        self._turn_recover_attempts = 0
        self._max_turn_recover_attempts = 3

        self.save_screenshots = save_screenshots
        self.save_battle_log = save_battle_log or deploy_session is not None
        self.screenshot_dir = Path(screenshot_dir) if screenshot_dir else _DEFAULT_SCREENSHOT_DIR
        self.screenshot_interval = screenshot_interval
        self.screenshot_keep = screenshot_keep
        self.deploy_session = deploy_session
        # When present, this contract is the authority for the own-side roster.
        # A complete contradictory preview/active read disables all policy taps
        # for the session rather than risking a decision with the wrong mask.
        self.team_contract = team_contract
        self.team_pool = team_pool
        self._auto_team_ready = False
        self._auto_team_candidate = None
        self._auto_team_frames: set[int] = set()
        self._auto_team_reads = 0
        self._team_contract_failed = False
        self._team_contract_last_error: dict[str, Any] | None = None
        self.max_battles = max_battles if max_battles is not None else (
            deploy_session.max_battles if deploy_session is not None else None
        )
        self.event_pipeline = event_pipeline or BattleEventPipeline()
        self._battle_log_path_override: Path | None = None
        self._ctx_jsonl_override: Path | None = None
        self._battle_issues: list[dict[str, Any]] = []
        self._battle_intro_meta: dict[str, Any] | None = None
        self._battle_outcome: dict[str, Any] | None = None
        self._intro_logged = False
        self._results_handled = False
        self._rank_up_reward_attempts = 0
        self._max_rank_up_reward_attempts = 3
        self._stop_after_battles = False
        self._session_interrupted = False
        self._title_screen_frames = 0
        self._title_screen_abort_frames = 3
        self._battles_completed = 0
        self._battle_log_started = False
        # A preview is a hard battle boundary.  Keep an explicit latch so a
        # one-frame RESULTS screen cannot leave the next battle sharing the
        # previous tracker/decision state.
        self._battle_context_active = False
        # A preview alone is not evidence that a playable battle started. This
        # prevents duplicate/transitional previews from becoming synthetic
        # zero-decision battle boundaries.
        self._battle_progressed = False

        # In no-tap shadow mode the operator, not the preview model, chooses the
        # brought four.  Keep the model recommendation as diagnostics and wait
        # for the numbered badges on the final Standing By screen before seeding
        # tracker state.
        self._preview_ally_resolved: list[str] = []
        self._preview_model_recommendation: dict[str, Any] | None = None
        self._manual_preview_selection: dict[str, Any] | None = None
        self._manual_preview_required = False
        self._manual_preview_selection_captured = False
        # A complete badge permutation can be visible before the operator has
        # finished rearranging the brought four. Keep polling until the preview
        # boundary so a later valid permutation can replace this provisional one.
        self._manual_preview_selection_provisional = False
        # A captured permutation is not final if a later preview read shows an
        # explicit deselection/ambiguous badge change.  A blank transition frame
        # is harmless; an observed change must fail closed instead of finalizing
        # the stale provisional roster.
        self._manual_preview_selection_unresolved_final: dict[str, Any] | None = None
        self._manual_preview_selection_issue_recorded = False
        self._last_stable_preview_frame: np.ndarray | None = None
        self._preview_roster_contradiction: dict[str, Any] | None = None
        self._preview_expected_leads: set[str] = set()
        self._preview_expected_lead_order: tuple[str, ...] = ()
        self._preview_observed_leads: list[str] = []
        # Board validation uses this temporary latch to distinguish a pending
        # replacement from a permanent identity contradiction.  It is consumed
        # by the decision gate and cleared on every validation attempt.
        self._awaiting_replacement_detail: list[dict[str, Any]] = []
        # Opening-lead validation is intentionally one-shot.  Once the first
        # command board is corroborated, later replacements are checked only
        # against the manually selected brought-four, not against the opening
        # lead order.
        self._opening_leads_checked = False
        self._board_identity_invalid = False
        self._manual_labeling_paused = False
        # Events observed after each manually played decision.  Labels are
        # finalized at the next decision/result boundary so the complete action
        # window is available.
        self._manual_decision_events: dict[int, list[dict[str, Any]]] = {}
        self._manual_decision_contexts: dict[int, dict[str, Any]] = {}
        self._manual_decision_labels: list[dict[str, Any]] = []
        self._manual_decision_labels_by_index: set[int] = set()

        self.last_log_text = ""
        # Window-scoped set of every battle-log line already applied this post-action
        # window. At the higher frame rate the same line is OCR'd across many frames
        # (and can flicker A->B->A), so deduping only against the *immediately*
        # previous line would re-apply events (e.g. double-counting a stat boost).
        self._seen_log_texts: set[str] = set()
        self._last_popup_texts: set[str] = set()
        self.turn_processed = False
        # Trajectory history must advance once per *game* turn (training parity).
        # A recovery re-decision re-enters the decision branch without the state
        # ever leaving TURN_DECISION; this flag keeps that re-decision from pushing
        # a duplicate frame into the rolling history.
        self._turn_history_advanced = False
        self._decision_index = 0
        # Authoritative input telemetry.  ``shadow_log.jsonl`` is sampled by an
        # asynchronous screenshot thread and can miss the frame that made a
        # decision, so every sent tap and control action is also written into the
        # per-battle ``battle_log.jsonl`` timeline.
        self._tap_history: list[dict[str, Any]] = []
        self._last_tap_monotonic: float | None = None
        self._pending_automatic_struggle = False
        self._input_timeout_count = 0
        self._automatic_struggle_count = 0
        # Some timeout banners are missed by OCR. Three consecutive same-turn
        # policy decisions that send no taps are an independent control signal.
        self._no_tap_redecision_streak = 0
        self._no_tap_timeout_recorded = False
        self._last_ctx_report: dict[str, Any] | None = None
        self._ctx_jsonl = self.screenshot_dir / "model_context.jsonl"
        # After we act, any non-menu state (animation / loading / …) sets this so we
        # never re-tap switches or re-decide until a *fresh* valid command menu.
        self._seen_post_action = False
        self._last_decision_observed_actives: tuple[str, ...] = ()
        # A changed sprite alone is not a new decision boundary.  Require a
        # post-action transition plus two consecutive command-board reads of the
        # same changed active signature before rearming shadow capture.
        self._rearm_candidate_signature: tuple[str, ...] = ()
        self._rearm_candidate_count = 0
        self._rearm_transition_seen = False
        # Frames spent waiting for "fell for the taunt" after opponent used Taunt.
        self._taunt_wait_frames = 0
        # Once the command HUD is visible, the prior Taunt victim subtitle has
        # normally disappeared. One final OCR read is useful; repeating the same
        # command frame only burns the move timer when Taunt failed into Protect.
        self._max_taunt_wait_frames = 1
        self.preview_processed = False

        # Battle-log / popup OCR is only meaningful in the post-action window: from
        # the moment we submit a move (or replacement) until the next decision point
        # (TURN_DECISION / MOVE_SELECTION / FORCE_SWITCH). On the command/move menus
        # the log box overlaps the turn timer, so reading it there yields junk like
        # "06:48". Gating to this window also skips the most expensive OCR calls.
        self._track_log = False

        # Frame debouncing: require the UI state to hold for N consecutive frames
        # before committing to a fresh decision / preview pick / replacement. This
        # eliminates acting on a single transition frame (faded HUD, mid-animation
        # "0/100" reads, transient form names) that the state detector still labels
        # TURN_DECISION/etc. Recovery retries are *not* gated (they must not stall).
        self.stability_frames = max(1, int(stability_frames))
        self._streak_state: str | None = None
        self._streak_count = 0
        self._last_printed_state: str | None = None
        self._screenshot_stop = threading.Event()
        self._screenshot_thread: threading.Thread | None = None
        self._screenshot_lock = threading.Lock()
        # Resolve opponent move target(s) from bottom-HUD icons on animation frames.
        self._pending_opp_move: dict[str, Any] | None = None
        self._opp_move_target_attempts = 0
        self._max_opp_move_target_attempts = 12
        self._closed = False

    @property
    def policy_tracker(self) -> LiveBattleTracker:
        """Tracker used for policy tensors. Direct-primary uses the private clone."""

        if (
            self.production_tracker_source == "direct"
            and self._direct_source is not None
        ):
            return self._direct_source.shadow_tracker
        return self.tracker

    def ingest_direct_row(self, row: Mapping[str, Any]) -> dict[str, Any] | None:
        """Feed one Frida journal row into the private clone. Does not tap."""

        if self._direct_source is None:
            raise RuntimeError("direct journal ingest requires a direct perception backend")
        return self._direct_source.consume_row(row)

    def ingest_direct_journal(self, events_path: Path) -> dict[str, Any]:
        """Replay a saved Frida journal into the private clone. Does not tap."""

        if self._direct_source is None:
            raise RuntimeError("direct journal ingest requires a direct perception backend")
        return self._direct_source.ingest_journal(Path(events_path))

    def replay_direct_journal(
        self,
        events_path: Path,
        *,
        log_path: Path | None = None,
    ) -> dict[str, Any]:
        """Replay a Frida journal through the clone and log policy samples. Does not tap."""

        if self.execute_taps:
            raise RuntimeError("direct journal replay cannot enable taps")
        if self._direct_source is None:
            raise RuntimeError("direct journal ingest requires a direct perception backend")
        events_path = Path(events_path)
        if not events_path.is_file():
            raise FileNotFoundError(f"direct journal not found: {events_path}")
        log_path = Path(log_path) if log_path is not None else events_path.parent / "shadowloop_direct_policy.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        samples = 0
        skipped = 0
        policy_rows = 0
        with events_path.open(encoding="utf-8") as source, log_path.open("w", encoding="utf-8") as log:
            for line in source:
                if not line.strip():
                    continue
                result = self.ingest_direct_row(json.loads(line))
                record = self._direct_source.policy_sample(result)
                if record is None:
                    continue
                record["perception_backend"] = self.perception_backend
                record["production_tracker_source"] = self.production_tracker_source
                record["ocr_conflicts"] = self.ocr_diagnostic_conflicts()
                if record["ocr_conflicts"]:
                    record["skipped"] = "direct_fail_closed"
                    record["fail_closed"] = list(dict.fromkeys(
                        [*(record.get("fail_closed") or []), OCR_DIRECT_CONFLICT]
                    ))
                    record["policy"] = None
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                samples += 1
                if record.get("skipped") == "direct_fail_closed":
                    skipped += 1
                elif record.get("policy"):
                    policy_rows += 1
        summary = {
            "events_path": str(events_path),
            "output": str(log_path),
            "packets": self._direct_source.packets,
            "applied": self._direct_source.applied,
            "policy_samples": samples,
            "policy_rows": policy_rows,
            "fail_closed_rows": skipped,
            "last_blockers": list(self.direct_fail_closed_blockers())[:16],
            "command_ready": False,
            "state_authority": False,
            "tracker_apply_authorized": False,
            "taps_enabled": False,
            "perception_backend": self.perception_backend,
            "production_tracker_source": self.production_tracker_source,
        }
        summary_path = log_path.with_name(log_path.stem + ".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        summary["summary_path"] = str(summary_path)
        return summary

    def direct_fail_closed_blockers(self) -> tuple[str, ...]:
        if self._direct_source is None:
            return ()
        blockers = list(self._direct_source.last_blockers)
        if self.ocr_diagnostic_conflicts():
            blockers.append(OCR_DIRECT_CONFLICT)
        return tuple(dict.fromkeys(blockers))

    def ocr_diagnostic_conflicts(self) -> list[dict[str, str]]:
        if self._direct_source is None:
            return []
        return ocr_direct_conflicts(self.tracker, self._direct_source.shadow_tracker)

    def attach_direct_journal(
        self,
        path: Path,
        *,
        follow: bool = False,
        stale_s: float = 20.0,
        startup_s: float = 20.0,
        follow_log: Path | None = None,
        clock_mode: str | None = None,
    ) -> None:
        """Follow a Frida journal the recorder owns. Does not attach Frida or tap."""

        if self.execute_taps:
            raise RuntimeError("direct journal follow cannot enable taps")
        if self._direct_source is None:
            raise RuntimeError("direct journal attach requires a direct perception backend")
        if is_placeholder_follow_path(path):
            raise ValueError(
                "direct journal path looks like a placeholder (SESSION / NEW_SESSION); "
                "pass the recorder session directory"
            )
        events = resolve_follow_journal_path(Path(path))
        mode = clock_mode or ("live" if follow else "replay")
        if mode not in ("live", "replay"):
            raise ValueError("clock_mode must be 'live' or 'replay'")
        self._direct_source = DirectPolicySource(clock_mode=mode)
        self._direct_tailer = DirectJournalTailer(events)
        self._direct_follow = bool(follow)
        self._direct_stale_s = float(stale_s)
        self._direct_startup_s = float(startup_s)
        self._direct_failover = None
        self._direct_source_abandoned = None
        if follow_log is not None:
            self._direct_follow_log = Path(follow_log)
        elif follow:
            self._direct_follow_log = events.parent / "shadowloop_direct_follow.jsonl"
        else:
            self._direct_follow_log = None

    def rollback_direct_to_ocr(
        self,
        reason: str,
        *,
        row: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Drop the private clone and use OCR. Never copies clone state. Never taps."""

        if persist_direct_state_on_ocr_rollback(self.perception_backend):
            raise RuntimeError("OCR rollback must not persist direct state")
        clone_species: dict[str, str] = {}
        if self._direct_source is not None:
            mons = self._direct_source.shadow_tracker.state.mons
            for slot in ("p1a", "p1b"):
                mon = mons.get(slot)
                species = getattr(mon, "species", None)
                if species:
                    clone_species[slot] = species
        record = {
            "reason": str(reason),
            "sequence": None if row is None else row.get("sequence"),
            "journal_kind": None if row is None else row.get("kind"),
            "perception_backend_before": self.perception_backend,
            "production_tracker_source_before": self.production_tracker_source,
            "clone_species": clone_species,
            "copied_to_ocr": False,
            "taps_enabled": False,
            "command_ready": False,
            "state_authority": False,
        }
        self._direct_source_abandoned = self._direct_source
        self._direct_source = None
        self.perception_backend = OCR
        self.production_tracker_source = production_tracker_source(OCR)
        self._direct_failover = record
        print(f"[DIRECT] failover to OCR ({reason}); clone discarded, taps stay off")
        if self._direct_tailer is not None:
            sidecar = self._direct_tailer.path.parent / "direct_failover.json"
            try:
                sidecar.parent.mkdir(parents=True, exist_ok=True)
                sidecar.write_text(json.dumps(record, indent=2), encoding="utf-8")
            except OSError:
                pass
        return record

    def drain_direct_journal(self) -> dict[str, Any]:
        """Ingest newly appended journal rows. Reader-death failovers to OCR."""

        out: dict[str, Any] = {"rows": 0, "applied": 0, "failover": None}
        if self._direct_failover is not None or self._direct_tailer is None:
            out["failover"] = self._direct_failover
            return out
        if self._direct_source is None:
            return out
        rows, io_reason = self._direct_tailer.poll()
        worst_reason: str | None = None
        worst_row: Mapping[str, Any] | None = None
        field_updates_closed = False
        for row in rows:
            reason = failover_reason_from_row(row)
            if reason and more_severe_failover(worst_reason, reason) == reason:
                worst_reason = reason
                worst_row = row
            if field_updates_closed and not reason:
                continue
            try:
                result = self._direct_source.consume_row(row)
            except Exception:
                if not reason:
                    worst_reason = more_severe_failover(worst_reason, "ingest_error")
                    worst_row = row
                    field_updates_closed = True
                else:
                    field_updates_closed = True
                continue
            if reason:
                field_updates_closed = True
                continue
            out["rows"] += 1
            if result and result.get("shadow_tracker_applied"):
                out["applied"] += 1
            if self._direct_follow_log is not None:
                sample = self._direct_source.policy_sample(result)
                if sample is not None:
                    sample["perception_backend"] = self.perception_backend
                    sample["production_tracker_source"] = self.production_tracker_source
                    conflicts = self.ocr_diagnostic_conflicts()
                    sample["ocr_conflicts"] = conflicts
                    if conflicts:
                        sample["skipped"] = "direct_fail_closed"
                        sample["fail_closed"] = list(dict.fromkeys(
                            [*(sample.get("fail_closed") or []), OCR_DIRECT_CONFLICT]
                        ))
                        sample["policy"] = None
                    self._direct_follow_log.parent.mkdir(parents=True, exist_ok=True)
                    with self._direct_follow_log.open("a", encoding="utf-8") as log:
                        log.write(json.dumps(sample, ensure_ascii=False) + "\n")
        if io_reason:
            worst_reason = more_severe_failover(worst_reason, io_reason)
            worst_row = worst_row
        if worst_reason:
            out["failover"] = self.rollback_direct_to_ocr(worst_reason, row=worst_row)
            return out
        if self._direct_follow and self._direct_tailer.startup_timed_out(
            startup_s=self._direct_startup_s
        ):
            out["failover"] = self.rollback_direct_to_ocr("follow_startup_timeout")
            return out
        if self._direct_follow and self._direct_tailer.stale(stale_s=self._direct_stale_s):
            out["failover"] = self.rollback_direct_to_ocr("follow_stale")
        return out

    def _validate_team_roster(
        self,
        observed: Any,
        *,
        source: str,
    ) -> dict[str, Any]:
        """Check a complete own-roster read and fail closed on disagreement."""

        if self.team_contract is None:
            return {"status": "not_configured", "source": source}
        check = self.team_contract.validate_roster(observed)
        result = {"status": "ok" if check.valid else "mismatch", "source": source, **check.as_dict()}
        if not check.valid:
            self._latch_team_contract_failure(result, source=source, errors=check.errors)
        return result

    def _latch_team_contract_failure(
        self,
        result: dict[str, Any],
        *,
        source: str,
        errors: tuple[str, ...] | list[str],
    ) -> None:
        if self.team_contract is None or self._team_contract_failed:
            return
        if not errors:
            errors = ("unspecified team contract mismatch",)
        if not self._team_contract_failed:
            self._team_contract_failed = True
            self._team_contract_last_error = result
            self._session_interrupted = True
            self._stop_after_battles = True
            # The current frame may still be in the command branch.  Clearing
            # policy/tap execution makes the fail-closed behavior explicit even
            # for callers that invoke helper methods directly in tests.
            self.execute_taps = False
            self.policy = None
            self.preview_policy = None
            message = (
                f"Live team contract mismatch during {source}: "
                + "; ".join(str(error) for error in errors)
            )
            self._record_issue(
                "team_contract_mismatch",
                message,
                source=source,
                team_id=self.team_contract.team_id,
                contract=self.team_contract.as_dict(),
                check=result,
            )
            self._append_battle_log_record(
                {
                    "kind": "team_contract_failure",
                    "source": source,
                    "team_id": self.team_contract.team_id,
                    "check": result,
                }
            )
            print(f"[TEAM] FAIL-CLOSED: {message}")

    def _validate_active_species(self, observed: Any) -> dict[str, Any]:
        """Validate the resolved own active slots against the live contract."""

        if self.team_contract is None:
            return {"status": "not_configured"}
        check = self.team_contract.validate_active_species(observed)
        result = {"status": "ok" if check.valid else "mismatch", **check.as_dict()}
        if not check.valid:
            self._latch_team_contract_failure(result, source="active", errors=check.errors)
        return result

    def _validate_observed_moves(self, observed: Any) -> dict[str, Any]:
        """Validate a complete move observation when a perception provider supplies one."""

        if self.team_contract is None:
            return {"status": "not_configured"}
        check = self.team_contract.validate_moves(observed)
        result = {"status": "ok" if check.valid else "mismatch", **check.as_dict()}
        if not check.valid:
            self._latch_team_contract_failure(result, source="moves", errors=check.errors)
        return result

    def _team_contract_guard(self, observation: dict[str, Any]) -> bool:
        """Return false when a prior roster mismatch latched the session."""

        if self._team_contract_failed:
            observation["team_contract"] = {
                "status": "failed",
                "error": self._team_contract_last_error,
            }
            observation["session"] = {
                "status": "session_interrupted",
                "reason": "team_contract_mismatch",
            }
            return False
        return True

    def validate_configured_team(self) -> dict[str, Any]:
        """Validate the profile loaded into the tracker against the manifest.

        This is a startup check rather than an OCR check: it proves that the
        closed-set species and move data used to construct masks are the same
        artifacts pinned by the selected live-team manifest.  Later complete
        preview/active reads are still checked independently in
        :meth:`process_frame`.
        """

        if self.team_contract is None:
            return {"status": "not_configured"}
        roster_check = self.team_contract.validate_roster(
            getattr(self.tracker, "known_team_species", ()),
            require_order=True,
        )
        known_team = getattr(self.tracker, "_known_team", {}) or {}
        observed_moves = {
            str(species): list(profile.get("moves") or [])
            for species, profile in known_team.items()
            if isinstance(profile, dict)
        }
        move_check = self.team_contract.validate_moves(observed_moves)
        result = {
            "status": (
                "ok"
                if roster_check.valid and roster_check.complete
                and move_check.valid and move_check.complete
                else "mismatch"
            ),
            "roster": roster_check.as_dict(),
            "moves": move_check.as_dict(),
        }
        if result["status"] != "ok":
            errors = tuple(roster_check.errors) + tuple(move_check.errors)
            self._latch_team_contract_failure(
                result,
                source="startup_profile",
                errors=errors or ("configured profile is incomplete",),
            )
        return result

    def _manual_preview_mode(self) -> bool:
        """Whether preview selection is controlled by the human operator.

        The marginal/shadow paths never tap, so a preview policy can only make a
        recommendation.  Execution mode retains the existing model-driven tap
        behavior and therefore must not use this path.
        """
        if self._manual_preview_override is not None:
            return self._manual_preview_override and not self.execute_taps
        return bool(
            not self.execute_taps
            and self.battle_format in {"doubles", "singles"}
            and (self.preview_policy is not None or self.shadow_lookahead is not None)
        )

    def _try_capture_manual_preview_selection(self, frame: np.ndarray) -> dict[str, Any]:
        """Poll the final preview badges and commit only an exact selection."""
        expected = 4 if self.battle_format == "doubles" else 3
        reader = getattr(self.perception, "read_manual_preview_selection", None)
        if not callable(reader):
            reader = getattr(self.perception, "read_preview_selection", None)
        if not callable(reader):
            result = {
                "status": "unavailable",
                "reason": "perception_provider_has_no_preview_selection_reader",
            }
            self._note_manual_preview_read(result, required=expected)
            return result
        try:
            selection = reader(frame, expected=expected)
        except TypeError:
            # Small test/fallback providers may expose a positional-only reader.
            try:
                selection = reader(frame)
            except Exception as exc:
                result = {
                    "status": "error",
                    "reason": "preview_selection_read_failed",
                    "error": repr(exc),
                }
                self._note_manual_preview_read(result, required=expected)
                return result
        except Exception as exc:
            result = {
                "status": "error",
                "reason": "preview_selection_read_failed",
                "error": repr(exc),
            }
            self._note_manual_preview_read(result, required=expected)
            return result
        if not isinstance(selection, dict):
            result = {"status": "unavailable", "reason": "preview_selection_reader_invalid"}
            self._note_manual_preview_read(result, required=expected)
            return result
        if str(selection.get("status") or "").lower() != "ready":
            self._note_manual_preview_read(selection, required=expected)
            return dict(selection)
        return self._commit_manual_preview_selection(selection)

    def _note_manual_preview_read(
        self, selection: dict[str, Any], *, required: int
    ) -> None:
        """Remember evidence that a provisional preview changed or became ambiguous.

        Blank OCR during the transition away from preview has no reliable
        selection evidence and is intentionally ignored.  A visible counter,
        any readable badge, or an OCR error while the preview is still being
        observed means the last complete permutation can no longer be assumed
        authoritative; it must be resolved by a later valid read or fail closed
        at the preview boundary.
        """
        if not self._manual_preview_selection_captured:
            return
        status = str(selection.get("status") or "").lower()
        counter = selection.get("counter")
        rows = selection.get("rows")
        visible_badges = []
        if isinstance(rows, list):
            visible_badges = [
                row
                for row in rows
                if isinstance(row, dict)
                and isinstance(row.get("order"), int)
                and 1 <= int(row["order"]) <= int(required)
            ]
        # A counter is authoritative evidence that the preview is still
        # rendering a changed/incomplete selection.  If no counter or badge is
        # visible, treat it as a harmless transition frame.
        explicit_evidence = bool(counter) or bool(visible_badges) or status == "error"
        if not explicit_evidence:
            return
        self._manual_preview_selection_unresolved_final = {
            "reason": "preview_selection_changed_or_unresolved",
            "status": status,
            "counter": counter,
            "selected": selection.get("selected"),
            "required": selection.get("required", required),
            "visible_badges": [
                {"slot": row.get("slot"), "order": row.get("order"), "text": row.get("text")}
                for row in visible_badges
            ],
            "last_read": dict(selection),
        }

    def _commit_manual_preview_selection(self, selection: dict[str, Any]) -> dict[str, Any]:
        """Map physical preview rows to the operator's ordered brought roster."""
        was_captured = self._manual_preview_selection_captured
        previous = dict(self._manual_preview_selection or {})
        previous_slots = tuple(int(value) for value in (previous.get("slots") or ()))
        slots_raw = selection.get("slots")
        try:
            slots = [int(value) for value in (slots_raw or [])]
        except (TypeError, ValueError):
            slots = []
        required = 4 if self.battle_format == "doubles" else 3
        if len(slots) != required or len(set(slots)) != required or any(
            slot < 1 or slot > len(self._preview_ally_resolved) for slot in slots
        ):
            if was_captured:
                # A reader claiming readiness but returning an incomplete or
                # malformed permutation is stronger evidence than a blank
                # transition frame. Preserve the candidate for diagnostics, but
                # do not allow the preview boundary to finalize it.
                self._manual_preview_selection_unresolved_final = {
                    "reason": "preview_selection_ready_but_invalid",
                    "last_read": dict(selection),
                    "candidate": previous,
                }
                return {
                    **selection,
                    "status": "unavailable",
                    "reason": "preview_selection_ready_but_invalid",
                    "candidate": previous,
                }
            result = {
                **selection,
                "status": "unavailable",
                "reason": "manual_preview_rows_do_not_map_to_required_roster",
            }
            self._mark_manual_preview_unresolved(result)
            return result
        # A complete later read repairs an earlier ambiguous/in-progress frame.
        self._manual_preview_selection_unresolved_final = None
        if was_captured and previous_slots == tuple(slots):
            # Keep polling the screen, but do not repeatedly rewrite tracker
            # state or append an identical timeline record on every preview frame.
            current = dict(previous)
            current.update(
                {
                    "status": "ready",
                    "counter": selection.get("counter", current.get("counter")),
                    "selected": selection.get("selected", current.get("selected")),
                    "layout": selection.get("layout", current.get("layout")),
                    "provisional": self._manual_preview_selection_provisional,
                }
            )
            self._manual_preview_selection = current
            return current
        brought = [self._preview_ally_resolved[slot - 1] for slot in slots]
        brought_keys = [roster_species_key(species) for species in brought]
        if any(not key or key == "unknown" for key in brought_keys) or len(set(brought_keys)) != required:
            result = {
                **selection,
                "status": "unavailable",
                "reason": "manual_preview_species_unresolved",
                "brought": brought,
            }
            self._mark_manual_preview_unresolved(result)
            return result
        committed = {
            **selection,
            "status": "ready",
            "source": "manual_preview_badges",
            "slots": slots,
            "brought": brought,
            "selection_order": list(range(1, required + 1)),
            "model_recommendation": self._preview_model_recommendation,
            "provisional": True,
        }
        self.tracker.record_brought_ally(brought)
        self._preview_expected_leads = {
            roster_species_key(species) for species in brought[: (2 if self.battle_format == "doubles" else 1)]
        }
        self._preview_expected_lead_order = tuple(
            roster_species_key(species)
            for species in brought[: (2 if self.battle_format == "doubles" else 1)]
        )
        self._preview_observed_leads = []
        self._manual_preview_selection = committed
        self._manual_preview_selection_captured = True
        self._manual_preview_selection_provisional = True
        print(f"[PREVIEW] manual selection -> rows {slots}; brought {brought}")
        self._append_battle_log_record(
            {
                "kind": (
                    "team_preview_selection_reconciled"
                    if was_captured and previous_slots != tuple(slots)
                    else "team_preview_selection"
                ),
                "source": "manual_preview_badges",
                "slots": slots,
                "brought": brought,
                "selection_order": list(range(1, required + 1)),
                "preview_layout": selection.get("layout"),
                "selection_counter": selection.get("counter"),
                "model_recommendation": self._preview_model_recommendation,
                "provisional": True,
                **(
                    {
                        "previous_slots": list(previous_slots),
                        "previous_brought": previous.get("brought"),
                    }
                    if was_captured and previous_slots != tuple(slots)
                    else {}
                ),
            }
        )
        return committed

    def _finalize_manual_preview_selection(self) -> dict[str, Any] | None:
        """Mark the latest valid preview permutation authoritative for this battle."""
        if not self._manual_preview_selection_captured:
            return None
        if self._manual_preview_selection_unresolved_final is not None:
            return None
        if not self._manual_preview_selection_provisional:
            return dict(self._manual_preview_selection or {})
        final = dict(self._manual_preview_selection or {})
        final["provisional"] = False
        final["final"] = True
        self._manual_preview_selection = final
        self._manual_preview_selection_provisional = False
        self._append_battle_log_record(
            {
                "kind": "team_preview_selection_final",
                "source": "manual_preview_badges",
                "slots": list(final.get("slots") or []),
                "brought": list(final.get("brought") or []),
                "selection_order": list(final.get("selection_order") or []),
                "preview_layout": final.get("layout"),
                "selection_counter": final.get("counter"),
                "model_recommendation": self._preview_model_recommendation,
                "provisional": False,
                "final": True,
            }
        )
        return final

    def _check_preview_lead_consistency(
        self,
        observed_species: list[str] | tuple[str, ...] | set[str],
        *,
        source: str,
    ) -> bool:
        """Validate the opening once, then validate replacements against Bring-4.

        The model recommendation is diagnostic only in manual shadow mode.  The
        first command board must contain the selected opening leads in order; a
        later replacement (for example Camerupt) is valid when it belongs to the
        selected brought roster and must never be compared with the opening lead
        order.  Any contradiction latches the board invalid and pauses both
        inference and expert-label collection.
        """
        if not self._preview_expected_leads:
            return True
        values = [
            roster_species_key(str(species))
            for species in observed_species
            if str(species).strip() and roster_species_key(str(species)) not in {"unknown", ""}
        ]
        if not values:
            return True
        opening = not self._opening_leads_checked
        expected = set(self._preview_expected_leads)
        brought = {
            roster_species_key(species)
            for species in (self.tracker.brought_ally or [])
            if str(species).strip()
        }
        allowed = expected if opening else brought
        unexpected = [value for value in values if value not in allowed]

        if opening:
            for species_key in values:
                if species_key not in self._preview_observed_leads:
                    self._preview_observed_leads.append(species_key)
            expected_order = self._preview_expected_lead_order
            observed_order = tuple(
                self._preview_observed_leads[: len(expected_order)]
            ) if expected_order else ()
            order_mismatch = bool(
                expected_order
                and len(observed_order) == len(expected_order)
                and observed_order != expected_order
                and not unexpected
            )
            # Do not close the opening check after only one of two leads has
            # been observed.  A later send-out/board can complete the pair.
            if (
                not unexpected
                and not order_mismatch
                and set(self._preview_observed_leads) >= expected
            ):
                self._opening_leads_checked = True
        else:
            expected_order = self._preview_expected_lead_order
            observed_order = tuple(values[: len(expected_order)]) if expected_order else ()
            order_mismatch = False

        if (
            not unexpected
            and not order_mismatch
            and self._preview_roster_contradiction is None
        ):
            return True
        if self._preview_roster_contradiction is not None:
            return False
        detail = {
            "source": source,
            "phase": "opening" if opening else "replacement",
            "expected_leads": sorted(expected),
            "expected_lead_order": list(expected_order),
            "observed_leads": list(self._preview_observed_leads),
            "observed_lead_order": list(observed_order),
            "unexpected": unexpected,
            "order_mismatch": order_mismatch,
            "allowed_roster": sorted(allowed),
            "brought": list(self.tracker.brought_ally),
            "preview_selection": self._manual_preview_selection,
        }
        self._preview_roster_contradiction = detail
        self._board_identity_invalid = True
        self._manual_labeling_paused = True
        category = (
            "preview_roster_contradiction" if opening else "active_roster_contradiction"
        )
        self._record_issue(
            category,
            (
                "Observed opening lead(s) contradict the latched brought roster; inference paused."
                if opening
                else "Observed replacement is outside the latched brought roster; inference paused."
            ),
            **detail,
        )
        self._append_battle_log_record(
            {"kind": category, **detail}
        )
        print(
            "[BOARD] CONTRADICTION: allowed roster "
            f"{sorted(allowed)}, observed {self._preview_observed_leads or values}; model paused"
        )
        return False

    def _mark_manual_preview_unresolved(self, detail: dict[str, Any]) -> None:
        """Record one fail-closed preview issue; never invent a brought roster."""
        if self._manual_preview_selection_issue_recorded:
            return
        self._manual_preview_selection_issue_recorded = True
        self._record_issue(
            "manual_preview_unresolved",
            "The operator's numbered brought roster could not be recovered; model decisions are paused.",
            detail=detail,
        )
        self._append_battle_log_record(
            {
                "kind": "manual_preview_unresolved",
                "detail": detail,
            }
        )

    def _record_manual_decision_event(self, event: dict[str, Any] | None) -> None:
        """Attach an applied/observed event to the current manual turn window."""
        if (
            not isinstance(event, dict)
            or self._decision_index <= 0
            or self._manual_labeling_paused
        ):
            return
        self._manual_decision_events.setdefault(self._decision_index, []).append(dict(event))

    def _finalize_manual_decision_label(self, decision_index: int) -> dict[str, Any] | None:
        """Close one manual action window and persist its conservative label."""
        if decision_index <= 0 or decision_index in self._manual_decision_labels_by_index:
            return None
        context = self._manual_decision_contexts.get(decision_index, {})
        events = self._manual_decision_events.get(decision_index, [])
        label = classify_manual_action_events(
            events,
            expected_species=context.get("expected_species") or (),
            expected_count=context.get("expected_count"),
            force_switch=bool(context.get("force_switch", False)),
            board_valid=not self._board_identity_invalid,
        )
        row = {
            "kind": "manual_action_label",
            "decision_index": decision_index,
            **label,
        }
        self._manual_decision_labels_by_index.add(decision_index)
        self._manual_decision_labels.append(row)
        self._append_battle_log_record(row)
        return row

    def _validate_active_board_identity(self, battle_data: Any) -> bool:
        """Reject a model packet when OCR disagrees with established identities.

        Sprite OCR is useful evidence, but it is not authoritative once a log
        send-out has established a physical slot.  Comparing the packet with the
        tracker here prevents a weak read from silently producing a fabricated
        switch mask or target list.  The mismatch is latched for labels too, so
        manual actions from a contaminated board are never counted as expert
        demonstrations.
        """
        self._awaiting_replacement_detail = []
        if not isinstance(battle_data, dict):
            return True
        mismatches: list[dict[str, Any]] = []
        pending_filter = getattr(self.tracker, "pending_replacement_for", None)
        for side, prefix in (
            (self.tracker.player_side, "player"),
            (self.tracker.opponent_side, "opp"),
        ):
            for suffix in ("a", "b") if self.battle_format == "doubles" else ("a",):
                slot = f"{side}{suffix}"
                row = battle_data.get(f"{prefix}_slot_{suffix}") or {}
                if callable(pending_filter) and bool(pending_filter(slot)):
                    self._awaiting_replacement_detail.append(
                        {
                            "slot": slot,
                            "observed": (
                                roster_species_key(
                                    str(row.get("species_id") or row.get("name") or "")
                                )
                                if isinstance(row, dict)
                                else ""
                            ),
                            "tracked": (
                                roster_species_key(
                                    self.tracker.state.mons[slot].species
                                )
                                if self.tracker.state.mons.get(slot)
                                and self.tracker.state.mons[slot].species
                                else ""
                            ),
                        }
                    )
                if not isinstance(row, dict):
                    continue
                observed = roster_species_key(
                    str(row.get("species_id") or row.get("name") or "")
                )
                if not observed or observed == "unknown":
                    continue
                mon = self.tracker.state.mons.get(slot)
                tracked = roster_species_key(mon.species) if mon and mon.species else ""
                if tracked and observed != tracked:
                    mismatches.append(
                        {
                            "slot": slot,
                            "observed": observed,
                            "tracked": tracked,
                        }
                    )
        if mismatches:
            if callable(pending_filter):
                # A withdrawal has vacated this physical slot, but the replacement
                # subtitle may be missing.  The tracker waits for corroborated HUD
                # evidence before changing its identity; retain the mismatch as a
                # temporary await state so inference cannot run against the old
                # identity.  A confirmed replacement will disappear on the next
                # board validation; only unrelated mismatches are permanent.
                retained: list[dict[str, Any]] = []
                for row in mismatches:
                    if bool(pending_filter(row["slot"], row["observed"])):
                        if not any(
                            pending.get("slot") == row.get("slot")
                            for pending in self._awaiting_replacement_detail
                        ):
                            self._awaiting_replacement_detail.append(dict(row))
                    else:
                        retained.append(row)
                mismatches = retained
        if self._awaiting_replacement_detail:
            return True
        if not mismatches:
            return True
        self._board_identity_invalid = True
        self._manual_labeling_paused = True
        detail = {"mismatches": mismatches, "decision_index": self._decision_index}
        self._record_issue(
            "board_identity_mismatch",
            "Perception board disagrees with established battle identities; inference paused.",
            **detail,
        )
        self._append_battle_log_record({"kind": "board_identity_mismatch", **detail})
        return False

    def process_packet(self, packet: FramePacket, *, observed_at_s: float | None = None,
                       archive: FrameArchive | None = None, evidence_only: bool = False) -> dict[str, Any]:
        """The same raw-frame boundary for live capture and offline replay."""
        started = time.monotonic()
        observed_at = started if observed_at_s is None else observed_at_s
        self._frame_context = {
            **packet.metadata(), "observed_at_s": observed_at,
            "frame_age_s": max(0.0, observed_at - packet.capture_finished_s),
            "frame_age_upper_bound_s": max(0.0, observed_at - packet.capture_started_s),
            "evidence_only": evidence_only,
        }
        self._evidence_only = evidence_only
        self._frame_deadline_s = (
            packet.capture_started_s + self.max_frame_age
            if self.temporal_control and observed_at_s is None else None
        )
        if archive is not None:
            archive.record("process_started", **self._frame_context)
        try:
            observation = self.process_frame(packet.image)
            observation["source_frame"] = dict(self._frame_context)
            observation["tracked_actives"] = self._actives_snapshot()
            observation["preview_slots"] = (
                list((self._manual_preview_selection or {}).get("slots") or [])
            )
            observation["decision_index"] = self._decision_index
            if archive is not None:
                archive.record("processed", frame_id=packet.frame_id,
                               processing_duration_s=time.monotonic() - started,
                               observation=observation)
            return observation
        except Exception as exc:
            if archive is not None:
                archive.record("processing_error", frame_id=packet.frame_id, error=repr(exc))
            raise
        finally:
            self._frame_context = None
            self._evidence_only = False
            self._frame_deadline_s = None

    def process_buffered_packets(self, packets: list[FramePacket] | tuple[FramePacket, ...], *,
                                 after_id: int, observed_at_s: float | None = None,
                                 archive: FrameArchive | None = None) -> list[dict[str, Any]]:
        batch = select_evidence(packets, after_id=after_id, limit=self.frame_buffer_size,
                                max_gap_s=self.max_frame_age, previous_capture_s=self._last_evidence_capture_s)
        if archive is not None:
            archive.record("evidence_batch", after_id=after_id,
                           selected_ids=[p.frame_id for p in batch.packets],
                           coalesced_ids=batch.coalesced_ids, lost_ids=batch.lost_ids,
                           timing_gaps=batch.timing_gaps)
        observations = []
        previous_id = after_id
        for index, packet in enumerate(batch.packets):
            if any(previous_id < missing < packet.frame_id for missing in batch.lost_ids) or any(
                previous_id < gap["before_frame_id"] <= packet.frame_id for gap in batch.timing_gaps
            ):
                self._board_reconciler.note_gap()
            previous_id = packet.frame_id
            self._last_evidence_capture_s = packet.capture_finished_s
            now = time.monotonic() if observed_at_s is None else observed_at_s
            historical = index < len(batch.packets) - 1 or now - packet.capture_started_s > self.max_frame_age
            observations.append(self.process_packet(packet, observed_at_s=observed_at_s, archive=archive,
                                                    evidence_only=historical))
            if self._stop_after_battles:
                break
        return observations

    def process_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Single iteration of the loop body (separated for testing).

        Returns a small observation summary used for debug capture.
        """
        perception_result = None
        perceive = getattr(self.perception, "perceive", None)
        if callable(perceive):
            perception_result = perceive(frame)
            state = perception_result.state
            self.tracker.perception_belief.set_state_confidence(
                perception_result.state_confidence
            )
        else:
            state = self.perception.get_current_state(frame)
        if self._control_frame_expired():
            self._evidence_only = True
            self._frame_context["evidence_only"] = True
        if state == self._streak_state:
            self._streak_count += 1
        else:
            self._streak_state = state
            self._streak_count = 1
        stable = self._streak_count >= self.stability_frames
        # RESULTS commonly remains visible for several capture frames after the
        # Continue/Quit tap. Keep finalization latched until a different state is
        # itself stable; otherwise resetting the battle context re-arms the same
        # screen and subsequent frames are inferred as extra losses.
        if self._results_handled and state != "RESULTS" and stable:
            self._results_handled = False
        if state != self._last_printed_state:
            print(f"[STATE] {state} (streak={self._streak_count})")
            self._last_printed_state = state

        if self.preview_processed and state in {
            "BATTLE_INTRO",
            "TURN_DECISION",
            "MOVE_SELECTION",
            "TARGET_SELECTION",
            "ANIMATION",
            "COMMUNICATING",
        }:
            self._battle_progressed = True

        # Reset per-window dedup when we commit to a fresh decision (menu covers log).
        if state == "MOVE_SELECTION":
            self._track_log = False
        elif state == "TURN_DECISION" and stable and not self.turn_processed:
            self._track_log = False
        elif state == "FORCE_SWITCH" and self.tracker.needs_force_switch():
            self._track_log = False

        observation: dict[str, Any] = {
            "state": state,
            "stable": stable,
            "streak": self._streak_count,
            "track_log": self._track_log,
            "log_text": None,
            "event": None,
            "decided": False,
            "state_confidence": (
                perception_result.state_confidence
                if perception_result is not None
                else None
            ),
        }

        # Do not OCR, tap, or issue another model decision after a complete
        # contradictory own-team observation.  Partial/unknown OCR remains
        # non-fatal until six species are resolved by the contract validator.
        if not self._team_contract_guard(observation):
            return observation

        # A persistent title screen in the middle of a deploy battle means the
        # client disconnected or restarted. Stop without finalizing the battle;
        # otherwise the background capture thread can write gigabytes forever.
        if state == "TITLE_SCREEN":
            self._title_screen_frames += 1
            active_deploy_battle = bool(
                self.deploy_session is not None
                and self.deploy_session.current_battle_dir is not None
            )
            if (
                active_deploy_battle
                and self._title_screen_frames >= self._title_screen_abort_frames
                and not self._session_interrupted
            ):
                self._session_interrupted = True
                self._stop_after_battles = True
                message = "Persistent title screen detected during an active battle"
                interruption = {
                    "status": "session_interrupted",
                    "reason": "title_screen",
                    "frames": self._title_screen_frames,
                    "decisions": self._decision_index,
                }
                observation["session"] = interruption
                self._append_battle_log_record({"kind": "session_interrupted", **interruption})
                self._record_issue("session_interrupted", message, **interruption)
                print(f"[DEPLOY] {message}; stopping capture without finalizing battle.")
        else:
            self._title_screen_frames = 0

        log_text: str | None = None
        # 1. Battle-log text (damage / stat changes / faints / weather).
        # OCR on any state where the log box is visible — not only after we armed
        # ``_track_log``. Gating solely on ``_track_log`` missed lines like
        # "Aggron used Meteor Beam" when a menu flicker cleared the flag.
        # Still skip TURN_DECISION / MOVE_SELECTION (timer sits on the log box).
        if state in _LOG_OCR_STATES:
            detailed_reader = getattr(self.perception, "read_battle_log_observation", None)
            if callable(detailed_reader):
                text_observation = detailed_reader(frame)
                text_observation.state = state
                log_text = text_observation.text or None
            else:
                log_text = self.perception.read_battle_log(frame)
                text_observation = (
                    BattleTextObservation.from_text(log_text, state=state)
                    if log_text
                    else BattleTextObservation(candidates=[], state=state)
                )
            if self._frame_context is not None:
                text_observation.observed_at = datetime.fromisoformat(self._frame_context["timestamp_utc"]).timestamp()
            # Apply each distinct line at most once per window: a lingering line is
            # re-OCR'd every frame, and the line can flicker out and back, so a
            # last-line-only guard would re-apply events.  The exact-text guard is
            # cheap; the event pipeline additionally blocks differently garbled
            # strings that resolve to the same semantic event.
            if (
                log_text
                and self._is_plausible_log_text(log_text)
                and log_text not in self._seen_log_texts
            ):
                self._seen_log_texts.add(log_text)
                self.last_log_text = log_text
                observation["log_text"] = log_text
                species_hints, move_hints = self._log_ocr_hints()
                decision = self.event_pipeline.interpret(
                    text_observation,
                    self._battle_event_context(
                        state=state,
                        species_hints=species_hints,
                        move_hints=move_hints,
                    ),
                )
                refined = decision.refined_text
                event = decision.event
                applied = False
                if (
                    event
                    and event.get("type") == "move"
                    and to_id_str(str(event.get("move") or "")) == "struggle"
                    and self._pending_automatic_struggle
                ):
                    event["automatic"] = True
                    event["automatic_reason"] = "no_usable_moves"
                    self._pending_automatic_struggle = False
                    self._automatic_struggle_count += 1
                    self._append_battle_log_record(
                        {
                            "kind": "automatic_struggle",
                            "decision_index": self._decision_index,
                            "state": state,
                            "event": event,
                        }
                    )
                if event and decision.should_apply:
                    applied = self.tracker.apply_log_event(event)
                    event["_applied"] = applied
                    self._refresh_enemy_recognition_after_sendout(event, applied=applied)
                    self._record_manual_decision_event(event)
                    if (
                        applied
                        and event.get("type") == "sent_out"
                        and not bool(event.get("is_opponent"))
                    ):
                        self._check_preview_lead_consistency(
                            list(event.get("species") or []), source="battle_log_sent_out"
                        )
                    if (
                        applied
                        and (self.temporal_control or (self._shadow_observation and not self.execute_taps))
                        and self.turn_processed
                        and event.get("type")
                        in {"move", "switch_out", "sent_out", "faint"}
                    ):
                        self._rearm_transition_seen = True
                        self._seen_post_action = True
                    if applied:
                        self.event_pipeline.commit(decision)
                    if (
                        applied
                        and event.get("type") == "move"
                        and event.get("is_opponent")
                    ):
                        self._pending_opp_move = event
                        self._opp_move_target_attempts = 0
                    elif applied:
                        self._maybe_backfill_opp_move_target(event)
                    observation["event"] = event
                    status = "applied" if applied else "unresolved"
                    display = refined if refined != log_text else log_text
                    print(f"[LOG] ({status}) {self._format_event(event)}  <- {display!r}")
                    if not applied:
                        self._record_issue(
                            "unresolved_log",
                            display,
                            state=state,
                            event=event,
                        )
                    if event.get("type") == "flavor":
                        flavor_kind = str(event.get("kind") or "")
                        if flavor_kind == "no_usable_moves":
                            self._pending_automatic_struggle = True
                        elif flavor_kind == "input_timeout":
                            if not self._no_tap_timeout_recorded:
                                self._input_timeout_count += 1
                            self._no_tap_timeout_recorded = True
                            self._disable_live_lookahead_canary("input_timeout")
                            elapsed = self._seconds_since_last_tap()
                            self._record_issue(
                                "input_timeout",
                                display,
                                state=state,
                                decision_index=self._decision_index,
                                seconds_since_last_tap=elapsed,
                            )
                            self._append_battle_log_record(
                                {
                                    "kind": "control_notice",
                                    "notice": "input_timeout",
                                    "text": display,
                                    "state": state,
                                    "decision_index": self._decision_index,
                                    "seconds_since_last_tap": elapsed,
                                }
                            )
                elif decision.status == "duplicate":
                    print(f"[LOG] (duplicate) {self._format_event(event)}  <- {log_text!r}")
                elif event:
                    observation["event"] = event
                    print(
                        f"[LOG] ({decision.status}/{decision.source}) "
                        f"{self._format_event(event)}  <- {log_text!r}"
                    )
                    self._record_issue(
                        f"{decision.status}_log",
                        log_text,
                        state=state,
                        event=event,
                        decision=decision.to_record(),
                    )
                elif refined or log_text:
                    print(f"[LOG] ({decision.status}) {log_text!r}")
                    # Outcome text has its own authoritative session record below;
                    # retaining it as an OCR issue only inflates the error count.
                    if self.perception.parse_battle_outcome(log_text) is None:
                        self._record_issue(
                            "unparsed_log",
                            log_text,
                            state=state,
                            refined_text=refined if refined != log_text else None,
                            decision=decision.to_record(),
                        )
                self._append_battle_log_record(
                    {
                        "kind": "log",
                        "text": log_text,
                        "refined_text": refined if refined != log_text else None,
                        "ocr_observation": text_observation.to_record(),
                        "decision": decision.to_record(),
                        "event": event,
                        "applied": applied,
                        "state": state,
                    }
                )

            # 1b. Ability / item activation banners (mid-screen) reveal opponent
            # abilities & held items; they linger, so only act on newly-seen text.
            popups = self.perception.read_ability_item_popups(frame)
            new_popups = [p for p in popups if p.get("key") not in self._last_popup_texts]
            self._last_popup_texts = {p.get("key") for p in popups if p.get("key")}
            popup_events: list[dict[str, Any]] = []
            for reading in new_popups:
                text = str(reading.get("text") or "")
                event = battle_log_parser.parse_ability_item_popup(
                    text,
                    banner_side=reading.get("banner_side"),
                    species_hints=self._log_ocr_hints()[0],
                )
                if not event:
                    continue
                applied = self.tracker.apply_log_event(event)
                event["_applied"] = applied
                if (
                    applied
                    and event.get("type") == "sent_out"
                    and not bool(event.get("is_opponent"))
                ):
                    self._check_preview_lead_consistency(
                        list(event.get("species") or []), source="ability_popup_sent_out"
                    )
                popup_events.append(event)
                status = "applied" if applied else "unresolved"
                print(f"[POPUP] ({status}) {self._format_event(event)}  <- {text!r}")
                if not applied:
                    self._record_issue(
                        "unresolved_popup",
                        text,
                        state=state,
                        event=event,
                    )
                self._append_battle_log_record(
                    {
                        "kind": "popup",
                        "text": text,
                        "event": event,
                        "applied": applied,
                        "state": state,
                    }
                )
            if popup_events:
                observation["popups"] = popup_events

        # 1c. Opponent move targets from bottom-HUD icons (same regions as command menu).
        if self._pending_opp_move is not None and state in _OPP_MOVE_TARGET_STATES:
            targets = self.perception.read_ally_move_target_slots(frame)
            if targets:
                if self.tracker.apply_opponent_move_targets(self._pending_opp_move, targets):
                    species = self._pending_opp_move.get("move_target_species") or []
                    user = self._pending_opp_move.get("user_name") or self._pending_opp_move.get("user")
                    move = self._pending_opp_move.get("move_name") or self._pending_opp_move.get("move")
                    print(
                        f"[TARGET] opp {user} {move} -> "
                        f"slots {targets} ({', '.join(species)})"
                    )
                self._pending_opp_move = None
                self._opp_move_target_attempts = 0
            else:
                self._opp_move_target_attempts += 1
                if self._opp_move_target_attempts >= self._max_opp_move_target_attempts:
                    self._pending_opp_move = None
                    self._opp_move_target_attempts = 0

        if self._battle_outcome is None and state in _LOG_OCR_STATES | {"RESULTS"}:
            self._maybe_capture_battle_outcome(frame, log_text=log_text)

        # 2. A rank-up reward can cover the results buttons after a win. Close it
        # first; the following frame will expose the normal RESULTS state, which
        # remains authoritative for finalization and continue/quit behavior.
        if state == "RANK_UP_REWARD" and stable and not self._evidence_only:
            if self._rank_up_reward_attempts < self._max_rank_up_reward_attempts:
                self._rank_up_reward_attempts += 1
                executed = bool(self.execute_taps)
                print(
                    "[POST-BATTLE] closing Rank-Up Reward "
                    f"(attempt {self._rank_up_reward_attempts})"
                )
                self._run_plan(self.executor.plan_close_rank_up_reward())
                modal = {
                    "status": "close_sent" if executed else "dry_run",
                    "modal": "rank_up_reward",
                    "attempt": self._rank_up_reward_attempts,
                    "executed": executed,
                }
                observation["post_battle_modal"] = modal
                self._append_battle_log_record({"kind": "post_battle_modal", **modal})
        else:
            self._rank_up_reward_attempts = 0

        # 2b. Post-battle results: finalize logs, reset context, queue next battle.
        if state == "RESULTS" and stable and not self._results_handled:
            self._results_handled = True
            observation["results"] = self._handle_results(frame, allow_navigation=not self._evidence_only)

        if self._evidence_only and state == "TEAM_PREVIEW" and not self._manual_preview_mode():
            return observation

        # 3. Team preview (Turn 0): pick the bring slots / lead order once.  A
        # fresh preview is normally preceded by a non-preview state, but if the
        # RESULTS frame (and every intervening loading frame) was missed, the
        # first observed state may still be TEAM_PREVIEW while the old latch is
        # set.  Evidence of a progressed prior battle makes that preview a hard
        # boundary as well.
        preview_reentry = bool(
            state == "TEAM_PREVIEW"
            and stable
            and self.preview_processed
            and (
                self._decision_index > 0
                or self.turn_processed
                or self.tracker.state.turn > 0
                or self._battle_outcome is not None
                or self.tracker.state.finished
            )
        )
        if state == "TEAM_PREVIEW" and stable and (
            not self.preview_processed or preview_reentry
        ):
            if self._has_open_battle_context():
                observation["battle_boundary"] = self._handle_team_preview_boundary()
            if self.team_pool and not self._auto_team_ready:
                detection = self._detect_saved_team(frame)
                observation["team_detection"] = detection
                if detection["status"] != "ready":
                    observation["decision"] = {"skipped": "team_detection", **detection}
                    return observation
            self._ensure_battle_started()
            self._battle_context_active = True
            if self.temporal_control:
                self._board_reconciler.reset()
                self._action_fault = None
            self._decision_index = 0
            self._last_ctx_report = None
            if self.preview_policy is not None:
                observation["preview"] = self._on_preview(frame)
            else:
                # Passive observation (you play): still read teams for closed-set
                # recognition and open the log window for lead send-out lines.
                observation["preview"] = self._observe_preview(frame)
            self.preview_processed = True
            if self._manual_preview_mode():
                # Keep the last complete preview frame available in case the
                # client transitions straight to the intro after the operator
                # presses Confirm.
                selection = observation.get("preview", {}).get("manual_selection")
                if (
                    isinstance(selection, dict)
                    and str(selection.get("status") or "").lower() == "ready"
                ):
                    self._last_stable_preview_frame = frame.copy()
        elif (
            state == "TEAM_PREVIEW"
            and self.preview_processed
            and self._manual_preview_mode()
            and (
                not self._manual_preview_selection_captured
                or self._manual_preview_selection_provisional
            )
        ):
            # The model recommendation was already emitted on the first preview
            # frame.  Poll every preview frame (including unstable/transitional
            # frames) so the first valid 4/4 permutation is latched before the
            # operator presses Done and the client can leave preview immediately.
            selection = self._try_capture_manual_preview_selection(frame)
            observation["preview_selection"] = selection
            if str(selection.get("status") or "").lower() == "ready":
                self._last_stable_preview_frame = frame.copy()
        elif state != "TEAM_PREVIEW":
            if (
                self._manual_preview_required
                and self._manual_preview_mode()
                and (
                    not self._manual_preview_selection_captured
                    or self._manual_preview_selection_provisional
                )
            ):
                # Try the last stable preview frame once more before leaving the
                # preview state.  If it still cannot be resolved, keep the
                # tracker unseeded and fail closed rather than using the model's
                # recommendation as a guessed roster.
                if (
                    self._manual_preview_selection_unresolved_final is None
                    and self._last_stable_preview_frame is not None
                ):
                    selection = self._try_capture_manual_preview_selection(
                        self._last_stable_preview_frame
                    )
                    observation["preview_selection"] = selection
                if not self._manual_preview_selection_captured:
                    self._mark_manual_preview_unresolved(
                        observation.get("preview_selection")
                        or {"status": "unavailable", "reason": "preview_ended_before_selection"}
                    )
                elif self._manual_preview_selection_unresolved_final is not None:
                    detail = {
                        "status": "unavailable",
                        "reason": "final_preview_selection_unresolved",
                        "candidate": self._manual_preview_selection,
                        "last_read": self._manual_preview_selection_unresolved_final,
                    }
                    observation["preview_selection"] = detail
                    self._mark_manual_preview_unresolved(detail)
                else:
                    self._finalize_manual_preview_selection()
            self.preview_processed = False

        # 3b. Ranked VS intro splash (after preview, before first turn).
        if state == "BATTLE_INTRO" and stable and not self._intro_logged:
            self._ensure_battle_started()
            intro = self.perception.read_battle_intro(frame)
            self._battle_intro_meta = intro
            self._intro_logged = True
            player = intro.get("player") or {}
            opponent = intro.get("opponent") or {}
            print(
                "[INTRO] "
                f"{intro.get('battle_mode')} {intro.get('format_hint')} | "
                f"us={player.get('tier')} rank {player.get('rank')} vs "
                f"opp={opponent.get('tier')} rank {opponent.get('rank')}"
            )
            self._append_battle_log_record({"kind": "battle_intro", "intro": intro})
            observation["battle_intro"] = intro

        # 4. State-based logic: act once per *valid* command menu. Do not clear
        # ``turn_processed`` on every non-menu flicker — that re-armed decisions
        # mid-animation and kept re-issuing switches after the timer was gone.
        if self._evidence_only:
            if state == "TURN_DECISION" and stable and self._seen_post_action:
                # A whole command window may pass while processing is behind.
                # Start a new event epoch without inventing a model decision or
                # labeling two turns' actions as one expert example.
                self._open_log_window()
                self._seen_post_action = False
                self._manual_labeling_paused = True
            observation["decision"] = {"skipped": "historical_evidence_only"}
            return observation
        if self._action_fault is not None:
            observation["decision"] = {"skipped": "action_unacknowledged", "detail": self._action_fault}
            return observation
        if self.temporal_control and self._board_reconciler.history_gap:
            observation["decision"] = {"skipped": "event_history_gap"}
            self._manual_labeling_paused = True
            return observation
        if self.team_pool and not self._auto_team_ready:
            observation["decision"] = {"skipped": "team_detection_required"}
            return observation
        want_decision = False
        if state in {"TURN_DECISION", "MOVE_SELECTION"}:
            self._maybe_rearm_from_active_board(frame)
        shadow_move_fallback = (
            state == "MOVE_SELECTION"
            and stable
            and self._shadow_observation
            and not self.execute_taps
            and not self.tracker.needs_force_switch()
            and not self._switch_in_progress
            and (not self.turn_processed or self._seen_post_action)
        )
        if shadow_move_fallback:
            # The operator can enter Fight before perception samples the brief
            # main command HUD.  Once a real battle event has re-armed shadow
            # capture, the move list still contains enough board information to
            # record the new turn's policy/search comparison.  A first stable
            # MOVE_SELECTION is also a valid no-tap shadow decision: the command
            # HUD can appear without a separately sampled TURN_DECISION frame.
            self._turn_history_advanced = False
            self._turn_recover_attempts = 0
            self._pending_turn_plan = None
            self._pending_move_taps = []
            self._seen_post_action = False
            want_decision = True
        elif state == "TURN_DECISION" and stable:
            menu_ok = self._command_menu_ready(frame)
            if not menu_ok:
                # Mid-animation false positive (no ally HP bars / timer).
                observation["recovery"] = {"status": "ignored_false_menu"}
            elif not self.turn_processed:
                want_decision = True
            elif self._seen_post_action:
                # Left the menu after acting, now a fresh command menu = new turn.
                self._turn_history_advanced = False
                self._turn_recover_attempts = 0
                self._pending_turn_plan = None
                self._pending_move_taps = []
                self._seen_post_action = False
                want_decision = True
            else:
                # Same turn, menu still up — action may not have landed.
                observation["recovery"] = self._run_recovery(
                    "turn", state, lambda: self._recover_turn_decision(frame)
                )
        elif state != "TURN_DECISION":
            if (
                state == "TARGET_SELECTION"
                and stable
                and self.turn_processed
                and self._pending_move_taps
                and self._battle_outcome is None
            ):
                observation["recovery"] = self._run_recovery(
                    "target", state, lambda: self._recover_target_selection(frame)
                )
            elif self.turn_processed and state in {
                "ANIMATION",
                "LOADING",
                "UNKNOWN",
                "COMMUNICATING",
            }:
                # Seeing a post-action transition is necessary but not
                # sufficient for rearming.  A single noisy sprite change on a
                # command board must not create a duplicate decision.
                self._rearm_transition_seen = True
                # Turn inputs are done; drop retry plans so we never switch again
                # into animations / a closed menu. Do NOT clear pending taps on
                # TARGET_SELECTION — the overlay may still need a self/foe confirm.
                if not self._shadow_observation or self.execute_taps:
                    self._seen_post_action = True
                self._pending_turn_plan = None
                self._pending_move_taps = []
                self._turn_recover_attempts = 0
                self._target_recover_attempts = 0

        if want_decision:
            self._battle_context_active = True
            # Close the preceding manual window before any fail-closed integrity
            # branch.  Otherwise a roster/board contradiction can strand the
            # prior decision's events until shutdown and make its label appear
            # to span later turns.
            completed_label = self._finalize_manual_decision_label(self._decision_index)
            if completed_label is not None:
                observation["manual_label"] = completed_label
            if self._preview_roster_contradiction is not None:
                observation["decision"] = {
                    "skipped": "preview_roster_contradiction",
                    "detail": self._preview_roster_contradiction,
                }
                return observation
            if (
                self._manual_preview_required
                and self._manual_preview_mode()
                and (
                    not self._manual_preview_selection_captured
                    or self._manual_preview_selection_unresolved_final is not None
                )
            ):
                # A no-tap model packet without the operator's actual Bring-4 is
                # unsafe: switch masks and lead order would be fabricated from
                # the preview model.  Pause this decision until a valid preview
                # selection is recovered (or let the operator stop the session).
                detail = {
                    "status": "unavailable",
                    "reason": (
                        "manual_preview_selection_unresolved"
                        if self._manual_preview_selection_unresolved_final is not None
                        else "manual_preview_selection_required_before_model_input"
                    ),
                    "recommendation": self._preview_model_recommendation,
                    "last_read": self._manual_preview_selection_unresolved_final,
                }
                observation["manual_preview"] = detail
                self._mark_manual_preview_unresolved(detail)
                observation["decision"] = {"skipped": "manual_preview_unresolved"}
                return observation
            if self.tracker.taunt_resolution_pending or self._any_active_taunted():
                # Command menu normally skips log OCR (timer sits on the box). Do one
                # extra read so taunt start/end lines still apply.
                self._try_read_log_for_taunt(frame, observation)
                self._taunt_wait_frames += 1
                if (
                    self.tracker.taunt_resolution_pending
                    and self._taunt_wait_frames <= self._max_taunt_wait_frames
                ):
                    print(
                        "[DECISION] waiting for taunt victim from log "
                        f"({self._taunt_wait_frames}/{self._max_taunt_wait_frames})"
                    )
                    observation["recovery"] = {
                        "status": "wait_taunt",
                        "attempt": self._taunt_wait_frames,
                    }
                    self._append_battle_log_record(
                        {
                            "kind": "recovery",
                            "phase": "taunt_resolution",
                            "state": state,
                            "decision_index": self._decision_index,
                            **observation["recovery"],
                            "sent_taps": [],
                        }
                    )
                    return observation
                if self.tracker.taunt_resolution_pending:
                    print("[DECISION] taunt victim unresolved; deciding with current state")
                    self.tracker.taunt_resolution_pending = False
            self._taunt_wait_frames = 0

            battle_data = self.perception.extract_battle_data(frame)
            observation["perception"] = battle_data
            if self._control_frame_expired():
                observation["decision"] = {"skipped": "frame_expired_during_perception"}
                return observation
            current_active_signature = self._active_signature_from_battle_data(battle_data)
            if isinstance(battle_data, dict):
                observed_moves = (
                    battle_data.get("own_moves")
                    or battle_data.get("player_moves")
                    or battle_data.get("team_moves")
                )
                if observed_moves:
                    observation["team_moves_contract"] = self._validate_observed_moves(
                        observed_moves
                    )
                    if self._team_contract_failed:
                        return observation
            print(f"[PERCEPTION] {self._format_perception(battle_data)}")
            if self.temporal_control:
                source = self._frame_context or {}
                self._control_read_index += 1
                accepted, reconciliation = self._board_reconciler.reconcile(
                    self.tracker, battle_data,
                    frame_id=int(source.get("frame_id", self._control_read_index)),
                    observed_at_s=float(source.get("capture_finished_s", time.monotonic())),
                )
                observation["reconciliation"] = reconciliation
                self._append_battle_log_record({"kind": "board_reconciliation", **reconciliation})
                for correction in reconciliation["corrections"]:
                    self.tracker.confirm_reconciled_identity(correction["slot"], correction["species"])
                if reconciliation["status"] != "ready":
                    self.tracker.update_from_perception({"state": state, "ocr": accepted})
                    observation["decision"] = {"skipped": "board_reconciliation", "status": reconciliation["status"]}
                    self._manual_labeling_paused = True
                    return observation
                battle_data = accepted
                current_active_signature = self._active_signature_from_battle_data(battle_data)
                # Only perception mismatch is recoverable here. Team/preview
                # contract failures retain their independent hard latch.
                self._board_identity_invalid = False
            self.tracker.update_turn(battle_data)
            board_identity_ok = self._validate_active_board_identity(battle_data)
            if current_active_signature:
                self._last_decision_observed_actives = current_active_signature
            own_active = [
                value.get("species_id")
                for key, value in battle_data.items()
                if key.startswith("player_slot_") and isinstance(value, dict)
            ]
            if self._preview_expected_leads:
                self._check_preview_lead_consistency(
                    [str(value) for value in own_active if value],
                    source=(
                        "first_command_board"
                        if not self._opening_leads_checked
                        else "command_board_replacement_check"
                    ),
                )
            if self._awaiting_replacement_detail:
                # The tracker has seen a withdrawal but has not yet accepted a
                # replacement identity.  This is a temporary recovery state,
                # not a board failure: do not create a model packet using the
                # withdrawn Pokémon and resume only after confirmation.
                observation["decision"] = {
                    "skipped": "awaiting_replacement",
                    "detail": list(self._awaiting_replacement_detail),
                }
                observation["replacement"] = {
                    "status": "awaiting_replacement",
                    "detail": list(self._awaiting_replacement_detail),
                }
                self._append_battle_log_record(
                    {
                        "kind": "replacement_wait",
                        "state": state,
                        "decision_index": self._decision_index,
                        "detail": list(self._awaiting_replacement_detail),
                    }
                )
                return observation
            if not board_identity_ok or self._board_identity_invalid:
                observation["decision"] = {
                    "skipped": "board_identity_invalid",
                    "detail": self._preview_roster_contradiction,
                }
                return observation
            active_contract = self._validate_active_species(own_active)
            observation["team_contract"] = active_contract
            if self._team_contract_failed:
                return observation
            # The preceding window was finalized before reconciliation. A fresh
            # valid decision starts a new label window after a recoverable wait.
            if self.temporal_control:
                self._manual_labeling_paused = False
            # Training increments turns_active on |turn|N| after the board reflects
            # who is active (including switch-ins). Must run AFTER update_turn:
            # end_turn before update used to bump the *outgoing* mons, then switch
            # detection reset the incomers to turns_active=0 — re-triggering switch spam.
            if self._decision_index >= 1:
                self.tracker.end_turn()
            # Snapshot who we think is on-field (4 actives in doubles) for passive
            # log-collection runs and for shadow_log / battle_log review.
            board = self._board_summary()
            actives = self._actives_snapshot()
            observation["board"] = board
            observation["actives"] = actives
            print(f"[BOARD] {board}")
            print(f"[TRACKER] {self._format_tracker_detail()}")
            self._append_battle_log_record(
                {
                    "kind": "board",
                    "board": board,
                    "actives": actives,
                    "perception": {
                        k: {
                            "species_id": v.get("species_id"),
                            "hp_text": v.get("hp_text"),
                            "hp_bar_present": v.get("hp_bar_present"),
                        }
                        for k, v in battle_data.items()
                        if isinstance(v, dict)
                    },
                    "state": state,
                }
            )
            # Only advance the trajectory once per game turn; a same-turn re-decision
            # (after recovery cleared turn_processed) must not push a duplicate frame.
            advance = not self._turn_history_advanced
            policy_tracker = self.policy_tracker
            direct_blockers = list(direct_decision_blockers(self.direct_fail_closed_blockers()))
            if self._direct_source is not None and direct_blockers:
                observation["decision"] = {
                    "skipped": "direct_fail_closed",
                    "blockers": direct_blockers[:16],
                    "taps_enabled": False,
                    "command_ready": False,
                    "perception_backend": self.perception_backend,
                    "ocr_conflicts": self.ocr_diagnostic_conflicts(),
                }
                self._append_battle_log_record(
                    {
                        "kind": "decision",
                        "state": state,
                        "advance_history": False,
                        **observation["decision"],
                    }
                )
                return observation
            obs, masks = policy_tracker.get_model_inputs(advance=advance)
            self._turn_history_advanced = True
            if self.policy is not None:
                self._decision_index += 1
                force_switch = policy_tracker.needs_force_switch()
                expected_species = [
                    mon.species
                    for slot, mon in policy_tracker.state.mons.items()
                    if slot.startswith(policy_tracker.player_side)
                    and slot.endswith(("a", "b"))
                    and mon.active
                    and not mon.fainted
                    and mon.hp > 0
                    and mon.species
                ]
                if force_switch:
                    active_slots = 2 if self.battle_format == "doubles" else 1
                    expected_count = max(1, active_slots - len(expected_species))
                else:
                    expected_count = max(1, len(expected_species))
                self._manual_decision_contexts[self._decision_index] = {
                    "expected_species": expected_species,
                    "expected_count": expected_count,
                    "force_switch": force_switch,
                }
                ctx_report = build_context_report(
                    policy_tracker,
                    obs,
                    masks,
                    decision_index=self._decision_index,
                    advance=advance,
                    force_switch=force_switch,
                    policy=self.policy,
                )
                ctx_diff = diff_context_reports(self._last_ctx_report, ctx_report)
                if self._frame_context is not None:
                    ctx_report["source_frame"] = dict(self._frame_context)
                print(format_context_report(ctx_report, ctx_diff))
                append_context_jsonl(self._ctx_jsonl, ctx_report, ctx_diff)
                self._last_ctx_report = ctx_report
                observation["model_context"] = ctx_report
            decision_started_utc = datetime.now(timezone.utc).isoformat()
            decision_started = time.monotonic()
            tap_cursor = len(self._tap_history)
            observation["decision"] = self._on_decision(obs, masks)
            observation["decision"].update(
                {
                    "decision_index": self._decision_index,
                    "started_utc": decision_started_utc,
                    "duration_s": round(time.monotonic() - decision_started, 4),
                    "sent_taps": self._taps_since(tap_cursor),
                }
            )
            self._track_no_tap_redecision(
                advance=advance,
                sent_taps=observation["decision"]["sent_taps"],
            )
            self._append_battle_log_record(
                {
                    "kind": "decision",
                    "state": state,
                    "advance_history": advance,
                    **observation["decision"],
                }
            )
            self.turn_processed = True
            self._seen_post_action = False
            self._rearm_candidate_signature = ()
            self._rearm_candidate_count = 0
            self._rearm_transition_seen = False
            observation["decided"] = True

        # 4. Recovery: the move list is still open, so the move tap was lost to the
        # menu transition. Re-issue just the move/target taps (Fight already done).
        # Never recover into a move list after the turn has already left the menu.
        if state == "MOVE_SELECTION":
            if self.turn_processed and self._seen_post_action:
                observation["recovery"] = {"status": "skipped_post_turn"}
            else:
                observation["recovery"] = self._run_recovery(
                    "move", state, lambda: self._recover_move_selection(frame)
                )
        else:
            self._move_recover_attempts = 0

        # 5. Party screen (red-pill Battle Info layout). Same UI for voluntary
        # Pokemon-menu and mandatory post-faint replacement. Sync party HP first —
        # if we missed the faint log line, the party list still shows 0 HP and we
        # must NOT tap Back (that loops forever on a real force switch).
        if state == "FORCE_SWITCH":
            if self._switch_in_progress:
                # Voluntary switch sequence owns the party screen; do not Back out.
                observation["force_switch"] = {"status": "switch_in_progress"}
            elif stable:
                tap_cursor = len(self._tap_history)
                force_started = time.monotonic()
                observation["force_switch"] = self._handle_party_screen(frame)
                observation["force_switch"].update(
                    {
                        "duration_s": round(time.monotonic() - force_started, 4),
                        "sent_taps": self._taps_since(tap_cursor),
                    }
                )
                self._append_battle_log_record(
                    {
                        "kind": "force_switch",
                        "state": state,
                        "decision_index": self._decision_index,
                        **observation["force_switch"],
                    }
                )
        else:
            self._force_switch_attempts = 0
            self._shadow_force_switch_observed = False
            self._force_switch_rejected_rows.clear()
            self._force_switch_timeout_recorded = False
            self._dual_force_switch = False
            self._dual_force_selected_species.clear()
            self._dual_force_selected_rows.clear()
            self._party_dismiss_attempts = 0

        return observation

    def _handle_party_screen(self, frame: np.ndarray) -> dict[str, Any]:
        """Decide forced replacement vs voluntary party UI using live party HP."""
        slots = self.perception.read_party_slots(frame)
        row_species = self.perception.read_party_species(frame)
        forced = self.tracker.sync_party_screen(slots, row_species)
        living = self.tracker.living_active_count()
        expected = 2 if self.battle_format == "doubles" else 1
        row_hp = [
            (s.get("slot"), s.get("hp_text") or f"{s.get('hp')}/{s.get('max_hp')}")
            for s in slots
        ]
        print(
            f"[PARTY] rows={row_hp} sprites={row_species} "
            f"living_actives={living}/{expected} forced={forced}"
        )
        if forced:
            self._party_dismiss_attempts = 0
            if self.battle_format == "doubles" and self.tracker.living_active_count() == 0:
                self._dual_force_switch = True
            return self._on_force_switch(frame)

        # Still on party after a Back tap ⇒ Back is not available (real force
        # switch we failed to detect). Fall through to replacement.
        if self._party_dismiss_attempts >= 1:
            print("[PARTY] Back did not leave party screen; treating as FORCE_SWITCH")
            self._party_dismiss_attempts = 0
            return self._on_force_switch(frame)

        self._force_switch_attempts = 0
        self._force_switch_rejected_rows.clear()
        self._party_dismiss_attempts += 1
        return self._dismiss_stale_party_screen()

    def _party_summary_open(self, frame: np.ndarray) -> bool:
        """True when the Moves & More summary overlay is covering the party list."""
        crop_fn = getattr(self.perception, "_crop_region", None)
        if not callable(crop_fn) or not getattr(self.perception, "ocr_enabled", False):
            return False
        crop = crop_fn(frame, "summary_overlay_center")
        if crop is None or getattr(crop, "size", 0) == 0:
            return False
        # Bottom strip of the summary panel carries "Hide Summary" / move names.
        h = crop.shape[0]
        strip = crop[int(h * 0.75) :, :]
        reader_fn = getattr(self.perception, "_get_ocr_reader", None)
        if not callable(reader_fn):
            return False
        from src.cv_bridge.ocr_utils import read_text_lines

        text = (read_text_lines(strip, reader_fn(), min_conf=0.25) or "").lower()
        return (
            "hide summary" in text
            or "hide sum" in text
            or ("moves" in text and "more" in text)
        )

    def _party_switch_popup_open(self, frame: np.ndarray, row: int) -> bool:
        """True when the Switch in / Cancel popup is open for ``row``.

        First checks the popup's distinctive two-button geometry/color, then
        falls back to OCR for Switch in + Cancel while tolerating common EasyOCR
        noise (``witch in``, ``@ancel``, ``iitch in``).
        """
        # OCR missed a plainly visible popup in the 2026-08-22 capture. Its two
        # lavender buttons extend farther right than the party rows, which gives
        # us a cheap geometry/color fallback independent of rendered text.
        if self._party_switch_popup_visual_open(frame, row):
            return True
        if not getattr(self.perception, "ocr_enabled", False):
            return False
        reader_fn = getattr(self.perception, "_get_ocr_reader", None)
        if not callable(reader_fn):
            return False
        from src.cv_bridge.ocr_utils import read_text_lines

        # Read the two button interiors separately first. OCR over the old broad
        # party-panel crop missed row 3's perfectly visible popup because HP text,
        # sprites, and the Moves & More panel dominated detection. The button
        # coordinates are calibrated already, so these small crops are both
        # faster and substantially cleaner.
        button_text: dict[str, str] = {}
        for kind in ("switch_in", "cancel"):
            tap = self.executor._force_popup_tap(row, kind, f"switch.{kind}")
            h, w = frame.shape[:2]
            x0, x1 = max(0, tap.x - 220), min(w, tap.x + 220)
            y0, y1 = max(0, tap.y - 48), min(h, tap.y + 48)
            crop = frame[y0:y1, x0:x1]
            if crop.size:
                button_text[kind] = (
                    read_text_lines(crop, reader_fn(), min_conf=0.1) or ""
                ).lower()
        switch_compact = re.sub(r"[^a-z]", "", button_text.get("switch_in", ""))
        cancel_compact = re.sub(r"[^a-z]", "", button_text.get("cancel", ""))
        if any(tok in switch_compact for tok in ("switchin", "witchin", "iitchin")) and (
            "cancel" in cancel_compact or "ancel" in cancel_compact
        ):
            return True

        force = self.executor._shared_battle().get("force_switch") or {}
        slot = force.get(f"slot_{row}")
        if not slot or len(slot) < 2:
            return False
        sx, sy = int(slot[0]), int(slot[1])
        h, w = frame.shape[:2]
        x0 = max(0, sx - 20)
        x1 = min(w, sx + 360)
        # Rows 1-3 open below; rows 4-6 flip above — cover both.
        y0 = max(0, sy - 220)
        y1 = min(h, sy + 230)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return False
        text = (read_text_lines(crop, reader_fn(), min_conf=0.2) or "").lower()
        compact = re.sub(r"[^a-z]", "", text)
        has_switch = any(tok in compact for tok in ("switchin", "switch", "witchin", "iitchin"))
        has_cancel = "cancel" in compact or "ancel" in compact
        return has_switch and has_cancel

    def _party_switch_popup_visual_open(self, frame: np.ndarray, row: int) -> bool:
        """Detect both popup buttons from their bright lavender right edge.

        The party rows end around x=580, while the Switch in / Cancel popup ends
        around x=620. Sampling only that extension avoids confusing a highlighted
        party row or the central Moves & More panel with an open popup.
        """
        if frame is None or getattr(frame, "size", 0) == 0:
            return False
        try:
            switch_tap = self.executor._force_popup_tap(
                row, "switch_in", "switch.switch_in"
            )
            cancel_tap = self.executor._force_popup_tap(row, "cancel", "switch.cancel")
        except (KeyError, TypeError, ValueError):
            return False
        h, w = frame.shape[:2]
        x0 = max(0, switch_tap.x + 187)
        x1 = min(w, switch_tap.x + 217)
        if x1 <= x0:
            return False
        coverages: list[float] = []
        for center_y in (switch_tap.y, cancel_tap.y):
            y0, y1 = max(0, center_y - 40), min(h, center_y + 40)
            crop = frame[y0:y1, x0:x1]
            if crop.size == 0:
                return False
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            lavender = (
                (hsv[:, :, 0] >= 105)
                & (hsv[:, :, 0] <= 155)
                & (hsv[:, :, 1] >= 35)
                & (hsv[:, :, 2] >= 130)
            )
            coverages.append(float(np.mean(lavender)))
        return min(coverages, default=0.0) >= 0.40

    def _party_position_popup_open(self, frame: np.ndarray, row: int) -> bool:
        """True when the dual force-switch Position left/right popup is open."""
        if not getattr(self.perception, "ocr_enabled", False):
            return False
        reader_fn = getattr(self.perception, "_get_ocr_reader", None)
        if not callable(reader_fn):
            return False
        force = self.executor._shared_battle().get("force_switch") or {}
        slot = force.get(f"slot_{row}")
        if not slot or len(slot) < 2:
            return False
        sx, sy = int(slot[0]), int(slot[1])
        h, w = frame.shape[:2]
        x0 = max(0, sx - 20)
        x1 = min(w, sx + 360)
        y0 = max(0, sy - 220)
        y1 = min(h, sy + 230)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return False
        from src.cv_bridge.ocr_utils import read_text_lines

        text = (read_text_lines(crop, reader_fn(), min_conf=0.2) or "").lower()
        compact = re.sub(r"[^a-z]", "", text)
        has_position = "position" in compact or "positio" in compact
        has_side = "left" in compact or "right" in compact
        return has_position and has_side

    def _needs_dual_force_position(self, frame: np.ndarray, row: int) -> bool:
        """First replacement after a simultaneous double-faint uses left/right."""
        del frame, row  # popup appears after the row tap; offsets are in the plan
        if self.battle_format != "doubles" or not self._dual_force_switch:
            return False
        return self._force_switch_attempts == 1

    def _count_fainted_actives(self) -> int:
        tr = self.tracker
        return sum(
            1
            for sl, mon in tr.state.mons.items()
            if sl.startswith(tr.player_side)
            and mon.active
            and (mon.fainted or mon.hp <= 0)
        )

    def _invoke_turn_policy(
        self,
        obs: np.ndarray,
        masks: dict[str, np.ndarray] | None,
    ) -> Any:
        """Invoke the turn policy with the ordered roster when supported.

        Semantic BC candidates need the model's six roster positions to map
        switch actions 1–6 to species.  PPO and test/dummy policies retain the
        historical two-argument interface, so only ``BCPolicy`` receives the
        optional context.
        """
        if self.policy is None:
            return None
        if isinstance(self.policy, BCPolicy):
            roster = list(
                self.tracker.state.team_roster.get(self.tracker.player_side, [])
            )
            return self.policy(obs, masks, roster_species=roster)
        return self.policy(obs, masks)

    def _model_force_switch_choice(
        self,
        alive: list[dict[str, Any]],
        row_species: dict[int, str],
    ) -> tuple[int, str | None, dict[str, Any]] | None:
        """Map a learned canonical replacement to the current party row.

        Party rows can reorder, so the canonical index is resolved through the
        model roster to a species and then through fresh party-screen perception.
        Any uncertain link returns ``None`` so live control retains its existing
        first-eligible safety fallback.
        """
        if self.battle_format != "doubles" or self.policy is None or not alive:
            return None
        try:
            obs, masks = self.tracker.get_model_inputs(advance=False)
            if not masks:
                return None
            action = self._invoke_turn_policy(obs, masks)
        except Exception as exc:
            print(f"[FORCE_SWITCH] model replacement selection failed: {exc!r}")
            return None

        suffix: str | None
        if isinstance(action, tuple):
            ca0, ca1 = int(action[0]), int(action[1])
            switch_a = bool(np.asarray(masks["slot_a"], dtype=bool)[1:7].any())
            switch_b = bool(np.asarray(masks["slot_b"], dtype=bool)[1:7].any())
            if switch_a and not switch_b:
                canonical, suffix = ca0, "a"
            elif switch_b and not switch_a:
                canonical, suffix = ca1, "b"
            elif switch_a and switch_b:
                second = bool(self._dual_force_selected_rows)
                canonical, suffix = (ca1, "b") if second else (ca0, "a")
            else:
                return None
            policy_action: Any = [ca0, ca1]
        else:
            return None

        if not 1 <= canonical <= 6:
            print(
                f"[FORCE_SWITCH] model returned non-switch index {canonical}; "
                "using eligible fallback"
            )
            return None
        roster = list(
            self.tracker.state.team_roster.get(self.tracker.player_side, [])
        )
        if canonical > len(roster):
            return None
        target_species = roster[canonical - 1]
        target_key = roster_species_key(target_species)
        eligible_rows = {int(row["slot"]) for row in alive}

        selected_row: int | None = None
        for row, species in row_species.items():
            if int(row) in eligible_rows and roster_species_key(species) == target_key:
                selected_row = int(row)
                break
        if selected_row is None:
            brought = list(getattr(self.tracker, "brought_ally", []) or []) or roster
            brought_keys = [roster_species_key(species) for species in brought]
            if target_key in brought_keys:
                fallback_row = brought_keys.index(target_key) + 1
                if fallback_row in eligible_rows:
                    selected_row = fallback_row
        if selected_row is None:
            print(
                f"[FORCE_SWITCH] model target {target_key} is not an eligible "
                "visible row; using eligible fallback"
            )
            return None
        return selected_row, suffix, {
            "source": "model",
            "policy_action": policy_action,
            "canonical_switch": canonical,
            "target_species": target_species,
            "target_row": selected_row,
        }

    def _dismiss_party_summary(self) -> dict[str, Any]:
        """Close Moves & More so Switch in / Cancel can appear on the next row tap."""
        turn_flow = self.executor._shared_battle().get("turn_flow") or {}
        xy = turn_flow.get("hide_summary") or turn_flow.get("back")
        if not xy:
            back = self.executor.party_back_tap()
            x, y = back.x, back.y
            label = back.label
        else:
            x, y = int(xy[0]), int(xy[1])
            label = "turn_flow.hide_summary"
        print(f"[PARTY] summary overlay open; tapping {label} -> ({x}, {y})")
        if self.execute_taps:
            self._send_tap(Tap(x, y, label))
            time.sleep(self.tap_delay + self.popup_settle)
        return {"status": "dismissed_summary", "taps": [label], "xy": [x, y]}

    def _dismiss_stale_party_screen(self) -> dict[str, Any]:
        """Back out of a voluntary / leftover party screen (not a forced replacement).

        After a phased voluntary switch the party UI often lingers for a frame or
        two; without this we would mis-fire ``_on_force_switch`` and tap Switch in
        on whatever row is highlighted (commonly row 4's Cancel/Switch-in popup).
        """
        back = self.executor.party_back_tap()
        print(f"[PARTY] voluntary/stale party screen; tapping {back.label} -> ({back.x}, {back.y})")
        if self.execute_taps:
            self._send_tap(back)
            time.sleep(self.tap_delay)
        return {
            "status": "dismissed_voluntary",
            "taps": [back.label],
            "xy": [back.x, back.y],
        }

    def _on_force_switch(self, frame: np.ndarray) -> dict[str, Any]:
        slots = self.perception.read_party_slots(frame)
        # The party screen is the authoritative readout of our whole team's HP;
        # persist faints so the next turn's switch mask excludes downed mons.
        self.tracker.record_party_readout(slots)
        if not self.execute_taps and self._shadow_force_switch_observed:
            return {"status": "shadow_observe_repeat", "slots": slots}
        alive = [
            s
            for s in slots
            if s.get("alive")
            and int(s["slot"]) not in self._force_switch_rejected_rows
        ]
        if not alive:
            if self._force_switch_rejected_rows:
                self._record_force_switch_timeout(slots)
                print(
                    "[FORCE_SWITCH] all living rows were rejected by the game; "
                    "cannot choose a replacement"
                )
                return {
                    "status": "exhausted",
                    "slots": slots,
                    "rejected_rows": sorted(self._force_switch_rejected_rows),
                }
            print("[FORCE_SWITCH] party HP unreadable; cannot choose a replacement")
            return {"status": "no_alive_slots", "slots": slots}
        if self.execute_taps and self._force_switch_attempts >= self._max_force_switch_attempts:
            self._record_force_switch_timeout(slots)
            return {"status": "exhausted", "slots": slots}
        if self.execute_taps:
            self._force_switch_attempts += 1
        # The party screen also lists the still-active partner; never pick a mon
        # that's already on the field. The list REORDERS as mons switch in, so the
        # row order is not the static brought order -- we read each row's sprite to
        # get the true row->species map and exclude rows whose species is currently
        # active. Falls back to brought-order, then HP matching.
        tr = self.tracker
        row_species = self.perception.read_party_species(frame)
        # This includes the visible board plus transitions which Champions still
        # considers unavailable: an unconfirmed commanded incomer and the user of
        # a pivot move awaiting its replacement. Looking only at ``mon.active``
        # lets Parting Shot/U-turn select their own outgoing user and produces the
        # game's "already battling" error until the replacement timer expires.
        active_species = tr.active_species_keys()
        benchable: list[dict[str, Any]] = []
        if row_species:
            benchable = [
                s
                for s in alive
                if int(s["slot"]) in row_species
                and roster_species_key(row_species[int(s["slot"])]) not in active_species
                and roster_species_key(row_species[int(s["slot"])])
                not in self._dual_force_selected_species
            ]
            if benchable:
                print(f"[FORCE_SWITCH] party rows by sprite -> {row_species}")
        if not benchable:
            active_rows = tr.active_party_rows()
            benchable = [
                s
                for s in alive
                if int(s["slot"]) not in active_rows
                and int(s["slot"]) not in self._dual_force_selected_rows
            ]
        if not benchable:
            active_hp = {
                (mon.hp, mon.max_hp)
                for sl, mon in tr.state.mons.items()
                if sl.startswith(tr.player_side)
                and mon.active
                and mon.species
                and not mon.fainted
            }
            benchable = [
                s
                for s in alive
                if (s.get("hp"), s.get("max_hp")) not in active_hp
                and int(s["slot"]) not in self._dual_force_selected_rows
            ]
        if benchable:
            alive = benchable
        else:
            print("[FORCE_SWITCH] could not exclude on-field rows; using first alive")
        learned = self._model_force_switch_choice(alive, row_species)
        selection: dict[str, Any]
        selected_suffix: str | None = None
        if learned is not None:
            choice, selected_suffix, selection = learned
            print(
                f"[FORCE_SWITCH] model selected {selection['target_species']} "
                f"(canonical {selection['canonical_switch']}) -> party row {choice}"
            )
        else:
            choice = int(alive[0]["slot"])
            selection = {"source": "first_eligible_fallback", "target_row": choice}
        position: str | None = None
        if self._needs_dual_force_position(frame, choice):
            position = "left"
            print("[FORCE_SWITCH] dual faint: confirming Position on the left")
        plan = self.executor.plan_force_switch(choice, position=position)  # type: ignore[arg-type]
        print(
            f"[FORCE_SWITCH] fainted; replacing with party slot {choice} "
            f"(alive={[s['slot'] for s in alive]}) "
            f"attempt {self._force_switch_attempts}/{self._max_force_switch_attempts} "
            f"-> {self._format_taps(plan)}"
        )
        popup_confirmed = False
        if self.execute_taps:
            if self.temporal_control:
                try:
                    self._acknowledge_switch_row(choice, target=row_species.get(choice), position=position)
                    popup_confirmed = True
                except ActionAcknowledgementError as exc:
                    self._latch_action_fault(str(exc))
            else:
                popup_confirmed = self._tap_switch_confirm(plan.taps, row=choice)
            if not popup_confirmed:
                # The row did not expose a confirmation popup, so Champions has
                # told us it is not selectable (most commonly the active mon).
                # Exclude it from subsequent model/fallback choices for this
                # replacement instead of deterministically retrying it.
                self._force_switch_rejected_rows.add(choice)
            time.sleep(self.post_action_delay)
        else:
            for t in plan.taps:
                print(f"  [dry-run] tap {t.label} -> ({t.x}, {t.y})")
        if self.execute_taps and position is not None and (popup_confirmed or not self.temporal_control):
            self._dual_force_selected_rows.add(choice)
            selected_species = row_species.get(choice) if row_species else None
            if selected_species:
                self._dual_force_selected_species.add(roster_species_key(selected_species))
        if (
            self.execute_taps
            and popup_confirmed
            and selected_suffix
            and selection.get("target_species")
        ):
            self.tracker.record_committed_switch(
                selected_suffix, str(selection["target_species"])
            )
        # Replacement sent -> reopen the window for entry hazards / abilities and
        # the opponent's ensuing action.
        if self.execute_taps:
            self._open_log_window()
        else:
            self._shadow_force_switch_observed = True
        if (
            self.execute_taps
            and not popup_confirmed
            and self._force_switch_attempts >= self._max_force_switch_attempts
        ):
            self._record_force_switch_timeout(slots)
        return {
            "status": (
                "switched"
                if self.execute_taps and popup_confirmed
                else "confirmation_unverified"
                if self.execute_taps
                else "dry_run"
            ),
            "popup_confirmed": popup_confirmed,
            "slot": choice,
            "selection": selection,
            "attempt": self._force_switch_attempts,
            "alive": [s["slot"] for s in alive],
            "rejected_rows": sorted(self._force_switch_rejected_rows),
            "slots": slots,
            "taps": [t.label for t in plan.taps],
            "tap_plan": [self._tap_record(t) for t in plan.taps],
        }

    def _record_force_switch_timeout(self, slots: list[dict[str, Any]]) -> None:
        """Record one control failure when replacement confirmation is exhausted."""
        if self._force_switch_timeout_recorded:
            return
        self._force_switch_timeout_recorded = True
        self._input_timeout_count += 1
        self._disable_live_lookahead_canary("force_switch_timeout")
        message = "Forced replacement confirmation exhausted before the move timer"
        elapsed = self._seconds_since_last_tap()
        self._record_issue(
            "input_timeout",
            message,
            state="FORCE_SWITCH",
            phase="force_switch",
            decision_index=self._decision_index,
            attempts=self._force_switch_attempts,
            seconds_since_last_tap=elapsed,
            slots=slots,
        )
        self._append_battle_log_record(
            {
                "kind": "control_notice",
                "notice": "force_switch_timeout",
                "text": message,
                "state": "FORCE_SWITCH",
                "phase": "force_switch",
                "decision_index": self._decision_index,
                "attempts": self._force_switch_attempts,
                "seconds_since_last_tap": elapsed,
            }
        )

    def _recover_move_selection(self, frame: np.ndarray | None = None) -> dict[str, Any] | None:
        if not self.execute_taps or not self._pending_move_taps:
            return None
        if self._move_recover_attempts >= self._max_move_recover_attempts:
            return {"status": "exhausted"}
        self._move_recover_attempts += 1
        taps = list(self._pending_move_taps)
        command_slot = self._detect_commanding_slot(frame)
        if self._pending_turn_plan is not None and command_slot is not None:
            taps = self._plan_taps_from_slot(
                self._pending_turn_plan, command_slot, include_opener=False
            )
        elif self._pending_turn_plan is not None and self._has_command_slot_detector():
            print("[RECOVER] move list command slot is ambiguous; not re-tapping")
            return {
                "status": "ambiguous_command_slot",
                "attempt": self._move_recover_attempts,
            }
        print(
            f"[RECOVER] move list still open; re-tapping slot "
            f"{command_slot if command_slot is not None else '?'} remainder "
            f"(attempt {self._move_recover_attempts}/{self._max_move_recover_attempts})"
        )
        self._tap_sequence(taps)
        time.sleep(self.post_action_delay)
        return {
            "status": "retapped",
            "attempt": self._move_recover_attempts,
            "command_slot": command_slot,
        }

    def _recover_target_selection(
        self, frame: np.ndarray | None = None
    ) -> dict[str, Any] | None:
        """Target overlay still open after a move confirm (Protect, spread, etc.)."""
        if not self.execute_taps or not self._pending_move_taps:
            return None
        if self._target_recover_attempts >= self._max_target_recover_attempts:
            return {"status": "target_exhausted"}
        self._target_recover_attempts += 1
        command_slot = self._detect_commanding_slot(frame)
        if self._pending_turn_plan is not None and command_slot is not None:
            taps = self._plan_taps_from_target(self._pending_turn_plan, command_slot)
        elif self._pending_turn_plan is not None and self._has_command_slot_detector():
            print("[RECOVER] target overlay command slot is ambiguous; not re-tapping")
            return {
                "status": "ambiguous_command_slot",
                "attempt": self._target_recover_attempts,
            }
        else:
            target_taps = [
                t
                for t in self._pending_move_taps
                if ".target." in t.label or t.label.startswith("target.")
            ]
            taps = target_taps[-1:]  # legacy/test fallback without slot perception
        if not taps:
            return None
        print(
            f"[RECOVER] target overlay still open for slot "
            f"{command_slot if command_slot is not None else '?'}; re-tapping remainder "
            f"(attempt {self._target_recover_attempts}/{self._max_target_recover_attempts})"
        )
        self._tap_sequence(taps)
        time.sleep(self.post_action_delay)
        return {
            "status": "target_retapped",
            "attempt": self._target_recover_attempts,
            "command_slot": command_slot,
        }

    def _resolve_switch_rows(self, ca0: int, ca1: int | None) -> dict[int, int]:
        """Map each switching slot's action to an on-screen party row (1-based).

        The model's switch index N refers to ``team_roster[N-1]`` (same order the
        legal-action mask uses). The in-battle party screen lists the full brought
        team in team-preview *selection order* at fixed rows (actives/fainted are
        shown but unselectable), so a target's row = its position in that order.
        The model only picks legal (benched, healthy) targets, so the row always
        lands on a selectable mon.
        """
        from src.core.data.roster_profile import roster_species_key
        from src.doubles.battle.canonical_inference import decode_canonical_tuple

        tr = self.tracker
        roster = list(tr.state.team_roster.get(tr.player_side, []))
        brought = list(getattr(tr, "brought_ally", []) or []) or roster
        if not brought:
            return {}
        brought_keys = [roster_species_key(s) for s in brought]

        def row_for(ca: int | None) -> int | None:
            if ca is None:
                return None
            decoded = decode_canonical_tuple(ca)
            if decoded.get("kind") != "switch":
                return None
            idx = int(decoded["bench_slot"])
            if not (1 <= idx <= len(roster)):
                return None
            tkey = roster_species_key(roster[idx - 1])
            return brought_keys.index(tkey) + 1 if tkey in brought_keys else None

        rows: dict[int, int] = {}
        r0 = row_for(ca0)
        if r0 is not None:
            rows[0] = r0
        r1 = row_for(ca1)
        if r1 is not None:
            rows[1] = r1
        return rows

    def _command_menu_ready(self, frame: np.ndarray) -> bool:
        """True when the command menu is real (ally HP HUD present), not a flicker.

        Mid-animation frames are sometimes labeled TURN_DECISION (fight-button
        template noise) while ally HP bars are gone. Acting there re-issues
        switches after the move timer has already ended.
        """
        try:
            data = self.perception.extract_battle_data(frame)
        except Exception:
            return False
        ally_keys = ("player_slot_a", "player_slot_b")
        if self.battle_format == "singles":
            ally_keys = ("player_slot_a",)
        present = 0
        for key in ally_keys:
            slot = data.get(key) or {}
            if not isinstance(slot, dict):
                continue
            if slot.get("hp_bar_present") or slot.get("hp_text"):
                present += 1
        return present >= 1

    @staticmethod
    def _active_signature_from_battle_data(data: Any) -> tuple[str, ...]:
        if not isinstance(data, dict):
            return ()
        values: list[str] = []
        for key in ("player_slot_a", "player_slot_b", "opp_slot_a", "opp_slot_b"):
            row = data.get(key)
            if not isinstance(row, dict):
                values.append("")
                continue
            if row.get("hp_bar_present") is False:
                values.append("")
                continue
            species = row.get("species_id") or row.get("name") or ""
            values.append(roster_species_key(str(species)) if str(species).strip() else "")
        return tuple(values)

    def _maybe_rearm_from_active_board(self, frame: np.ndarray) -> None:
        """Re-arm only after a corroborated replacement was missed by log OCR.

        A changed identity can be a transient sprite/OCR error.  Require both a
        post-action transition and two consecutive command-board observations of
        the same changed signature before treating it as a fresh decision.
        """
        if not self.turn_processed or self._seen_post_action:
            return
        reader = getattr(self.perception, "extract_battle_data", None)
        if not callable(reader):
            return
        try:
            data = reader(frame)
            if self.temporal_control:
                data = self._board_reconciler.normalize_established_hud(self.tracker, data)
            signature = self._active_signature_from_battle_data(data)
        except Exception:
            return
        if self.temporal_control and signature != self._last_decision_observed_actives:
            # Repeated weak guesses are not corroboration. The rearming path
            # must use the same established identities as decision reconciliation.
            valid = True
            for index, key in enumerate(("player_slot_a", "player_slot_b", "opp_slot_a", "opp_slot_b")):
                row = data.get(key) or {}
                if index >= len(self._last_decision_observed_actives) or signature[index] == self._last_decision_observed_actives[index]:
                    continue
                if not signature[index] or row.get("hp_bar_present") is not True:
                    valid = False
                    break
                known = self.tracker.known_team_species if index < 2 else self.tracker.enemy_species
                hp = row.get("hp") if row.get("hp") is not None else row.get("hp_percent")
                if (signature[index] not in {roster_species_key(s) for s in known}
                        or float(row.get("species_confidence") or 0) < 0.9
                        or float(row.get("hp_confidence") or 0) < 0.8
                        or (row.get("species_margin") is not None and float(row["species_margin"]) < 0.15)
                        or hp is None or float(hp) <= 0
                        or not self._board_reconciler._valid_hp(row)):
                    valid = False
                    break
            for pair in (signature[:2], signature[2:]):
                if pair[0] and pair[0] == pair[1]:
                    valid = False
            if not valid:
                self._rearm_candidate_signature = ()
                self._rearm_candidate_count = 0
                return
        if not signature or not self._last_decision_observed_actives:
            self._rearm_candidate_signature = ()
            self._rearm_candidate_count = 0
            return
        if signature == self._last_decision_observed_actives:
            self._rearm_candidate_signature = ()
            self._rearm_candidate_count = 0
            return
        if not self._rearm_transition_seen:
            self._rearm_candidate_signature = ()
            self._rearm_candidate_count = 0
            return
        if signature == self._rearm_candidate_signature:
            self._rearm_candidate_count += 1
        else:
            self._rearm_candidate_signature = signature
            self._rearm_candidate_count = 1
        if self._rearm_candidate_count >= 2:
            self._seen_post_action = True
            self._append_battle_log_record(
                {
                    "kind": "decision_rearmed",
                    "reason": "corroborated_active_identity_change",
                    "previous": list(self._last_decision_observed_actives),
                    "current": list(signature),
                    "decision_index": self._decision_index,
                    "corroboration": {
                        "transition_seen": True,
                        "stable_command_frames": self._rearm_candidate_count,
                    },
                }
            )
            self._rearm_candidate_signature = ()
            self._rearm_candidate_count = 0
            self._rearm_transition_seen = False

    def _any_active_taunted(self) -> bool:
        side = self.tracker.player_side
        for suffix in ("a", "b"):
            mon = self.tracker.state.mons.get(f"{side}{suffix}")
            if mon is not None and mon.active and "taunt" in mon.volatiles:
                return True
        return False

    def _try_read_log_for_taunt(
        self, frame: np.ndarray, observation: dict[str, Any]
    ) -> None:
        """One-shot battle-log OCR while taunt is pending or active on our side."""
        if not getattr(self.perception, "ocr_enabled", False):
            return
        try:
            log_text = self.perception.read_battle_log(frame)
        except Exception:
            return
        if (
            not log_text
            or not self._is_plausible_log_text(log_text)
            or log_text in self._seen_log_texts
        ):
            return
        self._seen_log_texts.add(log_text)
        species_hints, move_hints = self._log_ocr_hints()
        refined = battle_log_parser.refine_ocr_log_text(
            log_text, species_hints=species_hints, move_hints=move_hints
        )
        event = battle_log_parser.parse_string(
            log_text, species_hints=species_hints, move_hints=move_hints
        )
        applied = False
        if event:
            applied = self.tracker.apply_log_event(event)
            event["_applied"] = applied
            self._refresh_enemy_recognition_after_sendout(event, applied=applied)
            self._record_manual_decision_event(event)
            if (
                applied
                and self._shadow_observation
                and not self.execute_taps
                and self.turn_processed
                and event.get("type") in {"move", "switch_out", "sent_out", "faint"}
            ):
                # Manual UI navigation crosses MOVE_SELECTION/LOADING while the
                # human is still filling the same doubles command. A real battle
                # event proves the submitted turn has started resolving.
                self._seen_post_action = True
            observation["log_text"] = log_text
            observation["event"] = event
            status = "applied" if applied else "unresolved"
            display = refined if refined != log_text else log_text
            print(f"[LOG] ({status}) {self._format_event(event)}  <- {display!r}")
        self._append_battle_log_record(
            {
                "kind": "log",
                "text": log_text,
                "refined_text": refined if refined != log_text else None,
                "event": event,
                "applied": applied,
                "state": observation.get("state"),
            }
        )

    def _recover_turn_decision(self, frame: np.ndarray) -> dict[str, Any] | None:
        """Still on the command menu after acting -> re-issue taps, then re-decide.

        Without this a single dropped tap (e.g. a switch that didn't register)
        leaves the loop parked on ``TURN_DECISION`` until the move timer runs out.
        Never retries once the real command menu is gone (post-action animations).
        """
        if not self.execute_taps:
            return None
        if not self._command_menu_ready(frame):
            print("[RECOVER] command menu no longer ready; not re-tapping")
            self._pending_turn_plan = None
            self._pending_move_taps = []
            self._seen_post_action = True
            return {"status": "menu_gone"}
        if self._turn_recover_attempts >= self._max_turn_recover_attempts:
            if self._has_command_slot_detector():
                # A production doubles menu can be waiting for slot B after slot A
                # was committed. Re-deciding would submit a fresh slot-A plan into
                # that slot-B UI and mutate the action. Let Champions' own timer
                # fallback resolve the turn after bounded, slot-aware retries.
                print(
                    "[RECOVER] slot-aware retry limit reached; waiting for "
                    "Champions automatic fallback"
                )
                return None
            # Re-tapping the same plan isn't working; force a fresh decision.
            self.turn_processed = False
            self._turn_recover_attempts = 0
            self._pending_turn_plan = None
            print("[RECOVER] turn action didn't land; re-deciding next frame")
            return {"status": "redecide"}
        self._turn_recover_attempts += 1
        plan = self._pending_turn_plan
        if plan is None or not plan.taps:
            # Nothing to re-tap (e.g. pass/pass); re-arm to recompute the turn.
            self.turn_processed = False
            print(
                "[RECOVER] command menu still up, no taps to retry "
                f"(attempt {self._turn_recover_attempts}/{self._max_turn_recover_attempts}); re-deciding"
            )
            return {"status": "redecide", "attempt": self._turn_recover_attempts}
        # Never re-issue a switch plan once we've already left for animations —
        # caller should have cleared pending, but guard here too.
        if self._seen_post_action:
            print("[RECOVER] post-action already seen; not re-tapping")
            self._pending_turn_plan = None
            return {"status": "skipped_post_turn"}
        command_slot = self._detect_commanding_slot(frame)
        if command_slot is None and self._has_command_slot_detector():
            print("[RECOVER] command menu slot is ambiguous; not re-tapping")
            return {
                "status": "ambiguous_command_slot",
                "attempt": self._turn_recover_attempts,
            }
        if command_slot is None:
            # Compatibility for lightweight test/dry perception implementations.
            command_slot = 0
        taps = self._plan_taps_from_slot(plan, command_slot, include_opener=True)
        if not taps:
            print(f"[RECOVER] no pending taps for command slot {command_slot}; not re-tapping")
            return {
                "status": "no_slot_plan",
                "attempt": self._turn_recover_attempts,
                "command_slot": command_slot,
            }
        print(
            f"[RECOVER] command menu still up for slot {command_slot}; "
            "re-issuing only the uncommitted remainder "
            f"(attempt {self._turn_recover_attempts}/{self._max_turn_recover_attempts})"
        )
        self._tap_sequence(taps)
        time.sleep(self.post_action_delay)
        return {
            "status": "retapped",
            "attempt": self._turn_recover_attempts,
            "command_slot": command_slot,
        }

    def _has_command_slot_detector(self) -> bool:
        return callable(getattr(self.perception, "detect_commanding_slot", None))

    def _detect_commanding_slot(self, frame: np.ndarray | None) -> int | None:
        if self.battle_format == "singles":
            return 0
        detector = getattr(self.perception, "detect_commanding_slot", None)
        if frame is None or not callable(detector):
            return None
        try:
            slot = detector(frame)
        except Exception:
            return None
        return int(slot) if slot in (0, 1) else None

    @staticmethod
    def _plan_taps_from_slot(
        plan: Any, command_slot: int, *, include_opener: bool
    ) -> list[Any]:
        """Return only the uncommitted part of a doubles joint tap plan."""
        taps = list(getattr(plan, "taps", []) or [])
        prefix = f"slot{command_slot}.main."
        start = next(
            (i for i, tap in enumerate(taps) if str(getattr(tap, "label", "")).startswith(prefix)),
            None,
        )
        if start is None:
            return []
        if not include_opener:
            start += 1
        return taps[start:]

    @staticmethod
    def _plan_taps_from_target(plan: Any, command_slot: int) -> list[Any]:
        """Resume a joint plan at the current slot's target confirmation."""
        taps = list(getattr(plan, "taps", []) or [])
        prefix = f"slot{command_slot}.main."
        slot_start = next(
            (i for i, tap in enumerate(taps) if str(getattr(tap, "label", "")).startswith(prefix)),
            None,
        )
        if slot_start is None:
            return []
        next_prefix = f"slot{command_slot + 1}.main."
        slot_end = next(
            (
                i
                for i, tap in enumerate(taps[slot_start + 1 :], start=slot_start + 1)
                if str(getattr(tap, "label", "")).startswith(next_prefix)
            ),
            len(taps),
        )
        target = next(
            (
                i
                for i in range(slot_start, slot_end)
                if ".target." in str(getattr(taps[i], "label", ""))
                or str(getattr(taps[i], "label", "")).startswith("target.")
            ),
            None,
        )
        return taps[target:] if target is not None else []

    def _track_no_tap_redecision(
        self,
        *,
        advance: bool,
        sent_taps: list[dict[str, Any]],
    ) -> None:
        """Infer a missed input when a live same-turn loop produces no taps.

        The server's timeout subtitle is not guaranteed to land in an OCR frame.
        This catches the independent signature from the 2026-08-26 Milotic-row
        incident without affecting dry-run/shadow sessions.
        """
        if not self.execute_taps:
            return
        if advance:
            self._no_tap_redecision_streak = 0
            self._no_tap_timeout_recorded = False
            return
        if sent_taps:
            self._no_tap_redecision_streak = 0
            return
        self._no_tap_redecision_streak += 1
        if (
            self._no_tap_redecision_streak < self._max_turn_recover_attempts
            or self._no_tap_timeout_recorded
        ):
            return
        self._no_tap_timeout_recorded = True
        self._input_timeout_count += 1
        self._disable_live_lookahead_canary("input_timeout_inferred")
        message = (
            "Inferred input timeout from consecutive same-turn decisions with "
            "no sent taps"
        )
        record = {
            "kind": "control_notice",
            "notice": "input_timeout_inferred",
            "message": message,
            "decision_index": self._decision_index,
            "streak": self._no_tap_redecision_streak,
        }
        self._record_issue(
            "input_timeout",
            message,
            source="same_turn_no_tap",
            decision_index=self._decision_index,
            streak=self._no_tap_redecision_streak,
        )
        self._append_battle_log_record(record)
        print(f"[CONTROL] {message} (streak={self._no_tap_redecision_streak})")

    def _on_decision(self, obs: np.ndarray, masks: dict[str, np.ndarray] | None) -> dict[str, Any]:
        self._pending_turn_plan = None
        if self.policy is None:
            print(f"[DECISION] obs={obs.shape} masks={'yes' if masks else 'none'} (shadow: no policy)")
            # You are playing; arm OCR for the animations that follow your inputs.
            self._open_log_window()
            return {"skipped": "no_policy"}

        policy_started = time.monotonic()
        try:
            action = self._invoke_turn_policy(obs, masks)
        except PolicyDecisionError as exc:
            policy_duration_s = round(time.monotonic() - policy_started, 4)
            message = f"Policy decision blocked: {exc}"
            self._record_issue(
                "policy_fail_closed",
                message,
                **exc.as_record(),
                root_mask_fault=self.tracker.last_mask_fault,
                decision_index=self._decision_index,
                masks_available=masks is not None,
            )
            self._append_battle_log_record(
                {
                    "kind": "control_notice",
                    "notice": "policy_fail_closed",
                    "message": message,
                    "fault_code": exc.code,
                    "decision_index": self._decision_index,
                }
            )
            print(f"[DECISION] {message}; no taps will be sent")
            self._open_log_window()
            return {
                "skipped": "policy_fail_closed",
                "fault_code": exc.code,
                "policy_duration_s": policy_duration_s,
            }
        policy_duration_s = round(time.monotonic() - policy_started, 4)
        if action is None:
            print("[DECISION] policy returned no action; skipping turn")
            self._open_log_window()
            return {"skipped": "no_action", "policy_duration_s": policy_duration_s}
        policy_fault = getattr(self.policy, "last_fault", None)
        if isinstance(policy_fault, dict):
            self._record_issue(
                "policy_legal_fallback",
                "Model inference failed; submitted deterministic legal fallback",
                decision_index=self._decision_index,
                **policy_fault,
            )
        lookahead_trace: dict[str, Any] | None = None
        lookahead = self.shadow_lookahead or self.live_lookahead_canary
        if lookahead is not None and isinstance(action, tuple):
            baseline = (int(action[0]), int(action[1]))
            try:
                perception_belief = self.tracker.perception_belief_summary()
                if isinstance(perception_belief, dict):
                    perception_belief = {
                        **perception_belief,
                        # The CV tracker does not expose a protocol battle tag;
                        # its state object is replaced on every reset, so this
                        # identity is a stable per-battle budget key.
                        "battle_tag": f"cv:{id(self.tracker.state)}",
                    }
                action, lookahead_trace = lookahead.rerank(
                    baseline,
                    self.policy,  # type: ignore[arg-type]
                    obs,
                    masks,
                    self.tracker.to_battle_log_state(),
                    player_side=self.tracker.player_side,
                    force_switch=self.tracker.needs_force_switch(),
                    perception_belief=perception_belief,
                )
            except Exception as exc:
                action = baseline
                self._disable_live_lookahead_canary("adapter_error")
                lookahead_trace = {
                    "baseline": list(baseline),
                    "selected": list(baseline),
                    "activated": False,
                    "reason": "adapter_error",
                    "error": repr(exc),
                }
            lookahead_trace["changed"] = baseline != tuple(action)
            lookahead_trace["baseline_readable"] = self._describe_decision(
                baseline[0], baseline[1]
            )
            lookahead_trace["selected_readable"] = self._describe_decision(
                int(action[0]), int(action[1])
            )
            # Marginal shadow traces retain every scored canonical candidate;
            # resolve those IDs through the same tracker roster/move view used
            # for the committed decision so review logs are human-readable.
            for candidate_row in lookahead_trace.get("candidates", []) or []:
                if not isinstance(candidate_row, dict):
                    continue
                if "action0" in candidate_row and "action1" in candidate_row:
                    try:
                        candidate_row["readable"] = self._describe_decision(
                            int(candidate_row["action0"]),
                            int(candidate_row["action1"]),
                        )
                    except (TypeError, ValueError):
                        candidate_row["readable"] = "unresolved"
            prefix = (
                "MARGINAL_SHADOW"
                if getattr(lookahead, "adapter_id", "") == "marginal_selector_shadow_v1"
                else
                "LIVE_LOOKAHEAD"
                if self.live_lookahead_canary is not None
                else "LOOKAHEAD"
            )
            print(
                f"[{prefix}] "
                f"baseline={tuple(lookahead_trace['baseline'])} "
                f"selected={tuple(lookahead_trace['selected'])} "
                f"reason={lookahead_trace['reason']} "
                f"elapsed_ms={float(lookahead_trace.get('elapsed_ms') or 0.0):.1f}"
            )

        if isinstance(action, tuple):
            ca0, ca1 = action
        else:
            ca0, ca1 = action, None

        if self.temporal_control and self.execute_taps:
            if self._control_frame_expired():
                return {"ca0": ca0, "ca1": ca1, "executed": False,
                        "skipped": "frame_expired_during_policy", "policy_duration_s": policy_duration_s}
            cursor = len(self._tap_history)
            try:
                self._execute_acknowledged_turn(ca0, ca1)
                result = {"status": "acknowledged", "acknowledged": True}
            except ActionAcknowledgementError as exc:
                self._latch_action_fault(str(exc))
                result = {"status": "unacknowledged", "acknowledged": False, "reason": str(exc)}
            self._pending_turn_plan = None
            self._pending_move_taps = []
            self._open_log_window()
            return {"ca0": ca0, "ca1": ca1, "executed": bool(self._taps_since(cursor)),
                    "policy_duration_s": policy_duration_s, **result}

        switch_rows = None
        if self.battle_format == "doubles" and isinstance(action, tuple):
            if not self.temporal_control and (self.shadow_lookahead is None or self.execute_taps):
                self._record_committed_moves(ca0, ca1)
            # A switch needs the live party screen: the in-battle party list reorders
            # as mons faint / switch in, so the static brought-order row is wrong.
            # Execute the turn slot-by-slot, re-perceiving the party rows for each
            # switch instead of pre-baking row taps. (Dry-run keeps the old plan
            # path so the intended taps still log.)
            if self.execute_taps and (self._is_switch_action(ca0) or self._is_switch_action(ca1)):
                board = self._board_summary()
                readable = self._describe_decision(ca0, ca1)
                print(f"[BOARD] {board}")
                print(f"[DECISION] {readable}")
                print(f"[DECISION] raw idx -> Slot A: {ca0}, Slot B: {ca1} (phased: switch present)")
                taps = self._run_turn_phased(ca0, ca1)
                self._pending_turn_plan = None
                self._pending_move_taps = []
                self._move_recover_attempts = 0
                self._turn_recover_attempts = 0
                self._open_log_window()
                return {
                    "ca0": ca0,
                    "ca1": ca1,
                    "readable": readable,
                    "board": board,
                    "taps": taps,
                    "executed": True,
                    "phased": True,
                    "policy_duration_s": policy_duration_s,
                    "shadow_lookahead": (
                        lookahead_trace if self.shadow_lookahead is not None else None
                    ),
                    "live_lookahead_canary": (
                        lookahead_trace
                        if self.live_lookahead_canary is not None
                        else None
                    ),
                }
            switch_rows = self._resolve_switch_rows(ca0, ca1)
            plan = self.executor.plan_turn(
                action,
                switch_rows=switch_rows,
                move_names_slot0=self._active_move_order("a"),
                move_names_slot1=self._active_move_order("b"),
                default_foe_target=self._preferred_default_foe_target(),
            )
        else:
            plan = self.executor.plan_turn(action, move_names=self._active_move_order("a"))
        tap_plan = self._format_taps(plan)
        board = self._board_summary()
        readable = self._describe_decision(ca0, ca1)
        print(f"[BOARD] {board}")
        print(f"[DECISION] {readable}")
        if switch_rows:
            print(f"[DECISION] switch rows (slot->party_row): {switch_rows}")
        print(f"[DECISION] raw idx -> Slot A: {ca0}, Slot B: {ca1} -> {tap_plan}")
        # Remember the move/target taps (everything after opening the Fight menu)
        # so we can re-issue them if the move list is still open next frame.
        self._pending_move_taps = [t for t in plan.taps if not self._is_submenu_opener(t.label)]
        self._move_recover_attempts = 0
        self._target_recover_attempts = 0
        # Remember the full plan so we can re-issue it if we're still parked on
        # the command menu next frame (the action never registered).
        self._pending_turn_plan = plan
        self._turn_recover_attempts = 0
        self._run_plan(plan)
        # Move submitted -> open the post-action window so we OCR the resulting
        # log/popups (damage, faints, abilities) during the animations that follow.
        self._open_log_window()
        return {
            "ca0": ca0,
            "ca1": ca1,
            "readable": readable,
            "board": board,
            "taps": [t.label for t in plan.taps],
            "tap_plan": [self._tap_record(t) for t in plan.taps],
            "executed": self.execute_taps,
            "policy_duration_s": policy_duration_s,
            "shadow_lookahead": (
                lookahead_trace if self.shadow_lookahead is not None else None
            ),
            "live_lookahead_canary": (
                lookahead_trace if self.live_lookahead_canary is not None else None
            ),
        }

    def _record_committed_moves(self, ca0: int, ca1: int | None) -> None:
        """Latch each active's committed move so next turn's input/masks reflect it
        (last move, Protect streak, and Choice lock)."""
        from src.core.data.move_utils import canonical_move_list
        from src.doubles.battle.canonical_inference import decode_canonical_tuple

        for suffix, ca in (("a", ca0), ("b", ca1)):
            if ca is None:
                continue
            try:
                decoded = decode_canonical_tuple(ca)
            except Exception:
                continue
            if decoded.get("kind") != "move":
                continue
            order = self._active_move_order(suffix)
            canon = canonical_move_list(list(order)) if order else []
            slot = int(decoded["move_slot"])
            if 1 <= slot <= len(canon):
                self.tracker.record_committed_move(suffix, canon[slot - 1])

    @staticmethod
    def _is_switch_action(ca: int | None) -> bool:
        from src.doubles.battle.canonical_inference import decode_canonical_tuple

        if ca is None:
            return False
        try:
            return decode_canonical_tuple(ca).get("kind") == "switch"
        except Exception:
            return False

    def _preferred_default_foe_target(self) -> str:
        """An occupied opponent overlay cell for spread/default-target moves."""
        side = self.tracker.opponent_side
        for suffix, key in (("a", "opp_slot_a"), ("b", "opp_slot_b")):
            mon = self.tracker.state.mons.get(f"{side}{suffix}")
            if mon is not None and mon.active and not mon.fainted and mon.hp > 0:
                return key
        return "opp_slot_a"

    def _run_turn_phased(self, ca0: int, ca1: int | None) -> list[str]:
        """Execute a doubles turn slot-by-slot, re-perceiving the party screen for
        each switch so we tap the target's *current* row (handles reordering)."""
        labels: list[str] = []
        labels += self._execute_slot_phased(ca0, slot=0, suffix="a")
        if ca1 is not None:
            time.sleep(self.submenu_settle)
            labels += self._execute_slot_phased(ca1, slot=1, suffix="b")
        time.sleep(self.post_action_delay)
        return labels

    def _control_frame_expired(self) -> bool:
        deadline = getattr(self, "_frame_deadline_s", None)
        return deadline is not None and time.monotonic() > deadline

    def _read_control_screen(self) -> ScreenEvidence | None:
        packet_reader = getattr(self.bridge, "get_packet", None)
        if callable(packet_reader):
            packet = packet_reader()
            if packet is None:
                return None
            frame, frame_id, captured_at = packet.image, packet.frame_id, packet.capture_started_s
        else:
            # Legacy/test bridge: each call must still represent a fresh capture.
            captured_at = time.monotonic()
            frame = self.bridge.get_screen()
            if frame is None:
                return None
            self._control_read_index += 1
            frame_id = self._control_read_index
        state = self.perception.get_current_state(frame)
        if time.monotonic() - captured_at > self.max_frame_age:
            return None
        return ScreenEvidence(frame_id, captured_at, state,
                              self._detect_commanding_slot(frame), frame)

    def _latch_action_fault(self, reason: str) -> None:
        self._action_fault = {"reason": reason, "decision_index": self._decision_index}
        self._record_issue("action_unacknowledged", reason, decision_index=self._decision_index)
        self._append_battle_log_record({"kind": "action_unacknowledged", **self._action_fault})

    @staticmethod
    def _command_advanced(evidence: ScreenEvidence, slot: int) -> bool:
        return evidence.state in {"COMMUNICATING", "ANIMATION", "RESULTS"} or (
            slot == 0 and evidence.state == "TURN_DECISION" and evidence.command_slot == 1
        )

    def _execute_acknowledged_turn(self, ca0: int, ca1: int | None) -> None:
        from src.doubles.battle.canonical_inference import decode_canonical_tuple

        for slot, ca in enumerate((ca0, ca1)):
            if ca is None:
                continue
            decoded = decode_canonical_tuple(ca)
            if decoded["kind"] == "pass":
                continue
            suffix = "a" if slot == 0 else "b"
            if decoded["kind"] == "switch":
                roster = list(self.tracker.state.team_roster.get(self.tracker.player_side, []))
                index = int(decoded["bench_slot"]) - 1
                target = roster[index] if 0 <= index < len(roster) else None
                if not target or roster_species_key(target) in self.tracker.active_species_keys():
                    raise ActionAcknowledgementError("switch target is missing or already active")
                self._ack_actions.perform(
                    f"slot{slot}.open_party", [self.executor.switch_open_tap()],
                    before=lambda e: e.state == "TURN_DECISION" and e.command_slot == slot,
                    after=lambda e: e.state == "FORCE_SWITCH", retry_opener=True,
                )
                party = self._read_control_screen()
                if party is None:
                    raise ActionAcknowledgementError("party screen unavailable")
                species = self.perception.read_party_species(party.frame)
                alive = {int(r["slot"]) for r in self.perception.read_party_slots(party.frame) if r.get("alive")}
                rows = [r for r, s in species.items() if roster_species_key(s) == roster_species_key(target) and r in alive]
                if len(rows) != 1:
                    raise ActionAcknowledgementError("switch row not uniquely corroborated")
                self._acknowledge_switch_row(rows[0], slot=slot, target=target)
                self.tracker.record_committed_switch(suffix, target)
                continue
            seq = self.executor._plan_doubles_slot(
                ca, slot=slot, move_names=self._active_move_order(suffix),
                switch_row=None, default_foe_target=self._preferred_default_foe_target(),
            )
            opener = [t for t in seq.taps if ".main.fight" in t.label or ".gimmick." in t.label]
            moves = [t for t in seq.taps if ".move." in t.label]
            targets = [t for t in seq.taps if t.label.startswith("target.")]
            self._ack_actions.perform(
                f"slot{slot}.open_moves", opener,
                before=lambda e: e.state == "TURN_DECISION" and e.command_slot == slot,
                after=lambda e: e.state == "MOVE_SELECTION" and e.command_slot == slot,
                # A gimmick toggle is not idempotent and must never be retried.
                retry_opener=not any(".gimmick." in t.label for t in opener),
            )
            after_move = self._ack_actions.perform(
                f"slot{slot}.choose_move", moves,
                before=lambda e: e.state == "MOVE_SELECTION" and e.command_slot == slot,
                after=lambda e: e.state == "TARGET_SELECTION" or self._command_advanced(e, slot),
            )
            if after_move.state == "TARGET_SELECTION":
                self._ack_actions.perform(
                    f"slot{slot}.choose_target", targets,
                    before=lambda e: e.state == "TARGET_SELECTION",
                    after=lambda e: self._command_advanced(e, slot),
                )
            self._record_committed_moves(ca if slot == 0 else 0, ca if slot == 1 else None)

    def _acknowledge_switch_row(self, row: int, *, slot: int | None = None,
                                target: str | None = None, position: str | None = None) -> None:
        taps = self.executor.plan_force_switch(row, position=position).taps
        def popup(e: ScreenEvidence) -> bool:
            return (self._party_position_popup_open(e.frame, row) if position is not None
                    else self._party_switch_popup_open(e.frame, row))
        self._ack_actions.perform(
            "replacement.choose_row", taps[:-1],
            before=lambda e: e.state == "FORCE_SWITCH" and not popup(e),
            after=popup,
        )
        def accepted(e: ScreenEvidence) -> bool:
            if e.state in {"COMMUNICATING", "ANIMATION", "RESULTS"}:
                return True
            if e.state == "TURN_DECISION" and (slot is None or self._command_advanced(e, slot)):
                return True
            # A dual replacement may stay on the party screen. Only an actual
            # identified positive HUD for the incomer can acknowledge that case.
            if e.state == "FORCE_SWITCH" and target and not popup(e):
                board = self.perception.extract_battle_data(e.frame)
                return any(roster_species_key(str(r.get("species_id") or "")) == roster_species_key(target)
                           and r.get("hp_bar_present") is True and float(r.get("hp") or 0) > 0
                           and float(r.get("species_confidence") or 0) >= 0.90
                           for k, r in board.items() if k.startswith("player_slot_") and isinstance(r, dict))
            return False
        self._ack_actions.perform("replacement.confirm", [taps[-1]], before=popup, after=accepted)

    def _execute_slot_phased(self, ca: int, *, slot: int, suffix: str) -> list[str]:
        from src.doubles.battle.canonical_inference import decode_canonical_tuple

        try:
            decoded = decode_canonical_tuple(ca)
        except Exception:
            return []
        kind = decoded.get("kind")
        if kind == "pass":
            return []
        if kind == "switch":
            return self._execute_switch_phase(
                int(decoded["bench_slot"]), slot, suffix=suffix
            )
        # Move: per-slot plan (fight -> move -> target), no pre-baked switch row.
        seq = self.executor._plan_doubles_slot(
            ca,
            slot=slot,
            move_names=self._active_move_order(suffix),
            switch_row=None,
            default_foe_target=self._preferred_default_foe_target(),
        )
        self._tap_sequence(seq.taps)
        return [t.label for t in seq.taps]

    def _execute_switch_phase(
        self, bench_slot: int, slot: int, *, suffix: str | None = None
    ) -> list[str]:
        """Open the party screen, read its (reordered) rows live, then tap the
        target's current row -> popup -> confirm.

        ``bench_slot`` is the model's switch index (1-based into ``team_roster``,
        the same order the legal-action mask uses). We resolve it to a species and
        then to whatever on-screen row that species currently occupies.
        """
        from src.core.data.roster_profile import roster_species_key

        tr = self.tracker
        roster = list(tr.state.team_roster.get(tr.player_side, []))
        target_species = roster[bench_slot - 1] if 1 <= bench_slot <= len(roster) else None
        target_key = roster_species_key(target_species) if target_species else None
        brought = list(getattr(tr, "brought_ally", []) or [])
        brought_keys = {roster_species_key(s) for s in brought}

        # Preview selection is authoritative. Even if a noisy active-icon read ever
        # leaks an unbrought member of the configured six into a model mask, never
        # open the party screen or tap its greyed-out row.
        if target_key and brought_keys and target_key not in brought_keys:
            print(
                f"  [switch] target {target_key} was not brought; skipping illegal "
                f"switch for slot {slot}"
            )
            return []

        # Veto switching to a mon already on the field. The legal mask normally
        # excludes actives, but a flipped/stale active-species read can leak one in;
        # tapping an on-field mon's row does nothing and stalls the sequence.
        if target_key and target_key in tr.active_species_keys():
            print(
                f"  [switch] target {target_key} is already on the field; skipping "
                f"illegal switch for slot {slot}"
            )
            return []

        self._switch_in_progress = True
        try:
            open_tap = self.executor.switch_open_tap()
            print(f"  tap {open_tap.label} -> ({open_tap.x}, {open_tap.y})  [open party for slot {slot}]")
            self._send_tap(open_tap)
            # The party screen slides in slower than a normal submenu; wait it out so
            # the capture doesn't read the previous/animating screen.
            time.sleep(self.tap_delay + self.submenu_settle + self.party_settle)

            frame = self.bridge.get_screen()
            row: int | None = None
            row_species: dict[int, str] = {}
            selectable_rows: set[int] = set()
            party_slots_read = False
            target_seen_on_party = False
            if frame is not None and target_key:
                row_species = self.perception.read_party_species(frame)
                party_slots = self.perception.read_party_slots(frame)
                party_slots_read = bool(party_slots)
                selectable_rows = {
                    int(item["slot"])
                    for item in party_slots
                    if item.get("slot") is not None and item.get("alive")
                }
                for r, sp in row_species.items():
                    if roster_species_key(sp) != target_key:
                        continue
                    target_seen_on_party = True
                    if not party_slots_read or int(r) in selectable_rows:
                        row = int(r)
                    break
            if row is None and target_key and not target_seen_on_party:
                # Sprite read failed -> fall back to brought (preview-selection) order.
                brought_order = brought or roster
                brought_order_keys = [roster_species_key(s) for s in brought_order]
                if target_key in brought_order_keys:
                    fallback_row = brought_order_keys.index(target_key) + 1
                    # When HP rows were readable, they are authoritative: do not
                    # fall back onto a fainted or greyed-out row.
                    if not party_slots_read or fallback_row in selectable_rows:
                        row = fallback_row
                        print(
                            f"  [switch] sprite row not found; brought-order row "
                            f"{row} for {target_key}"
                        )
            if row is None:
                print(f"  [switch] could not resolve a row for bench_slot {bench_slot}; aborting slot {slot}")
                return [open_tap.label]
            print(f"  [switch] party rows -> {row_species or '<unread>'}; target {target_key} -> row {row}")
            confirm = self.executor.switch_row_confirm_taps(row)
            popup_confirmed = self._tap_switch_confirm(confirm, row=row)
            if popup_confirmed:
                tr.record_committed_switch(
                    suffix or ("a" if slot == 0 else "b"), target_species
                )
            else:
                print(
                    f"  [switch] confirmation for {target_key} was not verified; "
                    "leaving tracker state uncommitted"
                )
            time.sleep(self.post_action_delay)
            return [open_tap.label] + [t.label for t in confirm]
        finally:
            self._switch_in_progress = False

    def _tap_switch_confirm(self, confirm: list[Any], *, row: int) -> bool:
        """Tap party row until Switch in / Cancel appears, then confirm Switch in.

        A single row tap sometimes does nothing (popup never opens). We only tap
        Switch in after visual/OCR confirmation; otherwise we retap the mon. If
        Moves & More remains without a popup, dismiss it before the final retry.
        """
        if self.temporal_control and self.execute_taps:
            position = "left" if "position_left" in confirm[-1].label else "right" if "position_right" in confirm[-1].label else None
            try:
                self._acknowledge_switch_row(row, position=position)
                return True
            except ActionAcknowledgementError as exc:
                self._latch_action_fault(str(exc))
                return False
        if len(confirm) < 2:
            self._tap_sequence(confirm)
            return True

        select_taps, confirm_tap = confirm[:-1], confirm[-1]
        can_verify_popup = bool(
            getattr(self.perception, "ocr_enabled", False)
            and callable(getattr(self.perception, "_get_ocr_reader", None))
        )
        attempts = max(1, int(self.popup_select_attempts)) if can_verify_popup else 1
        popup_ready = False
        summary_dismissed = False

        for attempt in range(1, attempts + 1):
            for t in select_taps:
                print(
                    f"  tap {t.label} -> ({t.x}, {t.y})  "
                    f"[row {row} select {attempt}/{attempts}]"
                )
                self._send_tap(t)
                time.sleep(self.tap_delay)
            time.sleep(self.popup_settle)

            # With OCR disabled there is no signal to distinguish a missed row tap
            # from an open popup. Preserve the calibrated two-tap behavior instead
            # of blindly selecting the same row several times.
            if not can_verify_popup:
                popup_ready = True
                break

            frame = self.bridge.get_screen()
            if frame is None:
                print(f"  [switch] no frame after select (attempt {attempt}); retapping")
                continue

            wants_position = "position_" in str(getattr(confirm_tap, "label", ""))
            if wants_position and self._party_position_popup_open(frame, row):
                print(f"  [switch] Position left/right popup visible (attempt {attempt})")
                popup_ready = True
                break

            if self._party_switch_popup_open(frame, row):
                print(f"  [switch] Switch in/Cancel popup visible (attempt {attempt})")
                popup_ready = True
                break

            # Selecting a different party row first updates the Moves & More
            # panel; tapping that now-selected row again opens the action popup.
            # The panel also remains visible *behind an open popup*, so it must
            # not be dismissed before the popup checks above (2026-08-21 row-4
            # capture). Just retry the row when no popup was detected.
            if self._party_summary_open(frame):
                print(
                    f"  [switch] row {row} selected with Moves & More visible "
                    f"(attempt {attempt}); tapping selected row again"
                )
                if attempt >= 2 and attempt < attempts and not summary_dismissed:
                    print("  [switch] popup still absent; closing summary before final retry")
                    self._dismiss_party_summary()
                    summary_dismissed = True

            if wants_position and attempt == attempts:
                # Dual force-switch: row tap opens Position/Cancel, not Switch in.
                # OCR often misses it; still tap the calibrated position offset.
                print(
                    f"  [switch] position popup not OCR-confirmed for row {row}; "
                    f"tapping {confirm_tap.label} anyway"
                )
                popup_ready = True
                break

            print(
                f"  [switch] popup not visible after row tap "
                f"(attempt {attempt}/{attempts}); retapping mon"
            )

        if not popup_ready:
            print(
                f"  [switch] popup never confirmed for row {row} after {attempts} "
                f"attempts; tapping Switch in anyway"
            )

        print(
            f"  tap {confirm_tap.label} -> ({confirm_tap.x}, {confirm_tap.y})  "
            f"[row {row} popup_ready={popup_ready}]"
        )
        self._send_tap(confirm_tap)
        time.sleep(self.tap_delay)
        return popup_ready

    def _active_move_order(self, suffix: str) -> list[str]:
        """Active mon's moves in on-screen (physical) order from the team profile.

        The executor maps the model's canonical (alphabetical) move slot to the
        right physical button using this order, and uses the move name to resolve
        the doubles target (self / ally / foe).
        """
        mon = self.tracker.state.mons.get(f"{self.tracker.player_side}{suffix}")
        if not mon or not mon.moves:
            return []
        return list(mon.moves)

    def _board_summary(self) -> str:
        """Compact, in-game-matchable view of who is currently on the field."""
        def fmt(side: str) -> str:
            parts: list[str] = []
            for suffix in ("a", "b"):
                mon = self.tracker.state.mons.get(f"{side}{suffix}")
                if mon and mon.active and mon.species:
                    hp = f"{mon.hp}/{mon.max_hp}" if mon.max_hp else "?"
                    form = (
                        f"~{mon.transformed_species}"
                        if getattr(mon, "transformed_species", "")
                        else ""
                    )
                    parts.append(f"{suffix.upper()}:{mon.species}{form} ({hp})")
            return " + ".join(parts) if parts else "?"

        return f"us {fmt(self.tracker.player_side)}  vs  opp {fmt(self.tracker.opponent_side)}"

    @staticmethod
    def _format_event(event: dict[str, Any]) -> str:
        """One-line human summary of a parsed log/popup event."""
        kind = event.get("type", "?")
        if kind == "move":
            who = event.get("user_name") or event.get("user")
            side = "opp" if event.get("is_opponent") else "us"
            mv = event.get("move_name") or event.get("move")
            targets = event.get("move_target_species") or event.get("move_targets")
            extra = f" -> {targets}" if targets else ""
            return f"move {side}/{who} -> {mv}{extra}"
        if kind == "faint":
            who = event.get("target_name") or event.get("target")
            side = "opp" if event.get("is_opponent") else "us"
            return f"faint {side}/{who}"
        if kind == "stat_boost":
            who = event.get("target_name") or event.get("target")
            side = "opp" if event.get("is_opponent") else "us"
            stats = ",".join(event.get("stats") or [])
            amt = event.get("amount", 0)
            sign = "+" if int(amt) > 0 else ""
            return f"boost {side}/{who} {stats}{sign}{amt}"
        if kind == "status":
            who = event.get("target_name") or event.get("target")
            side = "opp" if event.get("is_opponent") else "us"
            return f"status {side}/{who} -> {event.get('status')}"
        if kind == "volatile":
            who = event.get("target_name") or event.get("target")
            side = "opp" if event.get("is_opponent") else "us"
            vol = event.get("volatile")
            on = "on" if event.get("active", True) else "off"
            return f"volatile {side}/{who} {vol}={on}"
        if kind == "ability_item":
            return (
                f"{event.get('subtype')} {event.get('holder_name') or event.get('holder')}"
                f" -> {event.get('name') or event.get('name_id')}"
            )
        if kind == "transform":
            side = "opp" if event.get("is_opponent") else "us"
            return (
                f"transform {side}/{event.get('user_name') or event.get('user')}"
                f" -> {event.get('transformed_species_name') or event.get('transformed_species')}"
            )
        if kind == "sent_out":
            side = "opp" if event.get("is_opponent") else "us"
            mons = ", ".join(event.get("species_names") or event.get("species") or [])
            return f"sent_out {side}: {mons}"
        if kind == "mega_evolve":
            who = event.get("target_name") or event.get("target")
            side = "opp" if event.get("is_opponent") else "us"
            stone = event.get("stone") or ""
            return f"mega {side}/{who}" + (f" ({stone})" if stone else "")
        if kind == "weather":
            w = event.get("weather")
            return f"weather {w if w else 'clear'}"
        if kind == "terrain":
            return f"terrain {event.get('terrain')}"
        if kind == "field_effect":
            on = "on" if event.get("active", True) else "off"
            return f"field {event.get('effect')} {on}"
        if kind == "side_condition":
            side = "opp" if event.get("is_opponent") else "us"
            return f"side {side}: {event.get('condition')}"
        if kind == "protect":
            who = event.get("target_name") or event.get("target")
            side = "opp" if event.get("is_opponent") else "us"
            return f"protect {side}/{who}"
        if kind == "flavor":
            return f"flavor/{event.get('kind')}"
        return str(event)

    @staticmethod
    def _format_perception(battle_data: dict[str, Any]) -> str:
        """Raw CV read for each slot (species + HP bar presence)."""
        labels = (
            ("player_slot_a", "usA"),
            ("player_slot_b", "usB"),
            ("opp_slot_a", "oppA"),
            ("opp_slot_b", "oppB"),
        )
        parts: list[str] = []
        for key, lab in labels:
            slot = battle_data.get(key) or {}
            if slot.get("hp_bar_present") is False:
                parts.append(f"{lab}:—")
                continue
            sid = slot.get("species_id") or slot.get("name") or "?"
            hp = slot.get("hp_text") or "?"
            parts.append(f"{lab}:{sid}({hp})")
        return " ".join(parts)

    def _format_tracker_detail(self) -> str:
        """Per-active species, HP, status, boosts, last move, known moves."""
        parts: list[str] = []
        for side, lab in (
            (self.tracker.player_side, "us"),
            (self.tracker.opponent_side, "opp"),
        ):
            for suffix in ("a", "b"):
                mon = self.tracker.state.mons.get(f"{side}{suffix}")
                if mon is None or not mon.species:
                    parts.append(f"{lab}{suffix.upper()}:—")
                    continue
                if not mon.active or mon.fainted:
                    tag = "FNT" if mon.fainted else "out"
                    parts.append(f"{lab}{suffix.upper()}:{mon.species}[{tag}]")
                    continue
                hp = f"{mon.hp}/{mon.max_hp}" if mon.max_hp else "?"
                bits = [hp]
                if mon.status:
                    bits.append(mon.status)
                if mon.volatiles:
                    bits.append("+".join(sorted(mon.volatiles)))
                if mon.mega:
                    bits.append("mega")
                if mon.boosts:
                    boosts = ",".join(
                        f"{s}{'+' if v > 0 else ''}{v}" for s, v in sorted(mon.boosts.items()) if v
                    )
                    if boosts:
                        bits.append(boosts)
                if mon.ability_revealed and mon.ability:
                    bits.append(f"ab={mon.ability}")
                if mon.item_revealed and mon.item:
                    bits.append(f"it={mon.item}")
                moves = ",".join(mon.moves[:4]) if mon.moves else ""
                if moves:
                    bits.append(f"mv=[{moves}]")
                if mon.last_move_id:
                    bits.append(f"last={mon.last_move_id}")
                parts.append(f"{lab}{suffix.upper()}:{mon.species}({' '.join(bits)})")
        weather = getattr(self.tracker.state.field, "weather", "") or ""
        terrain = getattr(self.tracker.state.field, "terrain", "") or ""
        field = []
        if weather:
            field.append(f"weather={weather}")
        if terrain:
            field.append(f"terrain={terrain}")
        tr = self.tracker
        side = tr.player_side
        sg = (
            tr.state.field.safeguard_p2
            if side == "p1"
            else tr.state.field.safeguard_p1
        )
        if sg:
            field.append(f"opp_safeguard={sg}")
        ours_sg = (
            tr.state.field.safeguard_p1
            if side == "p1"
            else tr.state.field.safeguard_p2
        )
        if ours_sg:
            field.append(f"safeguard={ours_sg}")
        if tr.state.field.trick_room:
            field.append("trick_room")
        tsp = (
            tr.state.field.toxic_spikes_p2
            if side == "p1"
            else tr.state.field.toxic_spikes_p1
        )
        if tsp:
            field.append(f"opp_toxic_spikes={tsp}")
        our_tsp = (
            tr.state.field.toxic_spikes_p1
            if side == "p1"
            else tr.state.field.toxic_spikes_p2
        )
        if our_tsp:
            field.append(f"toxic_spikes={our_tsp}")
        extra = f" | {' '.join(field)}" if field else ""
        return " ".join(parts) + extra

    def _maybe_backfill_opp_move_target(self, event: dict[str, Any]) -> None:
        """Use Protect / Encore victim lines to resolve pending opponent move targets."""
        from poke_env.data import to_id_str

        pending = self._pending_opp_move
        if pending is None:
            return
        kind = event.get("type")
        move_id = to_id_str(str(pending.get("move") or ""))
        suffix: str | None = None
        if kind == "protect" and not event.get("is_opponent"):
            suffix = self.tracker.ally_slot_suffix_for_species(
                str(event.get("target") or event.get("target_name") or "")
            )
        elif (
            kind == "volatile"
            and event.get("volatile") == "encore"
            and event.get("active")
            and move_id == "encore"
            and not event.get("is_opponent")
        ):
            suffix = self.tracker.ally_slot_suffix_for_species(
                str(event.get("target") or event.get("target_name") or "")
            )
        if suffix is None:
            return
        if self.tracker.apply_opponent_move_targets(pending, [suffix]):
            species = pending.get("move_target_species") or []
            user = pending.get("user_name") or pending.get("user")
            move = pending.get("move_name") or pending.get("move")
            print(
                f"[TARGET] (log) opp {user} {move} -> "
                f"slots ['{suffix}'] ({', '.join(species)})"
            )
            self._pending_opp_move = None
            self._opp_move_target_attempts = 0

    def _actives_snapshot(self) -> dict[str, dict[str, Any]]:
        """Per-slot active snapshot for board tracking in battle_log.jsonl."""
        out: dict[str, dict[str, Any]] = {}
        for side, label in (
            (self.tracker.player_side, "us"),
            (self.tracker.opponent_side, "opp"),
        ):
            for suffix in ("a", "b"):
                key = f"{label}_{suffix}"
                mon = self.tracker.state.mons.get(f"{side}{suffix}")
                if mon is None:
                    out[key] = {"species": None, "active": False}
                    continue
                out[key] = {
                    "species": mon.species or None,
                    "active": bool(mon.active and not mon.fainted),
                    "hp": mon.hp,
                    "max_hp": mon.max_hp,
                    "fainted": bool(mon.fainted),
                    "status": mon.status or "",
                    "volatiles": sorted(mon.volatiles) if mon.volatiles else [],
                    "mega": bool(getattr(mon, "mega", False)),
                }
        return out

    def _describe_decision(self, ca0: int, ca1: int | None) -> str:
        """Plain-English action(s) decoded against the live (bench-augmented) view."""
        side = self.tracker.player_side
        try:
            view = self.tracker._state_with_bench()
            if self.battle_format == "doubles":
                from src.doubles.data.action_codec import format_log_action_pair

                return format_log_action_pair(view, side, ca0, ca1 if ca1 is not None else 0)
            from src.singles.log_action_codec import format_singles_log_action

            return format_singles_log_action(view, side, ca0)
        except Exception as exc:  # never let logging break the turn
            return f"<decode failed: {exc!r}>"

    def _detect_saved_team(self, frame: np.ndarray) -> dict[str, Any]:
        # Preview recognition is unrestricted by the previously selected team.
        teams = self.perception.parse_team_preview(frame)
        result = match_live_team(self.team_pool, teams.get("ally_team", []))
        self._auto_team_reads += 1
        frame_id = (self._frame_context or {}).get("frame_id", self._auto_team_reads)
        candidate = result["candidates"][0] if result["status"] == "matched" else None
        if candidate != self._auto_team_candidate or candidate is None:
            self._auto_team_frames.clear()
        self._auto_team_candidate = candidate
        if candidate:
            self._auto_team_frames.add(frame_id)
            if len(self._auto_team_frames) < 2:
                result["status"] = "confirming"
            else:
                contract = next(team for team in self.team_pool if team.team_id == candidate)
                self.tracker.load_player_team({"pokemon": []})
                self.tracker.reset()
                self.tracker.load_player_team_file(contract.profile_path)
                self.team_contract = contract
                self.perception.set_own_team(self.tracker.known_team_species)
                if self.validate_configured_team().get("status") != "ok":
                    raise ValueError("auto-detected profile failed its team contract")
                self._auto_team_ready = True
                result.update(status="ready", team_contract=contract.as_dict())
                print(f"[TEAM] auto-detected {candidate}")
        self._append_battle_log_record({"kind": "team_detection", **result})
        return result

    def _refresh_enemy_recognition_after_sendout(self, event: dict[str, Any], *, applied: bool) -> None:
        """Keep a mistaken preview from permanently excluding a revealed species.

        This expands visual candidates only. It does not replace an uncertain
        preview row or relax any HUD identity/confidence gate.
        """
        if (not applied or event.get("type") != "sent_out"
                or event.get("is_opponent") is not True):
            return
        setter = getattr(self.perception, "set_enemy_team", None)
        if not callable(setter):
            return
        current = list(getattr(self.perception, "enemy_team_species", ()) or ())
        keys = {roster_species_key(species) for species in current}
        additions = []
        for species in event.get("species") or []:
            key = roster_species_key(str(species))
            if key and key != "unknown" and key not in keys:
                additions.append(str(species))
                keys.add(key)
        if additions:
            setter(current + additions)
            self._append_battle_log_record({
                "kind": "enemy_recognition_expanded", "source": "accepted_sent_out",
                "added": additions, "candidates": current + additions,
            })

    def _observe_preview(self, frame: np.ndarray) -> dict[str, Any]:
        """Read team-preview sprites and arm log OCR without issuing taps.

        Used for passive log-collection runs (``--no-policy``, you play).
        """
        teams = self.perception.parse_team_preview(frame)
        ally = teams.get("ally_team", [])
        enemy = teams.get("enemy_team", [])
        contract = self._validate_team_roster(ally, source="team_preview")
        if self._team_contract_failed:
            return {"ally": ally, "enemy": enemy, "error": "team_contract_mismatch", "team_contract": contract}
        self.tracker.record_team_preview(ally, enemy)
        self._manual_preview_required = self._manual_preview_mode()
        enemy_closed = [s for s in enemy if s and s != "unknown"]
        if enemy_closed:
            self.perception.set_enemy_team(enemy_closed)
            print(
                "[PREVIEW] enemy closed set -> "
                f"{sorted(getattr(self.perception, '_enemy_team_keys', enemy_closed))}"
            )
        ally_resolved = self.tracker.reconcile_preview_species(ally)
        self._preview_ally_resolved = list(ally_resolved)
        ally_closed = [s for s in ally_resolved if s and s != "unknown"]
        if ally_closed:
            self.perception.set_own_team(ally_closed)
        selection = None
        if self._manual_preview_mode():
            selection = self._try_capture_manual_preview_selection(frame)
        print(f"[PREVIEW] observe-only ally={ally_resolved} enemy={enemy}")
        self._open_log_window()
        result = {
            "ally": ally,
            "ally_resolved": ally_resolved,
            "enemy": enemy,
            "skipped": "no_preview_policy",
            "team_contract": contract,
        }
        if selection is not None:
            result["manual_selection"] = selection
        return result

    def _on_preview(self, frame: np.ndarray) -> dict[str, Any]:
        teams = self.perception.parse_team_preview(frame)
        ally = teams.get("ally_team", [])
        enemy = teams.get("enemy_team", [])
        contract = self._validate_team_roster(ally, source="team_preview")
        if self._team_contract_failed:
            return {"ally": ally, "enemy": enemy, "error": "team_contract_mismatch", "team_contract": contract}
        self.tracker.record_team_preview(ally, enemy)
        self._manual_preview_required = self._manual_preview_mode()
        # Constrain enemy-active identification to their previewed set (+ Mega/Primal
        # forms) so the 3D model isn't matched against the whole dex on the field.
        enemy_closed = [s for s in enemy if s and s != "unknown"]
        if enemy_closed:
            self.perception.set_enemy_team(enemy_closed)
            print(
                "[PREVIEW] enemy closed set -> "
                f"{sorted(getattr(self.perception, '_enemy_team_keys', enemy_closed))}"
            )
        # Our roster is known exactly from the configured Champions team. Repair
        # transient sprite misses before inference so a single OCR/classifier miss
        # cannot change which physical rows the preview policy selects.
        ally_resolved = self.tracker.reconcile_preview_species(ally)
        self._preview_ally_resolved = list(ally_resolved)
        ally_closed = [s for s in ally_resolved if s and s != "unknown"]
        if ally_closed:
            self.perception.set_own_team(ally_closed)
        try:
            slots = self.preview_policy(ally_resolved, enemy)  # type: ignore[misc]
        except Exception as exc:
            print(f"[PREVIEW] inference failed ({exc!r}); skipping preview taps")
            return {"ally": ally, "enemy": enemy, "error": repr(exc)}
        diagnostics = getattr(self.preview_policy, "last_diagnostics", None)
        print(
            f"[PREVIEW] ally={ally_resolved} enemy={enemy} -> bring slots {slots}"
            + (f" diagnostics={diagnostics}" if diagnostics else "")
        )
        recommended_brought = [
            ally_resolved[s - 1] for s in slots if 1 <= s <= len(ally_resolved)
        ]
        self._preview_model_recommendation = {
            "slots": [int(value) for value in slots],
            "brought": recommended_brought,
            "diagnostics": diagnostics,
        }
        if ally_resolved != ally:
            print(
                f"[PREVIEW] reconciled ally -> {ally_resolved}; "
                f"model recommendation={recommended_brought}"
            )
        if self._manual_preview_mode():
            # No-tap shadow is operator-controlled.  Do not seed the tracker from
            # the recommendation: the numbered badges on the final Standing By
            # screen are the only authoritative Bring-4/order source.
            selection = self._try_capture_manual_preview_selection(frame)
            self._open_log_window()
            return {
                "ally": ally,
                "ally_resolved": ally_resolved,
                "enemy": enemy,
                "recommended_slots": [int(value) for value in slots],
                "recommended_brought": recommended_brought,
                "recommendation": self._preview_model_recommendation,
                "manual_selection": selection,
                "brought": (
                    list(selection.get("brought") or [])
                    if isinstance(selection, dict)
                    and str(selection.get("status") or "").lower() == "ready"
                    else None
                ),
                "team_contract": contract,
                "taps": [],
                "executed": False,
            }
        brought = recommended_brought
        self.tracker.record_brought_ally(brought)
        self._preview_expected_leads = {
            roster_species_key(species)
            for species in brought[: (2 if self.battle_format == "doubles" else 1)]
        }
        self._preview_expected_lead_order = tuple(
            roster_species_key(species)
            for species in brought[: (2 if self.battle_format == "doubles" else 1)]
        )
        self._preview_observed_leads = []
        plan = self.executor.plan_teampreview(slots)
        print(f"[PREVIEW] taps -> {self._format_taps(plan)}")
        self._run_plan(plan)
        # Open the log/popup window for the lead send-out: turn-0 abilities (e.g.
        # Intimidate / Drizzle) fire during the entry animation, before the first
        # TURN_DECISION closes the window again.
        self._open_log_window()
        return {
            "ally": ally,
            "ally_resolved": ally_resolved,
            "enemy": enemy,
            "slots": slots,
            "recommended_slots": [int(value) for value in slots],
            "recommended_brought": recommended_brought,
            "team_contract": contract,
            "taps": [t.label for t in plan.taps],
            "executed": self.execute_taps,
        }

    @property
    def battle_log_path(self) -> Path:
        """Persistent OCR battle log for this shadow-loop session."""
        if self._battle_log_path_override is not None:
            return self._battle_log_path_override
        return self.screenshot_dir / "battle_log.jsonl"

    def _record_issue(self, category: str, message: str, **extra: Any) -> None:
        taxonomy = issue_taxonomy(category)
        for key, value in taxonomy.items():
            extra.setdefault(key, value)
        row = {"category": category, "message": message, **extra}
        self._battle_issues.append(row)
        if self.deploy_session is not None:
            self.deploy_session.record_issue(category, message, **extra)
        elif self.save_battle_log:
            self._append_battle_log_record({"kind": "issue", **row})

    def _ensure_battle_started(self) -> None:
        if self.deploy_session is None:
            return
        if self.deploy_session.current_battle_dir is not None:
            return
        battle_dir = self.deploy_session.begin_battle()
        self._apply_battle_paths(battle_dir)
        print(f"[DEPLOY] battle dir -> {battle_dir}")

    def _has_open_battle_context(self) -> bool:
        """Return whether a new preview must close a prior battle first.

        ``RESULTS`` can be visible for only one capture frame.  Do not infer an
        open battle merely from seeded roster metadata (that is present before a
        first preview); use evidence that the loop actually entered the battle.
        """
        outcome_known = bool(
            self._battle_outcome
            and self._battle_outcome.get("outcome") in {"win", "loss", "draw"}
        )
        return bool(
            self._battle_progressed
            or self._decision_index > 0
            or self.turn_processed
            or self.tracker.state.turn > 0
            or outcome_known
        )

    def _handle_team_preview_boundary(self) -> dict[str, Any]:
        """Close stale battle state when a new TEAM_PREVIEW is observed.

        This path is intentionally non-interactive: the client is already on the
        next preview, so there is no safe Continue/Quit tap to issue.  If RESULTS
        was missed, preserve any parsed outcome; otherwise mark the prior battle
        unknown/incomplete instead of fabricating a loss.
        """
        self._finalize_manual_decision_label(self._decision_index)
        outcome_row = self._battle_outcome or {}
        outcome = outcome_row.get("outcome") or "unknown"
        finalization_status = (
            "boundary_recovered" if self._battle_outcome is not None else "incomplete_boundary"
        )
        meta: dict[str, Any] = {
            "decisions": self._decision_index,
            "input_timeouts": self._input_timeout_count,
            "automatic_struggles": self._automatic_struggle_count,
            "intro": self._battle_intro_meta,
            "outcome": outcome,
            "outcome_message": outcome_row.get("message"),
            "outcome_opponent": outcome_row.get("opponent"),
            "outcome_source": outcome_row.get("source") or "unresolved_boundary",
            "outcome_known": outcome in {"win", "loss", "draw"},
            "finalization_status": finalization_status,
            "boundary_reason": "new_team_preview",
            "boundary_recovered": True,
            "team_contract": (
                self.team_contract.as_dict() if self.team_contract is not None else None
            ),
        }
        if self.live_lookahead_canary is not None:
            meta["live_lookahead_canary"] = self.live_lookahead_canary.summary()
        if self.shadow_lookahead is not None and hasattr(self.shadow_lookahead, "summary"):
            meta["shadow_adapter"] = self.shadow_lookahead.summary()
        if self._manual_decision_labels:
            meta["manual_action_labels"] = list(self._manual_decision_labels)
        print(
            f"[BOUNDARY] closing prior battle as {outcome} "
            f"after {self._decision_index} decision(s) ({finalization_status})"
        )
        self._append_battle_log_record({"kind": "battle_end", **meta})
        if self.deploy_session is not None:
            self.deploy_session.finalize_battle(meta=meta, issues=self._battle_issues)
        else:
            self._battles_completed += 1
        self._reset_battle_context()
        self._battle_log_path_override = None
        self._ctx_jsonl = (
            self.deploy_session.session_dir / "model_context.jsonl"
            if self.deploy_session is not None
            else self.screenshot_dir / "model_context.jsonl"
        )
        return {"status": "boundary_finalized", "meta": meta}

    def _apply_battle_paths(self, battle_dir: Path) -> None:
        self.screenshot_dir = battle_dir / "screenshots"
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self._battle_log_path_override = battle_dir / "battle_log.jsonl"
        self._ctx_jsonl = battle_dir / "model_context.jsonl"
        self._battle_log_started = False
        self._battle_issues = []
        self._battle_intro_meta = None
        self._battle_outcome = None
        self._intro_logged = False

    def _maybe_capture_battle_outcome(
        self,
        frame: np.ndarray,
        *,
        log_text: str | None = None,
    ) -> None:
        for text in (log_text,):
            parsed = self.perception.parse_battle_outcome(text)
            if parsed is not None:
                parsed["source"] = "battle_log"
                self._battle_outcome = parsed
                break
        if self._battle_outcome is None:
            self._battle_outcome = self.perception.read_battle_outcome(frame)
        if self._battle_outcome is None:
            return
        outcome = self._battle_outcome["outcome"]
        message = self._battle_outcome.get("message")
        print(f"[OUTCOME] {outcome} <- {message!r}")
        self._append_battle_log_record({"kind": "battle_outcome", **self._battle_outcome})

    def _reset_battle_context(self) -> None:
        """Clear per-battle tracker + loop state so the next match starts fresh."""
        if self.team_pool:
            self._auto_team_ready = False
            self._auto_team_candidate = None
            self._auto_team_frames.clear()
            self.team_contract = None
            self.perception.set_own_team([])
        self._board_reconciler.reset()
        self._action_fault = None
        self.tracker.reset()
        self.perception.set_enemy_team([])
        self.turn_processed = False
        self.preview_processed = False
        self._decision_index = 0
        self._tap_history = []
        self._last_tap_monotonic = None
        self._pending_automatic_struggle = False
        self._input_timeout_count = 0
        self._automatic_struggle_count = 0
        self._no_tap_redecision_streak = 0
        self._no_tap_timeout_recorded = False
        self._last_ctx_report = None
        if self.shadow_lookahead is not None:
            self.shadow_lookahead.reset()
        if self.live_lookahead_canary is not None:
            self.live_lookahead_canary.begin_next_battle()
        self._turn_history_advanced = False
        self._seen_post_action = False
        self._pending_turn_plan = None
        self._pending_move_taps = []
        self._turn_recover_attempts = 0
        self._move_recover_attempts = 0
        self._target_recover_attempts = 0
        self._force_switch_attempts = 0
        self._shadow_force_switch_observed = False
        self._force_switch_rejected_rows.clear()
        self._force_switch_timeout_recorded = False
        self._dual_force_switch = False
        self._dual_force_selected_species.clear()
        self._dual_force_selected_rows.clear()
        self._party_dismiss_attempts = 0
        self._switch_in_progress = False
        self._seen_log_texts.clear()
        self._last_popup_texts.clear()
        self._track_log = False
        self._pending_opp_move = None
        self._opp_move_target_attempts = 0
        self._taunt_wait_frames = 0
        self._battle_intro_meta = None
        self._battle_outcome = None
        self._intro_logged = False
        self._rank_up_reward_attempts = 0
        self._title_screen_frames = 0
        self._session_interrupted = False
        self._battle_issues = []
        self._battle_context_active = False
        self._battle_progressed = False
        self._preview_ally_resolved = []
        self._preview_model_recommendation = None
        self._manual_preview_selection = None
        self._manual_preview_required = False
        self._manual_preview_selection_captured = False
        self._manual_preview_selection_provisional = False
        self._manual_preview_selection_unresolved_final = None
        self._manual_preview_selection_issue_recorded = False
        self._last_stable_preview_frame = None
        self._preview_roster_contradiction = None
        self._preview_expected_leads = set()
        self._preview_expected_lead_order = ()
        self._preview_observed_leads = []
        self._awaiting_replacement_detail = []
        self._opening_leads_checked = False
        self._board_identity_invalid = False
        self._manual_labeling_paused = False
        self._manual_decision_events = {}
        self._manual_decision_contexts = {}
        self._manual_decision_labels = []
        self._manual_decision_labels_by_index = set()
        self._last_decision_observed_actives = ()
        self._rearm_candidate_signature = ()
        self._rearm_candidate_count = 0
        self._rearm_transition_seen = False
        self.perception.reset_log_frame_buffer()
        self.event_pipeline.reset_window()

    def _handle_results(self, frame: np.ndarray, *, allow_navigation: bool = True) -> dict[str, Any]:
        self._finalize_manual_decision_label(self._decision_index)
        if self._battle_outcome is None:
            self._maybe_capture_battle_outcome(frame)
        outcome_row = self._battle_outcome
        if outcome_row is None:
            outcome_row = {
                # A RESULTS frame without a parseable outcome is not evidence of
                # a loss.  Keep it explicit so summaries can exclude unknowns.
                "outcome": "unknown",
                "message": None,
                "opponent": None,
                "source": "unresolved",
            }
        meta: dict[str, Any] = {
            "decisions": self._decision_index,
            "input_timeouts": self._input_timeout_count,
            "automatic_struggles": self._automatic_struggle_count,
            "intro": self._battle_intro_meta,
            "outcome": outcome_row.get("outcome"),
            "outcome_message": outcome_row.get("message"),
            "outcome_opponent": outcome_row.get("opponent"),
            "outcome_source": outcome_row.get("source"),
            "team_contract": (
                self.team_contract.as_dict() if self.team_contract is not None else None
            ),
        }
        if self.live_lookahead_canary is not None:
            meta["live_lookahead_canary"] = self.live_lookahead_canary.summary()
        if self.shadow_lookahead is not None and hasattr(self.shadow_lookahead, "summary"):
            meta["shadow_adapter"] = self.shadow_lookahead.summary()
        if self._manual_decision_labels:
            meta["manual_action_labels"] = list(self._manual_decision_labels)
        meta["outcome_known"] = meta.get("outcome") in {"win", "loss", "draw"}
        print(
            f"[RESULTS] {meta['outcome']} after {self._decision_index} decision(s)"
            + (f" ({meta['outcome_message']!r})" if meta.get("outcome_message") else "")
        )
        self._append_battle_log_record({"kind": "battle_end", **meta})
        if self.deploy_session is not None:
            self.deploy_session.finalize_battle(meta=meta, issues=self._battle_issues)
        else:
            self._battles_completed += 1
        executed = False
        action = "none"
        if self.execute_taps and allow_navigation:
            if not self._should_continue_battling():
                print(
                    f"[DEPLOY] reached --max-battles ({self.max_battles}); "
                    "tapping Quit Battling and stopping."
                )
                self._run_plan(self.executor.plan_quit_battling())
                self._stop_after_battles = True
                action = "quit_battling"
            else:
                print("[RESULTS] tapping Continue Battling")
                self._run_plan(self.executor.plan_continue_battling())
                action = "continue_battling"
            executed = True
        self._reset_battle_context()
        self._battle_log_path_override = None
        self._ctx_jsonl = (
            self.deploy_session.session_dir / "model_context.jsonl"
            if self.deploy_session is not None
            else self.screenshot_dir / "model_context.jsonl"
        )
        return {"status": "finalized", "meta": meta, "executed": executed, "action": action}

    def _should_continue_battling(self) -> bool:
        if self.max_battles is None:
            return True
        done = (
            self.deploy_session.battles_completed
            if self.deploy_session is not None
            else self._battles_completed
        )
        return done < self.max_battles

    def _ensure_battle_log_session(self) -> None:
        if not self.save_battle_log or self._battle_log_started:
            return
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        self._append_battle_log_record(
            {
                "kind": "session_start",
                "live": self.execute_taps,
                "format": self.battle_format,
                "has_policy": self.policy is not None,
                "team_contract": (
                    self.team_contract.as_dict() if self.team_contract is not None else None
                ),
                "shadow_lookahead": self.shadow_lookahead is not None,
                "shadow_adapter": (
                    self.shadow_lookahead.summary()
                    if self.shadow_lookahead is not None
                    and hasattr(self.shadow_lookahead, "summary")
                    else None
                ),
                "live_lookahead_canary": (
                    self.live_lookahead_canary.summary()
                    if self.live_lookahead_canary is not None
                    else None
                ),
            }
        )
        self._battle_log_started = True

    def _append_battle_log_record(self, record: dict[str, Any]) -> None:
        """Append one battle-log / popup / session line to ``battle_log.jsonl``."""
        if getattr(self, "_frame_source", None) is not None and record.get("kind") in {
            "action_transaction", "action_unacknowledged", "board_reconciliation", "team_detection",
        }:
            self._frame_source.archive.record("control_evidence", record=record,
                                              source_frame=self._frame_context)
        if not self.save_battle_log:
            return
        self.battle_log_path.parent.mkdir(parents=True, exist_ok=True)
        line = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **record}
        if self._frame_context is not None:
            line["source_frame"] = dict(self._frame_context)
        with self.battle_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, default=str) + "\n")

    @staticmethod
    def _tap_record(tap: Any) -> dict[str, Any]:
        return {
            "label": str(getattr(tap, "label", "")),
            "x": int(getattr(tap, "x")),
            "y": int(getattr(tap, "y")),
        }

    def _send_tap(self, tap: Any) -> None:
        """Send one labeled tap and retain its exact coordinate and wall time."""
        if self._evidence_only:
            raise ActionAcknowledgementError("historical frames cannot send taps")
        record = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **self._tap_record(tap),
        }
        self.bridge.tap(tap.x, tap.y)
        self._tap_history.append(record)
        self._last_tap_monotonic = time.monotonic()

    def _taps_since(self, cursor: int) -> list[dict[str, Any]]:
        return [dict(row) for row in self._tap_history[max(0, cursor) :]]

    def _seconds_since_last_tap(self) -> float | None:
        if self._last_tap_monotonic is None:
            return None
        return round(max(0.0, time.monotonic() - self._last_tap_monotonic), 4)

    def _run_recovery(
        self,
        phase: str,
        state: str,
        recover: Callable[[], dict[str, Any] | None],
    ) -> dict[str, Any] | None:
        """Run and durably record one retry/recovery check."""
        started_utc = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        tap_cursor = len(self._tap_history)
        result = recover()
        if result is None:
            return None
        self._disable_live_lookahead_canary(f"control_recovery:{phase}")
        enriched = {
            "phase": phase,
            **result,
            "started_utc": started_utc,
            "duration_s": round(time.monotonic() - started, 4),
            "sent_taps": self._taps_since(tap_cursor),
        }
        self._append_battle_log_record(
            {
                "kind": "recovery",
                "state": state,
                "decision_index": self._decision_index,
                **enriched,
            }
        )
        return enriched

    def _disable_live_lookahead_canary(self, reason: str) -> None:
        """Latch baseline V6 for the rest of a live canary after one fault."""
        canary = self.live_lookahead_canary
        if canary is None or not canary.disable(reason):
            return
        summary = canary.summary()
        print(f"[LIVE_LOOKAHEAD] FALLBACK to baseline V6: {reason}")
        self._append_battle_log_record(
            {
                "kind": "control_notice",
                "notice": "live_lookahead_fallback",
                "reason": reason,
                "decision_index": self._decision_index,
                "canary": summary,
            }
        )

    @staticmethod
    def _format_taps(plan: Any) -> str:
        return ", ".join(f"{t.label}({t.x},{t.y})" for t in plan.taps) or "<none>"

    @staticmethod
    def _is_submenu_opener(label: str) -> bool:
        return "fight" in label or "pokemon_switch_menu" in label or "switch.open" in label

    def _tap_sequence(self, taps: list[Any]) -> None:
        for tap in taps:
            print(f"  tap {tap.label} -> ({tap.x}, {tap.y})")
            self._send_tap(tap)
            time.sleep(self.tap_delay)
            if self._is_submenu_opener(tap.label):
                # Wait for the move/switch list to slide in before the next tap.
                time.sleep(self.submenu_settle)

    def _open_log_window(self) -> None:
        """Start the post-action OCR window with fresh per-window dedup state.

        Called right after we submit a move / replacement / preview lead, so the
        log and ability/item popups produced by the ensuing animations are read
        (each distinct line once) until the next decision point closes the window.
        """
        self._track_log = True
        self.last_log_text = ""
        self._seen_log_texts = set()
        self._last_popup_texts = set()
        self.perception.reset_log_frame_buffer()
        self.event_pipeline.reset_window()

    @staticmethod
    def _is_plausible_log_text(text: str) -> bool:
        """Drop OCR junk fragments (``"0"``, ``"~k"``, ``"A:"``, ``"Jette'_ ("``)."""
        words = re.findall(r"[A-Za-z]{2,}", text or "")
        if len(words) >= 2:
            return True
        # Single long token (e.g. a move name alone) is rare but possible.
        return len(words) == 1 and len(words[0]) >= 8

    def _log_ocr_hints(self) -> tuple[list[str], list[str]]:
        """Species and move vocab hints for post-OCR fuzzy cleanup."""
        tr = self.tracker
        species: set[str] = set()
        moves: set[str] = set()
        for sp in tr.known_team_species:
            species.add(sp)
        for side_roster in tr.state.team_roster.values():
            for sp in side_roster:
                if sp and to_id_str(sp) != "unknown":
                    species.add(sp)
        for mon in tr.state.mons.values():
            if mon.species and to_id_str(mon.species) != "unknown":
                species.add(mon.species)
            for mv in mon.moves or []:
                if mv:
                    moves.add(mv)
        for sp in list(getattr(self.perception, "own_team_species", []) or []) + list(
            getattr(self.perception, "enemy_team_species", []) or []
        ):
            if sp:
                species.add(sp)
        for profile in tr._known_team.values():
            for mv in profile.get("moves") or []:
                if mv:
                    moves.add(mv)
        return sorted(species), sorted(moves)

    def _battle_event_context(
        self,
        *,
        state: str,
        species_hints: list[str],
        move_hints: list[str],
    ) -> EventContext:
        """Build the closed-world context used to validate model suggestions."""

        allies: set[str] = set(self.tracker.known_team_species)
        opponents: set[str] = set()
        for side, roster in self.tracker.state.team_roster.items():
            target = allies if side == self.tracker.player_side else opponents
            target.update(species for species in roster if species)
        for slot, mon in self.tracker.state.mons.items():
            if not mon.species:
                continue
            target = allies if slot.startswith(self.tracker.player_side) else opponents
            target.add(mon.species)
        return EventContext(
            species_hints=tuple(species_hints),
            move_hints=tuple(move_hints),
            ally_species=tuple(sorted(allies)),
            opponent_species=tuple(sorted(opponents)),
            ui_state=state,
        )

    def _run_plan(self, plan: Any) -> None:
        """Execute a tap plan on the device, or print it in dry-run mode."""
        if not self.execute_taps:
            for tap in plan.taps:
                print(f"  [dry-run] tap {tap.label} -> ({tap.x}, {tap.y})")
            return
        if self.temporal_control:
            labels = [tap.label for tap in plan.taps]
            if labels and all(label.startswith("teampreview.") for label in labels):
                before_states, after_states = {"TEAM_PREVIEW"}, {"BATTLE_INTRO", "ANIMATION", "COMMUNICATING"}
            elif "post_battle.rank_up_reward_close" in labels:
                before_states, after_states = {"RANK_UP_REWARD"}, {"RESULTS"}
            elif labels and all(label.startswith("post_battle.") for label in labels):
                before_states, after_states = {"RESULTS"}, {"IDLE", "LOADING", "TEAM_PREVIEW", "TITLE_SCREEN"}
            else:
                raise ActionAcknowledgementError("unverified tap plan is disabled in temporal control")
            self._ack_actions.perform("ui_transition", plan.taps,
                                      before=lambda e: e.state in before_states,
                                      after=lambda e: e.state in after_states)
            return
        self._tap_sequence(plan.taps)
        # Let the UI transition (animations / next prompt) before we read again,
        # so we don't spam inputs into a stale screen.
        time.sleep(self.post_action_delay)

    def _save_screenshot(self, frame: np.ndarray, observation: dict[str, Any]) -> None:
        """Write one debug PNG + shadow_log.jsonl line (caller enforces interval)."""
        self.screenshot_dir.mkdir(parents=True, exist_ok=True)
        label = str(observation.get("state", "") or "unknown").lower()

        png_path: Path | None = None
        save_fn = getattr(self.bridge, "save_screenshot", None)
        if callable(save_fn):
            png_path = save_fn(self.screenshot_dir, label=label, frame=frame)
        if png_path is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            png_path = self.screenshot_dir / f"{stamp}_{label}.png"
            # Some Windows/CI environments expose a frozen or coarse wall
            # clock.  Keep captures lossless even when several calls receive
            # the same timestamp instead of overwriting the prior frame.
            suffix = 1
            while png_path.exists():
                png_path = self.screenshot_dir / f"{stamp}_{suffix}_{label}.png"
                suffix += 1
            cv2.imwrite(str(png_path), frame)

        debug_line = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "screenshot": png_path.name,
            "state": observation.get("state"),
            "board": observation.get("board"),
            "actives": observation.get("actives"),
            "perception": observation.get("perception"),
            "log_text": observation.get("log_text"),
            "event": observation.get("event"),
            "popups": observation.get("popups"),
            "decided": observation.get("decided", False),
            "decision": observation.get("decision"),
            "preview": observation.get("preview"),
            "recovery": observation.get("recovery"),
            "force_switch": observation.get("force_switch"),
            "live": self.execute_taps,
            "has_policy": self.policy is not None,
            "has_preview_policy": self.preview_policy is not None,
            "team_contract": (
                self.team_contract.as_dict() if self.team_contract is not None else None
            ),
            "async_capture": bool(observation.get("async_capture")),
            "source_frame": observation.get("source_frame"),
        }
        log_root = (
            self._battle_log_path_override.parent
            if self._battle_log_path_override is not None
            else self.screenshot_dir
        )
        log_root.mkdir(parents=True, exist_ok=True)
        with (log_root / "shadow_log.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(debug_line) + "\n")

        self._prune_screenshots()

    def _screenshot_worker(self) -> None:
        """Capture frames on a wall-clock interval, independent of process_frame.

        The main loop only saves after ``process_frame`` returns, so long decisions
        / switches (10–20s) and slow OCR (~1–2s) created multi-second gaps. This
        thread keeps ~1 Hz captures even while the main loop is blocked.
        """
        last_frame_id = 0
        while not self._screenshot_stop.wait(self.screenshot_interval):
            try:
                packet = None
                if self._frame_source is not None:
                    packet = self._frame_source.latest(after_id=last_frame_id, timeout_s=0)
                    frame = packet.image if packet is not None else None
                    if packet is not None:
                        last_frame_id = packet.frame_id
                else:
                    frame = self.bridge.get_screen()
                if frame is None:
                    continue
                with self._screenshot_lock:
                    # Prefer a lightweight state label; full observation is only
                    # available when the main loop is idle between frames.
                    state = self._streak_state or "UNKNOWN"
                    self._save_screenshot(
                        frame,
                        {"state": state, "async_capture": True,
                         "source_frame": packet.metadata() if packet is not None else None},
                    )
            except Exception as exc:
                print(f"[screenshot] capture failed: {exc!r}")

    def _start_screenshot_thread(self) -> None:
        if not self.save_screenshots or self._screenshot_thread is not None:
            return
        self._screenshot_stop.clear()
        self._screenshot_thread = threading.Thread(
            target=self._screenshot_worker,
            name="shadow-screenshots",
            daemon=True,
        )
        self._screenshot_thread.start()

    def _stop_screenshot_thread(self) -> None:
        thread = self._screenshot_thread
        if thread is None:
            return
        self._screenshot_stop.set()
        thread.join(timeout=max(2.0, self.screenshot_interval + 1.0))
        self._screenshot_thread = None

    def _prune_screenshots(self) -> None:
        """Keep only the most recent ``screenshot_keep`` PNGs (+ their meta)."""
        if self.screenshot_keep <= 0:
            return
        pngs = sorted(
            self.screenshot_dir.glob("*.png"),
            key=lambda p: p.stat().st_mtime,
        )
        for stale in pngs[: -self.screenshot_keep]:
            stale.unlink(missing_ok=True)
            stale.with_suffix(".meta.json").unlink(missing_ok=True)

    @staticmethod
    def _poll_hotkey() -> str | None:
        """Non-blocking single-key read from the console (Windows). Returns the
        lowercased character pressed since the last poll, or ``None``."""
        try:
            import msvcrt  # type: ignore
        except Exception:
            return None
        if not msvcrt.kbhit():
            return None
        try:
            ch = msvcrt.getch()
            return ch.decode("utf-8", errors="ignore").lower() or None
        except Exception:
            return None

    def _manual_capture(self, frame: np.ndarray) -> None:
        """Save a debug snapshot on demand (hotkey 'c').

        Kept apart from the throttled auto-screenshots: written to a ``manual/``
        subfolder (never auto-pruned) with a ``manual_`` prefix and a sidecar JSON
        of the current perception so a frame can be inspected after the fact.
        """
        out_dir = self.screenshot_dir / "manual"
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        try:
            state = self.perception.get_current_state(frame)
        except Exception as exc:
            state = f"err:{exc!r}"
        label = str(state).lower().replace(":", "_").replace(" ", "_")
        png_path = out_dir / f"manual_{stamp}_{label}.png"
        cv2.imwrite(str(png_path), frame)

        info: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "screenshot": png_path.name,
            "state": state,
        }
        for key, fn in (
            ("board", lambda: self._board_summary()),
            ("battle_log", lambda: self.perception.read_battle_log(frame)),
            ("popups", lambda: self.perception.read_ability_item_popups(frame)),
            ("party_species", lambda: self.perception.read_party_species(frame)),
        ):
            try:
                info[key] = fn()
            except Exception as exc:
                info[key] = f"err:{exc!r}"
        sidecar = png_path.with_suffix(".json")
        sidecar.write_text(json.dumps(info, indent=2, default=str), encoding="utf-8")
        print(f"[CAPTURE] manual snapshot -> {png_path}  (state={state})")

    def close(self) -> None:
        """Stop capture and finalize an open battle exactly once.

        A human can stop shadow mode after the results text but before a stable
        RESULTS frame.  Persist that outcome (or an explicit unknown shutdown
        record) instead of leaving an open ``battle_meta.json`` that contaminates
        the next session summary.
        """
        if self._closed:
            return
        self._closed = True
        self._stop_screenshot_thread()
        if self._frame_source is not None:
            from src.cv_bridge.frame_replay import perception_runtime
            self._frame_source.archive.record("perception_runtime_final", **perception_runtime(self.perception))
            self._frame_source.close()
        if self.deploy_session is None or self.deploy_session.current_battle_dir is None:
            return
        self._finalize_manual_decision_label(self._decision_index)
        outcome_row = self._battle_outcome or {}
        outcome = outcome_row.get("outcome") or "unknown"
        meta: dict[str, Any] = {
            "decisions": self._decision_index,
            "input_timeouts": self._input_timeout_count,
            "automatic_struggles": self._automatic_struggle_count,
            "intro": self._battle_intro_meta,
            "outcome": outcome,
            "outcome_message": outcome_row.get("message"),
            "outcome_opponent": outcome_row.get("opponent"),
            "outcome_source": outcome_row.get("source") or "shutdown_unresolved",
            "outcome_known": outcome in {"win", "loss", "draw"},
            "finalization_status": "shutdown_recovered" if outcome in {"win", "loss", "draw"} else "shutdown_incomplete",
            "boundary_reason": "shutdown",
            "boundary_recovered": outcome in {"win", "loss", "draw"},
            "team_contract": self.team_contract.as_dict() if self.team_contract is not None else None,
        }
        if self._manual_decision_labels:
            meta["manual_action_labels"] = list(self._manual_decision_labels)
        self._append_battle_log_record({"kind": "battle_end", **meta})
        self.deploy_session.finalize_battle(meta=meta, issues=self._battle_issues)
        self._reset_battle_context()

    def _start_frame_source(self) -> None:
        if self.frame_archive_dir is None or self._frame_source is not None:
            return
        from src.cv_bridge.frame_replay import recording_metadata, snapshot_encoding, snapshot_team

        metadata = recording_metadata(self)
        archive = FrameArchive(
            self.frame_archive_dir, metadata=metadata,
            queue_size=self.frame_buffer_size,
        )
        try:
            snapshot_team(archive.root, self.team_contract)
            for index, contract in enumerate(self.team_pool):
                pool_dir = archive.root / "team_pool" / str(index)
                pool_dir.mkdir(parents=True)
                snapshot_team(pool_dir, contract)
            snapshot_encoding(archive.root, metadata)
            source = SharedFrameSource(
                self.bridge, archive=archive, interval_s=self.capture_interval,
                buffer_size=self.frame_buffer_size,
            )
        except Exception:
            archive.close()
            raise
        self._frame_source = source
        self.bridge = source
        source.start()
        print(f"[FRAMES] shared capture archive -> {archive.root.resolve()}")

    def run(self, *, max_iterations: int | None = None) -> None:
        print("Shadow loop started. Ctrl+C to stop.")
        print("Hotkey: press 'c' to save a manual debug capture.")
        if self.deploy_session is not None:
            print(f"[DEPLOY] session -> {self.deploy_session.session_dir.resolve()}")
            if self.max_battles is not None:
                print(f"[DEPLOY] will play up to {self.max_battles} battle(s)")
        if self.save_battle_log:
            self._ensure_battle_log_session()
            print(f"Appending battle log OCR to {self.battle_log_path.resolve()}")
        try:
            self._start_frame_source()
            self._run_iterations(max_iterations=max_iterations)
        except KeyboardInterrupt:
            print("\nShadow loop stopped.")
        finally:
            self.close()

    def _run_iterations(self, *, max_iterations: int | None) -> None:
        if self.save_screenshots:
            print(
                f"Saving debug screenshots every {self.screenshot_interval:.1f}s "
                f"to {self.screenshot_dir} (background thread)"
            )
            self._start_screenshot_thread()
        iterations = 0
        last_frame_id = 0
        while True:
            self.drain_direct_journal()
            packet = None
            if self._frame_source is not None:
                packet = self._frame_source.latest(after_id=last_frame_id, max_age_s=self.max_frame_age)
                frame = packet.image if packet is not None else None
            else:
                frame = self.bridge.get_screen()
            key = self._poll_hotkey()
            if key == "c":
                cap = frame if frame is not None else self.bridge.get_screen()
                if cap is not None:
                    self._manual_capture(cap)
            if frame is None:
                if self._frame_source is not None:
                    self._frame_source.archive.record("observation_wait", reason="no_fresh_frame",
                                                      observed_at_s=time.monotonic())
                if self._direct_tailer is not None:
                    iterations += 1
                    if max_iterations is not None and iterations >= max_iterations:
                        break
                time.sleep(self.poll_interval)
                continue
            if packet is not None:
                if self.temporal_control:
                    buffered = tuple(p for p in self._frame_source.buffered_after(last_frame_id)
                                     if p.frame_id <= packet.frame_id)
                    self.process_buffered_packets(buffered, after_id=last_frame_id,
                                                  archive=self._frame_source.archive)
                else:
                    self.process_packet(packet, archive=self._frame_source.archive)
                last_frame_id = packet.frame_id
            else:
                self.process_frame(frame)
            iterations += 1
            if self._stop_after_battles:
                if self._session_interrupted:
                    print("[DEPLOY] session interrupted; capture stopped.")
                else:
                    print("[DEPLOY] session complete.")
                break
            if max_iterations is not None and iterations >= max_iterations:
                break
            time.sleep(self.poll_interval)


class _NullScreenBridge:
    def get_screen(self):
        return None


def should_bind_live_team_manifest(args: Any) -> bool:
    """``--no-policy`` must not load a roster contract or OCR preview check."""

    return (
        not bool(getattr(args, "no_policy", False))
        and getattr(args, "team_manifest", None) is not None
        and not bool(getattr(args, "auto_team", False))
    )


def resolve_direct_journal_events_path(path: Path) -> Path:
    """Accept a session directory or an events.jsonl path."""

    path = Path(path)
    events = path / "events.jsonl" if path.is_dir() else path
    if not events.is_file():
        raise FileNotFoundError(f"direct journal not found: {events}")
    return events


def direct_journal_cli_error(*, live: bool, perception_backend: str) -> str | None:
    if live:
        return "--direct-journal cannot be combined with --live"
    if resolve_perception_backend(perception_backend) != DIRECT_PRIMARY_NO_INPUT:
        return "--direct-journal requires --perception-backend direct-primary-no-input"
    return None


def follow_direct_journal_cli_error(
    *,
    live: bool,
    perception_backend: str,
    journal: Path | None = None,
) -> str | None:
    if live:
        return "--follow-direct-journal cannot be combined with --live"
    resolved = resolve_perception_backend(perception_backend)
    if resolved not in (DIRECT_PRIMARY_NO_INPUT, DIRECT_SHADOW):
        return (
            "--follow-direct-journal requires --perception-backend "
            "direct-primary-no-input or direct-shadow"
        )
    if journal is not None and is_placeholder_follow_path(journal):
        return (
            "--follow-direct-journal path looks like a placeholder "
            "(SESSION / NEW_SESSION); pass the recorder session directory"
        )
    return None


def run_shadowloop_direct_journal(
    journal: Path,
    *,
    output: Path | None = None,
) -> dict[str, Any]:
    """No-tap ShadowLoop replay of a Frida journal with policy logging."""

    events = resolve_direct_journal_events_path(Path(journal))
    log_path = Path(output) if output is not None else events.parent / "shadowloop_direct_policy.jsonl"
    loop = ShadowLoop(
        bridge=_NullScreenBridge(),
        perception=object(),
        execute_taps=False,
        perception_backend=DIRECT_PRIMARY_NO_INPUT,
        save_screenshots=False,
        save_battle_log=False,
    )
    try:
        summary = loop.replay_direct_journal(events, log_path=log_path)
    finally:
        loop.close()
    digest = __import__("hashlib").sha256()
    with log_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    summary["sha256"] = digest.hexdigest()
    summary_path = Path(summary["summary_path"])
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _normalize_shadow_stability(args: argparse.Namespace) -> None:
    """Use first-frame debouncing for non-interactive shadow comparisons.

    Marginal shadow never taps, so waiting for the ordinary two-frame debounce can
    miss a short-lived command HUD.  Keep the CLI override in one testable helper
    so the legacy lookahead and marginal-shadow paths cannot drift apart.
    """
    if (
        (getattr(args, "shadow_lookahead", False) or getattr(args, "marginal_shadow", False))
        and args.stability_frames != 1
    ):
        args.stability_frames = 1
        print("[SHADOW] using stability_frames=1 for manual shadow capture")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CV shadow loop against a live battle.")
    parser.add_argument("--auto-team", action="store_true", help="Detect a unique saved team from two complete preview reads; pause on ambiguous variants")
    parser.add_argument("--format", choices=["singles", "doubles"], default="doubles")
    parser.add_argument(
        "--poll",
        type=float,
        default=0.15,
        help="Seconds between perception frames. Lower = catch brief log text (faints) better.",
    )
    parser.add_argument("--max-iters", type=int, default=None, help="Stop after N frames (debug).")
    parser.add_argument("--record-frames", type=Path, default=None,
                        help="New directory for shared capture and raw-frame replay evidence.")
    parser.add_argument("--temporal-control", action="store_true",
                        help="Buffered evidence, board reconciliation, and acknowledged actions; requires --record-frames.")
    parser.add_argument("--capture-interval", type=float, default=0.15,
                        help="Target seconds between shared capture starts; independent of OCR.")
    from src.cv_bridge.capture_codec import CAPTURE_BACKENDS
    parser.add_argument("--capture-backend", choices=CAPTURE_BACKENDS, default="adb-png",
                        help="ADB PNG (default), uncompressed raw, or lossless gzip raw capture.")
    parser.add_argument("--frame-buffer-size", type=int, default=32,
                        help="Maximum recent frames and queued PNG writes (overflow is logged).")
    parser.add_argument("--max-frame-age", type=float, default=2.0,
                        help="Maximum seconds since capture started for a shared frame used by perception.")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR (state only).")
    parser.add_argument(
        "--ocr-gpu",
        choices=["auto", "on", "off"],
        default="auto",
        help="EasyOCR device: 'auto' uses CUDA when available (default), 'on'/'off' force it.",
    )
    parser.add_argument(
        "--local-event-model",
        type=str,
        default=None,
        help=(
            "Optional LM Studio model id used only when the deterministic battle-log "
            "parser fails. Suggestions run in shadow mode unless --local-event-apply is set."
        ),
    )
    parser.add_argument(
        "--local-event-base-url",
        type=str,
        default="http://127.0.0.1:1234/v1",
        help="OpenAI-compatible local model endpoint (default: LM Studio localhost).",
    )
    parser.add_argument(
        "--local-event-timeout",
        type=float,
        default=3.0,
        help="Maximum seconds to wait for a local event interpretation.",
    )
    parser.add_argument(
        "--local-event-vision",
        action="store_true",
        help="Also send the battle-log crop to a vision-capable local model.",
    )
    parser.add_argument(
        "--local-event-apply",
        action="store_true",
        help=(
            "Allow high-confidence, schema-valid local-model events to mutate live state. "
            "Leave off during evaluation."
        ),
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help=(
            "BC .pt or doubles MaskablePPO .zip checkpoint "
            "(defaults to the format-appropriate production BC model)."
        ),
    )
    parser.add_argument(
        "--preview-model-path",
        type=str,
        default=None,
        help="Team-preview model checkpoint (defaults to the format-appropriate model).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Torch device (default: cuda if available, else cpu).",
    )
    parser.add_argument(
        "--no-policy",
        action="store_true",
        help=(
            "Skip loading models, the live-team manifest, and OCR team-contract "
            "checks. Use this for perception-only follow on any roster."
        ),
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute taps on the device (Phase 4 / Milestone B). Without this, decisions are dry-run only.",
    )
    parser.add_argument(
        "--perception-backend",
        choices=["ocr", "direct-shadow", "direct-primary-no-input"],
        default="ocr",
        help=(
            "A.5/A.6 canary uses direct-primary-no-input for the private clone. "
            "direct-shadow keeps OCR as production while the clone follows. "
            "Cannot be combined with --live."
        ),
    )
    parser.add_argument(
        "--direct-journal",
        type=Path,
        default=None,
        help=(
            "Replay a Frida events.jsonl or session directory through the private "
            "clone and write shadowloop_direct_policy.jsonl. Requires "
            "direct-primary-no-input. Cannot be combined with --live or "
            "--follow-direct-journal."
        ),
    )
    parser.add_argument(
        "--follow-direct-journal",
        type=Path,
        default=None,
        help=(
            "Follow a growing Frida events.jsonl or session directory the "
            "recorder owns. Does not attach Frida. Requires "
            "direct-primary-no-input or direct-shadow. Cannot be combined "
            "with --live or --direct-journal. The file may not exist yet."
        ),
    )
    parser.add_argument(
        "--direct-journal-stale-s",
        type=float,
        default=20.0,
        help=(
            "After the first followed journal row, fail over to OCR if no new "
            "line arrives for this many seconds (default: 20)."
        ),
    )
    parser.add_argument(
        "--direct-journal-startup-s",
        type=float,
        default=20.0,
        help=(
            "Fail over to OCR if the followed journal has no first row within "
            "this many seconds (default: 20). Prevents a missing path from "
            "staying on direct-primary forever."
        ),
    )
    parser.add_argument(
        "--direct-policy-log",
        type=Path,
        default=None,
        help="Output jsonl for --direct-journal (default: SESSION/shadowloop_direct_policy.jsonl).",
    )
    parser.add_argument(
        "--shadow-lookahead",
        action="store_true",
        help=(
            "Compare the promoted V4 one-ply reranker in dry-run only. "
            "Incompatible with --live and requires a doubles PPO .zip model."
        ),
    )
    parser.add_argument(
        "--marginal-shadow",
        action="store_true",
        help=(
            "Shadow-score ordinary move candidates with the locked deployable "
            "marginal selector. No taps are permitted; forced/voluntary switches "
            "always fall back to V3a."
        ),
    )
    parser.add_argument(
        "--marginal-shadow-lock",
        type=Path,
        default=_REPO_ROOT / "models/experiments/deployable_marginal_selector_v1/candidate_lock.json",
        help="Finalized candidate lock used by --marginal-shadow",
    )
    parser.add_argument(
        "--marginal-shadow-controller",
        type=Path,
        default=_REPO_ROOT / "models/experiments/deployable_marginal_selector_v1/marginal_shadow_controller_v1.json",
        help="Validation-calibrated selective controller used by --marginal-shadow",
    )
    parser.add_argument(
        "--marginal-shadow-top-k",
        type=int,
        default=6,
        help="Number of V3a legal candidates to score in marginal shadow mode",
    )
    parser.add_argument(
        "--marginal-shadow-max-ms",
        type=float,
        default=150.0,
        help="Latency ceiling for marginal shadow scoring; overages fall back to V3a",
    )
    parser.add_argument(
        "--live-lookahead-canary",
        action="store_true",
        help=(
            "Execute the bounded V4 reranker under a one-battle, two-override "
            "fail-closed canary. Requires --live --deploy --max-battles 1 and "
            "the exact staged V6 checkpoint/team/legacy preview model."
        ),
    )
    parser.add_argument(
        "--live-lookahead-validation",
        action="store_true",
        help=(
            "Execute the V2 reranker for exactly three battles with independent "
            "two-override/20-decision budgets. Requires the same fail-closed "
            "contracts as --live-lookahead-canary and --max-battles 3."
        ),
    )
    parser.add_argument(
        "--post-action-delay",
        type=float,
        default=3.0,
        help="Seconds to wait after issuing taps so the UI can transition.",
    )
    parser.add_argument(
        "--tap-delay",
        type=float,
        default=1.0,
        help="Seconds to wait between individual taps (move/switch selection pacing).",
    )
    parser.add_argument(
        "--party-settle",
        type=float,
        default=1.2,
        help="Extra seconds to wait for the party screen to slide in before re-capturing it.",
    )
    parser.add_argument("--no-screenshots", action="store_true", help="Disable debug screenshots.")
    parser.add_argument(
        "--no-battle-log",
        action="store_true",
        help="Disable battle_log.jsonl (OCR log lines are still printed to the console).",
    )
    parser.add_argument(
        "--screenshot-dir",
        type=Path,
        default=_DEFAULT_SCREENSHOT_DIR,
        help="Where to save debug screenshots, shadow_log.jsonl, and battle_log.jsonl.",
    )
    parser.add_argument(
        "--screenshot-interval",
        type=float,
        default=1.0,
        help="Seconds between saved debug screenshots.",
    )
    parser.add_argument(
        "--screenshot-keep",
        type=int,
        default=300,
        help="Max debug screenshots to retain (0 = unlimited).",
    )
    parser.add_argument(
        "--team",
        type=str,
        default=None,
        help=(
            "Our team profile JSON (teams/*.json from team_init). Seeds our move "
            "lists / bench so the legal-action mask isn't empty (required for play)."
        ),
    )
    parser.add_argument(
        "--team-manifest",
        type=Path,
        default=_DEFAULT_TEAM_MANIFEST,
        help=(
            "Manifest binding the selected live profile to its MB Showdown export "
            "(default: teams/live_team_manifest.json). Ignored with --no-policy."
        ),
    )
    parser.add_argument(
        "--team-id",
        type=str,
        default=None,
        help="Team entry selected from --team-manifest (defaults to its default_team_id).",
    )
    parser.add_argument(
        "--allow-dated-live-regression",
        action="store_true",
        help=(
            "Allow the dated champions_live_clams entry for CV/execution regression "
            "checks. It is rejected by marginal-shadow quality runs by default."
        ),
    )
    parser.add_argument(
        "--stability-frames",
        type=int,
        default=2,
        help=(
            "Consecutive identical-state frames required before committing to a "
            "fresh decision/preview/replacement (debounce mid-animation reads)."
        ),
    )
    parser.add_argument(
        "--deploy",
        action="store_true",
        help=(
            "Structured deployment logging under --deploy-dir with per-battle "
            "artifact folders (battle_log, model_context, issues, screenshots)."
        ),
    )
    parser.add_argument(
        "--deploy-dir",
        type=Path,
        default=Path("logs/deploy"),
        help="Root directory for deployment session folders (used with --deploy).",
    )
    parser.add_argument(
        "--max-battles",
        type=int,
        default=None,
        help=(
            "Stop after N consecutive ranked battles (taps Quit Battling on the "
            "results screen). Omit for unlimited."
        ),
    )
    args = parser.parse_args()
    if args.direct_journal is not None and args.follow_direct_journal is not None:
        parser.error("--follow-direct-journal cannot be combined with --direct-journal")
    if args.direct_journal is not None:
        journal_error = direct_journal_cli_error(
            live=bool(args.live),
            perception_backend=args.perception_backend,
        )
        if journal_error is not None:
            parser.error(journal_error)
        try:
            summary = run_shadowloop_direct_journal(
                args.direct_journal,
                output=args.direct_policy_log,
            )
        except FileNotFoundError as exc:
            parser.error(str(exc))
        print(json.dumps(summary, indent=2))
        return
    if args.follow_direct_journal is not None:
        follow_error = follow_direct_journal_cli_error(
            live=bool(args.live),
            perception_backend=args.perception_backend,
            journal=args.follow_direct_journal,
        )
        if follow_error is not None:
            parser.error(follow_error)
    if args.temporal_control and args.record_frames is None:
        parser.error("--temporal-control requires --record-frames")
    if args.temporal_control and args.live and args.format != "doubles":
        parser.error("acknowledged live actions currently require doubles")
    if not np.isfinite(args.capture_interval) or args.capture_interval <= 0 or args.frame_buffer_size < 1:
        parser.error("capture interval and frame buffer size must be positive")
    if not np.isfinite(args.max_frame_age) or args.max_frame_age <= 0:
        parser.error("max frame age must be positive")
    if args.record_frames is not None and args.record_frames.exists():
        parser.error("--record-frames must name a new directory; recordings are never overwritten")
    if args.marginal_shadow:
        if args.live:
            parser.error("--marginal-shadow is shadow-only and cannot be combined with --live")
        if args.format != "doubles":
            parser.error("--marginal-shadow is implemented only for doubles")
        if args.shadow_lookahead or args.live_lookahead_canary or args.live_lookahead_validation:
            parser.error("--marginal-shadow cannot be combined with another lookahead mode")
        lock_arg = args.marginal_shadow_lock.resolve()
        if not lock_arg.is_file():
            parser.error(f"marginal shadow lock does not exist: {lock_arg}")
        controller_arg = args.marginal_shadow_controller.resolve()
        if not controller_arg.is_file():
            parser.error(f"marginal shadow controller does not exist: {controller_arg}")
        try:
            lock_payload = json.loads(lock_arg.read_text(encoding="utf-8"))
            baseline_path = lock_payload.get("v3a_baseline", {}).get("path")
            typed_vocab = (lock_payload.get("contracts") or {}).get("typed_vocab")
            if typed_vocab:
                typed_path = (
                    Path(typed_vocab)
                    if Path(typed_vocab).is_absolute()
                    else _REPO_ROOT / typed_vocab
                ).resolve()
                if not typed_path.is_file():
                    parser.error(f"marginal shadow typed vocabulary does not exist: {typed_path}")
                # The recovered V3a checkpoint is contract-bearing.  Set the
                # process-wide tokenizer flags before BCPolicy is constructed;
                # otherwise the loader correctly (but unhelpfully) sees the
                # default legacy runtime and rejects the typed checkpoint.
                os.environ["POKEMON_TYPED_VOCAB"] = str(typed_path)
                os.environ["POKEMON_MECHANICS_ENCODING"] = "1"
            if args.model_path is None and baseline_path:
                args.model_path = str(
                    (Path(baseline_path) if Path(baseline_path).is_absolute() else _REPO_ROOT / baseline_path).resolve()
                )
        except (OSError, json.JSONDecodeError, AttributeError) as exc:
            parser.error(f"invalid marginal shadow lock: {exc}")
    team_contract: LiveTeamContract | None = None
    team_pool = ()
    if args.auto_team:
        if args.no_policy:
            parser.error("--auto-team cannot be combined with --no-policy")
        if args.team_id or args.team or args.team_manifest is None:
            parser.error("--auto-team requires --team-manifest and cannot combine with --team-id or --team")
        try:
            team_pool = load_live_team_pool(args.team_manifest)
        except (OSError, ValueError, KeyError) as exc:
            parser.error(f"invalid saved team pool: {exc}")
    if should_bind_live_team_manifest(args):
        manifest_path = args.team_manifest.resolve()
        if not manifest_path.is_file():
            if args.live:
                parser.error(f"--team-manifest does not exist: {manifest_path}")
            print(f"[TEAM] manifest not found ({manifest_path}); using legacy --team path")
        else:
            try:
                team_contract = load_live_team_manifest(
                    manifest_path,
                    team_id=args.team_id,
                )
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                parser.error(f"invalid live team manifest: {exc}")
            if args.team is not None and Path(args.team).resolve() != team_contract.profile_path:
                parser.error(
                    "--team disagrees with the selected live-team manifest entry: "
                    f"expected {team_contract.profile_path}, got {Path(args.team).resolve()}"
                )
            args.team = str(team_contract.profile_path)
            print(
                f"[TEAM] manifest={team_contract.manifest_path} "
                f"team_id={team_contract.team_id} "
                f"profile_sha256={team_contract.profile_sha256}"
            )
    if (
        args.marginal_shadow
        and team_contract is not None
        and team_contract.team_id == "champions_live_clams"
        and not any(row.get("team_id") == team_contract.team_id and row.get("registered_by_acknowledgement")
                    for row in json.loads(team_contract.manifest_path.read_text(encoding="utf-8"))["entries"])
        and not args.allow_dated_live_regression
    ):
        parser.error(
            "--marginal-shadow requires a current registered MB team; "
            "use --allow-dated-live-regression only for execution-regression checks"
        )
    if args.live_lookahead_canary and args.live_lookahead_validation:
        parser.error(
            "--live-lookahead-canary and --live-lookahead-validation are mutually exclusive"
        )
    live_lookahead_requested = bool(
        args.live_lookahead_canary or args.live_lookahead_validation
    )
    live_lookahead_flag = (
        "--live-lookahead-validation"
        if args.live_lookahead_validation
        else "--live-lookahead-canary"
    )
    live_lookahead_battles = 3 if args.live_lookahead_validation else 1
    if args.shadow_lookahead and args.live:
        parser.error("--shadow-lookahead is shadow-only and cannot be combined with --live")
    if args.shadow_lookahead and live_lookahead_requested:
        parser.error("shadow and live lookahead modes are mutually exclusive")
    if args.shadow_lookahead and args.no_policy:
        parser.error("--shadow-lookahead requires a loaded PPO policy")
    if args.shadow_lookahead and args.format != "doubles":
        parser.error("--shadow-lookahead is implemented only for doubles")
    if live_lookahead_requested:
        if not args.live:
            parser.error(f"{live_lookahead_flag} requires --live")
        if not args.deploy:
            parser.error(f"{live_lookahead_flag} requires --deploy")
        if args.max_battles != live_lookahead_battles:
            parser.error(
                f"{live_lookahead_flag} requires --max-battles "
                f"{live_lookahead_battles}"
            )
        if args.no_policy:
            parser.error(f"{live_lookahead_flag} requires a loaded PPO policy")
        if args.format != "doubles":
            parser.error(f"{live_lookahead_flag} is implemented only for doubles")
        if args.local_event_apply:
            parser.error(f"{live_lookahead_flag} cannot combine with --local-event-apply")
        if (
            team_contract is None
            or not args.team
            or Path(args.team).resolve() != _LIVE_LOOKAHEAD_CANARY_TEAM.resolve()
        ):
            parser.error(
                f"{live_lookahead_flag} requires the champions_live_clams entry "
                "from --team-manifest teams/live_team_manifest.json"
            )
        preview_arg = Path(
            args.preview_model_path or _DEFAULT_PREVIEW_MODELS[args.format]
        ).resolve()
        if preview_arg != _LIVE_LOOKAHEAD_CANARY_PREVIEW.resolve():
            parser.error(
                f"{live_lookahead_flag} requires the legacy preview checkpoint "
                "models/preview_model.pt"
            )
    # A human can select an action before two slow OCR/perception polls have
    # observed the command HUD. Shadow comparison cannot tap, so first-frame
    # capture is safe and avoids silently missing most turns.
    _normalize_shadow_stability(args)

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    policy: BCPolicy | PPOPolicy | None = None
    preview_policy: PreviewPolicy | None = None
    shadow_lookahead: Any | None = None
    live_lookahead_canary: LiveLookaheadCanary | None = None
    if not args.no_policy:
        from src.cv_bridge.action_executor import load_ui_coordinates

        model_path = args.model_path or _DEFAULT_BC_MODELS[args.format]
        preview_path = args.preview_model_path or _DEFAULT_PREVIEW_MODELS[args.format]

        if Path(model_path).is_file():
            policy = (
                PPOPolicy(model_path, device=device)
                if Path(model_path).suffix.lower() == ".zip"
                else BCPolicy(model_path, device=device)
            )
            model_fmt = "singles" if policy.is_singles else "doubles"
            policy_kind = policy.contract_metadata()["policy_kind"]
            print(
                f"[MODEL] {str(policy_kind).upper()} policy loaded: {model_path} "
                f"(action_space={model_fmt}, device={device})"
            )
            if model_fmt != args.format:
                print(f"[WARN] model action space '{model_fmt}' != --format '{args.format}'.")
        else:
            print(f"[WARN] BC model not found at {model_path}; running without a turn policy.")

        if Path(preview_path).is_file():
            pick_count = int(load_ui_coordinates()[args.format]["teampreview_pick_count"])
            preview_policy = PreviewPolicy(
                preview_path, battle_format=args.format, device=device, pick_count=pick_count
            )
            print(f"[MODEL] Preview policy loaded: {preview_path} (pick={pick_count}, device={device})")
        else:
            print(f"[WARN] Preview model not found at {preview_path}; team preview disabled.")

    if args.shadow_lookahead:
        if not isinstance(policy, PPOPolicy):
            parser.error("--shadow-lookahead requires a doubles MaskablePPO .zip model")
        shadow_lookahead = LiveShadowLookahead(
            BoundedLookaheadConfig(
                enabled=True,
                top_k=6,
                escape_top_k=64,
                damage_weight=0.75,
                max_policy_margin=0.35,
                activate_after_no_progress=2,
            )
        )
        print(
            "[LOOKAHEAD] shadow-only V4 adapter enabled "
            "(top_k=6, escape_top_k=64, no taps)"
        )

    if args.marginal_shadow:
        if not isinstance(policy, BCPolicy):
            parser.error("--marginal-shadow requires the recovered V3a BC checkpoint")
        try:
            shadow_lookahead = MarginalShadowAdapter(
                args.marginal_shadow_lock,
                device=device,
                top_k=args.marginal_shadow_top_k,
                max_elapsed_ms=args.marginal_shadow_max_ms,
                controller_path=args.marginal_shadow_controller,
            )
        except (OSError, ValueError, RuntimeError) as exc:
            parser.error(f"could not load marginal shadow adapter: {exc}")
        if policy.model_sha256 != shadow_lookahead.expected_v3a_sha256:
            parser.error(
                "--marginal-shadow policy checkpoint does not match the finalized V3a baseline"
            )
        print(
            "[MARGINAL_SHADOW] enabled (ordinary move requests only, no taps; "
            f"top_k={shadow_lookahead.top_k}, max_ms={shadow_lookahead.max_elapsed_ms:.1f})"
        )

    if live_lookahead_requested:
        if not isinstance(policy, PPOPolicy):
            parser.error(
                f"{live_lookahead_flag} requires a doubles MaskablePPO .zip model"
            )
        if policy.model_sha256 != _LIVE_LOOKAHEAD_CANARY_MODEL_SHA256:
            parser.error(
                f"{live_lookahead_flag} requires the exact staged V6 checkpoint "
                f"SHA-256 {_LIVE_LOOKAHEAD_CANARY_MODEL_SHA256}"
            )
        live_lookahead_canary = LiveLookaheadCanary(
            LiveShadowLookahead(
                BoundedLookaheadConfig(
                    enabled=True,
                    top_k=6,
                    escape_top_k=64,
                    damage_weight=0.75,
                    max_policy_margin=0.35,
                    activate_after_no_progress=2,
                )
            ),
            LiveLookaheadCanaryLimits(
                max_overrides=2,
                max_decisions=20,
                max_elapsed_ms=150.0,
            ),
            session_battles=live_lookahead_battles,
        )
        run_kind = "validation" if live_lookahead_battles == 3 else "canary"
        print(
            f"[LIVE_LOOKAHEAD] {live_lookahead_battles}-battle {run_kind} "
            "armed: exact V6, max 2 overrides / 20 decisions / "
            "150 ms per battle; any hard guard failure latches baseline V6 "
            "for the rest of the session"
        )

    if args.live:
        print("[LIVE] Tap execution ENABLED -- the bot will touch the device.")
    ocr_gpu = {"auto": None, "on": True, "off": False}[args.ocr_gpu]
    perception = PerceptionModule(ocr_enabled=not args.no_ocr, ocr_gpu=ocr_gpu)
    # Confirm the species recognizer at startup (and force-load the CNN now so any
    # load error surfaces here, not mid-battle). Live preview + actives all route
    # species ID through perception.sprite_matcher.
    _recognizer = perception.sprite_matcher
    if hasattr(_recognizer, "_cnn_model"):
        _recognizer._cnn_model()
    print(f"[PERCEPTION] species recognizer = {type(_recognizer).__name__}")
    print(f"[PERCEPTION] EasyOCR gpu = {perception.ocr_gpu}")
    deploy_session = None
    if args.deploy:
        deploy_metadata = None
        if team_contract is not None:
            deploy_metadata = {
                "team_contract": team_contract.as_dict(),
            }
        if live_lookahead_canary is not None:
            deploy_metadata = {
                **(deploy_metadata or {}),
                "live_lookahead_canary": {
                    **live_lookahead_canary.summary(),
                    "checkpoint_sha256": _LIVE_LOOKAHEAD_CANARY_MODEL_SHA256,
                    "team": str(_LIVE_LOOKAHEAD_CANARY_TEAM),
                    "preview_model": str(_LIVE_LOOKAHEAD_CANARY_PREVIEW),
                }
            }
        deploy_session = DeploySession.create(
            args.deploy_dir,
            battle_format=args.format,
            live=args.live,
            team_path=args.team,
            max_battles=args.max_battles,
            metadata=deploy_metadata,
        )
    event_fallback = None
    if args.local_event_model:
        event_fallback = LocalModelEventFallback(
            args.local_event_model,
            base_url=args.local_event_base_url,
            timeout=args.local_event_timeout,
            include_image=args.local_event_vision,
        )
        mode = "APPLY" if args.local_event_apply else "shadow-only"
        print(
            f"[EVENTS] local fallback={args.local_event_model} ({mode}, "
            f"vision={args.local_event_vision})"
        )
    event_pipeline = BattleEventPipeline(
        fallback=event_fallback,
        apply_fallback=args.local_event_apply,
    )
    loop = ShadowLoop(
        perception=perception,
        battle_format=args.format,
        policy=policy,
        preview_policy=preview_policy,
        shadow_lookahead=shadow_lookahead,
        live_lookahead_canary=live_lookahead_canary,
        execute_taps=args.live,
        perception_backend=getattr(args, "perception_backend", "ocr"),
        post_action_delay=args.post_action_delay,
        poll_interval=args.poll,
        tap_delay=args.tap_delay,
        party_settle=args.party_settle,
        save_screenshots=not args.no_screenshots,
        save_battle_log=not args.no_battle_log,
        screenshot_dir=args.screenshot_dir,
        screenshot_interval=args.screenshot_interval,
        screenshot_keep=args.screenshot_keep,
        stability_frames=args.stability_frames,
        deploy_session=deploy_session,
        max_battles=args.max_battles,
        event_pipeline=event_pipeline,
        team_contract=team_contract,
        team_pool=team_pool,
        frame_archive_dir=args.record_frames,
        temporal_control=args.temporal_control,
        capture_interval=args.capture_interval,
        capture_backend=args.capture_backend,
        frame_buffer_size=args.frame_buffer_size,
        max_frame_age=args.max_frame_age,
    )
    if args.follow_direct_journal is not None:
        loop.attach_direct_journal(
            args.follow_direct_journal,
            follow=True,
            stale_s=args.direct_journal_stale_s,
            startup_s=args.direct_journal_startup_s,
        )
        events = resolve_follow_journal_path(args.follow_direct_journal)
        print(
            f"[DIRECT] following {events} (recorder owns Frida attach; "
            "taps stay off; reader death rolls back to OCR)"
        )
    if args.team:
        if Path(args.team).is_file():
            loop.tracker.load_player_team_file(args.team)
            if team_contract is not None:
                startup_contract = loop.validate_configured_team()
                if startup_contract.get("status") != "ok":
                    loop.close()
                    parser.error(
                        "configured team profile does not satisfy the selected "
                        f"live-team manifest: {startup_contract}"
                    )
            # Constrain our-side active identification (sprite + nameplate OCR) to
            # this closed set of 6, so noisy reads snap to a known species.
            loop.perception.set_own_team(loop.tracker.known_team_species)
            print(
                f"[TEAM] Loaded our team from {args.team}: "
                f"{loop.tracker.known_team_species}"
            )
            if loop.perception._own_mega_to_base:
                print(
                    f"[TEAM] mega forms in closed set: "
                    f"{loop.perception._own_mega_to_base}"
                )
        else:
            print(f"[WARN] team profile not found at {args.team}; bot will likely pass.")
    elif not args.no_policy and not args.auto_team:
        print("[WARN] no --team given; our move/bench mask may be empty (bot passes).")
    loop.run(max_iterations=args.max_iters)


if __name__ == "__main__":
    main()
