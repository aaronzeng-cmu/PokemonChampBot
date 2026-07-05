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
import re
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import cv2
import numpy as np
from poke_env.data import to_id_str

from src.core.data.roster_profile import roster_species_key
from src.cv_bridge import battle_log_parser
from src.cv_bridge.action_executor import (
    ActionExecutor,
    BattleFormat,
)
from src.cv_bridge.bc_policy import BCPolicy, PreviewPolicy
from src.cv_bridge.bc_policy import PreviewPolicy as PreviewPolicy_
from src.cv_bridge.model_context_audit import (
    append_context_jsonl,
    build_context_report,
    diff_context_reports,
    format_context_report,
)
from src.cv_bridge.deploy_session import DeploySession
from src.cv_bridge.emulator_bridge import EmulatorBridge
from src.cv_bridge.perception import PerceptionModule
from src.cv_bridge.state_tracker import LiveBattleTracker

_DEFAULT_SCREENSHOT_DIR = Path("logs/cv_bridge/shadow")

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
    ):
        self.bridge = bridge if bridge is not None else EmulatorBridge()
        self.perception = perception or PerceptionModule()
        self.battle_format = battle_format
        self.tracker = tracker or LiveBattleTracker(battle_format=battle_format)
        # Always have an executor so dry-runs can show the taps we *would* send.
        self.executor = executor or ActionExecutor(battle_format=battle_format)
        self.policy = policy
        self.preview_policy = preview_policy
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
        # Rows 4-6 open the Switch in / Cancel popup above the row; wait for it
        # before tapping Switch in or the tap lands on Cancel / empty space.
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
        self._max_force_switch_attempts = 4
        self._dual_force_switch = False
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
        self.max_battles = max_battles if max_battles is not None else (
            deploy_session.max_battles if deploy_session is not None else None
        )
        self._battle_log_path_override: Path | None = None
        self._ctx_jsonl_override: Path | None = None
        self._battle_issues: list[dict[str, Any]] = []
        self._battle_intro_meta: dict[str, Any] | None = None
        self._battle_outcome: dict[str, Any] | None = None
        self._intro_logged = False
        self._results_handled = False
        self._stop_after_battles = False
        self._battles_completed = 0
        self._battle_log_started = False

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
        self._last_ctx_report: dict[str, Any] | None = None
        self._ctx_jsonl = self.screenshot_dir / "model_context.jsonl"
        # After we act, any non-menu state (animation / loading / …) sets this so we
        # never re-tap switches or re-decide until a *fresh* valid command menu.
        self._seen_post_action = False
        # Frames spent waiting for "fell for the taunt" after opponent used Taunt.
        self._taunt_wait_frames = 0
        self._max_taunt_wait_frames = 6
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

    def process_frame(self, frame: np.ndarray) -> dict[str, Any]:
        """Single iteration of the loop body (separated for testing).

        Returns a small observation summary used for debug capture.
        """
        state = self.perception.get_current_state(frame)
        if state == self._streak_state:
            self._streak_count += 1
        else:
            self._streak_state = state
            self._streak_count = 1
        stable = self._streak_count >= self.stability_frames
        if state != self._last_printed_state:
            print(f"[STATE] {state} (streak={self._streak_count})")
            self._last_printed_state = state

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
        }

        log_text: str | None = None
        # 1. Battle-log text (damage / stat changes / faints / weather).
        # OCR on any state where the log box is visible — not only after we armed
        # ``_track_log``. Gating solely on ``_track_log`` missed lines like
        # "Aggron used Meteor Beam" when a menu flicker cleared the flag.
        # Still skip TURN_DECISION / MOVE_SELECTION (timer sits on the log box).
        if state in _LOG_OCR_STATES:
            log_text = self.perception.read_battle_log(frame)
            # Apply each distinct line at most once per window: a lingering line is
            # re-OCR'd every frame, and the line can flicker out and back, so a
            # last-line-only guard would re-apply the same event.
            if (
                log_text
                and self._is_plausible_log_text(log_text)
                and log_text not in self._seen_log_texts
            ):
                self._seen_log_texts.add(log_text)
                self.last_log_text = log_text
                observation["log_text"] = log_text
                species_hints, move_hints = self._log_ocr_hints()
                refined = battle_log_parser.refine_ocr_log_text(
                    log_text,
                    species_hints=species_hints,
                    move_hints=move_hints,
                )
                event = battle_log_parser.parse_string(
                    log_text,
                    species_hints=species_hints,
                    move_hints=move_hints,
                )
                applied = False
                if event:
                    applied = self.tracker.apply_log_event(event)
                    event["_applied"] = applied
                    if (
                        event.get("type") == "move"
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
                elif refined or log_text:
                    print(f"[LOG] (unparsed) {log_text!r}")
                    self._record_issue(
                        "unparsed_log",
                        log_text,
                        state=state,
                        refined_text=refined if refined != log_text else None,
                    )
                self._append_battle_log_record(
                    {
                        "kind": "log",
                        "text": log_text,
                        "refined_text": refined if refined != log_text else None,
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
                )
                if not event:
                    continue
                applied = self.tracker.apply_log_event(event)
                event["_applied"] = applied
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

        # 2. Post-battle results: finalize logs, reset context, queue next battle.
        if state == "RESULTS" and stable and not self._results_handled:
            self._results_handled = True
            observation["results"] = self._handle_results(frame)

        # 3. Team preview (Turn 0): pick the bring slots / lead order once.
        if state == "TEAM_PREVIEW" and stable and not self.preview_processed:
            self._ensure_battle_started()
            self._decision_index = 0
            self._last_ctx_report = None
            if self.preview_policy is not None:
                observation["preview"] = self._on_preview(frame)
            else:
                # Passive observation (you play): still read teams for closed-set
                # recognition and open the log window for lead send-out lines.
                observation["preview"] = self._observe_preview(frame)
            self.preview_processed = True
        elif state != "TEAM_PREVIEW":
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
        want_decision = False
        if state == "TURN_DECISION" and stable:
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
                observation["recovery"] = self._recover_turn_decision(frame)
        elif state != "TURN_DECISION":
            if (
                state == "TARGET_SELECTION"
                and stable
                and self.turn_processed
                and self._pending_move_taps
            ):
                observation["recovery"] = self._recover_target_selection()
            elif self.turn_processed and state in {
                "ANIMATION",
                "LOADING",
                "UNKNOWN",
                "COMMUNICATING",
            }:
                # Turn inputs are done; drop retry plans so we never switch again
                # into animations / a closed menu. Do NOT clear pending taps on
                # TARGET_SELECTION — the overlay may still need a self/foe confirm.
                self._seen_post_action = True
                self._pending_turn_plan = None
                self._pending_move_taps = []
                self._turn_recover_attempts = 0
                self._target_recover_attempts = 0

        if want_decision:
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
                    return observation
                if self.tracker.taunt_resolution_pending:
                    print("[DECISION] taunt victim unresolved; deciding with current state")
                    self.tracker.taunt_resolution_pending = False
            self._taunt_wait_frames = 0

            battle_data = self.perception.extract_battle_data(frame)
            observation["perception"] = battle_data
            print(f"[PERCEPTION] {self._format_perception(battle_data)}")
            self.tracker.update_turn(battle_data)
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
            obs, masks = self.tracker.get_model_inputs(advance=advance)
            self._turn_history_advanced = True
            if self.policy is not None:
                self._decision_index += 1
                ctx_report = build_context_report(
                    self.tracker,
                    obs,
                    masks,
                    decision_index=self._decision_index,
                    advance=advance,
                    force_switch=self.tracker.needs_force_switch(),
                    policy=self.policy,
                )
                ctx_diff = diff_context_reports(self._last_ctx_report, ctx_report)
                print(format_context_report(ctx_report, ctx_diff))
                append_context_jsonl(self._ctx_jsonl, ctx_report, ctx_diff)
                self._last_ctx_report = ctx_report
                observation["model_context"] = ctx_report
            observation["decision"] = self._on_decision(obs, masks)
            self.turn_processed = True
            self._seen_post_action = False
            observation["decided"] = True

        # 4. Recovery: the move list is still open, so the move tap was lost to the
        # menu transition. Re-issue just the move/target taps (Fight already done).
        # Never recover into a move list after the turn has already left the menu.
        if state == "MOVE_SELECTION":
            if self.turn_processed and self._seen_post_action:
                observation["recovery"] = {"status": "skipped_post_turn"}
            else:
                observation["recovery"] = self._recover_move_selection()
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
                observation["force_switch"] = self._handle_party_screen(frame)
        else:
            self._force_switch_attempts = 0
            self._dual_force_switch = False
            self._party_dismiss_attempts = 0

        return observation

    def _handle_party_screen(self, frame: np.ndarray) -> dict[str, Any]:
        """Decide forced replacement vs voluntary party UI using live party HP."""
        # Summary overlay (Moves & More) blocks Switch in — dismiss it first.
        if self._party_summary_open(frame):
            return self._dismiss_party_summary()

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

        Crops a band around the party row (covers both below-row and above-row
        popup placements) and OCRs for Switch in + Cancel, tolerating common
        EasyOCR noise (``witch in``, ``@ancel``, ``iitch in``).
        """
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
        # Rows 1-3 open below; rows 4-6 flip above — cover both.
        y0 = max(0, sy - 220)
        y1 = min(h, sy + 230)
        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return False
        from src.cv_bridge.ocr_utils import read_text_lines

        text = (read_text_lines(crop, reader_fn(), min_conf=0.2) or "").lower()
        compact = re.sub(r"[^a-z]", "", text)
        has_switch = any(tok in compact for tok in ("switchin", "switch", "witchin", "iitchin"))
        has_cancel = "cancel" in compact or "ancel" in compact
        return has_switch and has_cancel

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
            self.bridge.tap(x, y)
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
            self.bridge.tap(back.x, back.y)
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
        alive = [s for s in slots if s.get("alive")]
        if not alive:
            print("[FORCE_SWITCH] party HP unreadable; cannot choose a replacement")
            return {"status": "no_alive_slots", "slots": slots}
        if self._force_switch_attempts >= self._max_force_switch_attempts:
            return {"status": "exhausted", "slots": slots}
        self._force_switch_attempts += 1
        # The party screen also lists the still-active partner; never pick a mon
        # that's already on the field. The list REORDERS as mons switch in, so the
        # row order is not the static brought order -- we read each row's sprite to
        # get the true row->species map and exclude rows whose species is currently
        # active. Falls back to brought-order, then HP matching.
        tr = self.tracker
        row_species = self.perception.read_party_species(frame)
        active_species = {
            roster_species_key(mon.species)
            for sl, mon in tr.state.mons.items()
            if sl.startswith(tr.player_side)
            and mon.active
            and mon.species
            and not mon.fainted
        }
        benchable: list[dict[str, Any]] = []
        if row_species:
            benchable = [
                s
                for s in alive
                if int(s["slot"]) in row_species
                and roster_species_key(row_species[int(s["slot"])]) not in active_species
            ]
            if benchable:
                print(f"[FORCE_SWITCH] party rows by sprite -> {row_species}")
        if not benchable:
            active_rows = tr.active_party_rows()
            benchable = [s for s in alive if int(s["slot"]) not in active_rows]
        if not benchable:
            active_hp = {
                (mon.hp, mon.max_hp)
                for sl, mon in tr.state.mons.items()
                if sl.startswith(tr.player_side)
                and mon.active
                and mon.species
                and not mon.fainted
            }
            benchable = [s for s in alive if (s.get("hp"), s.get("max_hp")) not in active_hp]
        if benchable:
            alive = benchable
        else:
            print("[FORCE_SWITCH] could not exclude on-field rows; using first alive")
        choice = int(alive[0]["slot"])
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
        if self.execute_taps:
            self._tap_switch_confirm(plan.taps, row=choice)
            time.sleep(self.post_action_delay)
        else:
            for t in plan.taps:
                print(f"  [dry-run] tap {t.label} -> ({t.x}, {t.y})")
        # Replacement sent -> reopen the window for entry hazards / abilities and
        # the opponent's ensuing action.
        self._open_log_window()
        return {
            "status": "switched" if self.execute_taps else "dry_run",
            "slot": choice,
            "attempt": self._force_switch_attempts,
            "alive": [s["slot"] for s in alive],
            "slots": slots,
            "taps": [t.label for t in plan.taps],
        }

    def _recover_move_selection(self) -> dict[str, Any] | None:
        if not self.execute_taps or not self._pending_move_taps:
            return None
        if self._move_recover_attempts >= self._max_move_recover_attempts:
            return {"status": "exhausted"}
        self._move_recover_attempts += 1
        print(
            f"[RECOVER] move list still open; re-tapping move "
            f"(attempt {self._move_recover_attempts}/{self._max_move_recover_attempts})"
        )
        self._tap_sequence(self._pending_move_taps)
        time.sleep(self.post_action_delay)
        return {"status": "retapped", "attempt": self._move_recover_attempts}

    def _recover_target_selection(self) -> dict[str, Any] | None:
        """Target overlay still open after a move confirm (Protect, spread, etc.)."""
        if not self.execute_taps or not self._pending_move_taps:
            return None
        target_taps = [t for t in self._pending_move_taps if ".target." in t.label or t.label.startswith("target.")]
        if not target_taps:
            return None
        if self._target_recover_attempts >= self._max_target_recover_attempts:
            return {"status": "target_exhausted"}
        self._target_recover_attempts += 1
        print(
            f"[RECOVER] target overlay still open; re-tapping "
            f"{target_taps[-1].label} "
            f"(attempt {self._target_recover_attempts}/{self._max_target_recover_attempts})"
        )
        self._tap_sequence([target_taps[-1]])
        time.sleep(self.post_action_delay)
        return {"status": "target_retapped", "attempt": self._target_recover_attempts}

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
        print(
            "[RECOVER] command menu still up; re-issuing turn plan "
            f"(attempt {self._turn_recover_attempts}/{self._max_turn_recover_attempts})"
        )
        self._run_plan(plan)
        return {"status": "retapped", "attempt": self._turn_recover_attempts}

    def _on_decision(self, obs: np.ndarray, masks: dict[str, np.ndarray] | None) -> dict[str, Any]:
        self._pending_turn_plan = None
        if self.policy is None:
            print(f"[DECISION] obs={obs.shape} masks={'yes' if masks else 'none'} (shadow: no policy)")
            # You are playing; arm OCR for the animations that follow your inputs.
            self._open_log_window()
            return {"skipped": "no_policy"}

        action = self.policy(obs, masks)
        if action is None:
            print("[DECISION] policy returned no action; skipping turn")
            self._open_log_window()
            return {"skipped": "no_action"}
        if isinstance(action, tuple):
            ca0, ca1 = action
        else:
            ca0, ca1 = action, None

        if masks and self.battle_format == "doubles" and isinstance(action, tuple):
            ca0 = self._maybe_upgrade_mega(ca0, "a", masks.get("slot_a"))
            ca1 = self._maybe_upgrade_mega(ca1, "b", masks.get("slot_b"))
            action = (ca0, ca1)

        switch_rows = None
        if self.battle_format == "doubles" and isinstance(action, tuple):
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
                }
            switch_rows = self._resolve_switch_rows(ca0, ca1)
            plan = self.executor.plan_turn(
                action,
                switch_rows=switch_rows,
                move_names_slot0=self._active_move_order("a"),
                move_names_slot1=self._active_move_order("b"),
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
            "executed": self.execute_taps,
        }

    def _maybe_upgrade_mega(
        self, ca: int, suffix: str, mask: np.ndarray | None
    ) -> int:
        """When we can mega and chose a damaging move, tap the mega variant instead.

        The BC model often argmaxes non-mega indices even when mega actions are
        legal; Champions requires the mega button before the move to transform.
        Setup / status moves (Calm Mind, Protect, ...) are left unchanged.
        """
        if ca <= 6 or mask is None:
            return ca
        from src.core.data.move_utils import canonical_move_list, is_status_move
        from src.doubles.battle.canonical_inference import decode_canonical_tuple
        from src.doubles.battle.move_order import decode_move_action_index, is_mega_action

        if is_mega_action(ca):
            return ca
        mon = self.tracker.state.mons.get(f"{self.tracker.player_side}{suffix}")
        if mon is None or not mon.can_mega or mon.mega or mon.terastallized:
            return ca
        try:
            decoded = decode_canonical_tuple(ca)
        except Exception:
            return ca
        if decoded.get("kind") != "move":
            return ca
        move_slot = int(decoded["move_slot"])
        moves = canonical_move_list(list(mon.moves)) if mon.moves else []
        if move_slot < 1 or move_slot > len(moves):
            return ca
        if is_status_move(moves[move_slot - 1]):
            return ca
        mega_ca = ca + 20
        if mega_ca < len(mask) and bool(mask[mega_ca]):
            move_slot2, _, mega, _tera = decode_move_action_index(mega_ca)
            if mega and move_slot2 == move_slot:
                print(
                    f"[MEGA] upgrading slot {suffix.upper()} action {ca} -> {mega_ca} "
                    f"({moves[move_slot - 1]} + mega)"
                )
                return mega_ca
        return ca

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
            return self._execute_switch_phase(int(decoded["bench_slot"]), slot)
        # Move: per-slot plan (fight -> move -> target), no pre-baked switch row.
        seq = self.executor._plan_doubles_slot(
            ca, slot=slot, move_names=self._active_move_order(suffix), switch_row=None
        )
        self._tap_sequence(seq.taps)
        return [t.label for t in seq.taps]

    def _execute_switch_phase(self, bench_slot: int, slot: int) -> list[str]:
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
            self.bridge.tap(open_tap.x, open_tap.y)
            # The party screen slides in slower than a normal submenu; wait it out so
            # the capture doesn't read the previous/animating screen.
            time.sleep(self.tap_delay + self.submenu_settle + self.party_settle)

            frame = self.bridge.get_screen()
            # A prior mis-tap may have opened Moves & More; close it so row taps
            # open Switch in / Cancel instead of another summary.
            if frame is not None and self._party_summary_open(frame):
                self._dismiss_party_summary()
                frame = self.bridge.get_screen()

            row: int | None = None
            row_species: dict[int, str] = {}
            if frame is not None and target_key:
                row_species = self.perception.read_party_species(frame)
                for r, sp in row_species.items():
                    if roster_species_key(sp) == target_key:
                        row = r
                        break
            if row is None and target_key:
                # Sprite read failed -> fall back to brought (preview-selection) order.
                brought = list(getattr(tr, "brought_ally", []) or []) or roster
                brought_keys = [roster_species_key(s) for s in brought]
                if target_key in brought_keys:
                    row = brought_keys.index(target_key) + 1
                    print(f"  [switch] sprite row not found; brought-order row {row} for {target_key}")
            if row is None:
                print(f"  [switch] could not resolve a row for bench_slot {bench_slot}; aborting slot {slot}")
                return [open_tap.label]
            print(f"  [switch] party rows -> {row_species or '<unread>'}; target {target_key} -> row {row}")
            confirm = self.executor.switch_row_confirm_taps(row)
            self._tap_switch_confirm(confirm, row=row)
            time.sleep(self.post_action_delay)
            return [open_tap.label] + [t.label for t in confirm]
        finally:
            self._switch_in_progress = False

    def _tap_switch_confirm(self, confirm: list[Any], *, row: int) -> None:
        """Tap party row until Switch in / Cancel appears, then confirm Switch in.

        A single row tap sometimes does nothing (popup never opens). We only tap
        Switch in after OCR sees the popup; otherwise we retap the mon. If a tap
        opens Moves & More instead, dismiss it and try again.
        """
        if len(confirm) < 2:
            self._tap_sequence(confirm)
            return

        select_taps, confirm_tap = confirm[:-1], confirm[-1]
        attempts = max(1, int(self.popup_select_attempts))
        popup_ready = False

        for attempt in range(1, attempts + 1):
            for t in select_taps:
                print(
                    f"  tap {t.label} -> ({t.x}, {t.y})  "
                    f"[row {row} select {attempt}/{attempts}]"
                )
                self.bridge.tap(t.x, t.y)
                time.sleep(self.tap_delay)
            time.sleep(self.popup_settle)

            frame = self.bridge.get_screen()
            if frame is None:
                print(f"  [switch] no frame after select (attempt {attempt}); retapping")
                continue

            if self._party_summary_open(frame):
                print(
                    f"  [switch] Moves & More opened instead of popup "
                    f"(attempt {attempt}); dismissing"
                )
                self._dismiss_party_summary()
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
        self.bridge.tap(confirm_tap.x, confirm_tap.y)
        time.sleep(self.tap_delay)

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
                    parts.append(f"{suffix.upper()}:{mon.species} ({hp})")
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

    def _observe_preview(self, frame: np.ndarray) -> dict[str, Any]:
        """Read team-preview sprites and arm log OCR without issuing taps.

        Used for passive log-collection runs (``--no-policy``, you play).
        """
        teams = self.perception.parse_team_preview(frame)
        ally = teams.get("ally_team", [])
        enemy = teams.get("enemy_team", [])
        self.tracker.record_team_preview(ally, enemy)
        enemy_closed = [s for s in enemy if s and s != "unknown"]
        if enemy_closed:
            self.perception.set_enemy_team(enemy_closed)
            print(f"[PREVIEW] enemy closed set -> {sorted(self.perception._enemy_team_keys)}")
        ally_closed = [s for s in ally if s and s != "unknown"]
        if ally_closed:
            self.perception.set_own_team(ally_closed)
        print(f"[PREVIEW] observe-only ally={ally} enemy={enemy}")
        self._open_log_window()
        return {"ally": ally, "enemy": enemy, "skipped": "no_preview_policy"}

    def _on_preview(self, frame: np.ndarray) -> dict[str, Any]:
        teams = self.perception.parse_team_preview(frame)
        ally = teams.get("ally_team", [])
        enemy = teams.get("enemy_team", [])
        self.tracker.record_team_preview(ally, enemy)
        # Constrain enemy-active identification to their previewed set (+ Mega/Primal
        # forms) so the 3D model isn't matched against the whole dex on the field.
        enemy_closed = [s for s in enemy if s and s != "unknown"]
        if enemy_closed:
            self.perception.set_enemy_team(enemy_closed)
            print(f"[PREVIEW] enemy closed set -> {sorted(self.perception._enemy_team_keys)}")
        try:
            slots = self.preview_policy(ally, enemy)  # type: ignore[misc]
        except Exception as exc:
            print(f"[PREVIEW] inference failed ({exc!r}); skipping preview taps")
            return {"ally": ally, "enemy": enemy, "error": repr(exc)}
        print(f"[PREVIEW] ally={ally} enemy={enemy} -> bring slots {slots}")
        # Repair garbled/unknown preview species against our known team so the
        # brought lineup (and thus the switch mask) is complete.
        ally_resolved = self.tracker.reconcile_preview_species(ally)
        brought = [ally_resolved[s - 1] for s in slots if 1 <= s <= len(ally_resolved)]
        self.tracker.record_brought_ally(brought)
        if ally_resolved != ally:
            print(f"[PREVIEW] reconciled ally -> {ally_resolved}; brought {brought}")
        plan = self.executor.plan_teampreview(slots)
        print(f"[PREVIEW] taps -> {self._format_taps(plan)}")
        self._run_plan(plan)
        # Open the log/popup window for the lead send-out: turn-0 abilities (e.g.
        # Intimidate / Drizzle) fire during the entry animation, before the first
        # TURN_DECISION closes the window again.
        self._open_log_window()
        return {
            "ally": ally,
            "enemy": enemy,
            "slots": slots,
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
        self.tracker.reset()
        self.perception.set_enemy_team([])
        self.turn_processed = False
        self.preview_processed = False
        self._decision_index = 0
        self._last_ctx_report = None
        self._turn_history_advanced = False
        self._seen_post_action = False
        self._pending_turn_plan = None
        self._pending_move_taps = []
        self._turn_recover_attempts = 0
        self._move_recover_attempts = 0
        self._target_recover_attempts = 0
        self._force_switch_attempts = 0
        self._dual_force_switch = False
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
        self._results_handled = False
        self._battle_issues = []
        self.perception.reset_log_frame_buffer()

    def _handle_results(self, frame: np.ndarray) -> dict[str, Any]:
        if self._battle_outcome is None:
            self._maybe_capture_battle_outcome(frame)
        outcome_row = self._battle_outcome
        if outcome_row is None:
            outcome_row = {
                "outcome": "loss",
                "message": None,
                "opponent": None,
                "source": "inferred",
            }
        meta: dict[str, Any] = {
            "decisions": self._decision_index,
            "intro": self._battle_intro_meta,
            "outcome": outcome_row.get("outcome"),
            "outcome_message": outcome_row.get("message"),
            "outcome_opponent": outcome_row.get("opponent"),
            "outcome_source": outcome_row.get("source"),
        }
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
        if self.execute_taps:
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
            }
        )
        self._battle_log_started = True

    def _append_battle_log_record(self, record: dict[str, Any]) -> None:
        """Append one battle-log / popup / session line to ``battle_log.jsonl``."""
        if not self.save_battle_log:
            return
        self.battle_log_path.parent.mkdir(parents=True, exist_ok=True)
        line = {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **record}
        with self.battle_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(line, default=str) + "\n")

    @staticmethod
    def _format_taps(plan: Any) -> str:
        return ", ".join(f"{t.label}({t.x},{t.y})" for t in plan.taps) or "<none>"

    @staticmethod
    def _is_submenu_opener(label: str) -> bool:
        return "fight" in label or "pokemon_switch_menu" in label or "switch.open" in label

    def _tap_sequence(self, taps: list[Any]) -> None:
        for tap in taps:
            print(f"  tap {tap.label} -> ({tap.x}, {tap.y})")
            self.bridge.tap(tap.x, tap.y)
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

    def _run_plan(self, plan: Any) -> None:
        """Execute a tap plan on the device, or print it in dry-run mode."""
        if not self.execute_taps:
            for tap in plan.taps:
                print(f"  [dry-run] tap {tap.label} -> ({tap.x}, {tap.y})")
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
            "async_capture": bool(observation.get("async_capture")),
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
        while not self._screenshot_stop.wait(self.screenshot_interval):
            try:
                frame = self.bridge.get_screen()
                if frame is None:
                    continue
                with self._screenshot_lock:
                    # Prefer a lightweight state label; full observation is only
                    # available when the main loop is idle between frames.
                    state = self._streak_state or "UNKNOWN"
                    self._save_screenshot(
                        frame,
                        {"state": state, "async_capture": True},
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
        if self.save_screenshots:
            print(
                f"Saving debug screenshots every {self.screenshot_interval:.1f}s "
                f"to {self.screenshot_dir} (background thread)"
            )
            self._start_screenshot_thread()
        iterations = 0
        try:
            while True:
                frame = self.bridge.get_screen()
                key = self._poll_hotkey()
                if key == "c":
                    cap = frame if frame is not None else self.bridge.get_screen()
                    if cap is not None:
                        self._manual_capture(cap)
                if frame is None:
                    time.sleep(self.poll_interval)
                    continue
                self.process_frame(frame)
                iterations += 1
                if self._stop_after_battles:
                    print("[DEPLOY] session complete.")
                    break
                if max_iterations is not None and iterations >= max_iterations:
                    break
                time.sleep(self.poll_interval)
        except KeyboardInterrupt:
            print("\nShadow loop stopped.")
        finally:
            self._stop_screenshot_thread()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CV shadow loop against a live battle.")
    parser.add_argument("--format", choices=["singles", "doubles"], default="doubles")
    parser.add_argument(
        "--poll",
        type=float,
        default=0.15,
        help="Seconds between perception frames. Lower = catch brief log text (faints) better.",
    )
    parser.add_argument("--max-iters", type=int, default=None, help="Stop after N frames (debug).")
    parser.add_argument("--no-ocr", action="store_true", help="Disable OCR (state only).")
    parser.add_argument(
        "--ocr-gpu",
        choices=["auto", "on", "off"],
        default="auto",
        help="EasyOCR device: 'auto' uses CUDA when available (default), 'on'/'off' force it.",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="BC transformer checkpoint (defaults to the format-appropriate model).",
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
        help="Skip loading models (pure perception/state shadow run).",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Execute taps on the device (Phase 4). Without this, decisions are dry-run only.",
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

    import torch

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    policy: BCPolicy | None = None
    preview_policy: PreviewPolicy | None = None
    if not args.no_policy:
        from src.cv_bridge.action_executor import load_ui_coordinates

        model_path = args.model_path or _DEFAULT_BC_MODELS[args.format]
        preview_path = args.preview_model_path or _DEFAULT_PREVIEW_MODELS[args.format]

        if Path(model_path).is_file():
            policy = BCPolicy(model_path, device=device)
            model_fmt = "singles" if policy.is_singles else "doubles"
            print(f"[MODEL] BC policy loaded: {model_path} (action_space={model_fmt}, device={device})")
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
        deploy_session = DeploySession.create(
            args.deploy_dir,
            battle_format=args.format,
            live=args.live,
            team_path=args.team,
            max_battles=args.max_battles,
        )
    loop = ShadowLoop(
        perception=perception,
        battle_format=args.format,
        policy=policy,
        preview_policy=preview_policy,
        execute_taps=args.live,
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
    )
    if args.team:
        if Path(args.team).is_file():
            loop.tracker.load_player_team_file(args.team)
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
    elif not args.no_policy:
        print("[WARN] no --team given; our move/bench mask may be empty (bot passes).")
    loop.run(max_iterations=args.max_iters)


if __name__ == "__main__":
    main()
