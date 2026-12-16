"""Run the live Nintendo Switch 1.3.0 read-only shadow advisor (Reg M-D).

Examples:
  # List connected cameras (verifies OBS Virtual Camera & UGREEN 25854 indices):
  python scripts/run_switch_live_advisor.py --list-cameras

  # Live Ranked testing while recording in OBS (recommended):
  #   In OBS Studio: click "Start Recording" AND "Start Virtual Camera", then run:
  python scripts/run_switch_live_advisor.py --source obs --team teams/reg_md_team.txt

  # Direct UGREEN 25854 capture (when OBS is NOT open):
  python scripts/run_switch_live_advisor.py --source ugreen --team teams/reg_md_team.txt

  # Offline replay verification on a recorded OBS .mkv battle:
  python scripts/run_switch_live_advisor.py --video "logs/switch_captures/2026-12-03 23-01-38.mkv" --no-web
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from dataclasses import replace
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cv_bridge.perception import PerceptionModule  # noqa: E402
from src.cv_bridge.switch_live_advisor import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_DEX_PATH,
    DEFAULT_LOG_ROOT,
    DEFAULT_TEAM_PATH,
    DEFAULT_TEAM_POOL_DIR,
    LatestFrameGrabber,
    SwitchBattleMemory,
    SwitchPolicyAdvisor,
    SwitchSessionLogger,
    SwitchTeamEntry,
    SwitchTeamPool,
    list_video_devices,
    load_own_team_from_export,
    load_switch_team_pool,
    read_switch_field_banner,
    read_switch_teampreview_selections,
    resolve_camera_source,
)
from src.cv_bridge.switch_damage_bridge import FormatDamageBridges, SwitchDamageBridge  # noqa: E402
from src.cv_bridge.switch_format import detect_switch_battle_format  # noqa: E402
from src.cv_bridge.switch_singles_advisor import (  # noqa: E402
    DEFAULT_SINGLES_CHECKPOINT,
    SwitchSinglesPolicyAdvisor,
    default_singles_team_path,
)
from src.cv_bridge.switch_state_machine import (  # noqa: E402
    DecisionSnapshot,
    SwitchBattleStateMachine,
    extract_frame_observation,
)

WEB_INDEX = ROOT / "web/switch_advisor/index.html"


class SharedAdvisorState:
    def __init__(self, source_name: str, model_label: str, log_dir: Path | None):
        self._lock = threading.Lock()
        self.payload: dict[str, Any] = {
            "source_name": source_name,
            "model_label": model_label,
            "log_dir_short": str(log_dir.relative_to(ROOT)) if (log_dir and log_dir.is_relative_to(ROOT)) else str(log_dir or ""),
            "signal_ok": False,
            "signal_warning": "Starting Switch 1.3.0 advisor...",
            "ui_state": "STARTING",
            "physical_screen": "STARTING",
            "choice_reason": "NONE",
            "advice_status": "idle",
            "pending_reason": None,
            "resolving_menu": None,
            "decision_rev": 0,
            "cv_ms": 0.0,
            "frames_processed": 0,
            "recommendation": None,
            "damage": None,
            "memory": {},
        }
        self._preview_jpeg: bytes | None = None
        self._catalog_bytes: bytes = b'{"species":[],"items":[],"abilities":[],"own_team":[],"team_pool":[]}'

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self.payload.update(kwargs)

    def set_catalog(self, catalog_obj: dict[str, Any]) -> None:
        body = json.dumps(catalog_obj, default=str).encode("utf-8")
        with self._lock:
            self._catalog_bytes = body

    def get_catalog_json(self) -> bytes:
        with self._lock:
            return self._catalog_bytes

    def set_preview(self, frame: np.ndarray) -> None:
        small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._lock:
                self._preview_jpeg = buf.tobytes()

    def get_json(self) -> bytes:
        with self._lock:
            return json.dumps(self.payload, default=str).encode("utf-8")

    def get_preview(self) -> bytes | None:
        with self._lock:
            return self._preview_jpeg


def build_override_catalog(
    dex: dict[str, Any],
    own_specs: list[Any],
    *,
    team_pool: SwitchTeamPool | None = None,
) -> dict[str, Any]:
    """Build searchable Reg M-D species, items, abilities, own-team, and Switch pool catalog for the HUD."""
    species_list = [
        {
            "id": sp_id,
            "name": str(entry.get("name") or sp_id.title()),
            "types": list(entry.get("types") or []),
        }
        for sp_id, entry in (dex.get("species") or {}).items()
        if isinstance(entry, dict) and entry.get("name")
    ]
    species_list.sort(key=lambda x: x["name"].lower())

    items_list = [
        {"id": it_id, "name": str(entry.get("name") or it_id.title()) if isinstance(entry, dict) else str(entry)}
        for it_id, entry in (dex.get("items") or {}).items()
        if (isinstance(entry, dict) and entry.get("name")) or (isinstance(entry, str) and entry.strip())
    ]
    items_list.sort(key=lambda x: x["name"].lower())

    abilities_list = [
        {"id": ab_id, "name": str(entry.get("name") or ab_id.title()) if isinstance(entry, dict) else str(entry)}
        for ab_id, entry in (dex.get("abilities") or {}).items()
        if (isinstance(entry, dict) and entry.get("name")) or (isinstance(entry, str) and entry.strip())
    ]
    abilities_list.sort(key=lambda x: x["name"].lower())

    own_team = [
        {
            "species_id": m.species_id,
            "species": m.species,
            "max_hp": m.max_hp,
            "item": m.item,
            "ability": m.ability,
            "moves": list(m.moves),
        }
        for m in own_specs
    ]
    return {
        "species": species_list,
        "items": items_list,
        "abilities": abilities_list,
        "own_team": own_team,
        "active_team_id": team_pool.active_id if team_pool is not None else "",
        "team_pool": team_pool.to_catalog_list() if team_pool is not None else [],
        "weathers": ["None", "Snow", "SunnyDay", "RainDance", "Sandstorm"],
        "terrains": ["None", "Grassy Terrain", "Psychic Terrain", "Electric Terrain", "Misty Terrain"],
        "side_conditions": ["Aurora Veil", "Tailwind", "Reflect", "Light Screen"],
    }


def start_web_server(
    shared: SharedAdvisorState,
    host: str,
    port: int,
    *,
    catalog_bytes: bytes | None = None,
    override_handler: Any | None = None,
    extra_get=None,
    extra_post=None,
) -> ThreadingHTTPServer:
    html_bytes = WEB_INDEX.read_bytes()
    cat_payload = catalog_bytes or b'{"species":[],"items":[],"abilities":[],"own_team":[]}'

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif path == "/api/state":
                body = shared.get_json()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/catalog":
                body = shared.get_catalog_json() if catalog_bytes is None else catalog_bytes
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/preview.jpg":
                jpg = shared.get_preview()
                if jpg is None:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            else:
                if extra_get is not None and extra_get(self, path, self.path.partition("?")[2]):
                    return
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if extra_post is not None and extra_post(self, path):
                return
            if path != "/api/override":
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()
                return
            if override_handler is None:
                err = json.dumps({"ok": False, "error": "manual_override_unavailable_in_legacy_mode"}).encode("utf-8")
                self.send_response(HTTPStatus.BAD_REQUEST)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                raw = self.rfile.read(min(length, 65536)) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8"))
                resp_obj = override_handler(payload if isinstance(payload, dict) else {})
                body = json.dumps(resp_obj, default=str).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                err = json.dumps({"ok": False, "error": str(exc)}).encode("utf-8")
                self.send_response(HTTPStatus.BAD_REQUEST)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.end_headers()
                self.wfile.write(err)

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, name="switch-advisor-http", daemon=True).start()
    return server


def process_frame(
    frame: np.ndarray,
    elapsed_s: float,
    perc: PerceptionModule,
    mem: SwitchBattleMemory,
    advisor: SwitchPolicyAdvisor,
    packed_team: str,
    logger: SwitchSessionLogger | None,
    last_rec_key: Any,
    last_kf_state: str,
    damage_bridge: SwitchDamageBridge | None = None,
    team_pool: SwitchTeamPool | None = None,
    auto_detect_team: bool = True,
    on_team_switch: Any | None = None,
) -> tuple[str, dict[str, Any] | None, Any, str, float]:
    t0 = time.perf_counter()
    res = perc.perceive(frame)
    st = res.state
    rec: dict[str, Any] | None = None

    if st == "TEAM_PREVIEW":
        tp = perc.parse_team_preview(frame)
        changed = mem.update_teampreview(elapsed_s, tp["enemy_team"])
        if tp.get("ally_team"):
            mem.update_teampreview_ally(elapsed_s, tp["ally_team"])
            if team_pool is not None and auto_detect_team and mem.tp_ally_team:
                matched, info = team_pool.match_from_preview(
                    mem.tp_ally_team,
                    current_team_id=team_pool.active_id,
                    vote_frames=len(mem.tp_ally_votes),
                )
                if matched is not None:
                    aligned = matched.reordered_for_preview(mem.tp_ally_team, dex=team_pool.dex)
                    cur_order = tuple(m.species_id for m in mem.own_specs)
                    if aligned.team_id != team_pool.active_id or aligned.species_order != cur_order:
                        reordered_only = aligned.team_id == team_pool.active_id
                        why_str = (
                            "team_preview_reorder (6/6)"
                            if reordered_only
                            else f"team_preview_auto ({info['best_exact']}/6)"
                        )
                        if on_team_switch is not None:
                            on_team_switch(aligned, info, elapsed_s, reason=why_str)
                        else:
                            team_pool.set_active_entry(aligned)
                            mem.set_own_team(
                                aligned.own_specs,
                                team_id=aligned.team_id,
                                team_label=aligned.label,
                                team_path=str(aligned.path),
                                t_s=elapsed_s,
                                reason=why_str,
                                auto_detected=True,
                            )
                            perc.set_own_team([m.species_id for m in aligned.own_specs])
                            if damage_bridge is not None:
                                damage_bridge.set_own_team(aligned.path, aligned.own_specs)
                    elif not mem.team_auto_detected:
                        mem.team_auto_detected = True
                        mem._add_event(
                            elapsed_s,
                            "team",
                            f"Confirmed team from Preview: {aligned.team_id} ({info['best_exact']}/6)",
                        )
        if changed:
            valid_enemies = [s for s in mem.enemy_team if s != "unknown"]
            perc.set_enemy_team(valid_enemies)
        # Capture user's exact 4 brought Pokémon (1-2-3-4 badges) once 4/4 are picked
        tp_cnt = res.ocr.get("teampreview") if isinstance(res.ocr, dict) else None
        if not isinstance(tp_cnt, dict) or tp_cnt.get("selected") == 4:
            sel_ids = read_switch_teampreview_selections(
                perc, frame, mem.own_specs, tp_ally_slots=mem.tp_ally_team or tp.get("ally_team")
            )
            if sel_ids:
                mem.update_teampreview_own_selections(elapsed_s, sel_ids)
        active_packed = team_pool.active.packed_team if team_pool is not None else packed_team
        if len([s for s in mem.enemy_team if s != "unknown"]) >= 4 and len(mem.tp_votes) >= 2:
            rec_key = ("TEAM_PREVIEW", mem.battle_index, mem.active_team_id, tuple(mem.enemy_team))
            if rec_key != last_rec_key:
                rec = advisor.recommend(mem, active_packed, "TEAM_PREVIEW", top_k=3)
                if rec.get("ok"):
                    last_rec_key = rec_key

    elif st == "TURN_DECISION" and not mem.battle_over:
        mem.update_active_slots(elapsed_s, st, res.ocr)
        banner = read_switch_field_banner(perc, frame)
        mem.update_field_banner(elapsed_s, banner)
        own_key = tuple((sp, mem.own_hp.get(sp, (0, 0))[0]) for sp in mem.own_actives)
        opp_key = tuple(
            (
                sp,
                mem.opp_hp.get(sp, 100)
                if mem.opp_hp_exact.get(sp, True)
                else int(round(mem.opp_hp.get(sp, 100) / 5.0) * 5),
            )
            for sp in mem.opp_actives
        )
        rec_key = (
            "TURN_DECISION",
            mem.battle_index,
            mem.turn,
            own_key,
            opp_key,
            tuple(mem.own_brought),
            tuple(sorted(mem.own_fainted)),
            tuple(sorted(mem.opp_fainted)),
            tuple(sorted(mem.own_choice_locked_move.items())),
            tuple((sp, tuple(sorted(mem.own_boosts.get(sp, {}).items()))) for sp in mem.own_actives),
            tuple((sp, tuple(sorted(mem.opp_boosts.get(sp, {}).items()))) for sp in mem.opp_actives),
            mem.own_mega_used,
            mem.weather,
            mem.terrain,
            tuple(sorted(mem.own_side_conditions)),
            mem.trick_room,
        )
        if rec_key != last_rec_key and len(mem.own_actives) >= 1 and len(mem.opp_actives) >= 1:
            rec = advisor.recommend(mem, packed_team, "TURN_DECISION", top_k=3)
            if rec.get("ok"):
                last_rec_key = rec_key

    elif st in ("MOVE_SELECTION", "TARGET_SELECTION") and not mem.battle_over:
        # During move/target picking, the player is already mid-turn for the current TURN_DECISION:
        # active Pokémon cannot change here, so keep the current recommendation locked steady
        # (prevents mid-turn recommendation jumps from dark target-overlay card crops).
        # Only seed actives if the advisor was started mid-turn before any TURN_DECISION was seen.
        mem._last_decision_t_s = elapsed_s
        if not mem.own_actives or not mem.opp_actives:
            mem.update_active_slots(elapsed_s, st, res.ocr)
            if len(mem.own_actives) >= 1 and len(mem.opp_actives) >= 1:
                rec_key = ("MID_TURN_SEED", mem.battle_index, tuple(mem.own_actives), tuple(mem.opp_actives))
                if rec_key != last_rec_key:
                    rec = advisor.recommend(mem, packed_team, "TURN_DECISION", top_k=3)
                    if rec.get("ok"):
                        last_rec_key = rec_key

    elif st == "FORCE_SWITCH" and not mem.battle_over:
        party_slots = perc.read_party_slots(frame)
        party_species = perc.read_party_species(frame)
        mem.update_party_screen(elapsed_s, party_slots, party_species)
        fnt_key = tuple(sorted(mem.own_fainted))
        rec_key = ("FORCE_SWITCH", mem.battle_index, mem.turn, fnt_key, tuple(mem.own_actives))
        if rec_key != last_rec_key and mem.own_actives and mem.opp_actives:
            rec = advisor.recommend(mem, packed_team, "FORCE_SWITCH", top_k=3)
            if rec.get("ok"):
                last_rec_key = rec_key

    elif st == "ANIMATION" or (
        st == "UNKNOWN" and (mem.in_battle or bool(mem.enemy_team)) and not mem.battle_over
    ):
        log_txt = perc.read_battle_log(frame)
        popups = perc.read_ability_item_popups(frame)
        mem.update_log_and_popups(elapsed_s, log_txt, popups)

    elif st == "RESULTS":
        if mem.in_battle:
            mem.battle_over = True
            if mem.prev_state != "RESULTS":
                mem._add_event(elapsed_s, "results", f"Battle #{mem.battle_index} finished.")

    if rec is not None and rec.get("ok") and damage_bridge is not None and damage_bridge.available:
        if rec.get("phase") == "TURN_DECISION" and mem.own_actives and mem.opp_actives:
            damage_bridge.compute(mem, rec=rec)

    dt_ms = round(1000.0 * (time.perf_counter() - t0), 1)

    if logger is not None:
        if st != mem.prev_state:
            logger.log_event("state_change", elapsed_s, prev=mem.prev_state, state=st, tpl=res.template_match, conf=round(res.state_confidence, 3), cv_ms=dt_ms)
        if st in ("TEAM_PREVIEW", "TURN_DECISION", "TARGET_SELECTION", "FORCE_SWITCH", "RESULTS") and st != last_kf_state:
            kf_name = f"b{mem.battle_index:02d}_t{int(elapsed_s):05d}s_{st}.jpg"
            logger.save_keyframe(kf_name, frame)
            last_kf_state = st
        if rec is not None and rec.get("ok"):
            logger.log_event("recommendation", elapsed_s, battle=mem.battle_index, turn=mem.turn, state=st, recommendation=rec, memory=mem.to_public_dict())

    mem.prev_state = st
    return st, rec, last_rec_key, last_kf_state, dt_ms


def _singles_preview_roster_mismatch(sm: SwitchBattleStateMachine) -> bool:
    """Require two full preview reads before blocking advice for a different team."""
    preview = set(sm.tp_ally_team)
    if len(preview) != 6 or "unknown" in preview or len(sm.tp_ally_votes) < 2:
        return False
    base_species = sm._base_species_token
    loaded = {base_species(mon.species_id) for mon in sm.own_specs}
    observed = {base_species(species) for species in preview}
    if len(loaded) != 6 or len(observed) != 6 or len(loaded & observed) > 2:
        return False
    return sum(set(vote) == preview for vote in sm.tp_ally_votes) >= 2


def process_frame_state_machine(
    frame: np.ndarray,
    elapsed_s: float,
    perc: PerceptionModule,
    sm: SwitchBattleStateMachine,
    advisor: SwitchPolicyAdvisor,
    packed_team: str,
    logger: SwitchSessionLogger | None,
    last_kf_state: str,
    damage_bridge: SwitchDamageBridge | None = None,
    team_pool: SwitchTeamPool | None = None,
    auto_detect_team: bool = True,
    on_team_switch: Any | None = None,
    singles_advisor: Any | None = None,
    singles_pool: SwitchTeamPool | None = None,
    format_mode: str = "doubles",
    on_format_change: Any | None = None,
) -> tuple[DecisionSnapshot, dict[str, Any] | None, str, float]:
    """Process one frame through the single-owner 4-slot state machine."""
    t0 = time.perf_counter()
    prev_screen = sm.physical_screen
    obs = extract_frame_observation(
        frame,
        elapsed_s,
        perc,
        sm.own_specs,
        in_battle=sm.in_battle,
        has_enemy_team=bool(sm.enemy_team),
        battle_over=sm.battle_over,
        need_midturn_seed=not any(s.has_occupant for s in sm.own_slots),
        voted_tp_ally=sm.tp_ally_team,
        brought_size=3 if sm.battle_format == "singles" else 4,
    )
    # Ranked Singles or Doubles: read once per team preview (header "Single/Double Battle").
    if format_mode == "auto":
        if obs.physical_screen == "TEAM_PREVIEW" and not getattr(sm, "_format_probe_done", False):
            fmt = detect_switch_battle_format(perc, frame)
            if fmt is not None:
                sm._format_probe_done = True
                if fmt != sm.battle_format:
                    if on_format_change is not None:
                        on_format_change(fmt, elapsed_s)
                    else:
                        sm.set_battle_format(fmt)
        elif obs.physical_screen != "TEAM_PREVIEW":
            sm._format_probe_done = False
    singles = sm.battle_format == "singles"
    if singles and singles_pool is not None:
        team_pool = singles_pool
    if obs.physical_screen == "TEAM_PREVIEW" and obs.tp_enemy_slots:
        prev_enemies = list(sm.enemy_team)
    else:
        prev_enemies = None

    snap = sm.ingest(obs)
    if prev_enemies is not None and sm.enemy_team != prev_enemies:
        valid_enemies = [s for s in sm.enemy_team if s != "unknown"]
        perc.set_enemy_team(valid_enemies)

    # Auto-detect our active team from the Switch roster pool during TEAM_PREVIEW
    if (
        obs.physical_screen == "TEAM_PREVIEW"
        and team_pool is not None
        and auto_detect_team
        and sm.tp_ally_team
    ):
        matched_entry, match_info = team_pool.match_from_preview(
            sm.tp_ally_team,
            current_team_id=team_pool.active_id,
            vote_frames=len(sm.tp_ally_votes),
        )
        if matched_entry is not None:
            aligned_entry = matched_entry.reordered_for_preview(sm.tp_ally_team, dex=team_pool.dex)
            cur_order = tuple(m.species_id for m in sm.own_specs)
            if aligned_entry.team_id != team_pool.active_id or aligned_entry.species_order != cur_order:
                reordered_only = aligned_entry.team_id == team_pool.active_id
                why_str = (
                    "team_preview_reorder (6/6)"
                    if reordered_only
                    else f"team_preview_auto ({match_info['best_exact']}/6)"
                )
                if on_team_switch is not None:
                    on_team_switch(aligned_entry, match_info, elapsed_s, reason=why_str)
                else:
                    team_pool.set_active_entry(aligned_entry)
                    sm.set_own_team(
                        aligned_entry.own_specs,
                        team_id=aligned_entry.team_id,
                        team_label=aligned_entry.label,
                        team_path=str(aligned_entry.path),
                        t_s=elapsed_s,
                        reason=why_str,
                        auto_detected=True,
                    )
                    perc.set_own_team([m.species_id for m in aligned_entry.own_specs])
                    if damage_bridge is not None:
                        damage_bridge.set_own_team(aligned_entry.path, aligned_entry.own_specs)
                if obs.tp_selected_count is None or obs.tp_selected_count == (3 if singles else 4):
                    sel_new = read_switch_teampreview_selections(
                        perc, frame, aligned_entry.own_specs, tp_ally_slots=sm.tp_ally_team,
                        count=3 if singles else 4,
                    )
                    if sel_new:
                        sm.update_teampreview_own_selections(elapsed_s, sel_new)
                valid_enemies = [s for s in sm.enemy_team if s != "unknown"]
                if len(valid_enemies) >= 4 and (len(sm.tp_votes) >= 2 or "enemy_team" in sm.manual_overrides):
                    sig = sm._compute_decision_sig("TEAM_PREVIEW")
                    sm.decision_rev += 1
                    sm._last_emitted_sig = sig
                    sm._last_decision_phase = "TEAM_PREVIEW"
                    sm._last_decision_turn = 0
                    sm.advice_status = "ready"
                    sm.pending_reason = None
                    sm.resolving_menu = None
                    snap = DecisionSnapshot(
                        battle_index=sm.battle_index,
                        turn=0,
                        decision_rev=sm.decision_rev,
                        physical_screen=obs.physical_screen,
                        choice_reason="TEAM_PREVIEW",
                        advice_status="ready",
                        should_recommend=True,
                        clear_advice=False,
                        recommend_phase="TEAM_PREVIEW",
                        acting_slots=("preview",),
                        slot_signature=sig,
                        revision_reason="team_preview_auto_switch",
                    )
            elif not sm.team_auto_detected:
                sm.team_auto_detected = True
                sm._add_event(
                    elapsed_s,
                    "team",
                    f"Confirmed team from Preview: {aligned_entry.team_id} ({match_info['best_exact']}/6)",
                )

    if (format_mode == "auto" and snap.recommend_phase == "TEAM_PREVIEW"
            and snap.should_recommend and sm._published_play is None
            and not sm.manual_overrides and len(sm.tp_votes) < 6):
        # The first frames can show partially loaded sprites. Wait for the voted
        # rows to agree with consecutive reads and the packed order after a swap.
        own_order = [m.species_id for m in sm.own_specs]
        settled = (getattr(sm, "_format_probe_done", False) and len(sm.tp_votes) >= 3
                   and sm.tp_votes[-2:] == [sm.enemy_team] * 2 and "unknown" not in sm.enemy_team
                   and (not auto_detect_team or sm.tp_ally_votes[-2:] == [own_order] * 2))
        if not settled:
            sm._last_emitted_sig = None  # retry even if the voted team itself stays the same
            sm.advice_status = "pending"
            sm.pending_reason = "waiting_for_preview_order"
            snap = replace(snap, advice_status="pending", pending_reason=sm.pending_reason,
                           should_recommend=False, clear_advice=True)

    if singles and singles_pool is not None and snap.advice_status == "ready" and _singles_preview_roster_mismatch(sm):
        sm.advice_status = "pending"
        sm.pending_reason = "Cartridge roster differs from the loaded Singles team"
        if snap.should_recommend and snap.recommend_phase == "TEAM_PREVIEW":
            print(f"[{elapsed_s:6.1f}s] [advisor] {sm.pending_reason}. Check --singles-team.", flush=True)
            if logger is not None:
                logger.log_event("singles_team_mismatch", elapsed_s, battle=sm.battle_index, observed=sm.tp_ally_team)
        snap = replace(
            snap,
            advice_status=sm.advice_status,
            pending_reason=sm.pending_reason,
            should_recommend=False,
            clear_advice=True,
        )

    active_packed = team_pool.active.packed_team if team_pool is not None else packed_team
    rec: dict[str, Any] | None = None
    if snap.should_recommend and snap.recommend_phase:
        if singles:
            rec = (singles_advisor.recommend(sm, active_packed, snap.recommend_phase, top_k=3)
                   if singles_advisor is not None and singles_pool is not None
                   else {"ok": False, "reason": "no_singles_team", "phase": snap.recommend_phase, "format": "singles"})
        else:
            rec = advisor.recommend(sm, active_packed, snap.recommend_phase, top_k=3)
        if rec.get("ok"):
            snap = sm.classify_publication(snap, rec)
            rec["decision_rev"] = snap.decision_rev
            rec["choice_reason"] = snap.choice_reason
            rec["acting_slots"] = [0] if singles else list(snap.acting_slots)
            rec["revision_reason"] = snap.revision_reason

    if rec is not None and rec.get("ok") and damage_bridge is not None and damage_bridge.available:
        if snap.recommend_phase == "TURN_DECISION" and sm.own_actives and sm.opp_actives:
            damage_bridge.compute(sm, rec=rec)

    dt_ms = round(1000.0 * (time.perf_counter() - t0), 1)
    if logger is not None:
        if obs.physical_screen != prev_screen:
            logger.log_event(
                "state_change",
                elapsed_s,
                prev=prev_screen,
                state=obs.physical_screen,
                choice_reason=snap.choice_reason,
                advice_status=snap.advice_status,
                tpl=obs.template_match,
                conf=round(obs.state_confidence, 3),
                cv_ms=dt_ms,
            )
        if (
            obs.physical_screen in ("TEAM_PREVIEW", "TURN_DECISION", "TARGET_SELECTION", "PARTY_SCREEN", "RESULTS")
            and obs.physical_screen != last_kf_state
        ):
            kf_name = f"b{sm.battle_index:02d}_t{int(elapsed_s):05d}s_{obs.physical_screen}.jpg"
            logger.save_keyframe(kf_name, frame)
            last_kf_state = obs.physical_screen
        if rec is not None and rec.get("ok"):
            logger.log_event(
                "evidence_refresh" if rec.get("evidence_refresh") else "recommendation",
                elapsed_s,
                battle=sm.battle_index,
                turn=sm.turn,
                decision_rev=snap.decision_rev,
                state=snap.recommend_phase,
                physical_screen=obs.physical_screen,
                choice_reason=snap.choice_reason,
                recommendation=rec,
                memory=sm.to_public_dict(),
            )
        elif snap.advice_status == "pending" and obs.physical_screen in ("TURN_DECISION", "PARTY_SCREEN"):
            logger.log_event(
                "advice_pending",
                elapsed_s,
                battle=sm.battle_index,
                turn=sm.turn,
                physical_screen=obs.physical_screen,
                pending_reason=snap.pending_reason,
                resolving_menu=snap.resolving_menu,
            )
        elif snap.clear_advice and prev_screen != obs.physical_screen:
            logger.log_event(
                "advice_expired",
                elapsed_s,
                battle=sm.battle_index,
                turn=sm.turn,
                physical_screen=obs.physical_screen,
                advice_status=snap.advice_status,
            )
        # The HUD shows advice only while the status is "ready". Journal every status change,
        # including ones within a run of same-screen frames, so replay scoring sees what was shown.
        if snap.advice_status != getattr(logger, "_journal_advice_status", None):
            logger.log_event(
                "advice_status",
                elapsed_s,
                battle=sm.battle_index,
                turn=sm.turn,
                decision_rev=snap.decision_rev,
                physical_screen=obs.physical_screen,
                advice_status=snap.advice_status,
                pending_reason=snap.pending_reason,
            )
            logger._journal_advice_status = snap.advice_status

    return snap, rec, last_kf_state, dt_ms


def print_recommendation(elapsed_s: float, mem: SwitchBattleMemory, rec: dict[str, Any]) -> None:
    print(
        f"\n[{elapsed_s:6.1f}s] === Battle #{mem.battle_index} | {rec['phase']} (Turn {mem.turn}) | "
        f"WinEst {rec['win_prob_pct']:.1f}% | {rec['latency_ms']}ms ===",
        flush=True,
    )
    if mem.own_actives or mem.opp_actives:
        own_trapped = getattr(mem, "own_trapped", {})
        own_s = ", ".join(
            f"{mem.own_by_id[s].species} {mem.own_hp[s][0]}/{mem.own_hp[s][1]}"
            + (f" [TRAPPED:{own_trapped[s].get('move_name', 'Trap')}]" if s in own_trapped else "")
            + (
                f" [ENCORE:{mem.move_names_by_id.get((mem.own_encore[s].get('move') or ''), '?')}]"
                if s in getattr(mem, "own_encore", {}) else ""
            )
            + (" [TAUNT]" if s in getattr(mem, "own_taunt", {}) else "")
            + (f" [PERISH:{mem.perish_count(s, is_opp=False)}]" if s in getattr(mem, "own_perish", {}) else "")
            for s in mem.own_actives if s in mem.own_by_id
        )
        opp_s = ", ".join(
            f"{s.title()} {mem.opp_hp.get(s, 100)}%"
            + (f" [PERISH:{mem.perish_count(s, is_opp=True)}]" if s in getattr(mem, "opp_perish", {}) else "")
            for s in mem.opp_actives
        )
        opp_sc = [f"Opp {sc}" for sc in sorted(getattr(mem, "opp_side_conditions", set()))]
        fields = [
            x
            for x in (
                mem.weather,
                mem.terrain,
                "Trick Room" if mem.trick_room else None,
                *sorted(mem.own_side_conditions),
                *opp_sc,
            )
            if x
        ]
        print(f"  Board: YOU[{own_s}] vs OPP[{opp_s}]" + (f" | Field: {', '.join(fields)}" if fields else ""), flush=True)
    for idx, cand in enumerate(rec.get("candidates", []), start=1):
        print(f"  #{idx} [{cand['prob']*100:5.1f}%] {cand['human']}   ({cand['command']})", flush=True)
        for warn in cand.get("protect_warnings") or []:
            w_txt = warn.get("text") if isinstance(warn, dict) else str(warn)
            if w_txt:
                print(f"      WARN: {w_txt}", flush=True)
        for note in cand.get("damage_notes") or []:
            summary = note.get("summary")
            if summary:
                print(f"      calc: {summary}", flush=True)
    alt = rec.get("non_protect_alternative")
    if isinstance(alt, dict) and alt.get("human"):
        print(
            f"  ALT (non-Protect) [{alt['prob']*100:5.1f}%] {alt['human']}   ({alt['command']})",
            flush=True,
        )
        for note in alt.get("damage_notes") or []:
            summary = note.get("summary")
            if summary:
                print(f"      calc: {summary}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list-cameras", action="store_true", help="List DirectShow cameras and exit.")
    ap.add_argument("--source", default="obs", help="Camera source: obs (OBS Virtual Camera), ugreen, auto, or index.")
    ap.add_argument("--video", type=Path, default=None, help="Replay an offline .mkv/.mp4 recording instead of a live camera.")
    ap.add_argument("--video-fps", type=float, default=1.0, help="Sampling rate (Hz) for --video offline replay.")
    ap.add_argument("--video-realtime", action="store_true", help="Pace offline replay to wall-clock time.")
    ap.add_argument("--video-start", type=float, default=0.0, help="Start --video replay at this many seconds.")
    ap.add_argument("--video-end", type=float, default=None, help="Stop --video replay after this many seconds.")
    ap.add_argument("--ui", choices=("hud", "play"), default="hud", help="Choose the dashboard to serve and open.")
    ap.add_argument("--team", type=Path, default=DEFAULT_TEAM_PATH, help="Initial Champions team Showdown export (.txt).")
    ap.add_argument(
        "--team-pool-dir",
        type=Path,
        default=DEFAULT_TEAM_POOL_DIR,
        help="Directory of Switch roster Showdown exports (.txt) for automatic Team Preview team selection.",
    )
    ap.add_argument(
        "--no-auto-team",
        action="store_true",
        help="Disable automatic own-team selection from Team Preview (always keep --team unless manually switched).",
    )
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="NativeSlotPolicyV2 checkpoint (.pt).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--poll-hz", type=float, default=3.0, help="Target live perception frequency (Hz).")
    ap.add_argument("--no-web", action="store_true", help="Disable local web HUD server.")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab.")
    ap.add_argument("--no-log", action="store_true", help="Do not write session logs/keyframes.")
    ap.add_argument("--log-dir", type=Path, default=None, help="Explicit output directory for session logs.")
    ap.add_argument("--cpu-ocr", action="store_true", help="Force EasyOCR to CPU.")
    ap.add_argument(
        "--no-damage",
        action="store_true",
        help="Disable live Battle Helper Reg M-D damage & speed calculator.",
    )
    ap.add_argument(
        "--legacy-tracker",
        action="store_true",
        help="Use legacy SwitchBattleMemory instead of the single-owner 4-slot SwitchBattleStateMachine.",
    )
    ap.add_argument("--format", choices=("auto", "doubles", "singles"), default="auto",
                    help="Ranked format: auto reads 'Single/Double Battle' at each team preview.")
    ap.add_argument("--singles-team", type=Path, default=default_singles_team_path(),
                    help="Your Singles team (Showdown export); without it Singles shows no plays.")
    ap.add_argument("--singles-checkpoint", type=Path, default=DEFAULT_SINGLES_CHECKPOINT,
                    help="Frozen Singles policy checkpoint (default: the tranche-4 reference model).")
    args = ap.parse_args()
    if args.format != "doubles" and args.legacy_tracker:
        ap.error("--format singles/auto requires the state machine and cannot be combined with --legacy-tracker")
    if args.ui == "play" and args.legacy_tracker:
        ap.error("--ui play requires the state machine and cannot be combined with --legacy-tracker")

    if args.list_cameras:
        cams = list_video_devices()
        print("Available DirectShow video devices:")
        for c in cams:
            print(f"  [{c['index']}] {c['name']}")
        return 0

    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    team_pool = load_switch_team_pool(
        primary_team_path=args.team,
        roster_dir=args.team_pool_dir,
        dex_path=DEFAULT_DEX_PATH,
    )
    active_entry = team_pool.active
    own_specs = active_entry.own_specs
    packed_team = active_entry.packed_team
    print(
        f"[advisor] Loaded Switch team pool ({len(team_pool.entries)} teams; auto-detect={'ON' if not args.no_auto_team else 'OFF'}):",
        flush=True,
    )
    for e in team_pool.entries:
        star = "*" if e.team_id == active_entry.team_id else " "
        print(
            f"  {star} [{e.team_id}] " + ", ".join(f"{m.species} ({m.max_hp})" for m in e.own_specs),
            flush=True,
        )

    advisor = SwitchPolicyAdvisor(args.checkpoint, DEFAULT_DEX_PATH, device="cpu")
    model_label = f"{args.checkpoint.parent.name} ({advisor.model_param_sha256[:8]}, pikapro {advisor.pikapro_version})"
    print(f"[advisor] Policy ready: {model_label}", flush=True)

    damage_bridge = FormatDamageBridges(SwitchDamageBridge(active_entry.path, own_specs, enabled=not args.no_damage))
    if damage_bridge.available:
        print("[advisor] Damage calculator ready: BattleHelper Reg M-D (Showdown engine worker)", flush=True)
    elif not args.no_damage:
        print(
            f"[advisor] Damage calculator unavailable ({damage_bridge._init_error}); continuing without damage calc.",
            flush=True,
        )

    perc = PerceptionModule(ocr_enabled=True, ocr_gpu=not args.cpu_ocr)
    perc.set_own_team([m.species_id for m in own_specs])
    use_sm = not args.legacy_tracker
    mem: SwitchBattleMemory = (
        SwitchBattleMemory(
            own_specs,
            dex,
            active_team_id=active_entry.team_id,
            active_team_label=active_entry.label,
            active_team_path=str(active_entry.path),
        )
        if args.legacy_tracker
        else SwitchBattleStateMachine(
            own_specs,
            dex,
            active_team_id=active_entry.team_id,
            active_team_label=active_entry.label,
            active_team_path=str(active_entry.path),
        )
    )

    source_name = str(args.video.name) if args.video else ""
    grabber: LatestFrameGrabber | None = None
    if args.video is None:
        cam_idx, source_name = resolve_camera_source(args.source)
        print(f"[advisor] Opening capture device [{cam_idx}] {source_name!r} @ 1920x1080...", flush=True)
        grabber = LatestFrameGrabber(int(cam_idx), source_name)

    log_dir: Path | None = None
    logger: SwitchSessionLogger | None = None
    if not args.no_log:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = args.log_dir or (DEFAULT_LOG_ROOT / stamp)
        logger = SwitchSessionLogger(log_dir, {
            "source_name": source_name,
            "video_path": str(args.video) if args.video else None,
            "team_path": str(active_entry.path),
            "own_team": [m.species for m in own_specs],
            "team_pool": team_pool.to_catalog_list(),
            "auto_detect_team": not args.no_auto_team,
            "tracker_mode": "legacy" if args.legacy_tracker else "state_machine_v1",
            "checkpoint": str(args.checkpoint),
            "checkpoint_file_sha256": advisor.checkpoint_file_sha256,
            "model_param_sha256": advisor.model_param_sha256,
            "model_sha256": advisor.model_sha256,
            "pikapro_version": advisor.pikapro_version,
        })
        print(f"[advisor] Session journal: {log_dir}", flush=True)

    shared = SharedAdvisorState(source_name, model_label, log_dir)
    shared.set_catalog(build_override_catalog(dex, own_specs, team_pool=team_pool))
    shared.update(memory=mem.to_public_dict())
    hooks = None
    if args.ui == "play":
        from src.switch_play.helper_view import HelperViewBuilder
        from src.switch_play.server import SwitchPlayHooks, live_frame_source

        video_mode = "replay"
        if grabber is not None:
            video_mode = "camera" if "obs virtual" in source_name.lower() else "capture_card"
        hooks = SwitchPlayHooks(
            builder=HelperViewBuilder(damage_bridge) if damage_bridge.available else None,
            shared=shared,
            web_root=ROOT / "web/switch_play",
            icon_root=ROOT / "src/cv_bridge/assets/pokemon_icons",
            video_mode=video_mode,
            camera_label=source_name if video_mode == "camera" else None,
            frame_source=live_frame_source(grabber) if grabber is not None else None,
        )
        shared.update(switch_play=hooks.status())

    state_lock = threading.Lock()
    start_mono_ref = [time.monotonic()]
    last_rec_box: list[dict[str, Any] | None] = [None]
    recs_emitted_box = [0]

    def apply_active_team(
        entry: SwitchTeamEntry,
        info: dict[str, Any] | None,
        elapsed_s: float,
        *,
        reason: str | None = None,
        auto_detected: bool = True,
    ) -> None:
        pool = singles_pool if (singles_pool is not None and entry.team_id in singles_pool.by_id
                                and mem.battle_format == "singles") else team_pool
        pool.set_active_entry(entry)
        why = reason or (
            f"team_preview_auto ({info.get('best_exact', 0)}/6)" if isinstance(info, dict) else "team_switch"
        )
        mem.set_own_team(
            entry.own_specs,
            team_id=entry.team_id,
            team_label=entry.label,
            team_path=str(entry.path),
            t_s=elapsed_s,
            reason=why,
            auto_detected=auto_detected,
        )
        perc.set_own_team([m.species_id for m in entry.own_specs])
        damage_bridge.set_own_team(entry.path, entry.own_specs)
        shared.set_catalog(build_override_catalog(dex, entry.own_specs, team_pool=pool))
        last_rec_box[0] = None
        print(
            f"\n[{elapsed_s:6.1f}s] [advisor] Active team -> [{entry.team_id}] ({why}): "
            + ", ".join(m.species for m in entry.own_specs),
            flush=True,
        )
        if logger is not None:
            logger.log_event(
                "team_switch",
                elapsed_s,
                battle=mem.battle_index,
                team_id=entry.team_id,
                team_path=str(entry.path),
                own_team=[m.species for m in entry.own_specs],
                reason=why,
                auto_detected=auto_detected,
                match_info=info,
            )

    singles_pool: SwitchTeamPool | None = None
    singles_advisor: SwitchSinglesPolicyAdvisor | None = None
    if args.format != "doubles" and use_sm:
        if args.singles_team and Path(args.singles_team).is_file():
            singles_pool = load_switch_team_pool(primary_team_path=args.singles_team, roster_dir=None,
                                                 dex_path=DEFAULT_DEX_PATH)
            singles_advisor = SwitchSinglesPolicyAdvisor(args.singles_checkpoint)
            damage_bridge.add("singles", SwitchDamageBridge(singles_pool.active.path, singles_pool.active.own_specs,
                                                            enabled=not args.no_damage, battle_format="singles"))
            print(f"[advisor] Singles ready: {singles_advisor.label} with team "
                  + ", ".join(m.species for m in singles_pool.active.own_specs), flush=True)
        else:
            print(f"[advisor] No Singles team at {args.singles_team}: Singles battles show no plays", flush=True)

    def apply_format(fmt: str, elapsed_s: float) -> None:
        """Switch between Ranked Singles and Doubles (team, perception, catalog follow the format)."""
        if fmt == mem.battle_format:
            return
        mem.set_battle_format(fmt)
        damage_bridge.select(fmt)
        pool = singles_pool if fmt == "singles" else team_pool
        if pool is not None:
            apply_active_team(pool.active, None, elapsed_s, reason=f"format_{fmt}", auto_detected=False)
        shared.update(battle_format=fmt)
        print(f"[{elapsed_s:6.1f}s] [advisor] Battle format -> {fmt}", flush=True)

    if args.format == "singles" and use_sm:
        apply_format("singles", 0.0)

    def handle_manual_override(payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(mem, SwitchBattleStateMachine):
            return {"ok": False, "error": "manual_override_requires_state_machine"}
        with state_lock:
            elapsed_s = max(0.0, time.monotonic() - start_mono_ref[0])
            is_singles = mem.battle_format == "singles"
            active_pool = singles_pool if is_singles else team_pool
            active_advisor = singles_advisor if is_singles else advisor
            if active_pool is None or active_advisor is None:
                return {"ok": False, "error": "no_singles_team"}
            if str(payload.get("action") or "") == "select_team":
                tid = str(payload.get("team_id") or "").strip()
                if tid not in active_pool.by_id:
                    return {"ok": False, "error": f"unknown_team_id:{tid}"}
                entry = active_pool.by_id[tid]
                apply_active_team(entry, None, elapsed_s, reason="manual_hud", auto_detected=False)
                rec: dict[str, Any] | None = None
                phase_now = (
                    "TEAM_PREVIEW"
                    if mem.physical_screen == "TEAM_PREVIEW"
                    else ("FORCE_SWITCH" if mem.choice_reason == "FORCE_SWITCH" else "TURN_DECISION")
                )
                can_rec = (
                    (phase_now == "TEAM_PREVIEW" and len([s for s in mem.enemy_team if s != "unknown"]) >= 4)
                    or (phase_now != "TEAM_PREVIEW" and bool(mem.own_actives) and bool(mem.opp_actives))
                )
                if can_rec:
                    mem.decision_rev += 1
                    rec = active_advisor.recommend(mem, active_pool.active.packed_team, phase_now, top_k=3)
                    if rec.get("ok"):
                        rec["decision_rev"] = mem.decision_rev
                        rec["choice_reason"] = mem.choice_reason
                        rec["revision_reason"] = "manual_team_switch"
                        last_rec_box[0] = rec
                        recs_emitted_box[0] += 1
                        print_recommendation(elapsed_s, mem, rec)
                damage_payload = None
                if damage_bridge.available and not mem.battle_over and mem.own_actives and mem.opp_actives:
                    damage_payload = damage_bridge.compute(mem, rec=last_rec_box[0])
                shared.update(
                    decision_rev=mem.decision_rev,
                    recommendation=last_rec_box[0],
                    damage=damage_payload,
                    memory=mem.to_public_dict(),
                )
                if hooks is not None:
                    hooks.after_update(mem, physical_screen=mem.physical_screen)
                return {"ok": True, "team_switched": True, "state": json.loads(shared.get_json().decode("utf-8"))}

            prev_enemies = list(mem.enemy_team)
            snap = mem.apply_manual_override(payload, t_s=elapsed_s)
            if mem.enemy_team != prev_enemies:
                perc.set_enemy_team([s for s in mem.enemy_team if s != "unknown"])
            rec = None
            if snap.should_recommend and snap.recommend_phase:
                rec = active_advisor.recommend(mem, active_pool.active.packed_team, snap.recommend_phase, top_k=3)
                if rec.get("ok"):
                    rec["decision_rev"] = snap.decision_rev
                    rec["choice_reason"] = snap.choice_reason
                    rec["acting_slots"] = [0] if is_singles else list(snap.acting_slots)
                    rec["revision_reason"] = "manual_override"
                    last_rec_box[0] = rec
                    recs_emitted_box[0] += 1
            active_rec = rec if (rec is not None and rec.get("ok")) else last_rec_box[0]
            damage_payload = None
            if damage_bridge.available and not mem.battle_over and mem.own_actives and mem.opp_actives:
                damage_payload = damage_bridge.compute(mem, rec=active_rec)
            if rec is not None and rec.get("ok"):
                print_recommendation(elapsed_s, mem, rec)
            if logger is not None:
                logger.log_event(
                    "manual_override",
                    elapsed_s,
                    battle=mem.battle_index,
                    turn=mem.turn,
                    decision_rev=snap.decision_rev,
                    payload=payload,
                    manual_overrides=dict(mem.manual_overrides),
                )
                if rec is not None and rec.get("ok"):
                    logger.log_event(
                        "recommendation",
                        elapsed_s,
                        battle=mem.battle_index,
                        turn=mem.turn,
                        decision_rev=snap.decision_rev,
                        state=snap.recommend_phase,
                        physical_screen=snap.physical_screen,
                        choice_reason=snap.choice_reason,
                        recommendation=rec,
                        memory=mem.to_public_dict(),
                    )
            shared.update(
                physical_screen=snap.physical_screen,
                choice_reason=snap.choice_reason,
                advice_status=snap.advice_status,
                pending_reason=snap.pending_reason,
                resolving_menu=snap.resolving_menu,
                decision_rev=snap.decision_rev,
                recommendation=None if snap.advice_status in ("pending", "expired", "idle") else last_rec_box[0],
                damage=damage_payload,
                memory=mem.to_public_dict(),
            )
            if hooks is not None:
                hooks.after_update(mem, physical_screen=mem.physical_screen)
            return {"ok": True, "state": json.loads(shared.get_json().decode("utf-8"))}

    server: ThreadingHTTPServer | None = None
    if not args.no_web:
        server = start_web_server(
            shared,
            args.host,
            args.port,
            catalog_bytes=None,
            override_handler=handle_manual_override if use_sm else None,
            extra_get=hooks.handle_get if hooks is not None else None,
            extra_post=hooks.handle_post if hooks is not None else None,
        )
        url = f"http://{args.host}:{args.port}"
        print(f"[advisor] Live side-monitor dashboard: {url}", flush=True)
        if hooks is not None:
            url += "/play/"
            print(f"[advisor] Switch Play window: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)

    last_rec_key: Any = None
    last_kf_state = ""
    frames_processed = 0

    try:
        if args.video is not None:
            cap = cv2.VideoCapture(str(args.video))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {args.video}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
            step = max(1, int(round(fps / max(args.video_fps, 0.1))))
            idx = 0
            if args.video_start > 0:
                idx = int(round(args.video_start * fps / step)) * step
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            if args.video_realtime:
                start_wall = time.monotonic()
                relay_step = max(1, round(fps / 15))
            while not (hooks is not None and hooks.stop_requested()) and cap.grab():
                if args.video_realtime:
                    delay = start_wall + idx / fps - time.monotonic()
                    if delay > 0:
                        if hooks is None:
                            time.sleep(delay)
                        elif hooks.wait_for_stop(delay):
                            break
                if idx % step != 0:
                    if args.video_realtime and hooks is not None and idx % relay_step == 0:
                        ok, display_frame = cap.retrieve()
                        if ok and display_frame is not None:
                            hooks.set_replay_frame(display_frame)
                    idx += 1
                    continue
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                elapsed_s = idx / fps
                if args.video_end is not None and elapsed_s > args.video_end:
                    break
                if use_sm:
                    assert isinstance(mem, SwitchBattleStateMachine)
                    with state_lock:
                        snap, rec, last_kf_state, dt_ms = process_frame_state_machine(
                            frame,
                            elapsed_s,
                            perc,
                            mem,
                            advisor,
                            team_pool.active.packed_team,
                            logger,
                            last_kf_state,
                            damage_bridge=damage_bridge,
                            team_pool=team_pool,
                            auto_detect_team=not args.no_auto_team,
                            on_team_switch=apply_active_team,
                            singles_advisor=singles_advisor,
                            singles_pool=singles_pool,
                            format_mode=args.format,
                            on_format_change=apply_format,
                        )
                        st = snap.physical_screen
                        if snap.clear_advice:
                            last_rec_box[0] = None
                        if rec is not None and rec.get("ok"):
                            last_rec_box[0] = rec
                            if not rec.get("evidence_refresh"):
                                recs_emitted_box[0] += 1
                                print_recommendation(elapsed_s, mem, rec)
                        visible_rec = None if snap.advice_status in ("pending", "expired", "idle") else last_rec_box[0]
                        damage_payload = None
                        if damage_bridge.available:
                            if st in ("TEAM_PREVIEW", "RESULTS") or mem.battle_over:
                                damage_bridge.clear_cache()
                            elif st in ("TURN_DECISION", "MOVE_SELECTION", "TARGET_SELECTION", "PARTY_SCREEN") and mem.own_actives and mem.opp_actives:
                                damage_payload = damage_bridge.compute(mem, rec=visible_rec)
                            elif st == "ANIMATION":
                                damage_payload = damage_bridge.last_payload
                        shared.update(
                            signal_ok=True,
                            signal_warning=None,
                            ui_state=st,
                            physical_screen=snap.physical_screen,
                            choice_reason=snap.choice_reason,
                            advice_status=snap.advice_status,
                            pending_reason=snap.pending_reason,
                            resolving_menu=snap.resolving_menu,
                            decision_rev=snap.decision_rev,
                            cv_ms=dt_ms,
                            frames_processed=frames_processed + 1,
                            recommendation=visible_rec,
                            damage=damage_payload,
                            memory=mem.to_public_dict(),
                        )
                        if hooks is not None:
                            hooks.after_update(mem, physical_screen=st)
                else:
                    st, rec, last_rec_key, last_kf_state, dt_ms = process_frame(
                        frame,
                        elapsed_s,
                        perc,
                        mem,
                        advisor,
                        team_pool.active.packed_team,
                        logger,
                        last_rec_key,
                        last_kf_state,
                        damage_bridge=damage_bridge,
                        team_pool=team_pool,
                        auto_detect_team=not args.no_auto_team,
                        on_team_switch=apply_active_team,
                    )
                    if rec is not None and rec.get("ok"):
                        last_rec_box[0] = rec
                        recs_emitted_box[0] += 1
                        print_recommendation(elapsed_s, mem, rec)
                    damage_payload = None
                    if damage_bridge.available:
                        if st in ("TEAM_PREVIEW", "RESULTS") or mem.battle_over:
                            damage_bridge.clear_cache()
                        elif st in ("TURN_DECISION", "MOVE_SELECTION", "TARGET_SELECTION", "FORCE_SWITCH") and mem.own_actives and mem.opp_actives:
                            damage_payload = damage_bridge.compute(mem, rec=last_rec_box[0])
                        elif st == "ANIMATION":
                            damage_payload = damage_bridge.last_payload
                    shared.update(
                        signal_ok=True, signal_warning=None, ui_state=st,
                        cv_ms=dt_ms, frames_processed=frames_processed + 1,
                        recommendation=last_rec_box[0], damage=damage_payload, memory=mem.to_public_dict(),
                    )
                if hooks is not None:
                    hooks.set_replay_frame(frame)
                frames_processed += 1
                idx += 1
            cap.release()
            print(
                f"\n[advisor] Offline replay complete: {frames_processed} frames, "
                f"{recs_emitted_box[0]} recommendations, mega_used={mem.own_mega_used}, "
                f"weather={mem.weather}, terrain={mem.terrain}, opp_moves={mem.opp_revealed_moves}",
                flush=True,
            )
            return 0

        # Live capture loop
        assert grabber is not None
        start_mono = time.monotonic()
        start_mono_ref[0] = start_mono
        min_interval = 1.0 / max(args.poll_hz, 0.5)
        print("[advisor] Live Switch 1.3.0 shadow loop running (Ctrl+C to stop).", flush=True)
        while not (hooks is not None and hooks.stop_requested()):
            loop_t0 = time.monotonic()
            frame, _ts, _count = grabber.read_latest()
            elapsed_s = loop_t0 - start_mono
            if frame is None:
                shared.update(
                    signal_ok=False,
                    signal_warning=f"Waiting for frames from {source_name!r}...",
                    ui_state="NO_SIGNAL",
                )
                time.sleep(0.25)
                continue

            # Detect blank/idle signal (Switch asleep or OBS Virtual Camera not started yet)
            if float(frame.std()) < 2.5:
                shared.update(
                    signal_ok=False,
                    signal_warning=f"Blank signal on {source_name!r}. Check Switch HDMI / click 'Start Virtual Camera' in OBS.",
                    ui_state="IDLE_SIGNAL",
                )
                shared.set_preview(frame)
                time.sleep(0.35)
                continue

            if use_sm:
                assert isinstance(mem, SwitchBattleStateMachine)
                with state_lock:
                    snap, rec, last_kf_state, dt_ms = process_frame_state_machine(
                        frame,
                        elapsed_s,
                        perc,
                        mem,
                        advisor,
                        team_pool.active.packed_team,
                        logger,
                        last_kf_state,
                        damage_bridge=damage_bridge,
                        team_pool=team_pool,
                        auto_detect_team=not args.no_auto_team,
                        on_team_switch=apply_active_team,
                        singles_advisor=singles_advisor,
                        singles_pool=singles_pool,
                        format_mode=args.format,
                        on_format_change=apply_format,
                    )
                    st = snap.physical_screen
                    if snap.clear_advice:
                        last_rec_box[0] = None
                    if rec is not None and rec.get("ok"):
                        last_rec_box[0] = rec
                        if not rec.get("evidence_refresh"):
                            recs_emitted_box[0] += 1
                            print_recommendation(elapsed_s, mem, rec)
                    frames_processed += 1
                    visible_rec = None if snap.advice_status in ("pending", "expired", "idle") else last_rec_box[0]
                    damage_payload = None
                    if damage_bridge.available:
                        if st in ("TEAM_PREVIEW", "RESULTS") or mem.battle_over:
                            damage_bridge.clear_cache()
                        elif st in ("TURN_DECISION", "MOVE_SELECTION", "TARGET_SELECTION", "PARTY_SCREEN") and mem.own_actives and mem.opp_actives:
                            damage_payload = damage_bridge.compute(mem, rec=visible_rec)
                        elif st == "ANIMATION":
                            damage_payload = damage_bridge.last_payload
                    shared.update(
                        signal_ok=True,
                        signal_warning=None,
                        ui_state=st,
                        physical_screen=snap.physical_screen,
                        choice_reason=snap.choice_reason,
                        advice_status=snap.advice_status,
                        pending_reason=snap.pending_reason,
                        resolving_menu=snap.resolving_menu,
                        decision_rev=snap.decision_rev,
                        cv_ms=dt_ms,
                        frames_processed=frames_processed,
                        recommendation=visible_rec,
                        damage=damage_payload,
                        memory=mem.to_public_dict(),
                    )
                    if hooks is not None:
                        hooks.after_update(mem, physical_screen=st)
            else:
                st, rec, last_rec_key, last_kf_state, dt_ms = process_frame(
                    frame,
                    elapsed_s,
                    perc,
                    mem,
                    advisor,
                    team_pool.active.packed_team,
                    logger,
                    last_rec_key,
                    last_kf_state,
                    damage_bridge=damage_bridge,
                    team_pool=team_pool,
                    auto_detect_team=not args.no_auto_team,
                    on_team_switch=apply_active_team,
                )
                frames_processed += 1
                if rec is not None and rec.get("ok"):
                    last_rec_box[0] = rec
                    recs_emitted_box[0] += 1
                    print_recommendation(elapsed_s, mem, rec)
                damage_payload = None
                if damage_bridge.available:
                    if st in ("TEAM_PREVIEW", "RESULTS") or mem.battle_over:
                        damage_bridge.clear_cache()
                    elif st in ("TURN_DECISION", "MOVE_SELECTION", "TARGET_SELECTION", "FORCE_SWITCH") and mem.own_actives and mem.opp_actives:
                        damage_payload = damage_bridge.compute(mem, rec=last_rec_box[0])
                    elif st == "ANIMATION":
                        damage_payload = damage_bridge.last_payload
                shared.update(
                    signal_ok=True, signal_warning=None, ui_state=st,
                    cv_ms=dt_ms, frames_processed=frames_processed,
                    recommendation=last_rec_box[0], damage=damage_payload, memory=mem.to_public_dict(),
                )
            shared.set_preview(frame)

            sleep_s = min_interval - (time.monotonic() - loop_t0)
            if sleep_s > 0:
                time.sleep(sleep_s)
        return 0

    except KeyboardInterrupt:
        print("\n[advisor] Stopped by user.", flush=True)
        return 0
    finally:
        if hooks is not None and hooks.stop_requested():
            print("[advisor] Shutdown requested by the play window.", flush=True)
        damage_bridge.close()
        if grabber is not None:
            grabber.close()
        if logger is not None:
            logger.close()
        if server is not None:
            server.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
