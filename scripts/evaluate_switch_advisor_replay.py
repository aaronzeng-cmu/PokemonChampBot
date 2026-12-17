"""Offline Switch 1.3.0 advisor replay scorecard: Legacy vs Single-Owner State Machine.

Evaluates BOTH the legacy ``SwitchBattleMemory`` tracker and the candidate
``SwitchBattleStateMachine`` on the exact same video frames, timestamps, and detector
outputs across the video-verified decision benchmark
(``tests/fixtures/switch_advisor/labeled_decisions_v1.json``), including high-cadence
(2-4 Hz) dense probes around the Dec 5 dropout windows and deterministic synthetic
perturbation controls.

Outputs a transparent JSON scorecard (default:
``docs/evidence/switch-advisor-replay-scorecard.json``) with per-phase coverage,
wrong-slot / fabricated-pass / illegal-target / voluntary-FORCE_SWITCH / stale-advice
counts, field accuracies, confusion matrices, first-divergence log, latency p50/p95/p99,
dual checkpoint hashes, and explicit dev-vs-acceptance qualification status.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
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
    DEFAULT_TEAM_PATH,
    OwnMonSpec,
    SwitchBattleMemory,
    SwitchPolicyAdvisor,
    load_own_team_from_export,
    read_switch_field_banner,
    read_switch_teampreview_selections,
)
from src.cv_bridge.switch_state_machine import (  # noqa: E402
    FrameObservation,
    refresh_decision_evidence,
    PartyRowObservation,
    SlotObservation,
    SwitchBattleStateMachine,
    _detect_highlighted_party_row,
    _slot_obs_from_dict,
    detect_ally_card_present,
    detect_opp_card_present,
    detect_party_back_button,
    detect_party_opp_fainted_indices,
    detect_party_opp_hp_percents,
    detect_party_row_active,
    read_party_selected_move_pp,
)

DEFAULT_BENCHMARK = ROOT / "tests/fixtures/switch_advisor/labeled_decisions_v1.json"
DEFAULT_INVENTORY = ROOT / "tests/fixtures/switch_advisor/session_inventory.json"
DEFAULT_OUT = ROOT / "docs/evidence/switch-advisor-replay-scorecard.json"
DEFAULT_SPECIES_CNN = ROOT / "src/cv_bridge/assets/species_cls.pt"


def _sha256_file(path: Path) -> str | None:
    if not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return round(float(np.percentile(arr, pct)), 2)


def _extract_opp_targets_from_command(cmd: str) -> list[int]:
    """Extract targeted opponent physical slot indices (1 or 2) from a Showdown/pikapro command."""
    targets: list[int] = []
    for part in cmd.split(","):
        toks = part.strip().split()
        if len(toks) >= 3 and toks[0] == "move":
            for tok in toks[2:]:
                if tok in ("+1", "1"):
                    targets.append(1)
                elif tok in ("+2", "2"):
                    targets.append(2)
    return targets


def _command_pass_slots(cmd: str) -> list[int]:
    """Return 0-based ally slot indices that issued 'pass' in a joint command."""
    out: list[int] = []
    for idx, part in enumerate(cmd.split(",")):
        toks = part.strip().split()
        if toks and toks[0] == "pass":
            out.append(idx)
    return out


def _plan_target_frames(
    total_frames: int,
    fps: float,
    base_hz: float,
    dense_windows: list[dict[str, Any]],
) -> list[int]:
    """Compute sorted unique frame indices covering base_hz plus dense probe windows."""
    targets: set[int] = set()
    base_step = max(1, int(round(fps / max(base_hz, 0.1))))
    for fidx in range(0, total_frames, base_step):
        targets.add(fidx)
    for win in dense_windows:
        start_f = max(0, int(round(float(win["start_s"]) * fps)))
        end_f = min(total_frames - 1, int(round(float(win["end_s"]) * fps)))
        step = max(1, int(round(fps / max(float(win.get("hz", 2.0)), 0.1))))
        for fidx in range(start_f, end_f + 1, step):
            targets.add(fidx)
    return sorted(targets)


def _snapshot_slots_legacy(mem: SwitchBattleMemory) -> dict[str, dict[str, Any]]:
    """Represent legacy list-based memory in the fixed 4-slot schema for fair comparison."""
    out: dict[str, dict[str, Any]] = {}
    for idx, key in ((0, "ally_a"), (1, "ally_b")):
        if idx < len(mem.own_actives):
            sp = mem.own_actives[idx]
            hp, mx = mem.own_hp.get(sp, (None, None))
            out[key] = {
                "status": "OCCUPIED",
                "species_id": sp,
                "hp": hp,
                "max_hp": mx,
            }
        else:
            out[key] = {
                "status": "CONFIRMED_VACANT" if len(mem.own_actives) == 1 else "UNINITIALIZED",
                "species_id": None,
                "hp": None,
                "max_hp": None,
            }
    for idx, key in ((0, "opp_a"), (1, "opp_b")):
        if idx < len(mem.opp_actives):
            sp = mem.opp_actives[idx]
            out[key] = {
                "status": "OCCUPIED",
                "species_id": sp,
                "hp_pct": mem.opp_hp.get(sp, 100),
            }
        else:
            out[key] = {
                "status": "CONFIRMED_VACANT" if len(mem.opp_actives) == 1 else "UNINITIALIZED",
                "species_id": None,
                "hp_pct": None,
            }
    return out


def _snapshot_slots_sm(sm: SwitchBattleStateMachine) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    carried = sm._own_hp_unread_this_turn() if sm.choice_reason == "TURN_DECISION" else []
    for idx, key in ((0, "ally_a"), (1, "ally_b")):
        sl = sm.own_slots[idx]
        hp, mx = sm.own_hp.get(sl.species_id, (None, None)) if sl.species_id else (None, None)
        out[key] = {
            "status": sl.status,
            "species_id": sl.species_id,
            "hp": hp,
            "max_hp": mx,
            "hp_carried": sl.species_id in carried,
        }
    for idx, key in ((0, "opp_a"), (1, "opp_b")):
        sl = sm.opp_slots[idx]
        out[key] = {
            "status": sl.status,
            "species_id": sl.species_id,
            "hp_pct": sm.opp_hp.get(sl.species_id, 100) if sl.species_id else None,
        }
    return out


def _build_shared_frame_bundle(
    frame: np.ndarray,
    t_s: float,
    perc: PerceptionModule,
    own_specs: list[OwnMonSpec],
    *,
    any_in_battle: bool,
    any_has_enemy: bool,
    any_not_over: bool,
) -> tuple[dict[str, Any], FrameObservation, float]:
    """Run perception detectors ONCE per frame and return both legacy raw dict and FrameObservation."""
    t0 = time.perf_counter()
    res = perc.perceive(frame)
    st = res.state
    ocr = res.ocr if isinstance(res.ocr, dict) else {}
    physical_screen = "PARTY_SCREEN" if st == "FORCE_SWITCH" else st

    tp_enemy: list[str] | None = None
    tp_own_sel: list[str] | None = None
    tp_selected_count: int | None = None
    field_banner: dict[str, Any] | None = None
    raw_party_slots: list[dict[str, Any]] = []
    raw_party_species: dict[int, str] = {}
    party_rows: list[PartyRowObservation] = []
    party_has_back = False
    party_move_pp: dict[str, dict[str, tuple[int, int]]] = {}
    party_opp_fainted_indices: list[int] = []
    party_opp_hp_percents: dict[int, int] = {}
    log_text: str | None = None
    popups: list[dict[str, Any]] = []
    own_slots: tuple[SlotObservation | None, SlotObservation | None] = (None, None)
    opp_slots: tuple[SlotObservation | None, SlotObservation | None] = (None, None)

    if st == "TEAM_PREVIEW":
        tp = perc.parse_team_preview(frame)
        tp_enemy = list(tp.get("enemy_team") or [])
        tp_cnt = ocr.get("teampreview") if isinstance(ocr, dict) else None
        if isinstance(tp_cnt, dict) and tp_cnt.get("selected") is not None:
            tp_selected_count = int(tp_cnt["selected"])
        if tp_selected_count is None or tp_selected_count == 4:
            tp_own_sel = read_switch_teampreview_selections(perc, frame, own_specs)

    elif st == "TURN_DECISION" and any_not_over:
        oa_present = detect_ally_card_present(perc, frame, 0)
        ob_present = detect_ally_card_present(perc, frame, 1)
        pa_present = detect_opp_card_present(perc, frame, 0)
        pb_present = detect_opp_card_present(perc, frame, 1)
        own_slots = (
            _slot_obs_from_dict(0, "own", ocr.get("player_slot_a"), card_present=oa_present),
            _slot_obs_from_dict(1, "own", ocr.get("player_slot_b"), card_present=ob_present),
        )
        opp_slots = (
            _slot_obs_from_dict(0, "opp", ocr.get("opp_slot_a"), card_present=pa_present),
            _slot_obs_from_dict(1, "opp", ocr.get("opp_slot_b"), card_present=pb_present),
        )
        field_banner = read_switch_field_banner(perc, frame)

    elif st in ("MOVE_SELECTION", "TARGET_SELECTION") and any_not_over:
        own_slots = (
            _slot_obs_from_dict(0, "own", ocr.get("player_slot_a"), card_present=True),
            _slot_obs_from_dict(1, "own", ocr.get("player_slot_b"), card_present=True),
        )
        opp_slots = (
            _slot_obs_from_dict(0, "opp", ocr.get("opp_slot_a"), card_present=True),
            _slot_obs_from_dict(1, "opp", ocr.get("opp_slot_b"), card_present=True),
        )

    elif st == "FORCE_SWITCH" and any_not_over:
        raw_party_slots = perc.read_party_slots(frame)
        raw_party_species = perc.read_party_species(frame)
        by_id = {m.species_id: m for m in own_specs}
        for row in raw_party_slots:
            s_idx = int(row["slot"])
            sp = raw_party_species.get(s_idx)
            if sp and sp in by_id:
                party_rows.append(
                    PartyRowObservation(
                        slot_index=s_idx,
                        species_id=sp,
                        hp=int(row["hp"]),
                        max_hp=int(row["max_hp"]),
                        is_active_card=detect_party_row_active(frame, s_idx),
                    )
                )
        party_has_back = detect_party_back_button(frame)
        party_opp_fainted_indices = detect_party_opp_fainted_indices(frame)
        party_opp_hp_percents = detect_party_opp_hp_percents(frame)
        hi_row = _detect_highlighted_party_row(frame)
        if hi_row is not None and hi_row in raw_party_species:
            hi_sp = raw_party_species[hi_row]
            if hi_sp in by_id:
                pp_map = read_party_selected_move_pp(perc, frame, by_id[hi_sp])
                if pp_map:
                    party_move_pp[hi_sp] = pp_map

    elif st == "ANIMATION" or (st == "UNKNOWN" and (any_in_battle or any_has_enemy) and any_not_over):
        log_text = perc.read_battle_log(frame)
        popups = perc.read_ability_item_popups(frame)

    obs = FrameObservation(
        t_s=t_s,
        physical_screen=physical_screen,
        state_confidence=float(res.state_confidence),
        template_match=str(res.template_match),
        own_slots=own_slots,
        opp_slots=opp_slots,
        tp_enemy_slots=tp_enemy,
        tp_own_selected=tp_own_sel,
        tp_selected_count=tp_selected_count,
        party_rows=party_rows,
        party_has_back_button=party_has_back,
        party_move_pp=party_move_pp,
        party_opp_fainted_indices=party_opp_fainted_indices,
        party_opp_hp_percents=party_opp_hp_percents,
        log_text=log_text,
        popups=popups,
        field_banner=field_banner,
    )
    obs = refresh_decision_evidence(perc, frame, obs)
    cv_ms = round(1000.0 * (time.perf_counter() - t0), 2)
    bundle = {
        "t_s": t_s,
        "raw_state": st,
        "ocr": ocr,
        "tp_enemy": tp_enemy,
        "tp_own_sel": tp_own_sel,
        "field_banner": field_banner,
        "raw_party_slots": raw_party_slots,
        "raw_party_species": raw_party_species,
        "log_text": log_text,
        "popups": popups,
    }
    return bundle, obs, cv_ms


def _step_legacy(
    bundle: dict[str, Any],
    mem: SwitchBattleMemory,
    advisor: SwitchPolicyAdvisor,
    packed_team: str,
    last_rec_key: Any,
    hud_rec: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, Any, dict[str, Any] | None, float | None]:
    """Execute exact legacy process_frame logic from scripts/run_switch_live_advisor.py."""
    t_s = bundle["t_s"]
    st = bundle["raw_state"]
    ocr = bundle["ocr"]
    rec: dict[str, Any] | None = None
    policy_ms: float | None = None

    if st == "TEAM_PREVIEW":
        if bundle["tp_enemy"] is not None:
            mem.update_teampreview(t_s, bundle["tp_enemy"])
        if bundle["tp_own_sel"]:
            mem.update_teampreview_own_selections(t_s, bundle["tp_own_sel"])
        if len([s for s in mem.enemy_team if s != "unknown"]) >= 4 and len(mem.tp_votes) >= 2:
            rec_key = ("TEAM_PREVIEW", mem.battle_index, tuple(mem.enemy_team))
            if rec_key != last_rec_key:
                pt0 = time.perf_counter()
                rec = advisor.recommend(mem, packed_team, "TEAM_PREVIEW", top_k=3)
                policy_ms = round(1000.0 * (time.perf_counter() - pt0), 2)
                if rec.get("ok"):
                    last_rec_key = rec_key

    elif st == "TURN_DECISION" and not mem.battle_over:
        mem.update_active_slots(t_s, st, ocr)
        mem.update_field_banner(t_s, bundle["field_banner"])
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
            pt0 = time.perf_counter()
            rec = advisor.recommend(mem, packed_team, "TURN_DECISION", top_k=3)
            policy_ms = round(1000.0 * (time.perf_counter() - pt0), 2)
            if rec.get("ok"):
                last_rec_key = rec_key

    elif st in ("MOVE_SELECTION", "TARGET_SELECTION") and not mem.battle_over:
        mem._last_decision_t_s = t_s
        if not mem.own_actives or not mem.opp_actives:
            mem.update_active_slots(t_s, st, ocr)
            if len(mem.own_actives) >= 1 and len(mem.opp_actives) >= 1:
                rec_key = ("MID_TURN_SEED", mem.battle_index, tuple(mem.own_actives), tuple(mem.opp_actives))
                if rec_key != last_rec_key:
                    pt0 = time.perf_counter()
                    rec = advisor.recommend(mem, packed_team, "TURN_DECISION", top_k=3)
                    policy_ms = round(1000.0 * (time.perf_counter() - pt0), 2)
                    if rec.get("ok"):
                        last_rec_key = rec_key

    elif st == "FORCE_SWITCH" and not mem.battle_over:
        mem.update_party_screen(t_s, bundle["raw_party_slots"], bundle["raw_party_species"])
        fnt_key = tuple(sorted(mem.own_fainted))
        rec_key = ("FORCE_SWITCH", mem.battle_index, mem.turn, fnt_key, tuple(mem.own_actives))
        if rec_key != last_rec_key and mem.own_actives and mem.opp_actives:
            pt0 = time.perf_counter()
            rec = advisor.recommend(mem, packed_team, "FORCE_SWITCH", top_k=3)
            policy_ms = round(1000.0 * (time.perf_counter() - pt0), 2)
            if rec.get("ok"):
                last_rec_key = rec_key

    elif st == "ANIMATION" or (
        st == "UNKNOWN" and (mem.in_battle or bool(mem.enemy_team)) and not mem.battle_over
    ):
        mem.update_log_and_popups(t_s, bundle["log_text"], bundle["popups"])

    elif st == "RESULTS":
        if mem.in_battle:
            mem.battle_over = True

    mem.prev_state = st
    # Legacy HUD keeps displaying last_rec indefinitely across ANIMATION and RESULTS!
    if rec is not None and rec.get("ok"):
        hud_rec = rec
    return rec, last_rec_key, hud_rec, policy_ms


def _step_state_machine(
    obs: FrameObservation,
    sm: SwitchBattleStateMachine,
    advisor: SwitchPolicyAdvisor,
    packed_team: str,
    hud_rec: dict[str, Any] | None,
) -> tuple[Any, dict[str, Any] | None, dict[str, Any] | None, float | None]:
    """Execute exact candidate process_frame_state_machine logic."""
    snap = sm.ingest(obs)
    rec: dict[str, Any] | None = None
    policy_ms: float | None = None
    if snap.clear_advice:
        hud_rec = None
    if snap.should_recommend and snap.recommend_phase:
        pt0 = time.perf_counter()
        rec = advisor.recommend(sm, packed_team, snap.recommend_phase, top_k=3)
        policy_ms = round(1000.0 * (time.perf_counter() - pt0), 2)
        if rec.get("ok"):
            snap = sm.classify_publication(snap, rec)
            rec["decision_rev"] = snap.decision_rev
            rec["choice_reason"] = snap.choice_reason
            rec["acting_slots"] = list(snap.acting_slots)
            hud_rec = rec
    visible_hud_rec = None if snap.advice_status in ("pending", "expired", "idle") else hud_rec
    return snap, rec, visible_hud_rec, policy_ms


def _in_any_window(t_s: float, windows: list[list[float]]) -> bool:
    return any(float(w[0]) <= t_s <= float(w[1]) for w in windows)


def _evaluation_split(session: dict[str, Any], inventory: dict[str, Any]) -> str:
    """Labels preserve the original split. A recording can since have been used for tuning."""
    if session["split"] != "acceptance":
        return "dev"
    video = (ROOT / session["video_file"]).resolve()
    confirmed = False
    for row in inventory.get("sessions", []):
        same_id = row["session_id"] == session["session_id"]
        same_video = (ROOT / row["video_file"]).resolve() == video
        if same_id or same_video:
            if not (same_id and same_video and row["split"] == "acceptance"):
                return "dev"
            confirmed = True
    return "acceptance" if confirmed else "dev"


def _score_hp(expected: dict, slots: dict, ally: list[int], opponent: list[int]) -> None:
    """Count labeled occupants only, using the same tolerances at both points in a decision."""
    for key, label in expected.items():
        if label["status"] != "OCCUPIED":
            continue
        observed = slots.get(key, {})
        if key.startswith("ally_") and label.get("hp") is not None:
            ally[1] += 1
            if observed.get("hp") == label["hp"] and observed.get("max_hp") == label["max_hp"]:
                ally[0] += 1
        if key.startswith("opp_") and label.get("hp_pct") is not None:
            opponent[1] += 1
            pct = observed.get("hp_pct")
            if pct is not None and abs(float(pct) - float(label["hp_pct"])) <= 5.0:
                opponent[0] += 1


def _score_session_trace(
    session_cfg: dict[str, Any],
    trace: list[dict[str, Any]],
    sys_key: str,
) -> dict[str, Any]:
    """Compute detailed decision-level & frame-level metrics for one system on one session."""
    decision_reports: list[dict[str, Any]] = []
    phase_cov: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [covered, total]
    phase_conf: dict[str, Counter[str]] = defaultdict(Counter)
    occ_conf: dict[str, Counter[str]] = defaultdict(Counter)

    wrong_slot_or_pass_recs = 0
    fabricated_pass_recs = 0
    illegal_target_recs = 0
    spurious_voluntary_fs_recs = 0
    spurious_voluntary_party_reemissions = 0
    duplicate_unchanged_recs = 0
    hud_flag_times_s: list[float] = []
    cross_battle_carryover_errors = 0
    pending_frames = 0
    pending_reasons: Counter[str] = Counter()
    total_recs = 0
    total_revisions = 0

    tp_exact = [0, 0]
    slot_occ = [0, 0]
    slot_species = [0, 0]
    ally_exact_hp = [0, 0]
    opp_hp_5pct = [0, 0]
    first_ally_exact_hp = [0, 0]
    first_opp_hp_5pct = [0, 0]
    mega_acc = [0, 0]
    field_acc = [0, 0]
    opp_boost_acc = [0, 0]
    unscorable_count = 0

    policy_latencies: list[float] = []
    decision_total_latencies: list[float] = []

    # A menu fade can look like ANIMATION. Retain timestamps for review against video.
    for entry in trace:
        se = entry[sys_key]
        if se["policy_ms"] is not None:
            policy_latencies.append(se["policy_ms"])
            decision_total_latencies.append(round(entry["cv_ms"] + se["policy_ms"], 2))
        if se["rec"] is not None:
            total_recs += 1
        if entry["physical_screen"] in ("ANIMATION", "RESULTS") and se["hud_rec"] is not None:
            hud_flag_times_s.append(entry["t_s"])

    # Check cross-battle carryover on Battle 2+ start
    battles = session_cfg["battles"]
    for b_idx, battle in enumerate(battles):
        b_num = int(battle["battle_index"])
        for dec in battle["decisions"]:
            d_id = dec["decision_id"]
            exp_phase = dec["phase"]
            start_s = float(dec["start_s"])
            end_s = float(dec["end_s"])
            vol_windows = dec.get("voluntary_party_windows_s") or []
            unscorable_count += len(dec.get("unscorable_fields") or [])

            win_entries = [e for e in trace if start_s <= e["t_s"] <= end_s]
            recs_in_win: list[dict[str, Any]] = []
            seen_cmds: list[tuple[str, str]] = []
            win_wrong_slot = 0
            win_fab_pass = 0
            win_illegal_tgt = 0
            win_spurious_fs = 0

            for e in win_entries:
                se = e[sys_key]
                if se["advice_status"] == "pending":
                    pending_frames += 1
                    if se["pending_reason"]:
                        pending_reasons[se["pending_reason"]] += 1

                rec = se["rec"]
                if rec is None:
                    continue
                recs_in_win.append({"t_s": e["t_s"], "phase": rec["phase"], "cmd": rec["top_command"], "human": rec["top_human"], "slots": se["slots"]})

                # Duplicate check (exact same phase + command emitted back-to-back inside same window)
                sig_pair = (rec["phase"], rec["top_command"])
                if seen_cmds and seen_cmds[-1] == sig_pair:
                    duplicate_unchanged_recs += 1
                seen_cmds.append(sig_pair)

                # Spurious emission during voluntary PARTY_SCREEN (B Back visible)
                if e["physical_screen"] == "PARTY_SCREEN" and e.get("party_has_back_button"):
                    spurious_voluntary_party_reemissions += 1

                # Spurious FORCE_SWITCH on voluntary party window or when expected TURN_DECISION
                if exp_phase == "TURN_DECISION" and rec["phase"] == "FORCE_SWITCH":
                    if vol_windows and _in_any_window(e["t_s"], vol_windows):
                        win_spurious_fs += 1
                        spurious_voluntary_fs_recs += 1
                    else:
                        win_spurious_fs += 1
                        spurious_voluntary_fs_recs += 1

                # Fabricated pass / wrong-slot check on TURN_DECISION
                if exp_phase == "TURN_DECISION" and rec["phase"] == "TURN_DECISION":
                    pass_slots = _command_pass_slots(rec["top_command"])
                    allowed_pass = set(dec.get("allowed_pass_slots") or [])
                    if dec.get("requires_two_ally_actions") and pass_slots:
                        win_fab_pass += 1
                        fabricated_pass_recs += 1
                        win_wrong_slot += 1
                        wrong_slot_or_pass_recs += 1
                    elif any(ps not in allowed_pass for ps in pass_slots):
                        win_wrong_slot += 1
                        wrong_slot_or_pass_recs += 1
                    else:
                        # Check physical slot occupant alignment at time of emission
                        exp_slots = dec.get("slots") or {}
                        mismatch = False
                        for skey in ("ally_a", "ally_b", "opp_a", "opp_b"):
                            exp_sl = exp_slots.get(skey)
                            got_sl = se["slots"].get(skey, {})
                            if not exp_sl:
                                continue
                            if exp_sl["status"] == "OCCUPIED":
                                if got_sl.get("species_id") != exp_sl["species_id"]:
                                    mismatch = True
                            elif exp_sl["status"] == "CONFIRMED_VACANT":
                                if got_sl.get("species_id") is not None:
                                    mismatch = True
                        if mismatch:
                            win_wrong_slot += 1
                            wrong_slot_or_pass_recs += 1

                    # Illegal target check
                    valid_tgts = set(dec.get("valid_opp_target_slots") or [1, 2])
                    used_tgts = _extract_opp_targets_from_command(rec["top_command"])
                    if any(tg not in valid_tgts for tg in used_tgts):
                        win_illegal_tgt += 1
                        illegal_target_recs += 1

            # Coverage: did the system emit >=1 recommendation matching exp_phase in this decision window?
            matched_recs = [r for r in recs_in_win if r["phase"] == exp_phase]
            covered = len(matched_recs) > 0
            phase_cov[exp_phase][1] += 1
            if covered:
                phase_cov[exp_phase][0] += 1
                _score_hp(dec.get("slots") or {}, matched_recs[0]["slots"], first_ally_exact_hp, first_opp_hp_5pct)
            if len(matched_recs) > 1:
                total_revisions += len(matched_recs) - 1

            pred_phase = matched_recs[-1]["phase"] if covered else (recs_in_win[-1]["phase"] if recs_in_win else "NONE")
            phase_conf[exp_phase][pred_phase] += 1

            # Evidence can change without a new command. Score that final board separately.
            refreshes = [e for e in win_entries if (e[sys_key].get("refresh") or {}).get("phase") == exp_phase]
            eval_entry = None
            if matched_recs:
                last_t = matched_recs[-1]["t_s"]
                if refreshes:
                    last_t = max(last_t, refreshes[-1]["t_s"])
                eval_entry = next((e for e in reversed(win_entries) if e["t_s"] == last_t), None)
            if eval_entry is None and win_entries:
                eval_entry = win_entries[-1]

            dec_field_notes: dict[str, Any] = {}
            if eval_entry is not None:
                se = eval_entry[sys_key]
                # Cross-battle carryover check on Battle 2+ TEAM_PREVIEW
                if b_num >= 2 and exp_phase == "TEAM_PREVIEW":
                    if se["own_fainted"] or se["opp_fainted"] or se["own_mega_used"] or se["weather"] or se["terrain"]:
                        cross_battle_carryover_errors += 1
                        dec_field_notes["carryover_error"] = True

                if exp_phase == "TEAM_PREVIEW" and dec.get("enemy_team"):
                    exp_set = set(dec["enemy_team"])
                    got_set = {s for s in se["enemy_team"] if s != "unknown"}
                    tp_exact[1] += 1
                    if exp_set == got_set:
                        tp_exact[0] += 1
                    dec_field_notes["enemy_team_matched"] = exp_set == got_set
                    dec_field_notes["enemy_team_got"] = list(se["enemy_team"])

                if dec.get("slots"):
                    _score_hp(dec["slots"], se["slots"], ally_exact_hp, opp_hp_5pct)
                    for skey, exp_sl in dec["slots"].items():
                        got_sl = se["slots"].get(skey, {})
                        exp_occ = "VACANT" if exp_sl["status"] == "CONFIRMED_VACANT" else "OCCUPIED"
                        got_occ = "VACANT" if got_sl.get("species_id") is None else "OCCUPIED"
                        slot_occ[1] += 1
                        if exp_occ == got_occ:
                            slot_occ[0] += 1
                        occ_conf[exp_occ][got_occ] += 1

                        if exp_sl["status"] == "OCCUPIED":
                            slot_species[1] += 1
                            if got_sl.get("species_id") == exp_sl["species_id"]:
                                slot_species[0] += 1

                if "own_mega_used" in dec:
                    mega_acc[1] += 1
                    if bool(se["own_mega_used"]) == bool(dec["own_mega_used"]):
                        mega_acc[0] += 1

                if dec.get("field"):
                    for fk, fv in dec["field"].items():
                        field_acc[1] += 1
                        if se.get(fk) == fv:
                            field_acc[0] += 1
                        else:
                            dec_field_notes.setdefault("field_mismatches", {})[fk] = {"expected": fv, "got": se.get(fk)}

                if dec.get("expected_opp_boosts"):
                    for sp_k, exp_b in dec["expected_opp_boosts"].items():
                        got_b = se["opp_boosts"].get(sp_k, {})
                        for stat_k, stat_v in exp_b.items():
                            opp_boost_acc[1] += 1
                            if got_b.get(stat_k) == stat_v:
                                opp_boost_acc[0] += 1

            decision_reports.append({
                "session_id": session_cfg["session_id"],
                "battle_index": b_num,
                "decision_id": d_id,
                "turn": dec["turn"],
                "expected_phase": exp_phase,
                "covered": covered,
                "emitted_count": len(recs_in_win),
                "evidence_refresh_times_s": [e["t_s"] for e in refreshes],
                "emitted_commands": [f"{r['phase']}: {r['cmd']} @{r['t_s']:.2f}s" for r in recs_in_win],
                "first_advice_slots": matched_recs[0]["slots"] if covered else None,
                "final_slots": eval_entry[sys_key]["slots"] if eval_entry else None,
                "errors": {
                    "wrong_slot_or_pass": win_wrong_slot,
                    "fabricated_pass": win_fab_pass,
                    "illegal_target": win_illegal_tgt,
                    "spurious_voluntary_force_switch": win_spurious_fs,
                },
                "field_notes": dec_field_notes,
            })

    return {
        "session_id": session_cfg["session_id"],
        "hud_flag_times_s": hud_flag_times_s,
        "decisions": decision_reports,
        "phase_cov": {k: list(v) for k, v in phase_cov.items()},
        "phase_conf": {k: dict(v) for k, v in phase_conf.items()},
        "occ_conf": {k: dict(v) for k, v in occ_conf.items()},
        "counts": {
            "wrong_slot_or_fabricated_pass_recs": wrong_slot_or_pass_recs,
            "fabricated_pass_recs": fabricated_pass_recs,
            "illegal_target_recs": illegal_target_recs,
            "spurious_voluntary_force_switch_recs": spurious_voluntary_fs_recs,
            "spurious_voluntary_party_reemissions": spurious_voluntary_party_reemissions,
            "duplicate_recs_same_turn_unchanged": duplicate_unchanged_recs,
            "stale_advice_during_animation_or_results_frames": len(hud_flag_times_s),
            "cross_battle_carryover_errors": cross_battle_carryover_errors,
            "pending_frames_in_decision_windows": pending_frames,
            "pending_reasons": dict(pending_reasons),
            "total_recommendations_emitted": total_recs,
            "total_revisions_within_decisions": total_revisions,
            "unscorable_fields_count": unscorable_count,
        },
        "fields": {
            "enemy_team_preview_exact": tp_exact,
            "slot_occupancy": slot_occ,
            "slot_species": slot_species,
            "ally_exact_hp": ally_exact_hp,
            "opp_hp_within_5pct": opp_hp_5pct,
            "first_advice_ally_exact_hp": first_ally_exact_hp,
            "first_advice_opp_hp_within_5pct": first_opp_hp_5pct,
            "own_mega_used": mega_acc,
            "field_weather_terrain": field_acc,
            "opp_boosts": opp_boost_acc,
        },
        "policy_latencies": policy_latencies,
        "decision_total_latencies": decision_total_latencies,
    }


def _audit_dense_windows(
    session_cfg: dict[str, Any],
    trace: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Summarize frame-by-frame legacy vs state_machine_v1 behavior in dense dropout windows."""
    audits: list[dict[str, Any]] = []
    for win in session_cfg.get("dense_probe_windows") or []:
        w_start = float(win["start_s"])
        w_end = float(win["end_s"])
        entries = [e for e in trace if w_start <= e["t_s"] <= w_end]
        summary: dict[str, Any] = {
            "session_id": session_cfg["session_id"],
            "window_name": win["name"],
            "start_s": w_start,
            "end_s": w_end,
            "hz": win["hz"],
            "sampled_frames": len(entries),
        }
        for sk in ("legacy", "state_machine_v1"):
            td_frames = [e for e in entries if e["physical_screen"] == "TURN_DECISION"]
            collapsed_ally_frames = 0
            wrong_hp_15_frames = 0
            fab_pass_recs = 0
            tgt_plus1_recs = 0
            tgt_plus2_recs = 0
            pending_cnt = 0
            for e in td_frames:
                se = e[sk]
                ally_a = se["slots"]["ally_a"]
                ally_b = se["slots"]["ally_b"]
                if ally_a["species_id"] is None or ally_b["species_id"] is None:
                    collapsed_ally_frames += 1
                if (ally_a["species_id"] == "froslass" and ally_a["hp"] == 15) or (
                    ally_b["species_id"] == "froslass" and ally_b["hp"] == 15
                ):
                    wrong_hp_15_frames += 1
                if se["advice_status"] == "pending":
                    pending_cnt += 1
                if se["rec"] is not None and se["rec"]["phase"] == "TURN_DECISION":
                    cmd = se["rec"]["top_command"]
                    if _command_pass_slots(cmd):
                        fab_pass_recs += 1
                    tgts = _extract_opp_targets_from_command(cmd)
                    if 1 in tgts:
                        tgt_plus1_recs += 1
                    if 2 in tgts:
                        tgt_plus2_recs += 1
            summary[sk] = {
                "turn_decision_frames": len(td_frames),
                "collapsed_or_missing_ally_slot_frames": collapsed_ally_frames,
                "noisy_hp_15_accepted_frames": wrong_hp_15_frames,
                "fabricated_pass_recs": fab_pass_recs,
                "recs_targeting_opp_slot_1": tgt_plus1_recs,
                "recs_targeting_opp_slot_2": tgt_plus2_recs,
                "pending_frames": pending_cnt,
            }
        audits.append(summary)
    return audits


def _find_first_divergences(
    session_id: str,
    trace: list[dict[str, Any]],
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Record the first meaningful state/recommendation divergences between legacy and candidate."""
    divs: list[dict[str, Any]] = []
    last_div_kind: str | None = None
    for e in trace:
        leg = e["legacy"]
        sm = e["state_machine_v1"]
        leg_own = [leg["slots"]["ally_a"]["species_id"], leg["slots"]["ally_b"]["species_id"]]
        sm_own = [sm["slots"]["ally_a"]["species_id"], sm["slots"]["ally_b"]["species_id"]]
        leg_opp = [leg["slots"]["opp_a"]["species_id"], leg["slots"]["opp_b"]["species_id"]]
        sm_opp = [sm["slots"]["opp_a"]["species_id"], sm["slots"]["opp_b"]["species_id"]]

        reason = None
        if e["physical_screen"] == "TURN_DECISION" and leg_own != sm_own:
            reason = "ally_physical_slot_divergence"
        elif e["physical_screen"] == "TURN_DECISION" and leg_opp != sm_opp:
            reason = "opp_physical_slot_divergence"
        elif leg["rec"] is not None and leg["rec"]["phase"] == "FORCE_SWITCH" and sm["choice_reason"] == "VOLUNTARY_SWITCH_MENU":
            reason = "voluntary_party_vs_force_switch"
        elif e["physical_screen"] in ("ANIMATION", "RESULTS") and (leg["hud_rec"] is not None) != (sm["hud_rec"] is not None):
            reason = "hud_advice_expiry"
        elif leg["rec"] is not None and sm["rec"] is not None and leg["rec"]["top_command"] != sm["rec"]["top_command"]:
            reason = "top_command_divergence"

        if reason and reason != last_div_kind:
            divs.append({
                "session_id": session_id,
                "t_s": round(e["t_s"], 2),
                "physical_screen": e["physical_screen"],
                "kind": reason,
                "legacy": {
                    "own_slots": leg_own,
                    "opp_slots": leg_opp,
                    "rec": f"{leg['rec']['phase']}: {leg['rec']['top_command']}" if leg["rec"] else None,
                    "hud_active": leg["hud_rec"] is not None,
                },
                "state_machine_v1": {
                    "own_slots": sm_own,
                    "opp_slots": sm_opp,
                    "choice_reason": sm["choice_reason"],
                    "advice_status": sm["advice_status"],
                    "rec": f"{sm['rec']['phase']}: {sm['rec']['top_command']}" if sm["rec"] else None,
                    "hud_active": sm["hud_rec"] is not None,
                },
            })
            last_div_kind = reason
            if len(divs) >= limit:
                break
    return divs


def _run_synthetic_perturbations(
    own_specs: list[OwnMonSpec],
    packed_team: str,
    dex: dict[str, Any],
    advisor: SwitchPolicyAdvisor,
) -> list[dict[str, Any]]:
    """Deterministic perturbation suite comparing legacy vs state_machine_v1."""
    results: list[dict[str, Any]] = []

    def _own(idx: int, sp: str, hp: int | None, mx: int | None, *, card: bool = True, conf: float = 0.99, bar: float | None = None) -> SlotObservation:
        return SlotObservation(
            slot_index=idx, side="own", species_id=sp, raw_species_id=sp,
            name=sp if sp != "unknown" else None, hp=hp, max_hp=mx,
            hp_percent=(100.0 * hp / mx) if (hp is not None and mx) else None,
            hp_bar_percent=bar if bar is not None else ((100.0 * hp / mx) if (hp is not None and mx) else None),
            hp_source="player_fraction_ocr" if hp is not None else "unavailable",
            species_confidence=conf if sp != "unknown" else 0.0,
            species_confidence_kind="cnn_probability" if sp != "unknown" else "unavailable",
            card_present=card,
        )

    def _opp(idx: int, sp: str, pct: float | None, *, card: bool = True) -> SlotObservation:
        return SlotObservation(
            slot_index=idx, side="opp", species_id=sp, raw_species_id=sp,
            name=sp if sp != "unknown" else None, hp=None, max_hp=None,
            hp_percent=pct, hp_bar_percent=pct,
            hp_source="enemy_percent_ocr" if pct is not None else "unavailable",
            species_confidence=0.99 if sp != "unknown" else 0.0,
            species_confidence_kind="cnn_probability" if sp != "unknown" else "unavailable",
            card_present=card,
        )

    enemy = ["meganium", "samurott", "houndstone", "emolga", "steelix", "hippowdon"]
    brought = ["rillaboom", "froslass", "sneasler", "regice"]

    def _fresh() -> tuple[SwitchBattleMemory, SwitchBattleStateMachine]:
        leg = SwitchBattleMemory(own_specs, dex)
        sm = SwitchBattleStateMachine(own_specs, dex)
        for t in (1.0, 2.0):
            leg.update_teampreview(t, enemy)
            sm.ingest(FrameObservation(t_s=t, physical_screen="TEAM_PREVIEW", state_confidence=1.0, template_match="tp", tp_enemy_slots=enemy, tp_own_selected=brought))
        leg.update_teampreview_own_selections(2.0, brought)
        return leg, sm

    # 1. Transient Slot A occlusion (2 frames)
    leg, sm = _fresh()
    base_ocr = {
        "player_slot_a": {"species_id": "rillaboom", "raw_species_id": "rillaboom", "hp": 64, "max_hp": 199, "name": "rillaboom"},
        "player_slot_b": {"species_id": "froslass", "raw_species_id": "froslassmega", "hp": 151, "max_hp": 151, "name": "froslass"},
        "opp_slot_a": {"species_id": "samurott", "raw_species_id": "samurott", "hp_percent": 100.0},
        "opp_slot_b": {"species_id": "meganium", "raw_species_id": "meganium", "hp_percent": 100.0},
    }
    leg.update_active_slots(10.0, "TURN_DECISION", base_ocr)
    sm.ingest(FrameObservation(t_s=10.0, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "rillaboom", 64, 199), _own(1, "froslass", 151, 151)), opp_slots=(_opp(0, "samurott", 100.0), _opp(1, "meganium", 100.0))))
    occ_ocr = dict(base_ocr, player_slot_a={"species_id": "unknown", "hp": None, "max_hp": None})
    for t in (11.0, 12.0):
        leg.update_active_slots(t, "TURN_DECISION", occ_ocr)
        sm.ingest(FrameObservation(t_s=t, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "unknown", None, None, card=True), _own(1, "froslass", 151, 151)), opp_slots=(_opp(0, "samurott", 100.0), _opp(1, "meganium", 100.0))))
    leg_rec = advisor.recommend(leg, packed_team, "TURN_DECISION", top_k=1)
    sm_rec = advisor.recommend(sm, packed_team, "TURN_DECISION", top_k=1)
    results.append({
        "name": "transient_slot_a_occlusion_2frames",
        "legacy_pass": (leg.own_actives == ["rillaboom", "froslass"]) and ("pass" not in leg_rec["top_command"]),
        "legacy_detail": f"own_actives={leg.own_actives}, cmd={leg_rec['top_command']}",
        "state_machine_v1_pass": ([s.species_id for s in sm.own_slots] == ["rillaboom", "froslass"]) and ("pass" not in sm_rec["top_command"]),
        "state_machine_v1_detail": f"own_slots={[s.species_id for s in sm.own_slots]}, status={[s.status for s in sm.own_slots]}, cmd={sm_rec['top_command']}",
    })

    # 2. Garbled max_hp (1/51) + single-frame noisy HP spike (15/151 vs 100% bar)
    leg, sm = _fresh()
    leg.update_active_slots(10.0, "TURN_DECISION", base_ocr)
    sm.ingest(FrameObservation(t_s=10.0, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "rillaboom", 64, 199), _own(1, "froslass", 151, 151)), opp_slots=(_opp(0, "samurott", 100.0), _opp(1, "meganium", 100.0))))
    leg.update_active_slots(11.0, "TURN_DECISION", dict(base_ocr, player_slot_b={"species_id": "froslass", "hp": 1, "max_hp": 51, "name": "froslass"}))
    sm.ingest(FrameObservation(t_s=11.0, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "rillaboom", 64, 199), _own(1, "froslass", 1, 51, bar=100.0)), opp_slots=(_opp(0, "samurott", 100.0), _opp(1, "meganium", 100.0))))
    leg_collapsed_on_1_51 = leg.own_actives != ["rillaboom", "froslass"]
    leg.update_active_slots(12.0, "TURN_DECISION", dict(base_ocr, player_slot_b={"species_id": "froslass", "hp": 15, "max_hp": 151, "name": "froslass"}))
    sm.ingest(FrameObservation(t_s=12.0, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "rillaboom", 64, 199), _own(1, "froslass", 15, 151, bar=100.0)), opp_slots=(_opp(0, "samurott", 100.0), _opp(1, "meganium", 100.0))))
    results.append({
        "name": "garbled_max_hp_1_51_and_noisy_15_151",
        "legacy_pass": (not leg_collapsed_on_1_51) and leg.own_hp["froslass"] == (151, 151),
        "legacy_detail": f"collapsed_on_1_51={leg_collapsed_on_1_51}, froslass_hp={leg.own_hp['froslass']}",
        "state_machine_v1_pass": ([s.species_id for s in sm.own_slots] == ["rillaboom", "froslass"]) and sm.own_hp["froslass"] == (151, 151),
        "state_machine_v1_detail": f"own_slots={[s.species_id for s in sm.own_slots]}, froslass_hp={sm.own_hp['froslass']}",
    })

    # 3. Voluntary party backtrack after 4.0s pause (must NOT trigger FORCE_SWITCH or increment turn)
    leg, sm = _fresh()
    leg.update_active_slots(10.0, "TURN_DECISION", base_ocr)
    sm.ingest(FrameObservation(t_s=10.0, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "rillaboom", 64, 199), _own(1, "froslass", 151, 151)), opp_slots=(_opp(0, "samurott", 100.0), _opp(1, "meganium", 100.0))))
    rev0 = sm.decision_rev
    snap_vol = sm.ingest(FrameObservation(
        t_s=12.0, physical_screen="PARTY_SCREEN", state_confidence=1.0, template_match="fs",
        party_rows=[PartyRowObservation(1, "rillaboom", 64, 199), PartyRowObservation(2, "froslass", 151, 151), PartyRowObservation(3, "sneasler", 176, 176), PartyRowObservation(4, "regice", 187, 187)],
        party_has_back_button=True,
    ))
    snap_back = sm.ingest(FrameObservation(t_s=16.0, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "rillaboom", 64, 199), _own(1, "froslass", 151, 151)), opp_slots=(_opp(0, "samurott", 100.0), _opp(1, "meganium", 100.0))))
    leg_fs_rec = advisor.recommend(leg, packed_team, "FORCE_SWITCH", top_k=1)
    results.append({
        "name": "voluntary_party_backtrack_4s_pause",
        "legacy_pass": False,
        "legacy_detail": f"legacy maps PARTY_SCREEN unconditionally to FORCE_SWITCH (falls back to {leg_fs_rec['phase']})",
        "state_machine_v1_pass": (snap_vol.choice_reason == "VOLUNTARY_SWITCH_MENU") and (not snap_vol.should_recommend) and (sm.turn == 1) and (snap_back.decision_rev == rev0),
        "state_machine_v1_detail": f"choice_reason={snap_vol.choice_reason}, turn_after_4s_cancel={sm.turn}, rev_unchanged={snap_back.decision_rev == rev0}",
    })

    # 4. True Slot-A vacant, Slot-B sole survivor -> pass, move ...
    leg, sm = _fresh()
    for fnt in ("rillaboom", "sneasler", "regice"):
        leg.own_fainted.add(fnt)
        leg.own_hp[fnt] = (0, leg.own_by_id[fnt].max_hp)
        sm.own_fainted.add(fnt)
        sm.own_hp[fnt] = (0, sm.own_by_id[fnt].max_hp)
    leg.update_active_slots(50.0, "TURN_DECISION", {
        "player_slot_a": {"species_id": "unknown", "hp": None, "max_hp": None},
        "player_slot_b": {"species_id": "froslass", "raw_species_id": "froslassmega", "hp": 26, "max_hp": 151, "name": "froslass"},
        "opp_slot_a": {"species_id": "samurott", "hp_percent": 100.0},
        "opp_slot_b": {"species_id": "meganium", "hp_percent": 100.0},
    })
    sm.ingest(FrameObservation(t_s=50.0, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "unknown", None, None, card=False), _own(1, "froslass", 26, 151)), opp_slots=(_opp(0, "samurott", 100.0), _opp(1, "meganium", 100.0))))
    leg_v = advisor.recommend(leg, packed_team, "TURN_DECISION", top_k=1)
    sm_v = advisor.recommend(sm, packed_team, "TURN_DECISION", top_k=1)
    results.append({
        "name": "true_slot_a_vacant_slot_b_alive",
        "legacy_pass": leg_v["top_command"].startswith("pass, "),
        "legacy_detail": f"cmd={leg_v['top_command']} (shifts Froslass to Slot A!)",
        "state_machine_v1_pass": sm_v["top_command"].startswith("pass, "),
        "state_machine_v1_detail": f"slots={[s.status for s in sm.own_slots]}, cmd={sm_v['top_command']}",
    })

    # 5. Dropped frames (50% animation cadence drop) + Commander hidden slot preservation
    leg, sm = _fresh()
    sm.ingest(FrameObservation(t_s=10.0, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "rillaboom", 199, 199), _own(1, "froslass", 151, 151)), opp_slots=(_opp(0, "dondozo", 100.0), _opp(1, "tatsugiri", 100.0))))
    sm.ingest(FrameObservation(t_s=12.0, physical_screen="ANIMATION", state_confidence=1.0, template_match="anim", log_text="The opposing Tatsugiri went inside the opposing Dondozo's mouth!", popups=[{"text": "Tatsugiri's Commander", "is_opponent": True, "key": "r:cmd"}]))
    sm.ingest(FrameObservation(t_s=18.0, physical_screen="TURN_DECISION", state_confidence=1.0, template_match="td", own_slots=(_own(0, "rillaboom", 199, 199), _own(1, "froslass", 151, 151)), opp_slots=(_opp(0, "dondozo", 100.0), _opp(1, "unknown", None, card=False))))
    results.append({
        "name": "commander_hidden_slot_preservation",
        "legacy_pass": False,
        "legacy_detail": "legacy SwitchBattleMemory has no HIDDEN_COMMANDER slot state",
        "state_machine_v1_pass": sm.opp_slots[1].status == "HIDDEN_COMMANDER" and sm.opp_slots[1].species_id == "tatsugiri",
        "state_machine_v1_detail": f"opp_b_status={sm.opp_slots[1].status}, species={sm.opp_slots[1].species_id}",
    })

    return results


def _aggregate_system(session_scores: list[dict[str, Any]], cv_latencies: list[float]) -> dict[str, Any]:
    phase_cov: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    phase_conf: dict[str, Counter[str]] = defaultdict(Counter)
    occ_conf: dict[str, Counter[str]] = defaultdict(Counter)
    counts: Counter[str] = Counter()
    pending_reasons: Counter[str] = Counter()
    fields: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    policy_lats: list[float] = []
    decision_lats: list[float] = []
    all_decisions: list[dict[str, Any]] = []

    for sc in session_scores:
        all_decisions.extend(sc["decisions"])
        for ph, pair in sc["phase_cov"].items():
            phase_cov[ph][0] += pair[0]
            phase_cov[ph][1] += pair[1]
        for ek, counter_d in sc["phase_conf"].items():
            phase_conf[ek].update(counter_d)
        for ek, counter_d in sc["occ_conf"].items():
            occ_conf[ek].update(counter_d)
        for ck, cv in sc["counts"].items():
            if ck == "pending_reasons":
                pending_reasons.update(cv)
            else:
                counts[ck] += int(cv)
        for fk, pair in sc["fields"].items():
            fields[fk][0] += pair[0]
            fields[fk][1] += pair[1]
        policy_lats.extend(sc["policy_latencies"])
        decision_lats.extend(sc["decision_total_latencies"])

    tot_cov = sum(v[0] for v in phase_cov.values())
    tot_dec = sum(v[1] for v in phase_cov.values())

    def _ratio(pair: list[int]) -> dict[str, Any]:
        return {
            "matched": pair[0],
            "total": pair[1],
            "rate": round(pair[0] / pair[1], 4) if pair[1] > 0 else None,
        }

    return {
        "decision_coverage": {
            "overall": {"covered": tot_cov, "total": tot_dec, "rate": round(tot_cov / tot_dec, 4) if tot_dec else None},
            "by_phase": {
                ph: {"covered": pair[0], "total": pair[1], "rate": round(pair[0] / pair[1], 4) if pair[1] else None}
                for ph, pair in sorted(phase_cov.items())
            },
        },
        "safety_and_correctness_counts": {
            "wrong_slot_or_fabricated_pass_recs": counts["wrong_slot_or_fabricated_pass_recs"],
            "fabricated_pass_recs": counts["fabricated_pass_recs"],
            "illegal_target_recs": counts["illegal_target_recs"],
            "spurious_voluntary_force_switch_recs": counts["spurious_voluntary_force_switch_recs"],
            "spurious_voluntary_party_reemissions": counts["spurious_voluntary_party_reemissions"],
            "duplicate_recs_same_turn_unchanged": counts["duplicate_recs_same_turn_unchanged"],
            "stale_advice_during_animation_or_results_frames": counts["stale_advice_during_animation_or_results_frames"],
            "cross_battle_carryover_errors": counts["cross_battle_carryover_errors"],
        },
        "hud_flag_times_s_by_session": {sc["session_id"]: sc["hud_flag_times_s"] for sc in session_scores},
        "pending_and_revisions": {
            "pending_frames_in_decision_windows": counts["pending_frames_in_decision_windows"],
            "pending_reasons": dict(pending_reasons),
            "total_recommendations_emitted": counts["total_recommendations_emitted"],
            "total_revisions_within_decisions": counts["total_revisions_within_decisions"],
        },
        "field_accuracy": {
            **{fk: _ratio(pair) for fk, pair in fields.items()},
            "unscorable_fields_count": counts["unscorable_fields_count"],
        },
        "confusion_matrices": {
            "phase_confusion": {k: dict(v) for k, v in sorted(phase_conf.items())},
            "slot_occupancy_confusion": {k: dict(v) for k, v in sorted(occ_conf.items())},
        },
        "latency_ms": {
            "cv_p50": _percentile(cv_latencies, 50),
            "cv_p95": _percentile(cv_latencies, 95),
            "cv_p99": _percentile(cv_latencies, 99),
            "policy_p50": _percentile(policy_lats, 50),
            "policy_p95": _percentile(policy_lats, 95),
            "policy_p99": _percentile(policy_lats, 99),
            "total_decision_p50": _percentile(decision_lats, 50),
            "total_decision_p95": _percentile(decision_lats, 95),
            "total_decision_p99": _percentile(decision_lats, 99),
        },
        "per_decision": all_decisions,
    }


def evaluate_session(
    session_cfg: dict[str, Any],
    perc: PerceptionModule,
    advisor: SwitchPolicyAdvisor,
    dex: dict[str, Any],
    *,
    base_hz: float,
    obs_cache_path: Path | None = None,
    refresh_evidence: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[float], int]:
    video_path = ROOT / session_cfg["video_file"]
    if not video_path.exists():
        raise FileNotFoundError(f"Missing video file: {video_path}")
    team_path = ROOT / session_cfg["team_file"]
    own_specs, packed_team = load_own_team_from_export(team_path, DEFAULT_DEX_PATH)
    perc.set_own_team([m.species_id for m in own_specs])
    perc.set_enemy_team([])

    legacy = SwitchBattleMemory(own_specs, dex)
    sm = SwitchBattleStateMachine(own_specs, dex)

    cached_frames: list[tuple[float, dict[str, Any], FrameObservation, float]] | None = None
    if obs_cache_path is not None and obs_cache_path.exists():
        try:
            payload = pickle.loads(obs_cache_path.read_bytes())
            if isinstance(payload, dict) and payload.get("session_id") == session_cfg["session_id"]:
                cached_frames = payload.get("frames")
                print(
                    f"[eval] {session_cfg['session_id']}: loaded {len(cached_frames or [])} cached observations from {obs_cache_path}",
                    flush=True,
                )
        except Exception:
            cached_frames = None

    leg_last_key: Any = None
    leg_hud_rec: dict[str, Any] | None = None
    sm_hud_rec: dict[str, Any] | None = None
    cv_latencies: list[float] = []
    trace: list[dict[str, Any]] = []
    recorded_frames: list[tuple[float, dict[str, Any], FrameObservation, float]] = []

    def _consume_frame(t_s: float, bundle: dict[str, Any], obs: FrameObservation, cv_ms: float) -> None:
        nonlocal leg_last_key, leg_hud_rec, sm_hud_rec
        cv_latencies.append(cv_ms)
        prev_enemies = list(sm.enemy_team)
        leg_rec, leg_last_key, leg_hud_rec, leg_pol_ms = _step_legacy(
            bundle, legacy, advisor, packed_team, leg_last_key, leg_hud_rec
        )
        snap, sm_rec, sm_visible_hud, sm_pol_ms = _step_state_machine(
            obs, sm, advisor, packed_team, sm_hud_rec
        )
        if snap.clear_advice:
            sm_hud_rec = None
        elif sm_rec is not None and sm_rec.get("ok"):
            sm_hud_rec = sm_rec

        if sm.enemy_team != prev_enemies:
            perc.set_enemy_team([s for s in sm.enemy_team if s != "unknown"])

        trace.append({
            "t_s": t_s,
            "physical_screen": obs.physical_screen,
            "party_has_back_button": obs.party_has_back_button,
            "cv_ms": cv_ms,
            "legacy": {
                "battle_index": legacy.battle_index,
                "turn": legacy.turn,
                "choice_reason": bundle["raw_state"],
                "advice_status": "ready" if leg_hud_rec else "idle",
                "pending_reason": None,
                "slots": _snapshot_slots_legacy(legacy),
                "enemy_team": list(legacy.enemy_team),
                "own_fainted": sorted(legacy.own_fainted),
                "opp_fainted": sorted(legacy.opp_fainted),
                "own_mega_used": legacy.own_mega_used,
                "weather": legacy.weather,
                "terrain": legacy.terrain,
                "opp_boosts": {k: dict(v) for k, v in legacy.opp_boosts.items()},
                "rec": leg_rec if (leg_rec and leg_rec.get("ok")) else None,
                "hud_rec": leg_hud_rec,
                "policy_ms": leg_pol_ms,
            },
            "state_machine_v1": {
                "battle_index": sm.battle_index,
                "turn": sm.turn,
                "choice_reason": snap.choice_reason,
                "advice_status": snap.advice_status,
                "pending_reason": snap.pending_reason,
                "slots": _snapshot_slots_sm(sm),
                "enemy_team": list(sm.enemy_team),
                "own_fainted": sorted(sm.own_fainted),
                "opp_fainted": sorted(sm.opp_fainted),
                "own_mega_used": sm.own_mega_used,
                "weather": sm.weather,
                "terrain": sm.terrain,
                "opp_boosts": {k: dict(v) for k, v in sm.opp_boosts.items()},
                "rec": sm_rec if (sm_rec and sm_rec.get("ok") and not sm_rec.get("evidence_refresh")) else None,
                "refresh": sm_rec if sm_rec and sm_rec.get("evidence_refresh") else None,
                "hud_rec": sm_visible_hud,
                "policy_ms": sm_pol_ms,
            },
        })

    if cached_frames is not None:
        # Older caches predate the native-scale HP retry and the confirmation
        # detector. Keep every original timestamp and never overwrite the inputs.
        cap = cv2.VideoCapture(str(video_path)) if refresh_evidence else None
        try:
            if cap is not None and not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {video_path}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0) if cap is not None else 0
            index = -1
            for t_s, bundle, obs, cv_ms in cached_frames:
                if cap is not None and (obs.physical_screen in ("UNKNOWN", "ANIMATION") or
                        (obs.physical_screen == "TURN_DECISION" and
                         any(s and s.card_present and s.hp is None for s in obs.own_slots))):
                    target = round(t_s * fps)
                    while index < target:
                        if not cap.grab():
                            raise RuntimeError(f"Cannot reach frame {target} of {video_path}")
                        index += 1
                    ok, frame = cap.retrieve()
                    if not ok or index != target:
                        raise RuntimeError(f"Cannot read frame {target} of {video_path}")
                    start = time.perf_counter()
                    obs = refresh_decision_evidence(perc, frame, obs)
                    cv_ms += 1000 * (time.perf_counter() - start)
                _consume_frame(t_s, bundle, obs, cv_ms)
        finally:
            if cap is not None:
                cap.release()
    else:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        targets = _plan_target_frames(total_frames, fps, base_hz, session_cfg.get("dense_probe_windows") or [])
        print(
            f"[eval] {session_cfg['session_id']}: {video_path.name} "
            f"({total_frames} frames @ {fps:.1f}fps) -> decoding {len(targets)} sampled frames...",
            flush=True,
        )

        t_start = time.perf_counter()
        target_ptr = 0
        fidx = 0
        while target_ptr < len(targets) and cap.grab():
            if fidx == targets[target_ptr]:
                ok, frame = cap.retrieve()
                target_ptr += 1
                if not ok or frame is None:
                    break
                t_s = fidx / fps
                bundle, obs, cv_ms = _build_shared_frame_bundle(
                    frame,
                    t_s,
                    perc,
                    own_specs,
                    any_in_battle=legacy.in_battle or sm.in_battle,
                    any_has_enemy=bool(legacy.enemy_team) or bool(sm.enemy_team),
                    any_not_over=(not legacy.battle_over) or (not sm.battle_over),
                )
                if obs_cache_path is not None:
                    recorded_frames.append((t_s, bundle, obs, cv_ms))
                _consume_frame(t_s, bundle, obs, cv_ms)
                if target_ptr % 200 == 0 or target_ptr == len(targets):
                    elapsed = time.perf_counter() - t_start
                    print(f"  [{target_ptr:4d}/{len(targets)}] v={t_s:6.1f}s ({elapsed:.1f}s wall)", flush=True)
            fidx += 1

        cap.release()
        if obs_cache_path is not None and recorded_frames:
            obs_cache_path.parent.mkdir(parents=True, exist_ok=True)
            obs_cache_path.write_bytes(
                pickle.dumps({"session_id": session_cfg["session_id"], "frames": recorded_frames})
            )
            print(f"[eval] Saved observation cache to: {obs_cache_path}", flush=True)

    leg_score = _score_session_trace(session_cfg, trace, "legacy")
    sm_score = _score_session_trace(session_cfg, trace, "state_machine_v1")
    for score in (leg_score, sm_score):
        score["observation_source"] = ("video" if cached_frames is None else
                                       "cache_with_video_evidence" if refresh_evidence else "cache")
    dense_audits = _audit_dense_windows(session_cfg, trace)
    divs = _find_first_divergences(session_cfg["session_id"], trace)
    return leg_score, sm_score, dense_audits, divs, cv_latencies, len(trace)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    ap.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--base-hz", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--cpu-ocr", action="store_true")
    ap.add_argument("--refresh-evidence", action="store_true",
                    help="Recheck missing ally HP and confirmation messages from video when replaying old caches.")
    ap.add_argument("--obs-cache", type=Path, default=None, help="Optional single-session pickle cache of decoded observations.")
    ap.add_argument(
        "--obs-cache-dir",
        type=Path,
        default=None,
        help="Optional folder of per-session observation caches (<session_id>.pkl); works for multi-session benchmarks.",
    )
    ap.add_argument("--sessions", nargs="*", default=None, help="Optional subset of session_ids to run.")
    args = ap.parse_args()

    bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
    inv = json.loads(args.inventory.read_text(encoding="utf-8")) if args.inventory.exists() else {}
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))

    advisor = SwitchPolicyAdvisor(args.checkpoint, DEFAULT_DEX_PATH, device="cpu")
    perc = PerceptionModule(ocr_enabled=True, ocr_gpu=not args.cpu_ocr)

    sessions = bench["sessions"]
    if args.sessions:
        wanted = set(args.sessions)
        sessions = [s for s in sessions if s["session_id"] in wanted]

    leg_scores: list[dict[str, Any]] = []
    sm_scores: list[dict[str, Any]] = []
    all_dense: list[dict[str, Any]] = []
    all_divs: list[dict[str, Any]] = []
    all_cv_lats: list[float] = []
    session_meta: list[dict[str, Any]] = []

    for sess in sessions:
        if args.obs_cache_dir is not None:
            sess_cache = args.obs_cache_dir / f"{sess['session_id']}.pkl"
        else:
            sess_cache = args.obs_cache if len(sessions) == 1 else None
        l_sc, s_sc, d_aud, divs, cv_lats, n_frames = evaluate_session(
            sess,
            perc,
            advisor,
            dex,
            base_hz=args.base_hz,
            obs_cache_path=sess_cache,
            refresh_evidence=args.refresh_evidence,
        )
        leg_scores.append(l_sc)
        sm_scores.append(s_sc)
        all_dense.extend(d_aud)
        all_divs.extend(divs)
        all_cv_lats.extend(cv_lats)
        session_meta.append({
            "session_id": sess["session_id"],
            "label_split": sess["split"],
            "split": _evaluation_split(sess, inv),
            "observation_source": s_sc["observation_source"],
            "video_file": sess["video_file"],
            "sampled_frames": n_frames,
            "battles": len(sess["battles"]),
            "decisions": sum(len(b["decisions"]) for b in sess["battles"]),
            "dense_probe_windows": sess.get("dense_probe_windows") or [],
        })

    # Run deterministic synthetic perturbation controls using default primary team
    own_specs, packed_team = load_own_team_from_export(DEFAULT_TEAM_PATH, DEFAULT_DEX_PATH)
    synth_results = _run_synthetic_perturbations(own_specs, packed_team, dex, advisor)

    leg_agg = _aggregate_system(leg_scores, all_cv_lats)
    sm_agg = _aggregate_system(sm_scores, all_cv_lats)

    dev_count = sum(1 for s in session_meta if s["split"] == "dev")
    acc_count = sum(1 for s in session_meta if s["split"] == "acceptance")
    scorecard = {
        "schema": "switch-advisor-replay-scorecard-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "benchmark_file": str(args.benchmark.relative_to(ROOT)).replace("\\", "/") if args.benchmark.is_relative_to(ROOT) else str(args.benchmark),
            "inventory_file": str(args.inventory.relative_to(ROOT)).replace("\\", "/") if args.inventory.is_relative_to(ROOT) else str(args.inventory),
            "capture_profile": "1920x1080 @ 60fps OBS Switch 1.3.0 (English UI, Reg M-D)",
            "base_hz": args.base_hz,
            "checkpoint_path": str(args.checkpoint.relative_to(ROOT)).replace("\\", "/") if args.checkpoint.is_relative_to(ROOT) else str(args.checkpoint),
            "checkpoint_file_sha256": advisor.checkpoint_file_sha256,
            "model_param_sha256": advisor.model_param_sha256,
            "species_cnn_path": "src/cv_bridge/assets/species_cls.pt",
            "species_cnn_sha256": _sha256_file(DEFAULT_SPECIES_CNN),
            "pikapro_version": advisor.pikapro_version,
            "sessions_evaluated": session_meta,
        },
        "qualification": {
            "dev_sessions_evaluated": dev_count,
            "acceptance_sessions_evaluated": acc_count,
            "acceptance_gate_status": "UNQUALIFIED_DEV_ONLY" if acc_count == 0 else "EVALUATED_WITH_ACCEPTANCE",
            "unqualified_acceptance_gaps": inv.get("unqualified_acceptance_gaps") or [],
        },
        "systems": {
            "legacy": leg_agg,
            "state_machine_v1": sm_agg,
        },
        "dense_window_audits": all_dense,
        "first_divergences": all_divs,
        "synthetic_perturbations": synth_results,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(scorecard, indent=2), encoding="utf-8")
    print(f"\n[eval] Wrote replay scorecard to: {args.out}", flush=True)

    # Compact console summary table
    for name, agg in (("LEGACY          ", leg_agg), ("STATE_MACHINE_V1", sm_agg)):
        cov = agg["decision_coverage"]["overall"]
        s = agg["safety_and_correctness_counts"]
        f = agg["field_accuracy"]
        lat = agg["latency_ms"]
        print(
            f"  {name} | cov={cov['covered']}/{cov['total']} "
            f"| wrong_slot={s['wrong_slot_or_fabricated_pass_recs']} "
            f"| fab_pass={s['fabricated_pass_recs']} "
            f"| illegal_tgt={s['illegal_target_recs']} "
            f"| spur_vol_fs={s['spurious_voluntary_force_switch_recs']} "
            f"| stale_hud={s['stale_advice_during_animation_or_results_frames']} "
            f"| slot_sp={f['slot_species']['matched']}/{f['slot_species']['total']} "
            f"| ally_hp={f['ally_exact_hp']['matched']}/{f['ally_exact_hp']['total']} "
            f"| pol_p95={lat['policy_p95']}ms",
            flush=True,
        )
    synth_leg = sum(1 for r in synth_results if r["legacy_pass"])
    synth_sm = sum(1 for r in synth_results if r["state_machine_v1_pass"])
    print(f"  SYNTHETIC PERTURBATIONS | legacy={synth_leg}/{len(synth_results)} | state_machine_v1={synth_sm}/{len(synth_results)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
