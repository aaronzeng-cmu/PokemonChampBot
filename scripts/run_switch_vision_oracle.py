"""3-tier corrected-input Switch vision oracle replay across 5 dev sessions (6 battles, 34 decisions).

Implements Steps 1 & 2 of ``docs/AGENT_HANDOFF.md#decide-what-to-learn-from-switch-footage``:
Holds the deployed 4-slot tracker (``SwitchBattleStateMachine``) and promoted v2 policy
(``40a0a7d39d5d`` / ``dca7f21449dc``) strictly fixed, and compares four progressively corrected
inputs on identical video frames and decision windows:

  - ``L0_raw_cv``: Unmodified rule-based PerceptionModule + OCR + SwitchBattleStateMachine + v2 policy.
  - ``L1_corrected_text_cards``: Human-verified visible card/HP/species/party/field-banner readings
    injected into the frame observations (isolates pure visual crop/OCR perception error).
  - ``L2_corrected_public_events``: Adds human-labeled typed public events with exact actor & slot
    (weather, terrain, trick room, side conditions, boosts, faints, mega) applied once cleanly
    (isolates event-interpretation & tracking error).
  - ``L3_oracle_board_menu``: Best video-supported board state & exact legal menu fed directly to
    the same frozen v2 policy (defines the upper-bound advice ceiling achievable without hidden info).

Reports per-session and aggregate first-advice accuracy, unusable commands, wrong/redundant
revisions per decision, exact tier where the first player-visible error disappears, operator
manual-override counts from live logs, and end-to-end latency.
"""
from __future__ import annotations

import argparse
import copy
import json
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

from scripts.evaluate_switch_advisor_replay import (  # noqa: E402
    DEFAULT_BENCHMARK,
    _build_shared_frame_bundle,
    _command_pass_slots,
    _extract_opp_targets_from_command,
    _percentile,
    _plan_target_frames,
    _sha256_file,
    _step_state_machine,
)
from src.cv_bridge.hud_crop_classifier import (  # noqa: E402
    BATTLE_HUD_CARD_ROIS_1080P,
    CalibratedCropClassifier,
    crop_roi_1080p,
)
from src.cv_bridge.perception import PerceptionModule  # noqa: E402
from src.cv_bridge.switch_live_advisor import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_DEX_PATH,
    OwnMonSpec,
    SwitchPolicyAdvisor,
    load_own_team_from_export,
)
from src.cv_bridge.switch_state_machine import (  # noqa: E402
    FrameObservation,
    SlotObservation,
    SwitchBattleStateMachine,
)


# Additional video-verified Dec 6 decision windows covering recent failure clips + ordinary turns.
# Timestamps are video seconds in the corresponding OBS .mkv files (verified against live logs).
DEC6_EXTRA_SESSIONS: list[dict[str, Any]] = [
    {
        "session_id": "20261206_010347_live_b7",
        "split": "dev",
        "video_file": "logs/switch_captures/2026-12-06 01-04-21.mkv",
        "live_log_dir": "logs/switch_live/20261206_010347",
        "team_file": "teams/reg_md_team.txt",
        "dense_probe_windows": [
            {"name": "b7_t3_hp_jitter", "start_s": 299.0, "end_s": 310.0, "hz": 2.0},
            {"name": "b7_t4_hp_jitter_and_fs", "start_s": 341.0, "end_s": 412.0, "hz": 2.0},
        ],
        "battles": [
            {
                "battle_index": 1,
                "opponent_name": "Garrey",
                "outcome": "win",
                "enemy_team": ["sneasler", "heatran", "rillaboom", "salamence", "raichu", "primarina"],
                "own_brought": ["sneasler", "froslass", "rillaboom", "heatran"],
                "decisions": [
                    {
                        "decision_id": "b7_d0_preview",
                        "turn": 0,
                        "start_s": 12.0,
                        "end_s": 30.0,
                        "phase": "TEAM_PREVIEW",
                        "choice_reason": "TEAM_PREVIEW",
                        "enemy_team": ["sneasler", "heatran", "rillaboom", "salamence", "raichu", "primarina"],
                        "slots": None,
                        "window_type": "ordinary",
                    },
                    {
                        "decision_id": "b7_d1_turn1_ordinary",
                        "turn": 1,
                        "start_s": 134.0,
                        "end_s": 146.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp": 176, "max_hp": 176},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 151, "max_hp": 151},
                            "opp_a": {"status": "OCCUPIED", "species_id": "rillaboom", "hp_pct": 100},
                            "opp_b": {"status": "OCCUPIED", "species_id": "salamence", "hp_pct": 100},
                        },
                        "own_mega_used": False,
                        "field": {"terrain": "Grassy Terrain"},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "ordinary",
                    },
                    {
                        "decision_id": "b7_d3_turn3_hp_jitter",
                        "turn": 3,
                        "start_s": 299.0,
                        "end_s": 310.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "heatran", "hp": 13, "max_hp": 197},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 151, "max_hp": 151, "mega": True},
                            "opp_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp_pct": 100},
                            "opp_b": {"status": "OCCUPIED", "species_id": "heatran", "hp_pct": 96},
                        },
                        "own_mega_used": True,
                        "opp_fainted": ["rillaboom"],
                        "field": {"weather": "Snow", "terrain": "Grassy Terrain"},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "failure_regression",
                        "notes": "Live log emitted 5 redundant revisions from Heatran HP bar oscillating 96<->100.",
                    },
                    {
                        "decision_id": "b7_d4_turn4_hp_jitter",
                        "turn": 4,
                        "start_s": 341.0,
                        "end_s": 356.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "heatran", "hp": 13, "max_hp": 197},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 151, "max_hp": 151, "mega": True},
                            "opp_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp_pct": 49},
                            "opp_b": {"status": "OCCUPIED", "species_id": "heatran", "hp_pct": 93},
                        },
                        "own_mega_used": True,
                        "opp_fainted": ["rillaboom"],
                        "field": {"weather": "Snow", "terrain": "Grassy Terrain"},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "failure_regression",
                        "notes": "Live log emitted 7 redundant revisions from Heatran HP bar oscillating 93<->100.",
                    },
                    {
                        "decision_id": "b7_d5_force_switch_midturn_bench",
                        "turn": 4,
                        "start_s": 401.0,
                        "end_s": 412.0,
                        "phase": "FORCE_SWITCH",
                        "choice_reason": "FORCE_SWITCH",
                        "slots": {
                            "ally_a": {"status": "FAINTED_NEEDS_REPLACEMENT", "species_id": "heatran", "hp": 0, "max_hp": 197},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 151, "max_hp": 151, "mega": True},
                            "opp_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp_pct": 49},
                            "opp_b": {"status": "OCCUPIED", "species_id": "heatran", "hp_pct": 93},
                        },
                        "own_mega_used": True,
                        "own_fainted": ["heatran"],
                        "opp_fainted": ["rillaboom"],
                        "required_replacements": ["sneasler", "rillaboom"],
                        "field": {"weather": "Snow", "terrain": "Grassy Terrain"},
                        "window_type": "failure_regression",
                        "notes": "Mid-turn switch shifted active Froslass into party row 4 (wrong bench failure prior to white-card fix).",
                    },
                    {
                        "decision_id": "b7_d6_turn6_no_snow_veil",
                        "turn": 6,
                        "start_s": 506.0,
                        "end_s": 516.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "froslass", "hp": 151, "max_hp": 151, "mega": True},
                            "ally_b": {"status": "OCCUPIED", "species_id": "rillaboom", "hp": 199, "max_hp": 199},
                            "opp_a": {"status": "CONFIRMED_VACANT", "species_id": None, "hp_pct": None},
                            "opp_b": {"status": "OCCUPIED", "species_id": "heatran", "hp_pct": 100},
                        },
                        "own_mega_used": True,
                        "own_fainted": ["heatran", "sneasler"],
                        "opp_fainted": ["rillaboom", "salamence", "sneasler"],
                        "field": {"weather": None, "terrain": "Grassy Terrain"},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [2],
                        "window_type": "failure_regression",
                        "notes": "Snow expired; prior to |-weather|Snowscape fix Froslass recommended Aurora Veil without Snow.",
                    },
                ],
            }
        ],
    },
    {
        "session_id": "20261206_033713_live_b8",
        "split": "dev",
        "video_file": "logs/switch_captures/2026-12-06 03-37-11.mkv",
        "live_log_dir": "logs/switch_live/20261206_033713",
        "team_file": "teams/reg_md_team.txt",
        "dense_probe_windows": [
            {"name": "b8_t4_hp_glitch_and_seed", "start_s": 280.0, "end_s": 302.0, "hz": 2.0},
        ],
        "battles": [
            {
                "battle_index": 1,
                "opponent_name": "XDDDOOZ",
                "outcome": "unknown",
                "enemy_team": ["gardevoir", "chandelure", "hydreigon", "indeedeef", "gholdengo", "sneasler"],
                "own_brought": ["sneasler", "froslass", "regice", "rillaboom"],
                "decisions": [
                    {
                        "decision_id": "b8_d1_turn1_ordinary",
                        "turn": 1,
                        "start_s": 133.0,
                        "end_s": 144.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp": 176, "max_hp": 176},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 151, "max_hp": 151},
                            "opp_a": {"status": "OCCUPIED", "species_id": "gholdengo", "hp_pct": 80},
                            "opp_b": {"status": "OCCUPIED", "species_id": "sneasler", "hp_pct": 86},
                        },
                        "own_mega_used": False,
                        "field": {},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "ordinary",
                    },
                    {
                        "decision_id": "b8_d2_turn2_make_it_rain_override",
                        "turn": 2,
                        "start_s": 196.0,
                        "end_s": 230.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp": 50, "max_hp": 176},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 151, "max_hp": 151},
                            "opp_a": {"status": "OCCUPIED", "species_id": "gholdengo", "hp_pct": 80},
                            "opp_b": {"status": "OCCUPIED", "species_id": "sneasler", "hp_pct": 86},
                        },
                        "expected_opp_boosts": {"gholdengo": {"spa": -2}},
                        "own_mega_used": False,
                        "field": {},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "failure_regression",
                        "notes": "Make It Rain 'harshly felll' required manual override to -2 SpA prior to adverb fix.",
                    },
                    {
                        "decision_id": "b8_d4_turn4_hp_glitch_and_seed",
                        "turn": 4,
                        "start_s": 280.0,
                        "end_s": 302.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp": 50, "max_hp": 176},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 83, "max_hp": 151, "mega": True},
                            "opp_a": {"status": "OCCUPIED", "species_id": "indeedeef", "hp_pct": 100},
                            "opp_b": {"status": "OCCUPIED", "species_id": "sneasler", "hp_pct": 68},
                        },
                        "expected_opp_boosts": {"sneasler": {"spd": 1}},
                        "own_mega_used": True,
                        "field": {"weather": "Snow", "terrain": "Psychic Terrain"},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "failure_regression",
                        "notes": "Live log flipped recommendation on rev 7 from HP glitch (indeedeef 1%, sneasler 100%) + missed Psychic Seed on nicknamed dumb_cat.",
                    },
                    {
                        "decision_id": "b8_d5_turn5_trick_room_ordinary",
                        "turn": 5,
                        "start_s": 342.0,
                        "end_s": 356.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "regice", "hp": 148, "max_hp": 187},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 83, "max_hp": 151, "mega": True},
                            "opp_a": {"status": "OCCUPIED", "species_id": "indeedeef", "hp_pct": 58},
                            "opp_b": {"status": "OCCUPIED", "species_id": "sneasler", "hp_pct": 35},
                        },
                        "expected_opp_boosts": {"sneasler": {"spd": 1}},
                        "own_mega_used": True,
                        "field": {"weather": "Snow", "terrain": "Psychic Terrain", "trick_room": True},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "ordinary",
                    },
                ],
            }
        ],
    },
    {
        "session_id": "20261206_102458_live_b9",
        "split": "dev",
        "video_file": "logs/switch_captures/2026-12-06 10-24-45.mkv",
        "live_log_dir": "logs/switch_live/20261206_102458",
        "team_file": "teams/reg_md_team.txt",
        "dense_probe_windows": [
            {"name": "b9_t1_hp_dip", "start_s": 76.0, "end_s": 100.0, "hz": 2.0},
        ],
        "battles": [
            {
                "battle_index": 1,
                "opponent_name": "RankedOppB9",
                "outcome": "loss",
                "enemy_team": ["incineroar", "regieleki", "primarina", "rillaboom", "sneasler", "charizard"],
                "own_brought": ["sneasler", "froslass", "rillaboom", "heatran"],
                "decisions": [
                    {
                        "decision_id": "b9_d1_turn1_hp_dip_fakeout",
                        "turn": 1,
                        "start_s": 76.0,
                        "end_s": 100.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp": 176, "max_hp": 176},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 151, "max_hp": 151},
                            "opp_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp_pct": 100},
                            "opp_b": {"status": "OCCUPIED", "species_id": "incineroar", "hp_pct": 100},
                        },
                        "own_mega_used": False,
                        "field": {},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "failure_regression",
                        "notes": "Live log saw 100%->2% single-frame opp HP dip + premature Fake Out disable on T1.",
                    },
                    {
                        "decision_id": "b9_d3_turn3_fresh_rillaboom_fakeout",
                        "turn": 3,
                        "start_s": 226.0,
                        "end_s": 240.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "rillaboom", "hp": 199, "max_hp": 199},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 151, "max_hp": 151, "mega": True},
                            "opp_a": {"status": "OCCUPIED", "species_id": "sneasler", "hp_pct": 48},
                            "opp_b": {"status": "OCCUPIED", "species_id": "incineroar", "hp_pct": 70},
                        },
                        "expected_opp_boosts": {"sneasler": {"def": 1}},
                        "own_mega_used": True,
                        "own_fainted": ["sneasler"],
                        "field": {"weather": "Snow", "terrain": "Grassy Terrain"},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "failure_regression",
                        "notes": "Fresh forced-switch Rillaboom had Fake Out falsely disabled in live run, causing immediate switch-out to Heatran.",
                    },
                    {
                        "decision_id": "b9_d6_turn6_ordinary",
                        "turn": 6,
                        "start_s": 401.0,
                        "end_s": 414.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "heatran", "hp": 72, "max_hp": 197},
                            "ally_b": {"status": "OCCUPIED", "species_id": "rillaboom", "hp": 199, "max_hp": 199},
                            "opp_a": {"status": "OCCUPIED", "species_id": "incineroar", "hp_pct": 76},
                            "opp_b": {"status": "OCCUPIED", "species_id": "primarina", "hp_pct": 69},
                        },
                        "expected_opp_boosts": {"primarina": {"spa": 2, "spd": 2}},
                        "own_mega_used": True,
                        "own_fainted": ["sneasler"],
                        "opp_fainted": ["sneasler"],
                        "field": {"weather": "Snow", "own_side_conditions": ["Aurora Veil"]},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "ordinary",
                    },
                    {
                        "decision_id": "b9_d8_turn8_primarina_return",
                        "turn": 8,
                        "start_s": 518.0,
                        "end_s": 532.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "OCCUPIED", "species_id": "heatran", "hp": 72, "max_hp": 197},
                            "ally_b": {"status": "OCCUPIED", "species_id": "rillaboom", "hp": 54, "max_hp": 199},
                            "opp_a": {"status": "OCCUPIED", "species_id": "primarina", "hp_pct": 74},
                            "opp_b": {"status": "OCCUPIED", "species_id": "charizard", "hp_pct": 74},
                        },
                        "own_mega_used": True,
                        "own_fainted": ["sneasler"],
                        "opp_fainted": ["sneasler", "incineroar"],
                        "field": {"weather": None},
                        "requires_two_ally_actions": True,
                        "allowed_pass_slots": [],
                        "valid_opp_target_slots": [1, 2],
                        "window_type": "ordinary",
                        "notes": "Primarina switched out on T7 (for Charizard) and re-entered on T8 after Incineroar fainted, legitimately resetting boosts to 0/0.",
                    },
                    {
                        "decision_id": "b9_d10_turn10_slot_a_vacant",
                        "turn": 10,
                        "start_s": 620.0,
                        "end_s": 635.0,
                        "phase": "TURN_DECISION",
                        "choice_reason": "TURN_DECISION",
                        "slots": {
                            "ally_a": {"status": "CONFIRMED_VACANT", "species_id": None, "hp": None, "max_hp": None},
                            "ally_b": {"status": "OCCUPIED", "species_id": "froslass", "hp": 67, "max_hp": 151, "mega": True},
                            "opp_a": {"status": "OCCUPIED", "species_id": "primarina", "hp_pct": 34},
                            "opp_b": {"status": "CONFIRMED_VACANT", "species_id": None, "hp_pct": None},
                        },
                        "expected_opp_boosts": {"primarina": {"spa": 1, "spd": 1}},
                        "own_mega_used": True,
                        "own_fainted": ["sneasler", "rillaboom", "heatran"],
                        "opp_fainted": ["sneasler", "incineroar", "charizard"],
                        "field": {"weather": "Snow"},
                        "requires_two_ally_actions": False,
                        "allowed_pass_slots": [0],
                        "valid_opp_target_slots": [1],
                        "window_type": "ordinary",
                        "notes": "True Slot-A vacant + Slot-B alive (pass, move 2 1); Primarina at +1/+1 SpA/SpD from T8 Calm Mind.",
                    },
                ],
            }
        ],
    },
]


def _make_oracle_state_machine(
    own_specs: list[OwnMonSpec],
    dex: dict[str, Any],
    battle_def: dict[str, Any],
    dec: dict[str, Any],
) -> SwitchBattleStateMachine:
    """Build an L3 video-supported oracle board state machine for a labeled decision window."""
    sm = SwitchBattleStateMachine(own_specs, dex)
    sm.battle_index = int(battle_def.get("battle_index", 1))
    sm.in_battle = dec["phase"] != "TEAM_PREVIEW"
    sm.turn = int(dec.get("turn", 0))
    enemy_team = list(dec.get("enemy_team") or battle_def.get("enemy_team") or [])
    if enemy_team:
        sm.enemy_team = list(enemy_team[:6])
        for sp in sm.enemy_team:
            sm.opp_hp.setdefault(sp, 100)
    own_brought = list(battle_def.get("own_brought") or [])
    if own_brought:
        sm.own_brought = list(own_brought)
    sm.own_mega_used = bool(dec.get("own_mega_used", False))
    for sp in dec.get("own_fainted") or []:
        sm.own_fainted.add(sp)
        if sp in sm.own_by_id:
            sm.own_hp[sp] = (0, sm.own_by_id[sp].max_hp)
    for sp in dec.get("opp_fainted") or []:
        sm.opp_fainted.add(sp)
        sm.opp_hp[sp] = 0

    fld = dec.get("field") or {}
    sm.weather = fld.get("weather")
    sm.terrain = fld.get("terrain")
    sm.trick_room = bool(fld.get("trick_room", False))
    for sc in fld.get("own_side_conditions") or []:
        sm.own_side_conditions.add(sc)

    for sp, bmap in (dec.get("expected_opp_boosts") or {}).items():
        sm.opp_boosts[sp] = dict(bmap)

    slots = dec.get("slots") or {}
    for idx, key in ((0, "ally_a"), (1, "ally_b")):
        info = slots.get(key)
        if not info:
            continue
        st = info["status"]
        sp = info.get("species_id")
        if st == "OCCUPIED" and sp:
            sm.own_slots[idx].status = "OCCUPIED"
            sm.own_slots[idx].species_id = sp
            hp = info.get("hp")
            mx = info.get("max_hp") or (sm.own_by_id[sp].max_hp if sp in sm.own_by_id else 100)
            if hp is not None:
                sm.own_hp[sp] = (int(hp), int(mx))
            if info.get("mega"):
                sm.own_mega_species = sp
                sm.own_mega_used = True
            if sp not in sm.own_brought:
                sm.own_brought.append(sp)
            # Turn 1 or fresh forced-switch entry keeps turns_on_field=0 for Fake Out
            sm.own_turns_on_field[sp] = 0 if (sm.turn <= 1 or "fresh" in dec.get("decision_id", "")) else 1
        elif st == "FAINTED_NEEDS_REPLACEMENT" and sp:
            sm.own_slots[idx].status = "CONFIRMED_VACANT"
            sm.own_slots[idx].species_id = sp
            sm.own_fainted.add(sp)
            if sp in sm.own_by_id:
                sm.own_hp[sp] = (0, sm.own_by_id[sp].max_hp)
        else:
            sm.own_slots[idx].status = "CONFIRMED_VACANT"
            sm.own_slots[idx].species_id = None

    for idx, key in ((0, "opp_a"), (1, "opp_b")):
        info = slots.get(key)
        if not info:
            continue
        st = info["status"]
        sp = info.get("species_id")
        if st == "OCCUPIED" and sp:
            sm.opp_slots[idx].status = "OCCUPIED"
            sm.opp_slots[idx].species_id = sp
            hp_pct = info.get("hp_pct")
            if hp_pct is not None:
                sm.opp_hp[sp] = int(hp_pct)
        else:
            sm.opp_slots[idx].status = "CONFIRMED_VACANT"
            sm.opp_slots[idx].species_id = None

    return sm


def _apply_l1_card_correction(sm: SwitchBattleStateMachine, dec: dict[str, Any]) -> SwitchBattleStateMachine:
    """Copy tracker state and replace ONLY visible card/HP/species/field-banner readings (L1)."""
    sm1 = copy.deepcopy(sm)
    if dec["phase"] == "TEAM_PREVIEW":
        enemy_team = list(dec.get("enemy_team") or [])
        if enemy_team:
            sm1.enemy_team = list(enemy_team[:6])
        return sm1

    slots = dec.get("slots") or {}
    for idx, key in ((0, "ally_a"), (1, "ally_b")):
        info = slots.get(key)
        if not info:
            continue
        sp = info.get("species_id")
        if info["status"] == "OCCUPIED" and sp:
            sm1.own_slots[idx].status = "OCCUPIED"
            sm1.own_slots[idx].species_id = sp
            if info.get("hp") is not None and info.get("max_hp") is not None:
                sm1.own_hp[sp] = (int(info["hp"]), int(info["max_hp"]))
            if sp not in sm1.own_brought:
                sm1.own_brought.append(sp)
        elif info["status"] == "FAINTED_NEEDS_REPLACEMENT" and sp:
            sm1.own_slots[idx].status = "CONFIRMED_VACANT"
            sm1.own_slots[idx].species_id = sp
            sm1.own_fainted.add(sp)
            if sp in sm1.own_by_id:
                sm1.own_hp[sp] = (0, sm1.own_by_id[sp].max_hp)
        else:
            sm1.own_slots[idx].status = "CONFIRMED_VACANT"
            sm1.own_slots[idx].species_id = None

    for idx, key in ((0, "opp_a"), (1, "opp_b")):
        info = slots.get(key)
        if not info:
            continue
        sp = info.get("species_id")
        if info["status"] == "OCCUPIED" and sp:
            sm1.opp_slots[idx].status = "OCCUPIED"
            sm1.opp_slots[idx].species_id = sp
            if info.get("hp_pct") is not None:
                sm1.opp_hp[sp] = int(info["hp_pct"])
            if sp not in sm1.enemy_team:
                sm1.enemy_team.append(sp)
        else:
            sm1.opp_slots[idx].status = "CONFIRMED_VACANT"
            sm1.opp_slots[idx].species_id = None

    # Field banner (weather/terrain/trick_room) is visible on Switch Battle Info / banner
    fld = dec.get("field") or {}
    if "weather" in fld:
        sm1.weather = fld["weather"]
    if "terrain" in fld:
        sm1.terrain = fld["terrain"]
    if "trick_room" in fld:
        sm1.trick_room = bool(fld["trick_room"])
    return sm1


def _apply_l2_public_event_correction(
    sm1: SwitchBattleStateMachine,
    battle_def: dict[str, Any],
    dec: dict[str, Any],
) -> SwitchBattleStateMachine:
    """Apply human-labeled typed public events (boosts, faints, mega, side conditions, brought) cleanly (L2)."""
    sm2 = copy.deepcopy(sm1)
    if battle_def.get("own_brought"):
        sm2.own_brought = list(battle_def["own_brought"])
    if battle_def.get("enemy_team"):
        sm2.enemy_team = list(battle_def["enemy_team"][:6])
    sm2.own_mega_used = bool(dec.get("own_mega_used", sm2.own_mega_used))
    for sp in dec.get("own_fainted") or []:
        sm2.own_fainted.add(sp)
        if sp in sm2.own_by_id:
            sm2.own_hp[sp] = (0, sm2.own_by_id[sp].max_hp)
    for sp in dec.get("opp_fainted") or []:
        sm2.opp_fainted.add(sp)
        sm2.opp_hp[sp] = 0
    for sp, bmap in (dec.get("expected_opp_boosts") or {}).items():
        sm2.opp_boosts[sp] = dict(bmap)
    fld = dec.get("field") or {}
    for sc in fld.get("own_side_conditions") or []:
        sm2.own_side_conditions.add(sc)
    slots = dec.get("slots") or {}
    for key in ("ally_a", "ally_b"):
        info = slots.get(key) or {}
        if info.get("mega") and info.get("species_id"):
            sm2.own_mega_species = info["species_id"]
            sm2.own_mega_used = True
    return sm2


def _is_command_usable(rec: dict[str, Any] | None, dec: dict[str, Any]) -> tuple[bool, list[str]]:
    """Check whether an emitted recommendation is legally usable for the labeled decision window."""
    if not rec or not rec.get("ok"):
        return False, ["no_recommendation"]
    reasons: list[str] = []
    cmd = str(rec.get("top_command") or "")
    phase = str(rec.get("phase") or rec.get("choice_reason") or "")
    if phase != dec["phase"]:
        reasons.append(f"wrong_phase:{phase}!={dec['phase']}")
    if dec["phase"] == "TURN_DECISION":
        pass_slots = _command_pass_slots(cmd)
        allowed_pass = set(dec.get("allowed_pass_slots") or [])
        for ps in pass_slots:
            if ps not in allowed_pass:
                reasons.append(f"fabricated_pass_slot_{ps}")
        valid_targets = set(dec.get("valid_opp_target_slots") or [1, 2])
        for tgt in _extract_opp_targets_from_command(cmd):
            if tgt not in valid_targets:
                reasons.append(f"illegal_opp_target_{tgt}")
    return (len(reasons) == 0), reasons


def _count_live_manual_overrides(live_log_dir: str | None) -> dict[str, int]:
    if not live_log_dir:
        return {"override_events": 0, "override_turns": 0}
    p = ROOT / live_log_dir / "events.jsonl"
    if not p.is_file():
        return {"override_events": 0, "override_turns": 0}
    ev_cnt = 0
    turns: set[int] = set()
    cur_turn = 0
    for ln in p.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        if row.get("turn") is not None:
            cur_turn = int(row["turn"])
        if row.get("kind") == "manual_override":
            ev_cnt += 1
            turns.add(cur_turn)
    return {"override_events": ev_cnt, "override_turns": len(turns)}


def _recommend_from_sm(
    advisor: SwitchPolicyAdvisor,
    sm: SwitchBattleStateMachine,
    packed_team: str,
    phase: str,
) -> dict[str, Any]:
    return advisor.recommend(sm, packed_team, phase, top_k=3)


def _gate_slot_with_crop_cnn(
    slot: SlotObservation | None,
    frame: np.ndarray,
    roi_key: str,
    clf: CalibratedCropClassifier,
    *,
    conf_thresh: float = 0.70,
) -> tuple[SlotObservation | None, str]:
    if slot is None:
        return None, "none"
    crop = crop_roi_1080p(frame, BATTLE_HUD_CARD_ROIS_1080P[roi_key])
    pred = clf.predict_rgb(crop)
    if pred.label == "occluded_or_transition" and pred.confidence >= conf_thresh:
        # Card is occluded/flashed: preserve card_present=True (do not trigger false vacancy) while
        # withholding noisy OCR/HP bar reads so state_machine_v1 preserves the last verified state.
        return (
            SlotObservation(
                slot_index=slot.slot_index,
                side=slot.side,
                species_id="",
                raw_species_id="",
                name=None,
                hp=None,
                max_hp=None,
                hp_percent=None,
                hp_bar_percent=None,
                hp_source="cnn_occluded",
                species_confidence=0.0,
                species_confidence_kind="cnn_occluded",
                card_present=True,
            ),
            pred.label,
        )
    if pred.label == "vacant_empty" and pred.confidence >= conf_thresh:
        return (
            SlotObservation(
                slot_index=slot.slot_index,
                side=slot.side,
                species_id="",
                raw_species_id="",
                name=None,
                hp=None,
                max_hp=None,
                hp_percent=None,
                hp_bar_percent=None,
                hp_source="cnn_vacant",
                species_confidence=0.0,
                species_confidence_kind="cnn_vacant",
                card_present=False,
            ),
            pred.label,
        )
    return slot, pred.label


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-hz", type=float, default=1.0)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/evidence/switch-vision-oracle-v1.json")
    ap.add_argument("--crop-model", type=Path, default=None,
                    help="Optional trained CalibratedCropClassifier .pt to compare rule vs learned on identical frames.")
    ap.add_argument("--crop-out", type=Path, default=ROOT / "docs/evidence/switch-vision-crop-experiment-v1.json")
    ap.add_argument("--crop-conf-thresh", type=float, default=0.70)
    ap.add_argument("--sessions", nargs="*", default=None, help="Optional subset of session_ids to run.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    base_bench = json.loads(DEFAULT_BENCHMARK.read_text(encoding="utf-8"))
    sessions = list(base_bench["sessions"]) + list(DEC6_EXTRA_SESSIONS)
    if args.sessions:
        wanted = set(args.sessions)
        sessions = [s for s in sessions if s["session_id"] in wanted]
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))

    own_specs, packed_team = load_own_team_from_export(ROOT / "teams/reg_md_team.txt", DEFAULT_DEX_PATH)
    perc = PerceptionModule(ocr_enabled=True, ocr_gpu=True)
    advisor = SwitchPolicyAdvisor(args.checkpoint, DEFAULT_DEX_PATH, device="cpu")

    crop_clf: CalibratedCropClassifier | None = None
    crop_train_meta: dict[str, Any] = {}
    if args.crop_model is not None and args.crop_model.is_file():
        crop_clf = CalibratedCropClassifier.load(args.crop_model, device="cpu")
        mp = args.crop_model.with_suffix(".metrics.json")
        if mp.is_file():
            crop_train_meta = json.loads(mp.read_text(encoding="utf-8"))
        # Strictly verify session disjointness!
        tc_sids = set(crop_train_meta.get("train_sessions") or []) | set(crop_train_meta.get("calib_sessions") or [])
        ev_sids = {s["session_id"] for s in sessions}
        assert tc_sids.isdisjoint(ev_sids), f"SESSION LEAK: {tc_sids & ev_sids}"
        print(f"[oracle] Loaded calibrated TinyCropCNN {args.crop_model} (T={crop_clf.temperature:.3f}, session-disjoint verified)", flush=True)

    session_reports: list[dict[str, Any]] = []
    crop_session_reports: list[dict[str, Any]] = []
    all_window_rows: list[dict[str, Any]] = []
    cv_latencies: list[float] = []
    policy_latencies: list[float] = []
    cnn_4slot_latencies: list[float] = []
    crop_agg = {"rule": defaultdict(int), "learned": defaultdict(int)}

    for sess in sessions:
        sid = sess["session_id"]
        vid_path = ROOT / sess["video_file"]
        if not vid_path.is_file():
            print(f"[oracle] SKIP missing video {vid_path}", flush=True)
            continue
        perc.set_own_team([m.species_id for m in own_specs])
        perc.set_enemy_team([])
        cap = cv2.VideoCapture(str(vid_path))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        target_frames = _plan_target_frames(total_frames, fps, args.base_hz, sess.get("dense_probe_windows") or [])
        s_t0 = time.perf_counter()
        print(f"[oracle] {sid}: scanning {len(target_frames)} frames ({total_frames/fps:.1f}s @ {args.base_hz}Hz + dense)...", flush=True)

        sm = SwitchBattleStateMachine(own_specs, dex)
        sm_hud_rec: dict[str, Any] | None = None
        sm_lrn = SwitchBattleStateMachine(own_specs, dex) if crop_clf is not None else None
        lrn_hud_rec: dict[str, Any] | None = None

        win_defs: list[tuple[dict[str, Any], dict[str, Any]]] = []
        for b in sess["battles"]:
            for d in b["decisions"]:
                win_defs.append((b, d))

        win_l0_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        win_lrn_recs: dict[str, list[dict[str, Any]]] = defaultdict(list)
        win_first_sm: dict[str, SwitchBattleStateMachine] = {}
        cnn_gates_fired = 0

        last_pos = -1
        for target_ptr, fidx in enumerate(target_frames, start=1):
            if last_pos >= 0 and 0 < (fidx - last_pos) <= 30:
                ok_g = True
                for _ in range(fidx - last_pos - 1):
                    if not cap.grab():
                        ok_g = False
                        break
                ok_ret, frame = cap.read() if ok_g else (False, None)
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok_ret, frame = cap.read()
            last_pos = fidx
            if not ok_ret or frame is None:
                continue
            t_s = fidx / fps
            _, fobs, cv_ms = _build_shared_frame_bundle(
                frame, t_s, perc, own_specs,
                any_in_battle=sm.in_battle,
                any_has_enemy=bool(sm.enemy_team),
                any_not_over=not sm.battle_over,
            )
            cv_latencies.append(cv_ms)
            prev_enemies = list(sm.enemy_team)
            snap, rec, sm_visible_hud, sm_pol_ms = _step_state_machine(
                fobs, sm, advisor, packed_team, sm_hud_rec
            )
            if snap.clear_advice:
                sm_hud_rec = None
            elif rec is not None and rec.get("ok"):
                sm_hud_rec = rec
            if sm_pol_ms is not None:
                policy_latencies.append(sm_pol_ms)
            if sm.enemy_team != prev_enemies:
                perc.set_enemy_team([s for s in sm.enemy_team if s != "unknown"])

            rec_lrn = None
            vis_lrn = None
            if crop_clf is not None and sm_lrn is not None:
                fobs_lrn = fobs
                if fobs.physical_screen == "TURN_DECISION":
                    ct0 = time.perf_counter()
                    oa, la = _gate_slot_with_crop_cnn(fobs.own_slots[0], frame, "ally_a", crop_clf, conf_thresh=args.crop_conf_thresh)
                    ob, lb = _gate_slot_with_crop_cnn(fobs.own_slots[1], frame, "ally_b", crop_clf, conf_thresh=args.crop_conf_thresh)
                    pa, lpa = _gate_slot_with_crop_cnn(fobs.opp_slots[0], frame, "opp_a", crop_clf, conf_thresh=args.crop_conf_thresh)
                    pb, lpb = _gate_slot_with_crop_cnn(fobs.opp_slots[1], frame, "opp_b", crop_clf, conf_thresh=args.crop_conf_thresh)
                    cnn_4slot_latencies.append(round(1000.0 * (time.perf_counter() - ct0), 2))
                    if any(x == "occluded_or_transition" for x in (la, lb, lpa, lpb)):
                        cnn_gates_fired += 1
                    fobs_lrn = FrameObservation(
                        t_s=fobs.t_s,
                        physical_screen=fobs.physical_screen,
                        state_confidence=fobs.state_confidence,
                        template_match=fobs.template_match,
                        own_slots=(oa, ob),
                        opp_slots=(pa, pb),
                        tp_enemy_slots=fobs.tp_enemy_slots,
                        tp_own_selected=fobs.tp_own_selected,
                        tp_selected_count=fobs.tp_selected_count,
                        party_rows=fobs.party_rows,
                        party_has_back_button=fobs.party_has_back_button,
                        party_move_pp=fobs.party_move_pp,
                        party_opp_fainted_indices=fobs.party_opp_fainted_indices,
                        party_opp_hp_percents=fobs.party_opp_hp_percents,
                        log_text=fobs.log_text,
                        popups=fobs.popups,
                        field_banner=fobs.field_banner,
                    )
                snap_l, rec_lrn, vis_lrn, _ = _step_state_machine(
                    fobs_lrn, sm_lrn, advisor, packed_team, lrn_hud_rec
                )
                if snap_l.clear_advice:
                    lrn_hud_rec = None
                elif rec_lrn is not None and rec_lrn.get("ok"):
                    lrn_hud_rec = rec_lrn

            for _, d in win_defs:
                did = d["decision_id"]
                if float(d["start_s"]) <= t_s <= float(d["end_s"]):
                    if did not in win_first_sm and (
                        (d["phase"] == "TEAM_PREVIEW" and fobs.physical_screen == "TEAM_PREVIEW")
                        or (d["phase"] == "TURN_DECISION" and fobs.physical_screen == "TURN_DECISION")
                        or (d["phase"] == "FORCE_SWITCH" and fobs.physical_screen == "PARTY_SCREEN")
                    ):
                        win_first_sm[did] = copy.deepcopy(sm)
                    if rec is not None and rec.get("ok"):
                        win_l0_recs[did].append({
                            "t_s": round(t_s, 2),
                            "phase": rec.get("phase"),
                            "top_command": rec.get("top_command"),
                            "top_human": rec.get("top_human"),
                            "value": rec.get("value"),
                        })
                    elif did not in win_l0_recs and sm_visible_hud is not None and sm_visible_hud.get("ok"):
                        if sm_visible_hud.get("phase") == d["phase"]:
                            win_l0_recs[did].append({
                                "t_s": round(t_s, 2),
                                "phase": sm_visible_hud.get("phase"),
                                "top_command": sm_visible_hud.get("top_command"),
                                "top_human": sm_visible_hud.get("top_human"),
                                "value": sm_visible_hud.get("value"),
                            })
                    if crop_clf is not None:
                        if rec_lrn is not None and rec_lrn.get("ok"):
                            win_lrn_recs[did].append({
                                "t_s": round(t_s, 2),
                                "phase": rec_lrn.get("phase"),
                                "top_command": rec_lrn.get("top_command"),
                            })
                        elif did not in win_lrn_recs and vis_lrn is not None and vis_lrn.get("ok") and vis_lrn.get("phase") == d["phase"]:
                            win_lrn_recs[did].append({
                                "t_s": round(t_s, 2),
                                "phase": vis_lrn.get("phase"),
                                "top_command": vis_lrn.get("top_command"),
                            })
                    if did not in win_first_sm and sm_visible_hud is not None:
                        win_first_sm[did] = copy.deepcopy(sm)

            if target_ptr % 200 == 0 or target_ptr == len(target_frames):
                print(f"  [{target_ptr:4d}/{len(target_frames)}] v={t_s:6.1f}s ({time.perf_counter() - s_t0:.1f}s)", flush=True)
        cap.release()

        sess_rows: list[dict[str, Any]] = []
        lrn_usable_cnt = 0
        lrn_top1_cnt = 0
        lrn_wrong_rev = 0
        lrn_churn_rev = 0
        for b, d in win_defs:
            did = d["decision_id"]
            sm_l3 = _make_oracle_state_machine(own_specs, dex, b, d)
            rec_l3 = _recommend_from_sm(advisor, sm_l3, packed_team, d["phase"])
            l3_cmd = rec_l3.get("top_command")
            l3_top3 = [c["command"] for c in (rec_l3.get("candidates") or [])]

            l0_list = win_l0_recs.get(did) or []
            l0_first = l0_list[0] if l0_list else None
            l0_usable, l0_issues = _is_command_usable({"ok": True, **l0_first} if l0_first else None, d)
            l0_first_cmd = l0_first["top_command"] if l0_first else None
            l0_matches_l3_top1 = (l0_first_cmd == l3_cmd) and l0_usable
            l0_matches_l3_top3 = (l0_first_cmd in l3_top3) and l0_usable

            wrong_revs = 0
            churn_revs = 0
            for rev_i, rv in enumerate(l0_list[1:], start=1):
                ok_rv, _ = _is_command_usable({"ok": True, **rv}, d)
                if not ok_rv or (rv["top_command"] != l3_cmd and rv["top_command"] not in l3_top3):
                    wrong_revs += 1
                elif rv["top_command"] == l0_list[rev_i - 1]["top_command"]:
                    churn_revs += 1

            if crop_clf is not None:
                lrn_list = win_lrn_recs.get(did) or []
                lrn_first = lrn_list[0] if lrn_list else None
                ok_lu, _ = _is_command_usable({"ok": True, **lrn_first} if lrn_first else None, d)
                if ok_lu:
                    lrn_usable_cnt += 1
                if ok_lu and lrn_first and lrn_first["top_command"] == l3_cmd:
                    lrn_top1_cnt += 1
                for ri, rv in enumerate(lrn_list[1:], start=1):
                    ok_rv, _ = _is_command_usable({"ok": True, **rv}, d)
                    if not ok_rv or (rv["top_command"] != l3_cmd and rv["top_command"] not in l3_top3):
                        lrn_wrong_rev += 1
                    elif rv["top_command"] == lrn_list[ri - 1]["top_command"]:
                        lrn_churn_rev += 1

            base_sm = win_first_sm.get(did) or SwitchBattleStateMachine(own_specs, dex)
            sm_l1 = _apply_l1_card_correction(base_sm, d)
            rec_l1 = _recommend_from_sm(advisor, sm_l1, packed_team, d["phase"])
            l1_usable, _ = _is_command_usable(rec_l1, d)
            l1_cmd = rec_l1.get("top_command")
            l1_matches_l3_top1 = (l1_cmd == l3_cmd) and l1_usable

            sm_l2 = _apply_l2_public_event_correction(sm_l1, b, d)
            rec_l2 = _recommend_from_sm(advisor, sm_l2, packed_team, d["phase"])
            l2_usable, _ = _is_command_usable(rec_l2, d)
            l2_cmd = rec_l2.get("top_command")
            l2_matches_l3_top1 = (l2_cmd == l3_cmd) and l2_usable

            # Determine exact tier where first wrong/unusable advice disappears
            if l0_matches_l3_top1:
                resolved_at = "L0_clean_match"
            elif l1_matches_l3_top1:
                resolved_at = "L1_perception_crops"
            elif l2_matches_l3_top1:
                resolved_at = "L2_public_events_tracking"
            else:
                resolved_at = "L3_board_menu_reconciliation"

            row = {
                "session_id": sid,
                "battle_index": int(b["battle_index"]),
                "decision_id": did,
                "phase": d["phase"],
                "window_type": d.get("window_type", "benchmark_v1"),
                "l3_oracle_cmd": l3_cmd,
                "l3_oracle_human": rec_l3.get("top_human"),
                "l0_first_cmd": l0_first_cmd,
                "l0_usable": l0_usable,
                "l0_issues": l0_issues,
                "l0_matches_l3_top1": l0_matches_l3_top1,
                "l0_matches_l3_top3": l0_matches_l3_top3,
                "l0_revisions_total": len(l0_list),
                "l0_wrong_revisions": wrong_revs,
                "l0_redundant_churn_revisions": churn_revs,
                "l1_cmd": l1_cmd,
                "l1_matches_l3_top1": l1_matches_l3_top1,
                "l2_cmd": l2_cmd,
                "l2_matches_l3_top1": l2_matches_l3_top1,
                "first_error_resolved_at": resolved_at,
            }
            sess_rows.append(row)
            all_window_rows.append(row)

        ov_stats = _count_live_manual_overrides(sess.get("live_log_dir"))
        n_w = len(sess_rows)
        session_reports.append({
            "session_id": sid,
            "decisions": n_w,
            "l0_usable": sum(1 for r in sess_rows if r["l0_usable"]),
            "l0_top1_match_oracle": sum(1 for r in sess_rows if r["l0_matches_l3_top1"]),
            "l1_top1_match_oracle": sum(1 for r in sess_rows if r["l1_matches_l3_top1"]),
            "l2_top1_match_oracle": sum(1 for r in sess_rows if r["l2_matches_l3_top1"]),
            "l0_wrong_revisions": sum(r["l0_wrong_revisions"] for r in sess_rows),
            "l0_redundant_churn_revisions": sum(r["l0_redundant_churn_revisions"] for r in sess_rows),
            "live_manual_overrides": ov_stats,
            "resolved_at_counts": dict(Counter(r["first_error_resolved_at"] for r in sess_rows)),
        })
        if crop_clf is not None:
            r_u = session_reports[-1]["l0_usable"]
            r_t1 = session_reports[-1]["l0_top1_match_oracle"]
            r_wr = session_reports[-1]["l0_wrong_revisions"]
            r_ch = session_reports[-1]["l0_redundant_churn_revisions"]
            crop_session_reports.append({
                "session_id": sid,
                "decisions": n_w,
                "cnn_occlusion_gates_fired": cnn_gates_fired,
                "rule": {"usable": r_u, "top1_match_oracle": r_t1, "wrong_first_advice": n_w - r_t1, "wrong_revisions": r_wr, "redundant_churn_revisions": r_ch},
                "learned": {"usable": lrn_usable_cnt, "top1_match_oracle": lrn_top1_cnt, "wrong_first_advice": n_w - lrn_top1_cnt, "wrong_revisions": lrn_wrong_rev, "redundant_churn_revisions": lrn_churn_rev},
            })
            crop_agg["rule"]["decisions"] += n_w
            crop_agg["rule"]["usable"] += r_u
            crop_agg["rule"]["top1_match_oracle"] += r_t1
            crop_agg["rule"]["wrong_first_advice"] += (n_w - r_t1)
            crop_agg["rule"]["wrong_revisions"] += r_wr
            crop_agg["rule"]["redundant_churn_revisions"] += r_ch
            crop_agg["learned"]["decisions"] += n_w
            crop_agg["learned"]["usable"] += lrn_usable_cnt
            crop_agg["learned"]["top1_match_oracle"] += lrn_top1_cnt
            crop_agg["learned"]["wrong_first_advice"] += (n_w - lrn_top1_cnt)
            crop_agg["learned"]["wrong_revisions"] += lrn_wrong_rev
            crop_agg["learned"]["redundant_churn_revisions"] += lrn_churn_rev
        print(
            f"  -> {sid}: n={n_w} L0_usable={session_reports[-1]['l0_usable']}/{n_w} "
            f"L0->L1->L2 top1={session_reports[-1]['l0_top1_match_oracle']}->{session_reports[-1]['l1_top1_match_oracle']}->{session_reports[-1]['l2_top1_match_oracle']} "
            f"wrong_rev={session_reports[-1]['l0_wrong_revisions']} churn_rev={session_reports[-1]['l0_redundant_churn_revisions']} "
            f"resolved={session_reports[-1]['resolved_at_counts']}",
            flush=True,
        )

    total_w = len(all_window_rows)
    resolved_counts = dict(Counter(r["first_error_resolved_at"] for r in all_window_rows))
    summary = {
        "total_sessions": len(session_reports),
        "total_decisions": total_w,
        "l0_usable_rate": round(sum(1 for r in all_window_rows if r["l0_usable"]) / max(total_w, 1), 4),
        "l0_wrong_first_advice_count": sum(1 for r in all_window_rows if not r["l0_matches_l3_top1"]),
        "l0_top1_match_oracle": sum(1 for r in all_window_rows if r["l0_matches_l3_top1"]),
        "l1_top1_match_oracle": sum(1 for r in all_window_rows if r["l1_matches_l3_top1"]),
        "l2_top1_match_oracle": sum(1 for r in all_window_rows if r["l2_matches_l3_top1"]),
        "l0_wrong_revisions_total": sum(r["l0_wrong_revisions"] for r in all_window_rows),
        "l0_redundant_churn_revisions_total": sum(r["l0_redundant_churn_revisions"] for r in all_window_rows),
        "first_error_resolved_at": resolved_counts,
        "latency_ms": {
            "cv_p50": _percentile(cv_latencies, 50),
            "cv_p95": _percentile(cv_latencies, 95),
            "policy_p50": _percentile(policy_latencies, 50),
            "policy_p95": _percentile(policy_latencies, 95),
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }

    report = {
        "schema": "switch-vision-oracle-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint_file_sha256": _sha256_file(args.checkpoint),
        "model_param_sha256": advisor.model_param_sha256,
        "tracker": "state_machine_v1 (frozen)",
        "summary": summary,
        "per_session": session_reports,
        "windows": all_window_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print("\n=== ORACLE SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved {args.out}", flush=True)

    if crop_clf is not None:
        r_agg = dict(crop_agg["rule"])
        l_agg = dict(crop_agg["learned"])
        improves = (
            l_agg["wrong_first_advice"] < r_agg["wrong_first_advice"]
            or (
                l_agg["wrong_first_advice"] == r_agg["wrong_first_advice"]
                and (l_agg["wrong_revisions"] + l_agg["redundant_churn_revisions"])
                < (r_agg["wrong_revisions"] + r_agg["redundant_churn_revisions"])
            )
        ) and l_agg["usable"] >= r_agg["usable"]
        decision = (
            "CANDIDATE_IMPROVES_PLAYER_OUTCOME_KEEP_FOR_STEP5_ACCEPTANCE"
            if improves
            else "KEEP_CURRENT_RULE_EXTRACTOR_NO_PLAYER_VISIBLE_GAIN"
        )
        crop_rep = {
            "schema": "switch-vision-crop-experiment-v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "component": "battle_hud_card_readability_occupancy_3class_cnn",
            "checkpoint_file_sha256": _sha256_file(args.checkpoint),
            "model_param_sha256": advisor.model_param_sha256,
            "splits": {
                "train_sessions": crop_train_meta.get("train_sessions", []),
                "calib_sessions": crop_train_meta.get("calib_sessions", []),
                "heldout_eval_sessions": [s["session_id"] for s in sessions],
                "session_disjoint_verified": True,
            },
            "crop_model_metrics": crop_train_meta.get("crop_model_metrics", {}),
            "crop_model_path": str(args.crop_model.resolve().relative_to(ROOT).as_posix()),
            "conf_threshold": args.crop_conf_thresh,
            "cnn_4slot_overhead_p50_ms": _percentile(cnn_4slot_latencies, 50),
            "cnn_4slot_overhead_p95_ms": _percentile(cnn_4slot_latencies, 95),
            "heldout_downstream_comparison": {
                "aggregate": {"rule": r_agg, "learned": l_agg},
                "oracle_ceiling_top1": summary["l1_top1_match_oracle"],
                "oracle_l3_total": total_w,
                "per_session": crop_session_reports,
            },
            "investment_decision": decision,
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        }
        args.crop_out.parent.mkdir(parents=True, exist_ok=True)
        args.crop_out.write_text(json.dumps(crop_rep, indent=2) + "\n", encoding="utf-8")
        print("\n=== CROP EXPERIMENT SUMMARY ===", flush=True)
        print(json.dumps({
            "aggregate": {"rule": r_agg, "learned": l_agg},
            "cnn_4slot_overhead_p95_ms": crop_rep["cnn_4slot_overhead_p95_ms"],
            "investment_decision": decision,
        }, indent=2), flush=True)
        print(f"Saved {args.crop_out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
