"""Model context audit helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.cv_bridge.model_context_audit import (
    build_context_report,
    diff_context_reports,
    format_context_report,
)
from src.cv_bridge.state_tracker import LiveBattleTracker

TEAM_FILE = Path(__file__).parent / "fixtures" / "context_audit_team.json"


def _seed_choice_team() -> LiveBattleTracker:
    t = LiveBattleTracker(battle_format="doubles", player_side="p1")
    t.load_player_team_file(TEAM_FILE)
    t.record_brought_ally(["ninetalesalola", "ceruledge", "milotic", "sinistcha"])
    t.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {"species_id": "ninetalesalola", "hp": 150, "max_hp": 150},
                "player_slot_b": {"species_id": "ceruledge", "hp": 181, "max_hp": 181},
                "opp_slot_a": {"species_id": "incineroar", "hp_percent": 100.0},
                "opp_slot_b": {"species_id": "floetteeternal", "hp_percent": 100.0},
            },
        }
    )
    return t


def test_context_audit_turn1_vs_turn2_diff():
    t = _seed_choice_team()
    obs1, masks1 = t.get_model_inputs(advance=True)
    r1 = build_context_report(
        t, obs1, masks1, decision_index=1, advance=True, force_switch=False
    )
    assert r1["slot_a"]["mask"]["move_actions"] > 0
    assert r1["slot_b"]["mask"]["move_actions"] > 0
    assert r1["history_len"] == 1
    assert r1["model_input"]["schema_version"] == 1
    assert r1["model_input"]["token_ids"] == obs1.astype("int64").tolist()
    assert len(r1["model_input"]["slot_a_mask"]) == len(masks1["slot_a"])
    assert len(r1["model_input"]["slot_b_mask"]) == len(masks1["slot_b"])
    assert set(r1["model_input"]["slot_a_mask"]) <= {0, 1}

    t.record_committed_move("a", "icywind")
    t.record_committed_move("b", "bitterblade")
    t.update_from_perception(
        {
            "state": "TURN_DECISION",
            "battle_format": "doubles",
            "ocr": {
                "player_slot_a": {"species_id": "ninetalesalola", "hp": 140, "max_hp": 150},
                "player_slot_b": {"species_id": "ceruledge", "hp": 170, "max_hp": 181},
                "opp_slot_a": {"species_id": "incineroar", "hp_percent": 90.0},
                "opp_slot_b": {"species_id": "floetteeternal", "hp_percent": 100.0},
            },
        }
    )
    t.end_turn()
    obs2, masks2 = t.get_model_inputs(advance=True)
    r2 = build_context_report(
        t, obs2, masks2, decision_index=2, advance=True, force_switch=False
    )
    diff = diff_context_reports(r1, r2)
    assert diff.get("history_len") == {"was": 1, "now": 2}
    assert "slot_a" in diff
    assert diff["slot_a"]["last_move_id"]["now"] != 0
    assert r2["slot_a"]["turns_active"] == 1
    assert r2["slot_b"]["turns_active"] == 1
    text = format_context_report(r2, diff)
    assert "[CTX]" in text
    assert "decision #2" in text
    json.dumps(diff)  # serializable for jsonl


def test_end_turn_must_follow_switch_in_perception():
    """Switch-ins after end_turn→update were stuck at turns_active=0 (decision #6+)."""
    t = LiveBattleTracker(battle_format="doubles", player_side="p1")
    t.load_player_team_file(TEAM_FILE)
    t.record_brought_ally(["sinistcha", "ceruledge", "ninetalesalola", "incineroar"])
    t.update_from_perception(
        {
            "state": "TURN_DECISION",
            "ocr": {
                "player_slot_a": {"species_id": "ceruledge", "hp": 181, "max_hp": 181},
                "player_slot_b": {"species_id": "sinistcha", "hp": 178, "max_hp": 178},
                "opp_slot_a": {"species_id": "sylveon", "hp_percent": 100.0},
                "opp_slot_b": {"species_id": "lucario", "hp_percent": 100.0},
            },
        }
    )
    switch_ocr = {
        "state": "TURN_DECISION",
        "ocr": {
            "player_slot_a": {"species_id": "ninetalesalola", "hp": 83, "max_hp": 150},
            "player_slot_b": {"species_id": "incineroar", "hp": 115, "max_hp": 202},
            "opp_slot_a": {"species_id": "sylveon", "hp_percent": 100.0},
            "opp_slot_b": {"species_id": "manectric", "hp_percent": 100.0},
        },
    }
    t.end_turn()
    t.update_from_perception(switch_ocr)
    assert t.state.mons["p1a"].turns_active == 0

    t2 = LiveBattleTracker(battle_format="doubles", player_side="p1")
    t2.load_player_team_file(TEAM_FILE)
    t2.record_brought_ally(["sinistcha", "ceruledge", "ninetalesalola", "incineroar"])
    t2.update_from_perception(
        {
            "state": "TURN_DECISION",
            "ocr": {
                "player_slot_a": {"species_id": "ceruledge", "hp": 181, "max_hp": 181},
                "player_slot_b": {"species_id": "sinistcha", "hp": 178, "max_hp": 178},
                "opp_slot_a": {"species_id": "sylveon", "hp_percent": 100.0},
                "opp_slot_b": {"species_id": "lucario", "hp_percent": 100.0},
            },
        }
    )
    t2.update_from_perception(switch_ocr)
    t2.end_turn()
    assert t2.state.mons["p1a"].turns_active == 1
    assert t2.state.mons["p1b"].turns_active == 1
