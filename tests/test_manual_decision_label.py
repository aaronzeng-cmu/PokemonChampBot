"""Conservative confidence labels for manually played decisions."""

import json
from pathlib import Path

import pytest

from src.cv_bridge.manual_decision_label import classify_manual_action_events


def test_complete_target_resolved_joint_action_is_exact():
    result = classify_manual_action_events(
        [
            {
                "type": "move",
                "user": "farigiraf",
                "is_opponent": False,
                "target_resolved": True,
            },
            {
                "type": "move",
                "user": "blastoise",
                "is_opponent": False,
                "target_pattern": "foe",
            },
        ],
        expected_species=["farigiraf", "blastoise"],
        expected_count=2,
    )
    assert result["label"] == "exact"
    assert result["usable_for_expert_match"] is True


def test_target_missing_or_flinch_confidence_is_not_an_expert_pass():
    result = classify_manual_action_events(
        [
            {"type": "move", "user": "farigiraf", "is_opponent": False},
            {
                "type": "flavor",
                "kind": "flinch",
                "target": "farigiraf",
                "is_opponent": False,
            },
        ],
        expected_species=["farigiraf", "blastoise"],
        expected_count=2,
    )
    assert result["label"] == "partial"
    assert result["usable_for_expert_match"] is False
    assert "flinch" in result["reasons"]
    assert "target_unresolved" in result["reasons"]


def test_opponent_block_and_flinch_do_not_downgrade_our_resolved_turn():
    result = classify_manual_action_events(
        [
            {"type": "move", "user": "blastoise", "is_opponent": False, "move": "fakeout"},
            {"type": "move", "user": "incineroar", "is_opponent": True, "move": "fakeout"},
            {"type": "move_failure", "user": "incineroar", "is_opponent": True, "move": "fakeout"},
            {"type": "flavor", "kind": "flinch", "target": "scovillain", "is_opponent": True},
            {"type": "move", "user": "farigiraf", "is_opponent": False, "move": "trickroom"},
        ],
        expected_species=["blastoise", "farigiraf"],
        expected_count=2,
    )
    assert result["label"] == "exact"
    assert result["reasons"] == []


def test_helping_hand_resolution_line_completes_ally_target():
    result = classify_manual_action_events(
        [
            {"type": "move", "user": "farigiraf", "is_opponent": False, "move": "helpinghand"},
            {
                "type": "flavor",
                "kind": "helping_hand_target",
                "user": "farigiraf",
                "is_opponent": False,
                "target": "blastoise",
                "target_is_opponent": False,
            },
            {"type": "move", "user": "blastoise", "is_opponent": False, "move": "waterspout"},
        ],
        expected_species=["farigiraf", "blastoise"],
        expected_count=2,
    )
    assert result["label"] == "exact"
    assert result["usable_for_expert_match"] is True


def test_pre_action_faint_without_action_is_censored():
    result = classify_manual_action_events(
        [
            {"type": "faint", "target": "blastoise", "is_opponent": False},
            {"type": "move", "user": "farigiraf", "is_opponent": False},
        ],
        expected_species=["farigiraf", "blastoise"],
        expected_count=2,
    )
    assert result["label"] == "censored"
    assert "pre_action_faint" in result["reasons"]


def test_endgame_single_living_actor_can_be_exact():
    result = classify_manual_action_events(
        [
            {
                "type": "move",
                "user": "farigiraf",
                "is_opponent": False,
                "target_resolved": True,
            }
        ],
        expected_species=["farigiraf"],
        expected_count=1,
    )
    assert result["label"] == "exact"


def test_opponent_faint_before_our_action_does_not_censor_clean_action():
    result = classify_manual_action_events(
        [
            {"type": "faint", "target": "archaludon", "is_opponent": True},
            {
                "type": "move",
                "user": "farigiraf",
                "is_opponent": False,
                "target_resolved": True,
            },
        ],
        expected_species=["farigiraf"],
        expected_count=1,
    )
    assert result["label"] == "exact"


def test_unapplied_move_event_is_not_counted_as_expert_action():
    result = classify_manual_action_events(
        [
            {
                "type": "move",
                "user": "farigiraf",
                "is_opponent": False,
                "target_resolved": True,
                "_applied": False,
            }
        ],
        expected_species=["farigiraf"],
        expected_count=1,
    )
    assert result["label"] == "censored"
    assert "event_unapplied" in result["reasons"]


def test_board_identity_invalid_is_censored_even_with_complete_actions():
    result = classify_manual_action_events(
        [
            {
                "type": "move",
                "user": "farigiraf",
                "is_opponent": False,
                "target_resolved": True,
            }
        ],
        expected_species=["farigiraf"],
        expected_count=1,
        board_valid=False,
    )
    assert result["label"] == "censored"
    assert result["usable_for_expert_match"] is False
    assert "board_identity_invalid" in result["reasons"]


def own_event(kind, **fields):
    return {"type": kind, "is_opponent": False, **fields}


def test_pivot_arrival_belongs_to_move_and_requires_a_destination():
    events = [
        own_event("move", user="incineroar", move="partingshot", target="tyranitar"),
        own_event("switch_out", target="incineroar"),
    ]
    incomplete = classify_manual_action_events(events, expected_species=["incineroar"])
    assert "pivot_replacement_unresolved" in incomplete["reasons"]
    events.append(own_event("sent_out", species=["sinistcha"]))
    result = classify_manual_action_events(events, expected_species=["incineroar"])
    assert result["label"] == "exact"
    assert len(result["actions_reconstructed"]) == 1
    assert result["actions_reconstructed"][0]["replacement"] == ["sinistcha"]


@pytest.mark.parametrize("departures", [[], ["floette", "sinistcha"]])
def test_missing_or_ambiguous_departure_cannot_be_an_exact_switch(departures):
    events = [own_event("switch_out", target=actor) for actor in departures]
    events.append(own_event("sent_out", species=["ceruledge"]))
    result = classify_manual_action_events(events, expected_species=["floetteeternal"])
    assert result["label"] == "partial"
    assert "switch_identity_unresolved" in result["reasons"]
    assert result["actions_reconstructed"][0]["actor"] == ""


def test_faint_replacement_does_not_substitute_for_unobserved_selected_move():
    result = classify_manual_action_events([
        own_event("move", user="sinistcha", move="protect"),
        own_event("faint", target="floette"),
        own_event("sent_out", species=["ceruledge"]),
    ], expected_species=["sinistcha", "floetteeternal"])
    assert not result["usable_for_expert_match"]
    assert "incomplete_joint_action" in result["reasons"]
    assert len(result["actions_reconstructed"]) == 1
    assert result["forced_replacements"] == [{"actor": "floetteeternal", "target": ["ceruledge"]}]


def test_unapplied_departure_does_not_resolve_arrival():
    result = classify_manual_action_events([
        own_event("switch_out", target="floette", _applied=False),
        own_event("sent_out", species=["ceruledge"]),
    ], expected_species=["floetteeternal"])
    assert "event_unapplied" in result["reasons"]
    assert "switch_identity_unresolved" in result["reasons"]


def test_two_resolved_actions_from_same_actor_are_not_a_complete_joint_action():
    result = classify_manual_action_events([
        own_event("move", user="sinistcha", move="protect"),
        own_event("switch_out", target="sinistcha"),
        own_event("sent_out", species=["ceruledge"]),
    ], expected_species=["sinistcha", "floetteeternal"])
    assert "actor_identity_unresolved" in result["reasons"]
    assert not result["usable_for_expert_match"]


def test_forced_double_replacement_counts_species_not_subtitles():
    result = classify_manual_action_events([
        own_event("sent_out", species=["ceruledge", "sinistcha"]),
    ], expected_count=2, force_switch=True)
    assert result["label"] == "exact"
    assert len(result["actions_reconstructed"]) == 2
    extra = classify_manual_action_events([
        own_event("sent_out", species=["ceruledge", "sinistcha"]),
    ], expected_count=1, force_switch=True)
    assert "incomplete_replacement" in extra["reasons"]


def test_duplicate_replacement_identity_cannot_fill_two_slots():
    result = classify_manual_action_events([
        own_event("sent_out", species=["floette", "floetteeternal"]),
    ], expected_count=2, force_switch=True)
    assert not result["usable_for_expert_match"]
    assert "incomplete_replacement" in result["reasons"]


CAPTURE_WINDOWS = json.loads((Path(__file__).parent / "fixtures/live_identity/clams_20260908_third_actions.json").read_text())["windows"]


@pytest.mark.parametrize("window,label,reasons", [
    (CAPTURE_WINDOWS[0], "partial", ["blocked_move", "target_unresolved"]),
    (CAPTURE_WINDOWS[1], "partial", ["target_unresolved"]),
    (CAPTURE_WINDOWS[2], "exact", []),
    (CAPTURE_WINDOWS[3], "exact", []),
    (CAPTURE_WINDOWS[4], "partial", ["target_unresolved"]),
    (CAPTURE_WINDOWS[5], "partial", ["actor_identity_unresolved", "incomplete_joint_action"]),
    (CAPTURE_WINDOWS[6], "partial", ["actor_identity_unresolved", "incomplete_joint_action"]),
], ids=[f"decision_{i}" for i in range(1, 8)])
def test_third_capture_selected_actions(window, label, reasons):
    result = classify_manual_action_events(window["events"], expected_species=window["expected_species"], expected_count=2)
    assert result["label"] == label
    assert result["reasons"] == reasons
    if label == "exact":
        assert len(result["actions_reconstructed"]) == 2
        assert all(action["actor"] for action in result["actions_reconstructed"])
    if window["decision_index"] == 2:
        assert result["pivot_replacement_count"] == 1
        assert result["voluntary_switch_count"] == 0
    if window["decision_index"] == 4:
        assert result["forced_replacements"] == [{"actor": "ceruledge", "target": ["floetteeternal"]}]
