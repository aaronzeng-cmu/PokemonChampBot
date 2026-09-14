from __future__ import annotations

from types import SimpleNamespace

from scripts.audit_counterfactual_mirror_controls import (
    _bootstrap_ci,
    _advance_to_agent_boundary,
    _boundary_mismatches,
    _first_post_turn_comparison,
    _json_pointer_diffs,
    _paired_return_difference,
    _request_boundary,
    _seed_for,
)
from src.doubles.rl.symmetry import mirror_snapshot
from src.doubles.rl.symmetry import normalize_split_event_line


def test_mirror_control_seed_batch_is_stable_and_preserves_seed_zero() -> None:
    original = [1, 2, 3, 4]
    assert _seed_for("state", "move 1, move 1", 0, original) == original
    assert _seed_for("state", "move 1, move 1", 1, original) == _seed_for(
        "state", "move 1, move 1", 1, original
    )
    assert _seed_for("state", "move 1, move 1", 1, original) != _seed_for(
        "state", "move 1, move 1", 2, original
    )


def test_one_turn_comparison_uses_side_normalized_state_and_event() -> None:
    original = {
        "sides": [{"id": "p1", "name": "A"}, {"id": "p2", "name": "B"}],
        "log": ["|turn|1", "|move|p1a: Foo|Protect|p1a: Foo"],
        "prngSeed": "1,2,3,4",
    }
    mirrored = mirror_snapshot(original)
    left = {
        "after_snapshot": original,
        "after_request": {"sides": [{"id": "p1"}, {"id": "p2"}]},
        "after_prng_seed": "1,2,3,4",
        "after_state_hash": "left",
    }
    right = {
        "after_snapshot": mirrored,
        "after_request": {"sides": [{"id": "p2"}, {"id": "p1"}]},
        "after_prng_seed": "1,2,3,4",
        "after_state_hash": "right",
    }
    comparison = _first_post_turn_comparison(left, right)
    assert comparison["normalized_state_equal"] is True
    assert comparison["normalized_event_equal"] is True


def test_signed_return_bootstrap_is_an_equivalence_interval() -> None:
    interval = _bootstrap_ci([-1.0, 1.0, 0.0], seed=7, draws=500)
    assert interval is not None
    assert interval[0] <= 0.0 <= interval[1]


def test_mirror_return_difference_keeps_agent_perspective() -> None:
    original = SimpleNamespace(return_value=1.0, terminal=True, censored=False)
    mirrored = SimpleNamespace(return_value=1.0, terminal=True, censored=False)
    assert _paired_return_difference(original, mirrored) == 0.0
    mirrored = SimpleNamespace(return_value=-1.0, terminal=True, censored=False)
    assert _paired_return_difference(original, mirrored) == -2.0


def test_pointer_diff_classifies_request_and_state_fields() -> None:
    state = _json_pointer_diffs(
        {"log": ["a"], "sides": [{"pokemonLeft": 2}]},
        {"log": ["b"], "sides": [{"pokemonLeft": 1}]},
        domain="state",
    )
    assert state["categories"]["serialization_bookkeeping"] == 1
    assert state["categories"]["battle_semantic"] == 1
    request = _json_pointer_diffs(
        {"sides": [{"id": "p1"}]},
        {"sides": [{"id": "p2"}]},
        domain="request",
    )
    assert request["categories"] == {"request_bookkeeping_or_order": 1}


def test_split_event_marker_is_side_neutral_for_mirror_comparison() -> None:
    assert normalize_split_event_line("|split|p1") == "|split|<side>"
    assert normalize_split_event_line("|split|p2") == "|split|<side>"
    assert normalize_split_event_line("|move|p1a: Foo|Protect|p1a: Foo") == (
        "|move|p1a: Foo|Protect|p1a: Foo"
    )


def test_one_turn_comparison_ignores_viewer_split_side_label() -> None:
    original = {
        "after_snapshot": {"turn": 1, "log": ["|split|p2", "|turn|1"]},
        "after_request": {},
        "after_prng_seed": "1,2,3,4",
        "after_state_hash": "left",
    }
    mirrored = {
        "after_snapshot": {"turn": 1, "log": ["|split|p2", "|turn|1"]},
        "after_request": {},
        "after_prng_seed": "1,2,3,4",
        "after_state_hash": "right",
    }
    comparison = _first_post_turn_comparison(original, mirrored)
    assert comparison["normalized_event_equal"] is True


def test_model_packet_diff_exposes_wait_to_move_mismatch() -> None:
    diff = _json_pointer_diffs(
        {"request_type": "wait", "tokens": [[1, 2, 3]]},
        {"request_type": "move", "tokens": [[1, 2, 3]]},
        domain="model_packet",
    )
    assert diff["total"] == 1
    assert diff["pointers"][0]["pointer"] == "/request_type"
    assert diff["categories"]["model_packet_observed_difference"] == 1


def test_request_boundary_reads_wait_payload_and_force_switch_flags() -> None:
    request = {
        "summary": {"turn": 7, "ended": False},
        "sides": [
            {"id": "p1", "requestState": "", "request": {"wait": True}},
            {"id": "p2", "requestState": "switch", "request": {"forceSwitch": [True, False]}},
        ],
    }
    assert _request_boundary(request, "p1") == {
        "turn": 7,
        "request_type": "wait",
        "force_switch": [],
        "terminal": False,
    }
    assert _request_boundary(request, "p2")["request_type"] == "switch"
    assert _request_boundary(request, "p2")["force_switch"] == [True, False]
    assert _boundary_mismatches(
        _request_boundary(request, "p1"),
        _request_boundary(request, "p2"),
    )["request_type"] == {"original": "wait", "mirrored": "switch"}


def test_wait_boundary_is_advanced_with_bounded_auto_commit() -> None:
    wait = {
        "summary": {"turn": 3, "ended": False},
        "sides": [
            {"id": "p1", "requestState": "", "request": {"wait": True}},
            {"id": "p2", "requestState": "move", "request": {"active": []}},
        ],
    }
    move = {
        "summary": {"turn": 4, "ended": False},
        "sides": [
            {"id": "p1", "requestState": "move", "request": {"active": []}},
            {"id": "p2", "requestState": "move", "request": {"active": []}},
        ],
    }

    class FakeBridge:
        def __init__(self) -> None:
            self.index = 0

        def request(self):
            return (wait, move)[self.index]

        def snapshot(self):
            return {"state_hash": f"state-{self.index}"}

        def auto(self):
            self.index = 1
            return {"summary": move["summary"], "state_hash": "state-1"}

    result = _advance_to_agent_boundary(FakeBridge(), agent_side="p1", max_auto_steps=1)
    assert result["synchronized"] is True
    assert result["boundary"]["request_type"] == "move"
    assert len(result["auto_steps"]) == 1


def test_boundary_mismatch_is_explicit_before_packet_comparison() -> None:
    original = {
        "after_snapshot": {"turn": 4, "sides": []},
        "after_request": {},
        "agent_boundary": {
            "turn": 4,
            "request_type": "move",
            "force_switch": [],
            "terminal": False,
        },
        "synchronized": True,
    }
    mirrored = {
        "after_snapshot": {"turn": 3, "sides": []},
        "after_request": {},
        "agent_boundary": {
            "turn": 3,
            "request_type": "terminal",
            "force_switch": [],
            "terminal": True,
        },
        "synchronized": True,
    }
    comparison = _first_post_turn_comparison(original, mirrored)
    assert comparison["agent_boundary_equal"] is False
    assert comparison["agent_boundary_mismatches"]["request_type"] == {
        "original": "move",
        "mirrored": "terminal",
    }
    assert comparison["first_divergence"] == "boundary_sync"
