from __future__ import annotations

from scripts.audit_counterfactual_symmetry import _reward_status_ok
from src.doubles.rl.symmetry import (
    mirror_reward,
    mirror_snapshot,
    mirror_terminal_status,
    swap_side_identifier,
)


def test_swap_side_identifier_covers_bare_and_slot_references() -> None:
    value = "[Pokemon:p1a] [Pokemon:p1c] p1 p100 p2b p2f"
    assert swap_side_identifier(value) == "[Pokemon:p2a] [Pokemon:p2c] p2 p100 p1b p1f"


def test_mirror_snapshot_swaps_only_side_indexed_array() -> None:
    snapshot = {
        "sides": [
            {"id": "p1", "n": 0, "active": ["[Pokemon:p1a]"], "pokemon": [{"position": 0}]},
            {"id": "p2", "n": 1, "active": ["[Pokemon:p2a]"], "pokemon": [{"position": 0}]},
        ],
        "faintQueue": ["[Pokemon:p1a]", "[Pokemon:p2a]"],
        "prngSeed": "1,2,3,4",
    }
    mirrored = mirror_snapshot(snapshot)
    assert mirrored["sides"][0]["id"] == "p1"
    assert mirrored["sides"][0]["n"] == 0
    assert mirrored["sides"][1]["n"] == 1
    assert mirrored["sides"][0]["active"] == ["[Pokemon:p1a]"]
    assert mirrored["sides"][1]["id"] == "p2"
    assert mirrored["faintQueue"] == ["[Pokemon:p2a]", "[Pokemon:p1a]"]
    assert mirror_snapshot(mirrored) == snapshot


def test_mirror_reward_and_terminal_status_are_zero_sum() -> None:
    assert mirror_reward(1.0) == -1.0
    assert mirror_reward(-1.0) == 1.0
    assert mirror_reward(None) is None
    assert mirror_terminal_status("win") == "loss"
    assert mirror_terminal_status("loss") == "win"
    assert mirror_terminal_status("tie") == "tie"


def test_reward_status_audit_rejects_inconsistent_terminal_labels() -> None:
    assert _reward_status_ok("win", 1.0)
    assert _reward_status_ok("loss", -1.0)
    assert _reward_status_ok("tie", 0.0)
    assert not _reward_status_ok("win", -1.0)
    assert not _reward_status_ok("loss", 1.0)
    assert _reward_status_ok("censored_horizon", None)
