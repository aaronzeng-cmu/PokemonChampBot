from __future__ import annotations

import pytest

import src.doubles.data.log_action_mask as doubles_masks
from src.cv_bridge.bc_policy import PolicyDecisionError
from src.cv_bridge.control_faults import MaskConstructionError, issue_taxonomy
from src.cv_bridge.state_tracker import LiveBattleTracker


def test_policy_mask_fault_has_skip_decision_taxonomy() -> None:
    fault = PolicyDecisionError("empty_mask", "no legal actions")

    assert fault.as_record() == {
        "fault_code": "empty_mask",
        "fault_domain": "mask",
        "fault_severity": "fatal",
        "fault_disposition": "skip_decision",
        "fault_context": {},
    }


def test_tracker_preserves_mask_builder_root_cause(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_builder(*_args, **_kwargs):
        raise ValueError("fault injection")

    monkeypatch.setattr(doubles_masks, "log_turn_slot_mask", broken_builder)
    tracker = LiveBattleTracker(battle_format="doubles")

    masks = tracker._legal_action_masks()

    assert masks is None
    assert tracker.last_mask_fault is not None
    assert tracker.last_mask_fault["fault_code"] == "mask_construction_error"
    assert tracker.last_mask_fault["fault_domain"] == "mask"
    assert "fault injection" in tracker.last_mask_fault["fault_context"]["error"]


def test_mask_construction_error_is_a_runtime_error() -> None:
    fault = MaskConstructionError("mask_error", "failed", phase="turn")

    assert isinstance(fault, RuntimeError)
    assert str(fault) == "failed"
    assert fault.as_record()["fault_context"] == {"phase": "turn"}


def test_legacy_issue_categories_receive_stable_domains() -> None:
    assert issue_taxonomy("unparsed_log")["fault_domain"] == "perception"
    assert issue_taxonomy("team_contract_mismatch")["fault_disposition"] == "stop_session"
    assert issue_taxonomy("policy_fail_closed")["fault_disposition"] == "skip_decision"
