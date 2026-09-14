from __future__ import annotations

from scripts.run_marginal_simulator_canary import (
    _adapter_metrics,
    _override_event_rows,
    _paired_arm_comparison,
    _override_metadata,
)


def _row(arm: str, index: int, points: float, *, override: bool = False) -> dict:
    trace = {
        "changed": override,
        "activated": override,
        "reason": "selected" if override else "no_tactical_trigger",
        "ungated_changed": True,
        "baseline": [7, 7],
        "selected": [8, 7] if override else [7, 7],
        "ungated_selected": [8, 7],
        "marginal_gain": 0.7,
        "candidates": [],
    }
    return {
        "arm": arm,
        "schedule_index": index,
        "opponent_policy_id": "v3a",
        "learner_family_id": f"family-{index}",
        "orientation": "p1",
        "points": points,
        "outcome": "win" if points > 0.5 else "loss",
        "battle_tag": f"battle-{index}",
        "had_override": override,
        "override_count": int(override),
        "trace_actions": [{"fingerprint": f"fp-{index}", "shadow_adapter": trace}],
    }


def test_paired_comparison_uses_positive_candidate_minus_baseline_direction() -> None:
    baseline = [_row("v3a", 0, 0.0), _row("v3a", 1, 1.0)]
    candidate = [_row("v3a_marginal", 0, 1.0, override=True), _row("v3a_marginal", 1, 1.0)]
    report = _paired_arm_comparison(baseline, candidate)
    assert report["state_weighted_delta"] == 0.5
    assert report["score_direction"].startswith("right_minus_left")
    assert report["substantive_opponents"]["family_bootstrap"]["point"] == 0.5
    assert report["substantive_opponents"]["outcome_attribution"]["with_override"]["rows"] == 1


def test_override_metadata_and_ungated_metrics_are_separate() -> None:
    actions = [{"shadow_adapter": {"changed": False, "ungated_changed": True, "reason": "v3a_confident"}}]
    metadata = _override_metadata(actions)
    assert metadata["override_count"] == 0
    assert metadata["ungated_suggestion_count"] == 1
    metrics = _adapter_metrics([{"trace_actions": actions}])
    assert metrics["overrides"] == 0
    assert metrics["ungated_suggestions"] == 1
    assert metrics["ungated_rejected"] == 1


def test_override_events_are_explicitly_snapshot_pending() -> None:
    rows = [_row("v3a_marginal", 4, 1.0, override=True)]
    rows[0]["trace_actions"][0]["shadow_adapter"]["baseline_showdown_choice"] = (
        "/choose move 1, move 2"
    )
    rows[0]["trace_actions"][0]["shadow_adapter"]["selected_showdown_choice"] = (
        "/choose move 3, move 4"
    )
    rows[0]["trace_actions"][0]["shadow_adapter"]["candidates"] = [
        {"action0": 8, "action1": 7, "showdown_choice": "/choose move 3, move 4"},
        {"action0": 7, "action1": 8, "choice": "/choose move 2, move 1"},
    ]
    events = _override_event_rows(rows)
    assert len(events) == 1
    assert events[0]["common_seed_fork_ready"] is False
    assert events[0]["common_seed_fork_status"] == "requires_showdown_toJSON_snapshot"
    assert events[0]["event_id"] == "battle-4|decision=0|fingerprint=fp-4"
    assert events[0]["raw_snapshot_required"] is True
    assert events[0]["raw_snapshot_format"] == "showdown_Battle.toJSON_v1"
    assert events[0]["source"]["request_fingerprint"] == "fp-4"
    assert events[0]["baseline_showdown_choice"] == "move 1, move 2"
    assert events[0]["selected_showdown_choice"] == "move 3, move 4"
    assert events[0]["candidates"][0]["showdown_choice"] == "move 3, move 4"
    assert events[0]["candidates"][1]["choice"] == "move 2, move 1"
