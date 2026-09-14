from scripts.evaluate_general_team_baseline import (
    _family_bootstrap_comparison,
    _packet_parity_report,
    _parity_report,
    _schedule_coverage,
    _summarize,
)


def _row(**updates):
    row = {
        "candidate_id": "v3a",
        "opponent_policy_id": "v3a",
        "learner_team_id": "team_a",
        "learner_family_id": "family_a",
        "matchup": "team_a__vs__team_b",
        "orientation": "candidate_challenges",
        "outcome": "win",
        "points": 1.0,
        "timed_out": False,
        "same_turn_limit_hit": False,
        "battle_created": True,
        "schedule_index": 0,
        "trace_actions": [],
    }
    row.update(updates)
    return row


def test_baseline_summary_separates_substantive_and_random() -> None:
    rows = [
        _row(),
        _row(opponent_policy_id="random", outcome="loss", points=0.0),
    ]
    summary = _summarize("v3a", rows)
    assert summary["overall"]["score"] == 0.5
    assert summary["substantive_opponents"]["score"] == 1.0
    assert summary["random_guardrail"]["score"] == 0.0
    assert summary["team_macro_score"]["score"] == 0.5
    assert summary["family_macro_score"]["score"] == 0.5
    assert summary["matchup_macro_score"]["score"] == 0.5
    assert summary["reliability"]["timeouts"] == 0


def test_baseline_summary_counts_turn_limit_failures() -> None:
    summary = _summarize(
        "v3a",
        [_row(turn_limit_hit=True, outcome="loss", points=0.0)],
    )
    assert summary["reliability"]["turn_limit_hits"] == 1
    assert summary["reliability"]["turn_limit_or_timeout_failures"] == 1


def test_trajectory_parity_only_compares_matching_request_fingerprints() -> None:
    base_trace = {
        "fingerprint": "same",
        "action": [7, 8],
    }
    records = [
        _row(candidate_id="v3a", trace_actions=[base_trace]),
        _row(candidate_id="ppo_initializer", trace_actions=[base_trace]),
        _row(
            candidate_id="ppo_initializer",
            schedule_index=1,
            trace_actions=[{"fingerprint": "different", "action": [7, 9]}],
        ),
    ]
    report = _parity_report(records)
    assert report["matched_states"] == 1
    assert report["changed_actions"] == 0
    assert report["action_match_rate"] == 1.0

    renamed = [
        records[0],
        _row(candidate_id="candidate_final", trace_actions=[base_trace]),
    ]
    renamed_report = _parity_report(renamed, ppo_candidate_id="candidate_final")
    assert renamed_report["matched_states"] == 1


def test_schedule_coverage_reports_family_orientation_surface() -> None:
    assignments = []
    for index, family in enumerate(("family_a", "family_b")):
        for orientation in ("candidate_challenges", "opponent_challenges"):
            assignments.append(
                {
                    "learner": {"family_id": family},
                    "opponent": {"family_id": f"opponent_{index}"},
                    "orientation": orientation,
                }
            )
    coverage = _schedule_coverage({"assignments": assignments})
    assert coverage["assignments"] == 4
    assert coverage["families_seen_both_orientations"] == 2
    assert coverage["max_family_orientation_difference"] == 0
    assert coverage["complete_validation_surface"] is False


def test_family_bootstrap_uses_family_macro_points() -> None:
    rows = [
        _row(candidate_id="v3a", learner_family_id="family_a", points=0.0),
        _row(candidate_id="ppo_initializer", learner_family_id="family_a", points=1.0),
        _row(
            candidate_id="v3a",
            learner_family_id="family_b",
            schedule_index=1,
            points=1.0,
        ),
        _row(
            candidate_id="ppo_initializer",
            learner_family_id="family_b",
            schedule_index=1,
            points=0.0,
        ),
    ]
    report = _family_bootstrap_comparison(rows, samples=100, seed=3)
    assert report["families"] == 2
    assert report["candidate_family_macro_score"] == 0.5
    assert report["reference_family_macro_score"] == 0.5
    assert report["delta_candidate_minus_reference"] == 0.0
    assert report["bootstrap_unit"] == "learner_family_id"
    assert report["candidate_family_iqm"] == 0.5
    assert report["reference_family_iqm"] == 0.5
    assert report["probability_of_improvement"] == 0.5
    assert 0.0 <= report["bootstrap_probability_delta_gt_zero"] <= 1.0


class _PacketModel:
    def predict(self, observation, *, deterministic, action_masks):
        assert deterministic is True
        assert observation.size > 0
        assert action_masks.size > 0
        return [7, 8], None


def test_packet_parity_evaluates_ppo_on_v3a_packets() -> None:
    packet = {
        "observation": [[0.0]],
        "mask": [True] * 214,
        "action": [7, 8],
    }
    records = [
        _row(
            candidate_id="v3a",
            trace_actions=[{"fingerprint": "x", "action": [7, 8], "packet": packet}],
        ),
        _row(candidate_id="ppo_initializer", trace_actions=[]),
    ]
    report = _packet_parity_report(records, _PacketModel())
    assert report["packet_count"] == 1
    assert report["exact_matches"] == 1
    assert report["mismatch_count"] == 0
    assert report["passed"] is True
