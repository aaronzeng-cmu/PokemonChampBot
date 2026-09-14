from __future__ import annotations

from scripts.run_counterfactual_q_move_only import filter_move_only, target_selection_metrics
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, CounterfactualSource, ForkSample


def _sample(source: CounterfactualSource, slot0: int, slot1: int) -> ForkSample:
    candidate = CounterfactualCandidate(slot0, slot1, "move 1, move 1")
    return ForkSample(
        source_state_hash=source.source_state_hash,
        source_state_id=source.source_state_id,
        action=candidate.to_dict(),
        candidate=candidate,
        return_value=1.0,
        prng_seed=1,
        opponent_policy_id="opp",
        opponent_checkpoint=None,
        horizon=1,
        terminal=True,
        state_hash=f"final-{source.source_state_hash}-{slot0}-{slot1}",
        simulator_commit="commit",
        source=source,
    )


def test_move_only_filter_excludes_switches_and_forced_requests() -> None:
    ordinary = CounterfactualSource(
        source_state_hash="ordinary",
        source_state_id="ordinary:state_0",
        request_type="move",
        force_switch=(False, False),
    )
    forced = CounterfactualSource(
        source_state_hash="forced",
        source_state_id="forced:state_0",
        request_type="move",
        force_switch=(True, False),
    )
    voluntary = CounterfactualSource(
        source_state_hash="voluntary",
        source_state_id="voluntary:state_0",
        request_type="switch",
        force_switch=(False, False),
    )
    kept, report = filter_move_only(
        [
            _sample(ordinary, 7, 8),
            _sample(ordinary, 1, 8),
            _sample(forced, 7, 8),
            _sample(voluntary, 3, 4),
        ]
    )
    assert len(kept) == 1
    assert kept[0].source_state_hash == "ordinary"
    assert report["excluded_rows"]["switch_or_pass_candidate"] == 1
    assert report["excluded_rows"]["forced_switch"] == 1
    assert report["excluded_rows"]["non_move_request"] == 1


def test_target_selection_metrics_reports_q_and_policy_patterns() -> None:
    evaluation = {
        "group_details": [
            {
                "rankable": True,
                "action_details": [
                    {"candidate": {"slot0": 9, "slot1": 14}, "q_score": 2.0, "policy_score": 1.0, "empirical_return": 1.0},
                    {"candidate": {"slot0": 10, "slot1": 15}, "q_score": 1.0, "policy_score": 2.0, "empirical_return": -1.0},
                ],
            }
        ]
    }
    metrics = target_selection_metrics(evaluation)
    assert metrics["rankable_groups"] == 1
    assert metrics["q_target_pattern_accuracy"] == 1.0
    assert metrics["policy_target_pattern_accuracy"] == 0.0
