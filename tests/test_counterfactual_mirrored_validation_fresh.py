from __future__ import annotations

from scripts.run_counterfactual_mirrored_validation_fresh import (
    _choice_trace_equal,
    _distribution_summary,
    _first_trace_divergence,
)


def _event(choice: str, prng: int, *, side: str = "p1") -> dict:
    return {
        "step": 0,
        "turn": 1,
        "after_turn": 2,
        "request_state": "move",
        "agent_request_state": "move",
        "opponent_request_state": "move",
        "agent_choice": choice,
        "opponent_choice": "move 1, move 1",
        "before_prng_seed": prng,
        "after_prng_seed": prng + 1,
        "ended": False,
        "choice_events": [{"side": side, "log_tail": ["|turn|1"]}],
    }


def test_fresh_mirror_trace_reports_first_action_or_rng_difference() -> None:
    original = [_event("move 1, move 1", 10)]
    mirrored = [_event("move 2, move 1", 10, side="p2")]
    divergence = _first_trace_divergence(original, mirrored)
    assert divergence is not None
    assert divergence["kind"] == "continuation_action"


def test_choice_trace_parity_ignores_side_labeled_logs() -> None:
    original = [_event("move 1, move 1", 10, side="p1")]
    mirrored = [_event("move 1, move 1", 99, side="p2")]
    mirrored[0]["choice_events"][0]["log_tail"] = ["|turn|1", "|switch|p2a: Foo"]
    assert _choice_trace_equal(original, mirrored)


def test_distribution_summary_keeps_seed_batch_returns_and_censor_rates() -> None:
    pairs = []
    for seed, left, right, left_censored, right_censored in (
        (1, 1.0, -1.0, False, False),
        (2, -1.0, -1.0, True, False),
    ):
        pairs.append(
            {
                "source_state_hash": "state",
                "opponent_policy_id": "opp",
                "candidate": {"slot0": 7, "slot1": 8, "choice": "move 1, move 1"},
                "prng_seed": seed,
                "original": {"return_value": None if left_censored else left, "censored": left_censored},
                "mirrored": {"return_value": None if right_censored else right, "censored": right_censored},
            }
        )
    summary = _distribution_summary(pairs)
    group = summary["groups"][0]
    assert group["seed_count"] == 2
    assert group["original_mean_return"] == 1.0
    assert group["mirrored_mean_return"] == -1.0
    assert group["original_censor_rate"] == 0.5
