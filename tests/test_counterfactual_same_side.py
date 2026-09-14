from __future__ import annotations

from types import SimpleNamespace

from scripts.audit_counterfactual_same_side import (
    _first_available_divergence,
    _new_tuple,
    _same_tuple,
)
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, ForkSample


def _row() -> ForkSample:
    candidate = CounterfactualCandidate(7, 8, "move 1, move 1")
    return ForkSample(
        source_state_hash="state",
        action=candidate.to_dict(),
        candidate=candidate,
        return_value=1.0,
        prng_seed=[1],
        opponent_policy_id="opp",
        opponent_checkpoint=None,
        horizon=4,
        terminal=True,
        state_hash="final-old",
        simulator_commit="commit",
        terminal_status="win",
    )


def test_same_side_tuple_and_new_tuple_preserve_terminal_fields() -> None:
    row = _row()
    outcome = SimpleNamespace(
        return_value=1.0,
        terminal=True,
        censored=False,
        terminal_status="win",
        horizon=4,
        final_state_hash="final-old",
    )
    assert _same_tuple(row) == _new_tuple(outcome)
    assert _first_available_divergence(row, outcome, []) is None


def test_same_side_divergence_is_explicitly_historical_trace_limited() -> None:
    row = _row()
    outcome = SimpleNamespace(
        return_value=None,
        terminal=False,
        censored=True,
        terminal_status="censored_horizon",
        horizon=8,
        final_state_hash="final-new",
    )
    event = {"step": 7, "before_state_hash": "before", "agent_choice": "move 1"}
    divergence = _first_available_divergence(row, outcome, [event])
    assert divergence["comparison_kind"] == "first_available_final_tuple_difference"
    assert divergence["historical_trace_available"] is False
    assert divergence["step"] == 7
