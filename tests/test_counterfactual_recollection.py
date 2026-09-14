from __future__ import annotations

from scripts.recollect_counterfactual_forks import _candidate_key, _row_comparison
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, ForkSample


def _row(*, final_hash: str = "final") -> ForkSample:
    candidate = CounterfactualCandidate(7, 8, "move 1, move 1")
    return ForkSample(
        source_state_hash="state",
        action=candidate.to_dict(),
        candidate=candidate,
        return_value=1.0,
        prng_seed=[7, 8],
        opponent_policy_id="opp",
        opponent_checkpoint=None,
        horizon=4,
        terminal=True,
        state_hash=final_hash,
        simulator_commit="commit",
        agent_policy_id="agent",
    )


def test_recollection_key_includes_policy_action_choice_and_seed() -> None:
    row = _row()
    assert _candidate_key(row) == (
        "state",
        "agent",
        "opp",
        7,
        8,
        "move 1, move 1",
        "[7,8]",
    )


def test_recollection_comparison_exposes_final_state_drift() -> None:
    same = _row()
    changed = _row(final_hash="new-final")
    comparison = _row_comparison(same, changed)
    assert comparison["return"] is True
    assert comparison["final_state_hash"] is False
