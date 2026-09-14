from __future__ import annotations

from src.doubles.rl.recensor import is_censored, merge_recensored_rows, rollout_key
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, ForkSample


def _row(seed, *, terminal: bool, censored: bool, value):
    candidate = CounterfactualCandidate(4, 8, "move 1 +1, move 1 +1")
    return ForkSample(
        "source", candidate.to_dict(), value, seed, "v3a", None, 8,
        terminal, "final", "sim", candidate=candidate, censored=censored,
    )


def test_rollout_key_is_stable_for_canonical_candidate_and_seed():
    left = _row([1, 2], terminal=False, censored=True, value=None)
    right = _row([1, 2], terminal=False, censored=True, value=None)
    assert rollout_key(left) == rollout_key(right)
    assert is_censored(left)


def test_merge_drops_duplicate_censored_rows_but_preserves_terminal_rows():
    terminal = _row([1, 2], terminal=True, censored=False, value=1.0)
    censored = _row([1, 2], terminal=False, censored=True, value=None)
    replacement = _row([1, 2], terminal=True, censored=False, value=-1.0)
    merged, counts = merge_recensored_rows([terminal, censored], [replacement])
    assert merged == [terminal, replacement]
    assert counts["dropped_censored_rows"] == 1
    assert counts["preserved_terminal_rows"] == 1

