from __future__ import annotations

import importlib.util
import pytest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_counterfactual_tie_equivalence",
    ROOT / "scripts" / "run_counterfactual_tie_equivalence.py",
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_common_seed_is_independent_of_candidate() -> None:
    first = MODULE._common_seed("source", 3, [1, 2, 3, 4])
    second = MODULE._common_seed("source", 3, [9, 8, 7, 6])
    assert first == second
    assert MODULE._common_seed("source", 0, [1, 2, 3, 4]) == [1, 2, 3, 4]


def test_average_ranks_and_spearman_allow_expected_ties() -> None:
    left = {"a": 1.0, "b": 1.0, "c": 0.0}
    right = {"a": 1.0, "b": 1.0, "c": 0.0}
    assert MODULE._average_ranks(left, tie_tolerance=1e-6) == {"a": 1.5, "b": 1.5, "c": 3.0}
    assert MODULE._spearman(left, right, tie_tolerance=1e-6) == 1.0


def test_top_action_probability_splits_constant_return_ties() -> None:
    probabilities, usable = MODULE._top_action_probabilities(
        {
            "a": {0: 1.0, 1: 0.0},
            "b": {0: 1.0, 1: 0.0},
        },
        tie_tolerance=1e-6,
    )
    assert usable == 2
    assert probabilities == {"a": 0.5, "b": 0.5}


def test_top_action_probability_excludes_censored_seed() -> None:
    probabilities, usable = MODULE._top_action_probabilities(
        {
            "a": {0: 1.0, 1: None},
            "b": {0: 0.0, 1: 1.0},
        },
        tie_tolerance=1e-6,
    )
    assert usable == 1
    assert probabilities == {"a": 1.0, "b": 0.0}


def test_gate_fails_when_any_group_has_unresolved_terminal_rows() -> None:
    groups = [
        {
            "max_mean_utility_abs_delta": 0.01,
            "expected_ranking_spearman": 1.0,
            "top_action_probability_max_abs_delta": 0.0,
            "paired_terminal_rate": 1.0,
        },
        {
            "max_mean_utility_abs_delta": 0.01,
            "expected_ranking_spearman": 1.0,
            "top_action_probability_max_abs_delta": 0.0,
            "paired_terminal_rate": 0.5,
        },
    ]
    result = MODULE.evaluate_gates(
        groups,
        mean_utility_tolerance=0.05,
        min_ranking_spearman=0.75,
        max_top_probability_delta=0.15,
        min_paired_terminal_rate=0.90,
    )
    assert result["status"] == "fail"
    assert result["checks"]["all_group_paired_terminal_rate_above_threshold"] is False


def test_group_summary_compares_expected_rankings_and_pair_rates() -> None:
    records = []
    for seed, left, right in ((0, 1.0, 1.0), (1, 0.0, 0.0)):
        records.extend(
            [
                {
                    "source_state_hash": "source",
                    "opponent_policy_id": "policy",
                    "candidate_key": "a",
                    "candidate": {"slot0": 1, "slot1": 1, "choice": "move 1, move 1"},
                    "seed_index": seed,
                    "original": {"return_value": left},
                    "mirrored": {"return_value": right},
                },
                {
                    "source_state_hash": "source",
                    "opponent_policy_id": "policy",
                    "candidate_key": "b",
                    "candidate": {"slot0": 2, "slot1": 2, "choice": "move 2, move 2"},
                    "seed_index": seed,
                    "original": {"return_value": 0.0},
                    "mirrored": {"return_value": 0.0},
                },
            ]
        )
    groups = MODULE.summarize_groups(records, tie_tolerance=1e-6)
    assert len(groups) == 1
    assert groups[0]["paired_terminal_rate"] == 1.0
    assert groups[0]["expected_ranking_spearman"] == pytest.approx(1.0)
    assert groups[0]["top_action_probability_max_abs_delta"] == 0.0
