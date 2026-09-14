from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "run_counterfactual_orientation_validation",
    ROOT / "scripts" / "run_counterfactual_orientation_validation.py",
)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def _source(source_hash: str, side: str, pair_id: str, *strata: str) -> dict:
    return {
        "source_state_hash": source_hash,
        "agent_side": side,
        "coverage_strata": list(strata),
        "team_provenance": {"orientation_pair_id": pair_id},
    }


def _fork(source_hash: str, terminal: bool, value: float | None) -> dict:
    return {
        "source_state_hash": source_hash,
        "terminal": terminal,
        "censored": not terminal,
        "return_value": value,
    }


def test_orientation_precision_bootstraps_true_pair_units() -> None:
    sources = [
        _source("p1-source", "p1", "pair-1", "ordinary"),
        _source("p2-source", "p2", "pair-1", "ordinary"),
        _source("p1-source-2", "p1", "pair-2", "ordinary"),
        _source("p2-source-2", "p2", "pair-2", "ordinary"),
    ]
    forks = [
        _fork("p1-source", True, 1.0),
        _fork("p2-source", True, -1.0),
        _fork("p1-source-2", True, -1.0),
        _fork("p2-source-2", True, 1.0),
    ]
    result = MODULE.orientation_precision(
        sources,
        forks,
        bootstrap_seed=5,
        draws=200,
        required_slices=("ordinary",),
        min_slice_pairs=2,
    )
    assert result["pair_count_with_both_terminal_sides"] == 2
    assert result["p2_minus_p1_mean"] == pytest.approx(0.0)
    assert result["slice_counts"]["ordinary"] == {"p1": 2, "p2": 2, "pair_any_side": 2}
    assert result["slice_gate"]["ordinary"]["pass"] is True


def test_orientation_precision_excludes_censored_rows_and_missing_pairs() -> None:
    sources = [
        _source("p1-source", "p1", "pair-1", "ordinary"),
        _source("p2-source", "p2", "pair-1", "ordinary"),
        _source("p1-source-2", "p1", "pair-2", "ordinary"),
        _source("p2-source-2", "p2", "pair-2", "ordinary"),
    ]
    forks = [
        _fork("p1-source", True, 1.0),
        _fork("p2-source", False, None),
        _fork("p1-source-2", True, -1.0),
        _fork("p2-source-2", True, 1.0),
    ]
    result = MODULE.orientation_precision(
        sources,
        forks,
        bootstrap_seed=5,
        draws=200,
        required_slices=("ordinary",),
        min_slice_pairs=1,
    )
    assert result["pair_count_with_both_terminal_sides"] == 1
    assert result["pair_rows"][0]["orientation_pair_id"] == "pair-2"


def test_precision_stop_requires_minimum_pairs_width_and_slices() -> None:
    precision = {
        "p2_minus_p1_half_width": 0.05,
        "slice_gate": {"ordinary": {"pass": True}},
    }
    result = MODULE.precision_stop(
        precision,
        completed_pairs=72,
        min_pairs=72,
        precision_half_width=0.08,
    )
    assert result["stop"] is True
    precision["slice_gate"]["ordinary"]["pass"] = False
    assert MODULE.precision_stop(
        precision,
        completed_pairs=72,
        min_pairs=72,
        precision_half_width=0.08,
    )["stop"] is False


def test_shared_pair_rollout_seed_makes_orientation_schedule_paired() -> None:
    schedule = {
        "schema_version": 1,
        "assignments": [
            {"episode_index": 0, "orientation_pair_id": "pair-0", "rollout_seed": 11},
            {"episode_index": 1, "orientation_pair_id": "pair-0", "rollout_seed": 22},
        ],
        "sha256": "stale",
    }
    result = MODULE._share_pair_rollout_seeds(schedule)
    assert result["assignments"][0]["rollout_seed"] == 11
    assert result["assignments"][1]["rollout_seed"] == 11
    assert result["sha256"] != "stale"
    assert schedule["assignments"][1]["rollout_seed"] == 22


def test_trim_orientation_schedule_rehashes_prepared_prefix() -> None:
    schedule = {
        "schema_version": 1,
        "seed": 7,
        "battles": 4,
        "split": "validation",
        "matched_orientations": True,
        "assignments": [
            {
                "episode_index": index,
                "orientation_pair_id": f"pair-{index // 2}",
                "orientation": "candidate_challenges" if index % 2 == 0 else "opponent_challenges",
                "learner": {"team_id": f"team-{index // 2}", "family_id": f"family-{index // 2}"},
            }
            for index in range(4)
        ],
        "sha256": "stale",
    }
    result = MODULE._trim_orientation_schedule(schedule, 1)
    assert result["battles"] == 2
    assert len(result["assignments"]) == 2
    assert result["sha256"] != "stale"
    assert result["orientation_counts"] == {
        "candidate_challenges": 1,
        "opponent_challenges": 1,
    }


def test_censoring_report_is_split_by_side_and_opponent_policy() -> None:
    sources = [
        _source("p1-source", "p1", "pair-1", "ordinary"),
        _source("p2-source", "p2", "pair-1", "ordinary"),
    ]
    forks = [
        {"source_state_hash": "p1-source", "opponent_policy_id": "v3a", "terminal": True, "return_value": 1.0},
        {"source_state_hash": "p1-source", "opponent_policy_id": "v3a", "terminal": False, "censored": True, "return_value": None},
        {"source_state_hash": "p2-source", "opponent_policy_id": "max", "terminal": True, "return_value": -1.0},
    ]
    result = MODULE._censoring_by_side_and_opponent_policy(sources, forks)
    assert result["p1"]["v3a"] == {"rows": 2, "censored": 1, "censor_rate": 0.5}
    assert result["p2"]["max"] == {"rows": 1, "censored": 0, "censor_rate": 0.0}


def test_hidden_ensemble_precision_equal_weights_sources_and_pairs() -> None:
    details = []
    rows = [
        ("pair-1", "p1", "p1-s0", 0.10, 0.20, "ordinary"),
        ("pair-1", "p1", "p1-s1", 0.30, 0.20, "ordinary"),
        ("pair-1", "p2", "p2-s0", 0.20, 0.40, "ordinary"),
        ("pair-2", "p1", "p3-s0", 0.30, 0.20, "ordinary"),
        ("pair-2", "p2", "p4-s0", 0.20, 0.40, "ordinary"),
    ]
    for pair, side, source, model, v3a, phase in rows:
        details.append(
            {
                "orientation_pair_id": pair,
                "orientation": side,
                "source_state_hash": source,
                "regret": model,
                "v3a_regret": v3a,
                "phase": phase,
                "forced_switch": False,
                "one_side_endgame": False,
                "mutual_endgame": False,
                "request_type": "move",
            }
        )
    result = MODULE.hidden_ensemble_precision(
        {"hidden_opponent": {"modes": {"policy_weighted": {"details": details}}}},
        bootstrap_seed=17,
        draws=100,
        required_slices=("ordinary",),
        min_slice_pairs=2,
    )
    assert result["pairs"] == 2
    assert result["p1"]["pairs"] == 2
    assert result["p2"]["pairs"] == 2
    assert result["slice_gate"]["ordinary"]["pass"] is True
    # Pair 1 is -0.10 (p1 average 0, p2 -0.20); pair 2 is -0.05.
    assert result["model_minus_v3a"] == pytest.approx(-0.075)
    assert result["model_minus_v3a_ci95"]["lower"] <= result["model_minus_v3a"]
    assert result["model_minus_v3a_ci95"]["upper"] >= result["model_minus_v3a"]
    stop = MODULE.ensemble_precision_stop(
        result,
        completed_pairs=2,
        min_pairs=2,
        precision_half_width=0.05,
    )
    assert stop["stop"] is True


def test_ensemble_precision_stop_requires_both_sides_for_each_policy() -> None:
    precision = {
        "model_minus_v3a_ci95": {"lower": -0.05, "upper": 0.05},
        "p2": {"model_minus_v3a_ci95": {"lower": -0.04, "upper": 0.04}},
        "p2_minus_p1_delta_vs_v3a_ci95": {"lower": -0.03, "upper": 0.03},
        "slice_gate": {},
    }
    censoring = {
        "p1": {"v3a": {"rows": 10, "censor_rate": 0.0}},
        "p2": {},
    }
    result = MODULE.ensemble_precision_stop(
        precision,
        completed_pairs=8,
        min_pairs=8,
        precision_half_width=0.1,
        censoring_by_side_and_policy=censoring,
        max_censor_rate=0.05,
    )
    assert result["checks"]["censoring_by_side_and_opponent_policy"] is False
    assert result["stop"] is False

    censoring["p2"]["v3a"] = {"rows": 10, "censor_rate": 0.05}
    result = MODULE.ensemble_precision_stop(
        precision,
        completed_pairs=8,
        min_pairs=8,
        precision_half_width=0.1,
        censoring_by_side_and_policy=censoring,
        max_censor_rate=0.05,
    )
    assert result["checks"]["censoring_by_side_and_opponent_policy"] is True
    assert result["stop"] is True


def test_hidden_precision_counts_mixed_slices_per_source() -> None:
    details = []
    for side in ("p1", "p2"):
        for index, tie_sensitive in enumerate((True, False)):
            details.append(
                {
                    "orientation_pair_id": "pair-1",
                    "orientation": side,
                    "source_state_hash": f"{side}-{index}",
                    "regret": 0.1,
                    "v3a_regret": 0.2,
                    "request_type": "move",
                    "tie_sensitive": tie_sensitive,
                    "slices": ["tie_sensitive" if tie_sensitive else "non_tie"],
                }
            )
    result = MODULE.hidden_ensemble_precision(
        {"hidden_opponent": {"modes": {"policy_weighted": {"details": details}}}},
        bootstrap_seed=3,
        draws=100,
        required_slices=("tie_sensitive", "non_tie"),
        min_slice_pairs=1,
    )
    assert result["slice_counts"]["tie_sensitive"] == {
        "p1": 1,
        "p2": 1,
        "pair_any_side": 1,
        "pair_both_sides": 1,
    }
    assert result["slice_counts"]["non_tie"] == {
        "p1": 1,
        "p2": 1,
        "pair_any_side": 1,
        "pair_both_sides": 1,
    }
    assert result["slice_gate"]["tie_sensitive"]["pass"] is True
    assert result["slice_gate"]["non_tie"]["pass"] is True
