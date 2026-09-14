from __future__ import annotations

import pytest

from scripts.summarize_dense_dynamics_ensemble import (
    _aggregate_group,
    _fixed_ensemble_bootstrap,
    _fixed_ensemble_orientation_summary,
    _orientation_did_summary,
    _orientation_pair_summary,
    _summary,
)
from scripts.train_dense_dynamics import _matched_orientation_summary


def _action(slot0: int, slot1: int) -> dict:
    return {"slot0": slot0, "slot1": slot1, "choice": f"move {slot0}, move {slot1}"}


def _detail(seed: int, *, missing_second: bool = False) -> dict:
    candidates = [
        {"action": _action(1, 1), "predicted_utility": 0.1 + seed, "empirical_utility": 1.0},
        {"action": _action(2, 2), "predicted_utility": 0.2 + seed, "empirical_utility": 0.0},
    ]
    if missing_second:
        candidates.pop()
    return {
        "group_key": "g",
        "source_state_hash": "s",
        "battle_id": "b",
        "family_id": "f",
        "candidate_scores": candidates,
        "endgame": False,
    }


def test_fixed_ensemble_requires_common_candidate_surface() -> None:
    aggregate = _aggregate_group([_detail(0), _detail(1, missing_second=True)])
    assert aggregate is not None
    assert aggregate["candidate_count"] == 1
    aggregate = _aggregate_group([_detail(0), _detail(1)])
    assert aggregate is not None
    assert aggregate["candidate_count"] == 2
    assert aggregate["seed_count"] == 2


def test_fixed_ensemble_bootstrap_reports_cluster_estimands() -> None:
    details = [
        {"regret": 0.0, "family_id": "f1", "battle_id": "b1"},
        {"regret": 1.0, "family_id": "f1", "battle_id": "b1"},
        {"regret": 0.5, "family_id": "f2", "battle_id": "b2"},
    ]
    report = _fixed_ensemble_bootstrap(details, seed=7, replicates=100)
    assert report["estimand"].startswith("equal-weight frozen ensemble")
    assert report["family"]["cluster_count"] == 2
    assert report["family"]["cluster_macro"]["point"] == 0.5
    assert report["battle"]["state_weighted"]["point"] == 0.5


def test_fixed_ensemble_preserves_orientation_pair_id() -> None:
    first = _detail(0)
    second = _detail(1)
    first.update({"orientation": "p1", "orientation_pair_id": "pair-7"})
    second.update({"orientation": "p1", "orientation_pair_id": "pair-7"})
    aggregate = _aggregate_group([first, second])
    assert aggregate is not None
    assert aggregate["orientation_pair_id"] == "pair-7"
    assert aggregate["orientation_pair_id_consistent"] is True


def test_fixed_ensemble_preserves_tie_slice_metadata() -> None:
    first = _detail(0)
    second = _detail(1)
    for detail in (first, second):
        detail.update(
            {
                "tie_sensitive": True,
                "non_tie": False,
                "slices": ["ordinary_move", "tie_sensitive"],
            }
        )
    aggregate = _aggregate_group([first, second])
    assert aggregate is not None
    assert aggregate["tie_sensitive"] is True
    assert aggregate["non_tie"] is False
    assert "tie_sensitive" in aggregate["slices"]
    assert aggregate["metadata_consistent"] is True


def test_summary_reports_mutual_endgame_pairs_with_both_sides() -> None:
    details = []
    for pair, sides in (("pair-1", ("p1", "p2")), ("pair-2", ("p1",))):
        for side in sides:
            details.append(
                {
                    "regret": 0.0,
                    "hit": True,
                    "family_id": f"family-{pair}",
                    "orientation_pair_id": pair,
                    "orientation": side,
                    "one_side_endgame": True,
                    "mutual_endgame": True,
                }
            )
    summary = _summary(details)
    assert summary["one_side_endgame_pair_both_sides"] == 1
    assert summary["mutual_endgame_pair_both_sides"] == 1


def test_fixed_ensemble_orientation_bootstrap_uses_pair_clusters() -> None:
    details = []
    # Multiple policy/phase cells belong to each pair; the interval must
    # resample pair IDs rather than treating those cells as independent.
    for pair, p1, p2 in (("pair-1", 0.1, 0.3), ("pair-2", 0.2, 0.4)):
        for side, value in (("p1", p1), ("p2", p2)):
            for cell in range(2):
                details.append(
                    {
                        "orientation_pair_id": pair,
                        "orientation": side,
                        "regret": value + cell * 0.01,
                    }
                )
    report = _fixed_ensemble_orientation_summary(details, seed=3, replicates=100)
    assert report["available"] is True
    assert report["pairs"] == 2
    assert report["pair_cells"] == 8
    assert report["bootstrap_unit"] == "orientation_pair"
    assert report["regret_delta_p2_minus_p1"] == pytest.approx(0.2)


def test_orientation_pair_summary_accepts_hidden_policy_rows() -> None:
    rows = [
        {"orientation_pair_id": "pair-1", "orientation": "p1", "regret": 0.2},
        {"orientation_pair_id": "pair-1", "orientation": "p2", "regret": 0.4},
        {"orientation_pair_id": "pair-2", "orientation": "p1", "regret": 0.3},
        {"orientation_pair_id": "pair-2", "orientation": "p2", "regret": 0.5},
    ]
    report = _orientation_pair_summary(
        rows,
        value_key="regret",
        seed=5,
        replicates=100,
        estimand="hidden",
    )
    assert report["pairs"] == 2
    assert report["value_delta_p2_minus_p1"] == pytest.approx(0.2)
    assert report["regret_delta_ci95"]["lower"] <= 0.2
    assert report["regret_delta_ci95"]["upper"] >= 0.2
    assert report["p1_ci95"]["lower"] <= report["p1_value"] <= report["p1_ci95"]["upper"]
    assert report["p2_ci95"]["lower"] <= report["p2_value"] <= report["p2_ci95"]["upper"]


def test_orientation_difference_in_differences_is_macro_balanced() -> None:
    rows = []
    for pair in ("pair-1", "pair-2"):
        for side in ("p1", "p2"):
            rows.append(
                {
                    "orientation_pair_id": pair,
                    "orientation": side,
                    "phase": "early",
                    "request_type": "move",
                    "opponent_policy_id": "v3a",
                    "regret": 0.2 if side == "p1" else 0.1,
                    "baseline": 0.3,
                }
            )
        for side in ("p1", "p2"):
            rows.append(
                {
                    "orientation_pair_id": pair,
                    "orientation": side,
                    "phase": "late",
                    "request_type": "switch",
                    "opponent_policy_id": "maxdamage",
                    "regret": 0.4 if side == "p1" else 0.5,
                    "baseline": 0.3,
                }
            )
    report = _orientation_did_summary(
        rows,
        left_key="regret",
        right_key="baseline",
        seed=9,
        replicates=100,
    )
    assert report["strata_count"] == 2
    assert report["p1_delta"] == pytest.approx(0.0)
    assert report["p2_delta"] == pytest.approx(0.0)
    assert report["difference_in_differences_p2_minus_p1"] == pytest.approx(0.0)
    assert report["p1_ci95"]["lower"] <= report["p1_delta"] <= report["p1_ci95"]["upper"]
    assert report["p2_ci95"]["lower"] <= report["p2_delta"] <= report["p2_ci95"]["upper"]


def test_orientation_bootstrap_uses_true_pair_not_pair_policy_phase_cells() -> None:
    details = []
    for side, value in (("p1", 0.1), ("p2", 0.3)):
        for policy in ("v3a", "maxdamage"):
            for phase in ("early", "late"):
                details.append(
                    {
                        "orientation_pair_id": "pair-1",
                        "orientation": side,
                        "opponent_policy_id": policy,
                        "phase": phase,
                        "model_regret": value,
                    }
                )
    report = _matched_orientation_summary(details, seed=3)
    assert report["pairs"] == 1
    assert report["pair_keys"] == 1
    assert report["pair_cells"] == 8
    assert report["p1_regret"] == pytest.approx(0.1)
    assert report["p2_regret"] == pytest.approx(0.3)
    assert report["regret_delta_p2_minus_p1"] == pytest.approx(0.2)
