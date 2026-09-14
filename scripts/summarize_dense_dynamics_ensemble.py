"""Build an equal-weight dense-dynamics ensemble and fixed-cluster reports.

The trainer writes candidate-level validation predictions into each report.
This utility averages those predictions across the requested model seeds,
selects one action per collected source/policy/seed group, and reports
family/orientation slices plus confidence intervals for the *fixed* ensemble.
Model-seed variability is reported separately and is never presented as an
ensemble confidence interval.  It never selects a retrospectively best seed.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _action_key(action: Mapping[str, Any]) -> str:
    return json.dumps(
        {
            "slot0": action.get("slot0", action.get("action_slot0")),
            "slot1": action.get("slot1", action.get("action_slot1")),
            "choice": action.get("choice", action.get("showdown_choice", "")),
        },
        sort_keys=True,
        separators=(",", ":"),
    )


def _aggregate_group(details: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    if not details:
        return None
    # A fixed ensemble must use the candidate intersection, otherwise a
    # missing candidate in one seed silently changes the action surface and
    # gives that seed a different weight.
    per_detail: list[dict[str, tuple[Mapping[str, Any], float, float]]] = []
    for detail in details:
        candidates: dict[str, tuple[Mapping[str, Any], float, float]] = {}
        for candidate in detail.get("candidate_scores") or []:
            action = candidate.get("action")
            if not isinstance(action, Mapping):
                continue
            key = _action_key(action)
            candidates[key] = (
                action,
                float(candidate.get("predicted_utility", 0.0)),
                float(candidate.get("empirical_utility", 0.0)),
            )
        if candidates:
            per_detail.append(candidates)
    if not per_detail:
        return None
    common_keys = set(per_detail[0])
    for candidates in per_detail[1:]:
        common_keys.intersection_update(candidates)
    if not common_keys:
        return None
    scores: dict[str, list[float]] = defaultdict(list)
    actions: dict[str, Mapping[str, Any]] = {}
    empirical: dict[str, float] = {}
    for key in sorted(common_keys):
        for candidates in per_detail:
            action, predicted, observed = candidates[key]
            scores[key].append(predicted)
            actions[key] = action
            empirical[key] = observed
    if not scores:
        return None
    averaged = {key: float(np.mean(values)) for key, values in scores.items()}
    selected_key = max(averaged, key=lambda key: (averaged[key], key))
    best_empirical = max(empirical.values())
    selected_empirical = empirical[selected_key]
    first = details[0]
    # Preserve the per-group coverage metadata when collapsing model seeds.
    # The checkpoint evaluator emits ``tie_sensitive``/``non_tie`` and the
    # complete slice list, but older aggregation discarded those fields.  A
    # downstream orientation gate would then see every group as an implicit
    # non-tie and report zero tie-sensitive coverage even when the source
    # artifact contains speed-order-sensitive states.  Unioning labels is
    # safe because all seeds evaluate the same source/candidate group; expose
    # a consistency bit so malformed seed reports remain visible.
    metadata_slices = {
        str(label)
        for detail in details
        for label in (detail.get("slices") or ())
        if str(label)
    }
    metadata_tie = {
        bool(detail.get("tie_sensitive"))
        for detail in details
        if "tie_sensitive" in detail
    }
    metadata_non_tie = {
        bool(detail.get("non_tie"))
        for detail in details
        if "non_tie" in detail
    }
    if any(metadata_tie):
        metadata_slices.add("tie_sensitive")
    if any(metadata_non_tie):
        metadata_slices.add("non_tie")
    # Orientation pairing is scheduler-owned provenance.  Preserve it on
    # the fixed-ensemble row so downstream confidence intervals can resample
    # the actual matched p1/p2 pair rather than independently generated
    # policy/phase cells.  A disagreement indicates malformed input; retain
    # the value from the first row for backwards compatibility and expose the
    # consistency flag for diagnostics.
    orientation_pair_ids = {
        str(detail.get("orientation_pair_id"))
        if detail.get("orientation_pair_id")
        else None
        for detail in details
    }
    request_type = _request_type_label(first)
    return {
        "group_key": first.get("group_key"),
        "source_state_hash": first.get("source_state_hash"),
        "battle_id": first.get("battle_id"),
        "future_seed": first.get("future_seed"),
        "family_id": first.get("family_id"),
        "opponent_family_id": first.get("opponent_family_id"),
        "opponent_policy_id": first.get("opponent_policy_id"),
        "orientation": first.get("orientation"),
        "orientation_pair_id": first.get("orientation_pair_id"),
        "orientation_pair_id_consistent": len(orientation_pair_ids) <= 1,
        "tie_sensitive": bool("tie_sensitive" in metadata_slices),
        "non_tie": bool("non_tie" in metadata_slices),
        "slices": sorted(metadata_slices),
        "metadata_consistent": len(metadata_tie) <= 1 and len(metadata_non_tie) <= 1,
        "request_type": request_type,
        "phase": first.get("phase"),
        "forced_switch": bool(first.get("forced_switch")),
        "one_side_endgame": bool(first.get("one_side_endgame", first.get("endgame"))),
        "mutual_endgame": bool(first.get("mutual_endgame", first.get("endgame"))),
        # Historical alias remains strict for newly generated reports.
        "endgame": bool(first.get("mutual_endgame", first.get("endgame"))),
        "candidate_count": len(averaged),
        "selected_action": actions[selected_key],
        "selected_predicted_utility": averaged[selected_key],
        "selected_empirical_utility": selected_empirical,
        "best_empirical_utility": best_empirical,
        "regret": float(best_empirical - selected_empirical),
        "hit": bool(selected_empirical >= best_empirical - 1e-8),
        "seed_count": len(details),
        "candidate_scores": [
            {
                "action": actions[key],
                "predicted_utility": averaged[key],
                "empirical_utility": empirical[key],
            }
            for key in sorted(averaged)
        ],
        "v3a_top1_action": first.get("v3a_top1_action"),
        "v3a_top1_regret": first.get("v3a_top1_regret"),
        "max_damage_regret": first.get("max_damage_regret"),
        "empirical_random_regret": first.get("empirical_random_regret"),
    }


def _summary(details: list[Mapping[str, Any]]) -> dict[str, Any]:
    family: dict[str, list[float]] = defaultdict(list)
    mutual_endgame_pairs: dict[str, set[str]] = defaultdict(set)
    one_side_endgame_pairs: dict[str, set[str]] = defaultdict(set)
    for detail in details:
        family[str(detail.get("family_id") or "unknown")].append(float(detail["regret"]))
        pair_id = str(detail.get("orientation_pair_id") or "")
        orientation = str(detail.get("orientation") or "")
        if pair_id and orientation in {"p1", "p2"}:
            if bool(detail.get("one_side_endgame", detail.get("endgame"))):
                one_side_endgame_pairs[pair_id].add(orientation)
            if bool(detail.get("mutual_endgame", detail.get("endgame"))):
                mutual_endgame_pairs[pair_id].add(orientation)
    return {
        "groups": len(details),
        "regret": float(np.mean([detail["regret"] for detail in details])) if details else None,
        "hit_rate": float(np.mean([detail["hit"] for detail in details])) if details else None,
        "family_macro_regret": float(np.mean([np.mean(values) for values in family.values()])) if family else None,
        "families": len(family),
        "by_orientation": {
            side: {
                "groups": sum(detail.get("orientation") == side for detail in details),
                "regret": float(np.mean([detail["regret"] for detail in details if detail.get("orientation") == side]))
                if any(detail.get("orientation") == side for detail in details) else None,
            }
            for side in ("p1", "p2")
        },
        "by_opponent_policy": {
            policy: {
                "groups": sum(detail.get("opponent_policy_id") == policy for detail in details),
                "regret": float(np.mean([detail["regret"] for detail in details if detail.get("opponent_policy_id") == policy]))
                if any(detail.get("opponent_policy_id") == policy for detail in details) else None,
            }
            for policy in sorted({str(detail.get("opponent_policy_id") or "") for detail in details})
        },
        "one_side_endgame_groups": sum(
            bool(detail.get("one_side_endgame", detail.get("endgame"))) for detail in details
        ),
        "mutual_endgame_groups": sum(
            bool(detail.get("mutual_endgame", detail.get("endgame"))) for detail in details
        ),
        "one_side_endgame_pair_both_sides": sum(
            orientations == {"p1", "p2"} for orientations in one_side_endgame_pairs.values()
        ),
        "mutual_endgame_pair_both_sides": sum(
            orientations == {"p1", "p2"} for orientations in mutual_endgame_pairs.values()
        ),
        # Deprecated historical field; it now means the strict mutual slice.
        "endgame_groups": sum(
            bool(detail.get("mutual_endgame", detail.get("endgame"))) for detail in details
        ),
        "forced_switch_groups": sum(bool(detail.get("forced_switch")) for detail in details),
    }


def _cluster_bootstrap(
    details: list[Mapping[str, Any]],
    *,
    unit_key: str,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    """Bootstrap a fixed ensemble by battle or roster family.

    The ensemble predictions and selected actions are held fixed.  Each
    replicate samples complete clusters with replacement, then reports both
    state-weighted and cluster-macro regret so the point estimate and interval
    have an explicit, matching estimand.
    """

    clusters: dict[str, list[float]] = defaultdict(list)
    for detail in details:
        cluster = str(detail.get(unit_key) or "unknown")
        clusters[cluster].append(float(detail["regret"]))
    cluster_ids = sorted(clusters)
    cluster_means = {cluster: float(np.mean(values)) for cluster, values in clusters.items()}
    state_point = float(np.mean([detail["regret"] for detail in details])) if details else None
    macro_point = float(np.mean(list(cluster_means.values()))) if cluster_means else None
    rng = random.Random(int(seed))
    state_draws: list[float] = []
    macro_draws: list[float] = []
    for _ in range(max(1, int(replicates))):
        if not cluster_ids:
            continue
        sampled = [rng.choice(cluster_ids) for _ in cluster_ids]
        sampled_values = [value for cluster in sampled for value in clusters[cluster]]
        state_draws.append(float(np.mean(sampled_values)))
        macro_draws.append(float(np.mean([cluster_means[cluster] for cluster in sampled])))

    def interval(values: list[float]) -> dict[str, float | None]:
        return {
            "lower": float(np.quantile(values, 0.025)) if values else None,
            "upper": float(np.quantile(values, 0.975)) if values else None,
        }

    return {
        "unit": unit_key,
        "cluster_count": len(cluster_ids),
        "replicates": int(replicates),
        "state_weighted": {"point": state_point, "ci95": interval(state_draws)},
        "cluster_macro": {"point": macro_point, "ci95": interval(macro_draws)},
    }


def _fixed_ensemble_bootstrap(
    details: list[Mapping[str, Any]], *, seed: int, replicates: int
) -> dict[str, Any]:
    return {
        "estimand": (
            "equal-weight frozen ensemble predictions with a fixed common candidate surface; "
            "bootstrap resamples complete source clusters after action selection"
        ),
        "family": _cluster_bootstrap(
            details, unit_key="family_id", seed=seed, replicates=replicates
        ),
        "battle": _cluster_bootstrap(
            details, unit_key="battle_id", seed=seed + 1, replicates=replicates
        ),
        "orientation": _fixed_ensemble_orientation_summary(
            details, seed=seed + 2, replicates=replicates
        ),
    }


def _fixed_ensemble_orientation_summary(
    details: list[Mapping[str, Any]], *, seed: int, replicates: int
) -> dict[str, Any]:
    """Bootstrap the fixed ensemble's paired p2-minus-p1 orientation effect.

    Each scheduler ``orientation_pair_id`` contributes one p1 and one p2
    cluster after averaging all of its policy/phase/source rows.  Sampling
    those pair clusters with replacement keeps the confidence interval tied
    to the true matched orientation unit.  Rows from older artifacts without
    a pair id are deliberately excluded rather than treated as paired by
    coincidence.
    """

    summary = _orientation_pair_summary(
        details,
        value_key="regret",
        seed=seed,
        replicates=replicates,
        estimand="fixed_equal_weight_ensemble_p2_minus_p1_regret",
    )
    summary["unpaired_rows_excluded"] = sum(
        not bool(detail.get("orientation_pair_id"))
        for detail in details
        if str(detail.get("orientation") or "") in {"p1", "p2"}
    )
    summary["note"] = (
        "Only scheduler-matched orientation pairs are included; rows without "
        "orientation_pair_id remain in unpaired orientation summaries."
    )
    return summary


def _hierarchical_bootstrap(
    per_seed: dict[str, list[Mapping[str, Any]]],
    *,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    """Bootstrap seeds, then families within each sampled seed."""

    seed_ids = sorted(per_seed)
    family_means: dict[str, dict[str, float]] = {}
    for seed_id, details in per_seed.items():
        grouped: dict[str, list[float]] = defaultdict(list)
        for detail in details:
            grouped[str(detail.get("family_id") or "unknown")].append(float(detail["regret"]))
        family_means[seed_id] = {family: float(np.mean(values)) for family, values in grouped.items()}
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(max(1, int(replicates))):
        sampled_seed_values: list[float] = []
        for _ in seed_ids:
            selected_seed = rng.choice(seed_ids)
            values = family_means.get(selected_seed, {})
            if values:
                families = list(values)
                sampled_seed_values.append(float(np.mean([values[rng.choice(families)] for _ in families])))
        if sampled_seed_values:
            draws.append(float(np.mean(sampled_seed_values)))
    return {
        "purpose": "model_seed_variability; not a confidence interval for the fixed ensemble",
        "unit": "seed_then_family",
        "seed_count": len(seed_ids),
        "family_counts": {seed_id: len(values) for seed_id, values in family_means.items()},
        "regret_ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
        },
        "replicates": int(replicates),
    }


def _future_seed_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _request_type_label(row: Mapping[str, Any]) -> str:
    value = row.get("request_type")
    if value:
        return str(value)
    return "switch" if bool(row.get("forced_switch")) else "move"


def _paired_cluster_delta(
    rows: list[Mapping[str, Any]],
    *,
    left_key: str,
    right_key: str,
    unit_key: str,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    """Summarize left-minus-right regret on exactly paired hidden groups."""

    deltas = [
        float(row[left_key]) - float(row[right_key])
        for row in rows
        if row.get(left_key) is not None and row.get(right_key) is not None
    ]
    clusters: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        if row.get(left_key) is None or row.get(right_key) is None:
            continue
        clusters[str(row.get(unit_key) or "unknown")].append(
            float(row[left_key]) - float(row[right_key])
        )
    cluster_ids = sorted(clusters)
    cluster_means = {key: float(np.mean(values)) for key, values in clusters.items()}
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(max(1, int(replicates))):
        if not cluster_ids:
            continue
        sampled = [rng.choice(cluster_ids) for _ in cluster_ids]
        draws.append(float(np.mean([cluster_means[key] for key in sampled])))
    return {
        "groups": len(deltas),
        "point": float(np.mean(deltas)) if deltas else None,
        "cluster_macro_point": float(np.mean(list(cluster_means.values()))) if cluster_means else None,
        "unit": unit_key,
        "cluster_count": len(cluster_ids),
        "ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
        },
        "replicates": int(replicates),
    }


def _orientation_pair_summary(
    rows: list[Mapping[str, Any]],
    *,
    value_key: str,
    seed: int,
    replicates: int,
    estimand: str,
) -> dict[str, Any]:
    """Summarize a metric over true scheduler-matched p1/p2 pairs.

    Values within a pair/orientation are first averaged across policy/phase
    cells.  The confidence interval then resamples the pair IDs, preventing
    unequal cell counts from making the orientation effect look more certain
    than the schedule supports.
    """

    grouped: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"p1": [], "p2": []}
    )
    for row in rows:
        pair = row.get("orientation_pair_id")
        side = str(row.get("orientation") or "")
        if not pair or side not in {"p1", "p2"}:
            continue
        try:
            value = float(row[value_key])
        except (KeyError, TypeError, ValueError):
            continue
        grouped[str(pair)][side].append(value)

    pairs: list[dict[str, Any]] = []
    for pair, values in sorted(grouped.items()):
        if not values["p1"] or not values["p2"]:
            continue
        p1 = float(np.mean(values["p1"]))
        p2 = float(np.mean(values["p2"]))
        pairs.append(
            {
                "orientation_pair_id": pair,
                "p1_value": p1,
                "p2_value": p2,
                "value_delta_p2_minus_p1": p2 - p1,
                "p1_cells": len(values["p1"]),
                "p2_cells": len(values["p2"]),
            }
        )

    pair_ids = [str(pair["orientation_pair_id"]) for pair in pairs]
    deltas = [float(pair["value_delta_p2_minus_p1"]) for pair in pairs]
    rng = random.Random(int(seed))
    draws: list[float] = []
    p1_draws: list[float] = []
    p2_draws: list[float] = []
    by_id = {str(pair["orientation_pair_id"]): pair for pair in pairs}
    for _ in range(max(1, int(replicates))):
        if not pair_ids:
            continue
        sampled = [rng.choice(pair_ids) for _ in pair_ids]
        p1_draws.append(float(np.mean([float(by_id[pair]["p1_value"]) for pair in sampled])))
        p2_draws.append(float(np.mean([float(by_id[pair]["p2_value"]) for pair in sampled])))
        draws.append(
            float(
                np.mean(
                    [float(by_id[pair]["value_delta_p2_minus_p1"]) for pair in sampled]
                )
            )
        )

    p1_point = float(np.mean([pair["p1_value"] for pair in pairs])) if pairs else None
    p2_point = float(np.mean([pair["p2_value"] for pair in pairs])) if pairs else None
    delta_point = float(np.mean(deltas)) if deltas else None
    return {
        "available": bool(pairs),
        "estimand": estimand,
        "value_key": value_key,
        "pairs": len(pairs),
        "pair_keys": len(pairs),
        "pair_cells": int(sum(pair["p1_cells"] + pair["p2_cells"] for pair in pairs)),
        "p1_value": p1_point,
        "p2_value": p2_point,
        "value_delta_p2_minus_p1": delta_point,
        # Stable regret-named aliases retain the schema consumed by the
        # earlier fixed-ensemble orientation report.
        "p1_regret": p1_point,
        "p2_regret": p2_point,
        "regret_delta_p2_minus_p1": delta_point,
        "regret_delta_ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
        },
        "value_delta_ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
        },
        "p1_ci95": {
            "lower": float(np.quantile(p1_draws, 0.025)) if p1_draws else None,
            "upper": float(np.quantile(p1_draws, 0.975)) if p1_draws else None,
        },
        "p2_ci95": {
            "lower": float(np.quantile(p2_draws, 0.025)) if p2_draws else None,
            "upper": float(np.quantile(p2_draws, 0.975)) if p2_draws else None,
        },
        "bootstrap_unit": "orientation_pair",
        "bootstrap_replicates": int(replicates),
        "pairs_detail": pairs,
    }


def _orientation_difference_rows(
    rows: list[Mapping[str, Any]], *, left_key: str, right_key: str
) -> list[dict[str, Any]]:
    """Materialize a per-row left-minus-right metric for orientation pairing."""

    result: list[dict[str, Any]] = []
    for row in rows:
        if row.get(left_key) is None or row.get(right_key) is None:
            continue
        try:
            value = float(row[left_key]) - float(row[right_key])
        except (TypeError, ValueError):
            continue
        item = dict(row)
        item["_orientation_metric"] = value
        result.append(item)
    return result


def _orientation_did_summary(
    rows: list[Mapping[str, Any]],
    *,
    left_key: str,
    right_key: str,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    """Compute a macro-balanced p2-vs-p1 difference-in-differences.

    The inner difference is left_key - right_key (for example model regret
    minus V3a regret).  Each common phase/request/opponent-policy stratum
    receives equal weight, while its p1/p2 means are formed from scheduler
    pair clusters.  This avoids overweighting strata with more candidate
    cells or one orientation with more rows.
    """

    metric_rows = _orientation_difference_rows(
        rows, left_key=left_key, right_key=right_key
    )
    grouped: dict[str, dict[str, dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: {"p1": [], "p2": []})
    )
    for row in metric_rows:
        pair = row.get("orientation_pair_id")
        side = str(row.get("orientation") or "")
        if not pair or side not in {"p1", "p2"}:
            continue
        request = _request_type_label(row)
        stratum = "|".join(
            (
                str(row.get("phase") or "unknown"),
                str(request),
                str(row.get("opponent_policy_id") or "unknown"),
            )
        )
        grouped[stratum][str(pair)][side].append(float(row["_orientation_metric"]))

    strata: list[dict[str, Any]] = []
    for stratum, by_pair in sorted(grouped.items()):
        pair_rows = []
        for pair, values in sorted(by_pair.items()):
            if values["p1"] and values["p2"]:
                p1 = float(np.mean(values["p1"]))
                p2 = float(np.mean(values["p2"]))
                pair_rows.append((pair, p1, p2))
        if not pair_rows:
            continue
        p1 = float(np.mean([value[1] for value in pair_rows]))
        p2 = float(np.mean([value[2] for value in pair_rows]))
        strata.append(
            {
                "stratum": stratum,
                "p1_delta": p1,
                "p2_delta": p2,
                "difference_in_differences_p2_minus_p1": p2 - p1,
                "pairs": len(pair_rows),
                "p1_cells": sum(
                    len(by_pair[pair]["p1"]) for pair, _p1, _p2 in pair_rows
                ),
                "p2_cells": sum(
                    len(by_pair[pair]["p2"]) for pair, _p1, _p2 in pair_rows
                ),
            }
        )

    values = [
        float(row["difference_in_differences_p2_minus_p1"]) for row in strata
    ]
    rng = random.Random(int(seed))
    draws: list[float] = []
    p1_draws: list[float] = []
    p2_draws: list[float] = []
    for _ in range(max(1, int(replicates))):
        if values:
            sampled_rows = [rng.choice(strata) for _ in strata]
            p1_draws.append(float(np.mean([row["p1_delta"] for row in sampled_rows])))
            p2_draws.append(float(np.mean([row["p2_delta"] for row in sampled_rows])))
            draws.append(
                float(
                    np.mean(
                        [row["difference_in_differences_p2_minus_p1"] for row in sampled_rows]
                    )
                )
            )
    p1_point = float(np.mean([row["p1_delta"] for row in strata])) if strata else None
    p2_point = float(np.mean([row["p2_delta"] for row in strata])) if strata else None
    did_point = float(np.mean(values)) if values else None
    return {
        "available": bool(strata),
        "left_key": left_key,
        "right_key": right_key,
        "estimand": "macro-balanced common phase/request/opponent-policy strata",
        "strata_count": len(strata),
        "p1_delta": p1_point,
        "p2_delta": p2_point,
        "difference_in_differences_p2_minus_p1": did_point,
        "ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
        },
        "p1_ci95": {
            "lower": float(np.quantile(p1_draws, 0.025)) if p1_draws else None,
            "upper": float(np.quantile(p1_draws, 0.975)) if p1_draws else None,
        },
        "p2_ci95": {
            "lower": float(np.quantile(p2_draws, 0.025)) if p2_draws else None,
            "upper": float(np.quantile(p2_draws, 0.975)) if p2_draws else None,
        },
        "bootstrap_unit": "common_phase_request_opponent_stratum",
        "bootstrap_replicates": int(replicates),
        "strata_detail": strata,
    }


def _hidden_ensemble_report(
    ensemble_details: list[Mapping[str, Any]],
    *,
    native_report: Mapping[str, Any] | None,
    bootstrap_replicates: int,
    seed: int,
) -> dict[str, Any]:
    """Build hidden-opponent scores from candidate-level ensemble outputs.

    The realized opponent action is held out at selection time.  Candidate
    predictions are first averaged equally across model seeds within each
    source/policy/seed context, then leave-one-policy-out aggregation selects
    one action.  All comparisons use the intersection of legal candidates.
    """

    native_by_group: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    if native_report:
        for row in native_report.get("details") or []:
            if row.get("source_state_hash") and row.get("opponent_policy_id"):
                native_by_group[
                    (
                        str(row["source_state_hash"]),
                        str(row["opponent_policy_id"]),
                        _future_seed_key(row.get("future_seed")),
                    )
                ] = row

    contexts: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = defaultdict(dict)
    for detail in ensemble_details:
        source = str(detail.get("source_state_hash") or "")
        seed_key = _future_seed_key(detail.get("future_seed"))
        policy = str(detail.get("opponent_policy_id") or "")
        contexts[(source, seed_key)][policy] = detail

    modes = ("uniform", "policy_weighted", "lower_quantile", "minimax")
    rows_by_mode: dict[str, list[dict[str, Any]]] = {mode: [] for mode in modes}
    policy_weights = {
        "bc_v3a_typed_recovered": 0.5,
        "opponent:max-damage-v1": 0.5,
    }
    for (source_hash, seed_key), by_policy in sorted(contexts.items()):
        if len(by_policy) < 2:
            continue
        for heldout_policy, heldout in sorted(by_policy.items()):
            context = [detail for policy, detail in by_policy.items() if policy != heldout_policy]
            if not context:
                continue
            candidate_maps: list[dict[str, tuple[Mapping[str, Any], float, float]]] = []
            for detail in [*context, heldout]:
                candidate_maps.append({
                    _action_key(candidate["action"]): (
                        candidate["action"],
                        float(candidate.get("predicted_utility", 0.0)),
                        float(candidate.get("empirical_utility", 0.0)),
                    )
                    for candidate in detail.get("candidate_scores") or []
                    if isinstance(candidate.get("action"), Mapping)
                })
            if not all(candidate_maps):
                continue
            common_actions = set(candidate_maps[0])
            for mapping in candidate_maps[1:]:
                common_actions.intersection_update(mapping)
            if not common_actions:
                continue
            heldout_map = candidate_maps[-1]
            candidate_values: dict[str, list[float]] = {
                key: [mapping[key][1] for mapping in candidate_maps[:-1]]
                for key in sorted(common_actions)
            }
            empirical = {key: heldout_map[key][2] for key in common_actions}
            best_empirical = max(empirical.values())
            v3a_key = _action_key(heldout.get("v3a_top1_action") or {})
            native_row = native_by_group.get(
                (source_hash, heldout_policy, seed_key)
            )
            native_key = _action_key((native_row or {}).get("native_action") or {})
            for mode in modes:
                scores: dict[str, float] = {}
                for key, values in candidate_values.items():
                    if mode == "uniform":
                        score = float(np.mean(values))
                    elif mode == "policy_weighted":
                        weighted = [
                            (policy_weights.get(policy, 0.0), value)
                            for policy, value in zip(
                                [policy for policy in by_policy if policy != heldout_policy], values
                            )
                        ]
                        total = sum(weight for weight, _value in weighted)
                        score = (
                            sum(weight * value for weight, value in weighted) / total
                            if total > 0
                            else float(np.mean(values))
                        )
                    elif mode == "lower_quantile":
                        score = float(np.quantile(values, 0.25))
                    else:
                        score = float(min(values))
                    scores[key] = score
                selected_key = max(scores, key=lambda key: (scores[key], key))

                def regret_for(action_key: str) -> float | None:
                    if action_key not in empirical:
                        return None
                    return float(best_empirical - empirical[action_key])

                rows_by_mode[mode].append({
                    "group_key": heldout.get("group_key"),
                    "source_state_hash": source_hash,
                    "battle_id": heldout.get("battle_id"),
                    "future_seed": heldout.get("future_seed"),
                    "heldout_opponent_policy_id": heldout_policy,
                    "opponent_policy_id": heldout_policy,
                    "orientation": heldout.get("orientation"),
                    "orientation_pair_id": heldout.get("orientation_pair_id"),
                    "family_id": heldout.get("family_id"),
                    "opponent_family_id": heldout.get("opponent_family_id"),
                    "phase": heldout.get("phase"),
                    "forced_switch": bool(heldout.get("forced_switch")),
                    "request_type": _request_type_label(heldout),
                    "one_side_endgame": bool(heldout.get("one_side_endgame", heldout.get("endgame"))),
                    "mutual_endgame": bool(heldout.get("mutual_endgame", heldout.get("endgame"))),
                    "tie_sensitive": bool(
                        heldout.get("tie_sensitive")
                        or "tie_sensitive" in (heldout.get("slices") or ())
                    ),
                    "non_tie": bool(
                        heldout.get("non_tie")
                        or "non_tie" in (heldout.get("slices") or ())
                        or not (
                            heldout.get("tie_sensitive")
                            or "tie_sensitive" in (heldout.get("slices") or ())
                        )
                    ),
                    "slices": list(heldout.get("slices") or ()),
                    "candidate_count": len(common_actions),
                    "selected_action": candidate_maps[-1][selected_key][0],
                    "selected_score": float(scores[selected_key]),
                    "best_empirical_utility": float(best_empirical),
                    "selected_empirical_utility": float(empirical[selected_key]),
                    "regret": float(best_empirical - empirical[selected_key]),
                    "v3a_regret": regret_for(v3a_key),
                    "native_regret": regret_for(native_key),
                    "native_available": native_key in empirical,
                    "context_opponent_policies": sorted(
                        policy for policy in by_policy if policy != heldout_policy
                    ),
                })

    def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        family: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            family[str(row.get("family_id") or "unknown")].append(float(row["regret"]))
        result = {
            "groups": len(rows),
            "regret": float(np.mean([row["regret"] for row in rows])) if rows else None,
            "family_macro_regret": float(np.mean([np.mean(values) for values in family.values()])) if family else None,
            "families": len(family),
            "by_orientation": {
                side: {
                    "groups": sum(row.get("orientation") == side for row in rows),
                    "regret": float(np.mean([row["regret"] for row in rows if row.get("orientation") == side]))
                    if any(row.get("orientation") == side for row in rows) else None,
                }
                for side in ("p1", "p2")
            },
            "paired_regret_deltas": {
                "vs_v3a": {
                    "family": _paired_cluster_delta(
                        rows, left_key="regret", right_key="v3a_regret", unit_key="family_id",
                        seed=seed, replicates=bootstrap_replicates,
                    ),
                    "battle": _paired_cluster_delta(
                        rows, left_key="regret", right_key="v3a_regret", unit_key="battle_id",
                        seed=seed + 1, replicates=bootstrap_replicates,
                    ),
                },
                "vs_native_max_damage": {
                    "family": _paired_cluster_delta(
                        rows, left_key="regret", right_key="native_regret", unit_key="family_id",
                        seed=seed + 2, replicates=bootstrap_replicates,
                    ),
                    "battle": _paired_cluster_delta(
                        rows, left_key="regret", right_key="native_regret", unit_key="battle_id",
                        seed=seed + 3, replicates=bootstrap_replicates,
                    ),
                },
            },
            "native_coverage": {
                "groups_with_native_action": sum(bool(row.get("native_available")) for row in rows),
                "groups": len(rows),
            },
        }
        result["orientation"] = {
            "regret": _orientation_pair_summary(
                rows,
                value_key="regret",
                seed=seed + 10,
                replicates=bootstrap_replicates,
                estimand="hidden_opponent_fixed_ensemble_p2_minus_p1_regret",
            ),
            "vs_v3a": _orientation_pair_summary(
                _orientation_difference_rows(
                    rows, left_key="regret", right_key="v3a_regret"
                ),
                value_key="_orientation_metric",
                seed=seed + 11,
                replicates=bootstrap_replicates,
                estimand="hidden_opponent_fixed_ensemble_minus_v3a_p2_minus_p1_delta",
            ),
            "vs_native_max_damage": _orientation_pair_summary(
                _orientation_difference_rows(
                    rows, left_key="regret", right_key="native_regret"
                ),
                value_key="_orientation_metric",
                seed=seed + 12,
                replicates=bootstrap_replicates,
                estimand="hidden_opponent_fixed_ensemble_minus_native_p2_minus_p1_delta",
            ),
        }
        result["difference_in_differences"] = {
            "vs_v3a": _orientation_did_summary(
                rows,
                left_key="regret",
                right_key="v3a_regret",
                seed=seed + 13,
                replicates=bootstrap_replicates,
            ),
            "vs_native_max_damage": _orientation_did_summary(
                rows,
                left_key="regret",
                right_key="native_regret",
                seed=seed + 14,
                replicates=bootstrap_replicates,
            ),
        }
        return result

    return {
        "definition": (
            "equal-weight frozen ensemble, leave-one-opponent-policy-out selection, "
            "using only the common legal candidate intersection"
        ),
        "candidate_surface": "intersection of model-seed and held-out/context legal candidates",
        "modes": {mode: {**summarize(rows), "details": rows} for mode, rows in rows_by_mode.items()},
        "groups_total": len(contexts),
        "groups_with_multiple_opponent_policies": sum(len(value) >= 2 for value in contexts.values()),
        "baselines": {
            "v3a": "V3a top-1 action from the held-out candidate packet",
            "native_max_damage": "simulator-native pre-turn selector; unavailable actions are excluded from paired deltas",
        },
    }


def _attach_native_baseline(
    details: list[dict[str, Any]], native_report: Mapping[str, Any] | None
) -> dict[str, int]:
    """Attach native-MaxDamage regret on each fixed ensemble candidate surface.

    Native reports may have been generated with a different future-seed batch
    than the model reports.  The selector is a pre-turn action, so we match
    the exact context first and fall back only when every native row for a
    source/policy agrees on one action.  Regret is then recomputed from the
    ensemble row's own empirical utilities, keeping the comparison on the
    identical candidate intersection.
    """

    if not native_report:
        for detail in details:
            detail["native_max_damage_regret"] = None
            detail["native_max_damage_available"] = False
        return {"available": 0, "unavailable": len(details)}

    exact: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    by_source_policy: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in native_report.get("details") or []:
        action = row.get("native_action")
        source = str(row.get("source_state_hash") or "")
        policy = str(row.get("opponent_policy_id") or "")
        if not source or not policy or not isinstance(action, Mapping):
            continue
        exact[(source, policy, _future_seed_key(row.get("future_seed")))] = row
        by_source_policy[(source, policy)].append(row)

    available = 0
    for detail in details:
        source = str(detail.get("source_state_hash") or "")
        policy = str(detail.get("opponent_policy_id") or "")
        seed_key = _future_seed_key(detail.get("future_seed"))
        row = exact.get((source, policy, seed_key))
        if row is None:
            candidates = by_source_policy.get((source, policy), [])
            action_keys = {
                _action_key(value.get("native_action") or {})
                for value in candidates
                if isinstance(value.get("native_action"), Mapping)
            }
            row = candidates[0] if len(action_keys) == 1 and candidates else None
        native_action = (row or {}).get("native_action")
        native_key = _action_key(native_action or {})
        empirical = {
            _action_key(candidate["action"]): float(candidate.get("empirical_utility", 0.0))
            for candidate in detail.get("candidate_scores") or []
            if isinstance(candidate.get("action"), Mapping)
        }
        if native_key in empirical and empirical:
            best = max(empirical.values())
            detail["native_max_damage_regret"] = float(best - empirical[native_key])
            detail["native_max_damage_available"] = True
            detail["native_max_damage_action"] = native_action
            available += 1
        else:
            detail["native_max_damage_regret"] = None
            detail["native_max_damage_available"] = False
            detail["native_max_damage_action"] = native_action
    return {"available": available, "unavailable": len(details) - available}


def build_report(
    report_paths: list[Path],
    *,
    bootstrap_replicates: int = 2000,
    seed: int = 0,
    native_report_path: Path | None = None,
) -> dict[str, Any]:
    if not report_paths:
        raise ValueError("at least one dense dynamics report is required")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in report_paths]
    by_group: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    per_seed: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for path, report in zip(report_paths, reports):
        seed_id = str(report.get("seed", report.get("checkpoint_seed", path.stem)))
        details = report.get("validation_ranking_group_details") or []
        for detail in details:
            if detail.get("group_key"):
                by_group[str(detail["group_key"])].append(detail)
    ensemble_details: list[dict[str, Any]] = []
    complete_group_count = 0
    for values in by_group.values():
        if len(values) != len(reports):
            continue
        complete_group_count += 1
        aggregate = _aggregate_group(values)
        if aggregate is not None:
            ensemble_details.append(aggregate)
    # Recompute each seed's selected decisions from its own candidate scores
    # for the hierarchical bootstrap; this preserves seed uncertainty rather
    # than treating three reports as independent rows.
    for path, report in zip(report_paths, reports):
        seed_id = str(report.get("seed", report.get("checkpoint_seed", path.stem)))
        for detail in report.get("validation_ranking_group_details") or []:
            aggregate = _aggregate_group([detail])
            if aggregate is not None:
                per_seed[seed_id].append(aggregate)
    native_report = (
        json.loads(native_report_path.read_text(encoding="utf-8"))
        if native_report_path is not None and native_report_path.is_file()
        else None
    )
    if native_report is not None:
        # Older trainer reports only carried the ambiguous ``endgame`` bit.
        # The native per-group report is generated from the same source
        # snapshots, so use it to backfill the explicit labels when rebuilding
        # a historical ensemble without retraining.
        labels_by_group = {
            (
                str(row.get("source_state_hash") or ""),
                str(row.get("opponent_policy_id") or ""),
                _future_seed_key(row.get("future_seed")),
            ): row
            for row in native_report.get("details") or []
        }
        for detail in ensemble_details:
            label_row = labels_by_group.get(
                (
                    str(detail.get("source_state_hash") or ""),
                    str(detail.get("opponent_policy_id") or ""),
                    _future_seed_key(detail.get("future_seed")),
                )
            )
            if label_row is not None:
                detail["one_side_endgame"] = bool(label_row.get("one_side_endgame", label_row.get("endgame")))
                detail["mutual_endgame"] = bool(label_row.get("mutual_endgame", label_row.get("endgame")))
                detail["endgame"] = detail["mutual_endgame"]
    native_binding = _attach_native_baseline(ensemble_details, native_report)
    seed_variability = _hierarchical_bootstrap(
        per_seed,
        seed=seed,
        replicates=bootstrap_replicates,
    )
    fixed_bootstrap = _fixed_ensemble_bootstrap(
        ensemble_details,
        seed=seed,
        replicates=bootstrap_replicates,
    )
    fixed_orientation = fixed_bootstrap["orientation"]
    fixed_orientation["paired_deltas"] = {
        "vs_v3a": _orientation_pair_summary(
            _orientation_difference_rows(
                ensemble_details,
                left_key="regret",
                right_key="v3a_top1_regret",
            ),
            value_key="_orientation_metric",
            seed=seed + 20,
            replicates=bootstrap_replicates,
            estimand="fixed_ensemble_minus_v3a_p2_minus_p1_delta",
        ),
        "vs_native_max_damage": _orientation_pair_summary(
            _orientation_difference_rows(
                ensemble_details,
                left_key="regret",
                right_key="native_max_damage_regret",
            ),
            value_key="_orientation_metric",
            seed=seed + 21,
            replicates=bootstrap_replicates,
            estimand="fixed_ensemble_minus_native_max_damage_p2_minus_p1_delta",
        ),
    }
    fixed_orientation["difference_in_differences"] = {
        "vs_v3a": _orientation_did_summary(
            ensemble_details,
            left_key="regret",
            right_key="v3a_top1_regret",
            seed=seed + 22,
            replicates=bootstrap_replicates,
        ),
        "vs_native_max_damage": _orientation_did_summary(
            ensemble_details,
            left_key="regret",
            right_key="native_max_damage_regret",
            seed=seed + 23,
            replicates=bootstrap_replicates,
        ),
    }
    output = {
        "schema_version": 2,
        "reports": [str(path.resolve()) for path in report_paths],
        "seeds": [
            str(report.get("seed", report.get("checkpoint_seed", path.stem)))
            for path, report in zip(report_paths, reports)
        ],
        "candidate_surface": {
            "groups_in_all_reports": complete_group_count,
            "groups_scored": len(ensemble_details),
            "definition": "intersection of group keys and legal candidates present in every supplied model report",
        },
        "ensemble": {
            "weighting": "equal_weight_per_model_seed; no retrospective seed selection",
            "summary": _summary(ensemble_details),
            "details": ensemble_details,
        },
        "per_seed": {seed_id: _summary(values) for seed_id, values in per_seed.items()},
        "fixed_ensemble_bootstrap": fixed_bootstrap,
        "seed_variability": seed_variability,
        # Compatibility alias.  It is explicitly marked as seed variability
        # rather than a confidence interval for the fixed ensemble.
        "hierarchical_seed_family_bootstrap": seed_variability,
        "evaluation_scope": "collected legal candidate surface only",
        "promotion_note": "Use this ensemble report alongside hidden-opponent and orientation-paired gates; do not promote from a best-seed point estimate.",
        "native_baseline_binding": native_binding,
    }
    # Keep a short top-level handle for consumers that need the fixed
    # ensemble orientation gate without traversing the generic bootstrap
    # sections.  The nested value remains authoritative and identical.
    output["fixed_ensemble_orientation"] = output["fixed_ensemble_bootstrap"]["orientation"]
    # Hidden-opponent aggregation is independent of the optional native
    # MaxDamage report.  Older callers only requested this section when they
    # supplied native per-group details, which made a fixed ensemble report
    # unusable as an orientation-run stopping statistic.  Always emit it;
    # the native baseline fields remain unavailable when no native report was
    # provided, but V3a/policy-weighted hidden regret is still well-defined.
    output["hidden_opponent"] = _hidden_ensemble_report(
        ensemble_details,
        native_report=native_report,
        bootstrap_replicates=bootstrap_replicates,
        seed=seed,
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--native-report",
        type=Path,
        help="optional simulator-native MaxDamage report with per-group details for hidden-opponent pairing",
    )
    args = parser.parse_args()
    paths = [path.resolve() for path in args.reports]
    for path in paths:
        if not path.is_file():
            parser.error(f"report not found: {path}")
    native_path = args.native_report.resolve() if args.native_report else None
    if native_path is not None and not native_path.is_file():
        parser.error(f"native report not found: {native_path}")
    report = build_report(
        paths,
        bootstrap_replicates=args.bootstrap_replicates,
        seed=args.seed,
        native_report_path=native_path,
    )
    args.out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.out.resolve().write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
