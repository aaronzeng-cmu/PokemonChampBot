#!/usr/bin/env python3
"""Audit the reliability of terminal-return labels before another Q run.

The audit is deliberately model-free.  It uses the self-contained fork rows
to compare action rankings across two deterministic future-seed halves and to
compare the two continuation-policy strata (recovered V3a and MaxDamage).
Only terminal, uncensored rows with a numeric ``return_value`` are used for a
ranking; censored rows and duplicate seeds remain visible in the report.

This is a measurement artifact.  It does not train Q, connect a head to
reranking, or alter PPO/live behavior.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.data.action_space_spec import target_offset_label  # noqa: E402
from src.doubles.battle.move_order import decode_move_action_index  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    ForkSample,
    SimulatorPin,
    assert_artifact_simulator_pin,
    load_jsonl,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_key(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _action_pair(sample: ForkSample) -> tuple[int, int] | None:
    candidate = sample.candidate
    if candidate is None:
        return None
    return int(candidate.slot0), int(candidate.slot1)


def _seed_key(value: Any) -> str:
    """Use a stable representation for a future PRNG seed."""

    return _json_key(value)


def _target_component(action: int) -> str:
    if int(action) < 7:
        return "switch_or_pass"
    _slot, offset, _mega, _tera = decode_move_action_index(int(action))
    return target_offset_label(int(offset))


def _target_pattern(pair: tuple[int, int]) -> str:
    return f"slot0={_target_component(pair[0])};slot1={_target_component(pair[1])}"


def _rankdata(values: Iterable[float]) -> np.ndarray:
    """Average ranks with ties, without adding a scipy dependency."""

    array = np.asarray(list(values), dtype=np.float64)
    result = np.empty(len(array), dtype=np.float64)
    order = np.argsort(array, kind="mergesort")
    sorted_values = array[order]
    start = 0
    while start < len(sorted_values):
        end = start + 1
        while end < len(sorted_values) and sorted_values[end] == sorted_values[start]:
            end += 1
        result[order[start:end]] = (start + 1 + end) / 2.0
        start = end
    return result


def _spearman(left: Iterable[float], right: Iterable[float]) -> float | None:
    x = np.asarray(list(left), dtype=np.float64)
    y = np.asarray(list(right), dtype=np.float64)
    if len(x) < 2 or len(x) != len(y):
        return None
    xr = _rankdata(x)
    yr = _rankdata(y)
    x_centered = xr - xr.mean()
    y_centered = yr - yr.mean()
    denominator = float(np.linalg.norm(x_centered) * np.linalg.norm(y_centered))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(x_centered, y_centered) / denominator)


def _mean(values: Iterable[float]) -> float | None:
    values = list(values)
    return float(np.mean(values)) if values else None


def _std(values: Iterable[float]) -> float | None:
    values = list(values)
    if not values:
        return None
    if len(values) < 2:
        return 0.0
    return float(np.std(values, ddof=1))


def _best_set(means: Mapping[tuple[int, int], float]) -> set[tuple[int, int]]:
    if not means:
        return set()
    best = max(means.values())
    return {action for action, value in means.items() if math.isclose(value, best, abs_tol=1e-12)}


def _selected(best: set[tuple[int, int]]) -> tuple[int, int] | None:
    return min(best) if best else None


def _source_meta(sample: ForkSample) -> dict[str, Any]:
    source = sample.source
    provenance = dict(source.team_provenance or {}) if source is not None else {}
    learner = provenance.get("learner") if isinstance(provenance.get("learner"), Mapping) else {}
    return {
        "source_state_hash": sample.source_state_hash,
        "battle_id": source.battle_id if source is not None else None,
        "source_state_id": source.source_state_id if source is not None else sample.source_state_id,
        "orientation": source.agent_side if source is not None else None,
        "request_type": source.request_type if source is not None else None,
        "force_switch": list(source.force_switch or []) if source is not None else [],
        "coverage_strata": list(
            provenance.get("coverage_strata")
            or getattr(source, "coverage_strata", ())
            or []
        ),
        "agent_family_id": provenance.get("agent_family_id") or learner.get("family_id"),
        "opponent_family_id": provenance.get("opponent_family_id"),
    }


def _group_key(sample: ForkSample) -> tuple[str, str]:
    return sample.source_state_hash, str(sample.opponent_policy_id)


def _valid_terminal(sample: ForkSample) -> bool:
    return bool(sample.terminal) and not bool(sample.censored) and sample.return_value is not None


def _action_uncertainty(values: list[float]) -> dict[str, Any]:
    deviation = _std(values)
    count = len(values)
    standard_error = float(deviation / math.sqrt(count)) if deviation is not None and count else None
    return {
        "seed_count": count,
        "mean": _mean(values),
        "std": deviation,
        "standard_error": standard_error,
        "ci95": (
            [float(np.mean(values) - 1.96 * standard_error), float(np.mean(values) + 1.96 * standard_error)]
            if standard_error is not None
            else None
        ),
    }


def _build_group_report(
    *,
    key: tuple[str, str],
    action_seeds: Mapping[tuple[int, int], Mapping[str, list[float]]],
    row_counts: Mapping[tuple[int, int], int],
    censored_counts: Mapping[tuple[int, int], int],
    meta: Mapping[str, Any],
    min_seeds_per_half: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    actions = sorted(action_seeds)
    means_by_action: dict[tuple[int, int], dict[str, float]] = {}
    duplicate_seed_rows = 0
    for action in actions:
        means_by_action[action] = {}
        for seed, values in action_seeds[action].items():
            duplicate_seed_rows += max(0, len(values) - 1)
            if values:
                means_by_action[action][seed] = float(np.mean(values))
    common_seeds: set[str] = set()
    if means_by_action:
        common_seeds = set.intersection(*(set(values) for values in means_by_action.values()))
    usable = sorted(common_seeds)
    if len(usable) % 2:
        usable = usable[:-1]
    required = 2 * int(min_seeds_per_half)
    row_count = sum(int(value) for value in row_counts.values())
    censored = sum(int(value) for value in censored_counts.values())
    record: dict[str, Any] = {
        **dict(meta),
        "opponent_policy_id": key[1],
        "actions": len(actions),
        "row_count": row_count,
        "observed_terminal_rows": sum(len(values) for values in means_by_action.values()),
        "censored_rows": censored,
        "unusable_rows": max(0, row_count - censored - sum(len(values) for values in means_by_action.values())),
        "duplicate_seed_rows": duplicate_seed_rows,
        "seed_count_per_action": {f"{action[0]},{action[1]}": len(values) for action, values in means_by_action.items()},
        "common_seed_count": len(usable),
        "rankable": False,
        "rankability_reason": None,
        "informative": False,
    }
    action_diagnostics: list[dict[str, Any]] = []
    if len(actions) < 2:
        record["rankability_reason"] = "fewer_than_two_actions"
        return record, action_diagnostics
    if len(usable) < required:
        record["rankability_reason"] = f"fewer_than_{required}_common_future_seeds"
        return record, action_diagnostics

    half_size = len(usable) // 2
    half_a = usable[:half_size]
    half_b = usable[half_size:]
    half_means = {
        "a": {action: float(np.mean([means_by_action[action][seed] for seed in half_a])) for action in actions},
        "b": {action: float(np.mean([means_by_action[action][seed] for seed in half_b])) for action in actions},
    }
    full_means = {
        action: float(np.mean([means_by_action[action][seed] for seed in usable]))
        for action in actions
    }
    best_a = _best_set(half_means["a"])
    best_b = _best_set(half_means["b"])
    selected_a = _selected(best_a)
    selected_b = _selected(best_b)
    full_order = sorted(actions, key=lambda action: (-full_means[action], action))
    top = full_order[0]
    second = full_order[1]
    top_values = [means_by_action[top][seed] for seed in usable]
    second_values = [means_by_action[second][seed] for seed in usable]
    top_stats = _action_uncertainty(top_values)
    second_stats = _action_uncertainty(second_values)
    gap = float(full_means[top] - full_means[second])
    # Common-random-number seeds make the action values paired observations.
    # Estimate the Monte Carlo uncertainty from per-seed top-minus-runner-up
    # differences rather than treating the two action means as independent.
    paired_gap_values = [
        float(means_by_action[top][seed] - means_by_action[second][seed])
        for seed in usable
    ]
    paired_gap_stats = _action_uncertainty(paired_gap_values)
    uncertainty = float(1.96 * float(paired_gap_stats["standard_error"] or 0.0))
    gap_z = None if uncertainty == 0.0 and gap == 0.0 else (float("inf") if uncertainty == 0.0 else gap / uncertainty)
    finite_gap_z = None if gap_z is None or not math.isfinite(gap_z) else float(gap_z)
    record.update(
        {
            "seed_split": {"half_a": half_a, "half_b": half_b},
            "half_a_best_actions": [list(action) for action in sorted(best_a)],
            "half_b_best_actions": [list(action) for action in sorted(best_b)],
            "half_a_selected_action": list(selected_a) if selected_a is not None else None,
            "half_b_selected_action": list(selected_b) if selected_b is not None else None,
            "best_action_agreement": bool(best_a & best_b),
            "selected_action_agreement": selected_a == selected_b,
            "cross_half_regret_a_to_b": (
                float(max(half_means["b"].values()) - half_means["b"][selected_a])
                if selected_a is not None
                else None
            ),
            "cross_half_regret_b_to_a": (
                float(max(half_means["a"].values()) - half_means["a"][selected_b])
                if selected_b is not None
                else None
            ),
            "half_rank_spearman": _spearman(
                [half_means["a"][action] for action in actions],
                [half_means["b"][action] for action in actions],
            ),
            "full_best_action": list(top),
            "full_best_target_pattern": _target_pattern(top),
            "full_best_mean": full_means[top],
            "full_runner_up_action": list(second),
            "full_runner_up_target_pattern": _target_pattern(second),
            "full_runner_up_mean": full_means[second],
            "full_top_gap": gap,
            "full_top_gap_uncertainty95": uncertainty,
            "full_top_gap_standard_error": paired_gap_stats["standard_error"],
            "full_top_gap_ci95": paired_gap_stats["ci95"],
            "full_top_gap_z": finite_gap_z,
            "full_top_gap_exceeds_95": bool(gap > uncertainty),
            "informative": bool(max(full_means.values()) - min(full_means.values()) > 1e-12),
        }
    )
    record["rankable"] = True
    record["rankability_reason"] = None
    for rank, action in enumerate(full_order, 1):
        values = [means_by_action[action][seed] for seed in usable]
        stats = _action_uncertainty(values)
        action_gap_values = [
            float(means_by_action[top][seed] - means_by_action[action][seed])
            for seed in usable
        ]
        action_gap_stats = _action_uncertainty(action_gap_values)
        action_diagnostics.append(
            {
                **dict(meta),
                "opponent_policy_id": key[1],
                "action": list(action),
                "target_pattern": _target_pattern(action),
                "rank": rank,
                "full_mean": full_means[action],
                "gap_to_full_best": float(full_means[top] - full_means[action]),
                "top_action": action == top,
                "seed_count": len(values),
                "censored_rows": int(censored_counts.get(action, 0)),
                "duplicate_seed_rows": sum(max(0, len(values_for_seed) - 1) for values_for_seed in action_seeds[action].values()),
                "mean_std": stats["std"],
                "mean_standard_error": stats["standard_error"],
                "mean_ci95": stats["ci95"],
                "gap_standard_error": action_gap_stats["standard_error"],
                "gap_uncertainty95": float(1.96 * float(action_gap_stats["standard_error"] or 0.0)),
                "gap_ci95": action_gap_stats["ci95"],
            }
        )
    return record, action_diagnostics


def _aggregate_groups(records: list[Mapping[str, Any]], key_fn: Callable[[Mapping[str, Any]], str]) -> dict[str, Any]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for record in records:
        buckets[str(key_fn(record))].append(record)

    def average(values: Iterable[Any]) -> float | None:
        numeric = [float(value) for value in values if value is not None]
        return float(np.mean(numeric)) if numeric else None

    output: dict[str, Any] = {}
    for key, values in sorted(buckets.items()):
        rankable = [value for value in values if value.get("rankable")]
        informative = [value for value in rankable if value.get("informative")]
        regrets = [
            float(value[direction])
            for value in rankable
            for direction in ("cross_half_regret_a_to_b", "cross_half_regret_b_to_a")
            if value.get(direction) is not None
        ]
        output[key] = {
            "groups": len(values),
            "rankable_groups": len(rankable),
            "informative_groups": len(informative),
            "best_action_agreement_rate": average(value.get("best_action_agreement") for value in informative),
            "selected_action_agreement_rate": average(value.get("selected_action_agreement") for value in informative),
            "mean_cross_half_regret": average(regrets),
            "mean_half_rank_spearman": average(value.get("half_rank_spearman") for value in informative),
            "mean_full_top_gap": average(value.get("full_top_gap") for value in informative),
            "mean_full_top_gap_z": average(value.get("full_top_gap_z") for value in informative),
            "top_gap_exceeds_95_rate": average(value.get("full_top_gap_exceeds_95") for value in informative),
            "rows": sum(int(value.get("row_count") or 0) for value in values),
            "censored_rows": sum(int(value.get("censored_rows") or 0) for value in values),
        }
    return output


def _aggregate_actions(action_rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in action_rows:
        buckets[str(row.get("target_pattern"))].append(row)
    output: dict[str, Any] = {}
    for pattern, values in sorted(buckets.items()):
        output[pattern] = {
            "actions": len(values),
            "top_action_rate": float(np.mean([bool(value.get("top_action")) for value in values])) if values else None,
            "mean_full_return": _mean(value.get("full_mean") for value in values),
            "mean_gap_to_full_best": _mean(value.get("gap_to_full_best") for value in values),
            "mean_standard_error": _mean(value.get("mean_standard_error") for value in values),
            "mean_gap_standard_error": _mean(value.get("gap_standard_error") for value in values),
            "mean_gap_uncertainty95": _mean(value.get("gap_uncertainty95") for value in values),
            "mean_censored_rows": _mean(value.get("censored_rows") for value in values),
            "orientations": dict(Counter(str(value.get("orientation")) for value in values)),
            "opponent_policies": dict(Counter(str(value.get("opponent_policy_id")) for value in values)),
        }
    return output


def _aggregate_policy_comparisons(
    records: list[Mapping[str, Any]],
    key_fn: Callable[[Mapping[str, Any]], Any] | None = None,
) -> dict[str, Any]:
    """Aggregate V3a-versus-MaxDamage label agreement by a source field."""

    buckets: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    key_fn = key_fn or (lambda record: record.get("orientation") or "unknown")
    for record in records:
        buckets[str(key_fn(record))].append(record)

    def average(values: Iterable[Any]) -> float | None:
        numeric = [float(value) for value in values if value is not None]
        return float(np.mean(numeric)) if numeric else None

    output: dict[str, Any] = {}
    for key, values in sorted(buckets.items()):
        output[key] = {
            "source_groups": len(values),
            "best_action_agreement_rate": average(value.get("best_action_agreement") for value in values),
            "selected_action_agreement_rate": average(value.get("selected_action_agreement") for value in values),
            "mean_spearman": average(value.get("within_source_spearman") for value in values),
            "mean_absolute_action_value_delta": average(
                value.get("mean_absolute_action_value_delta") for value in values
            ),
        }
    return output


def _policy_pair_reports(
    action_seeds: Mapping[tuple[str, str], Mapping[tuple[int, int], Mapping[str, list[float]]]],
    metadata: Mapping[tuple[str, str], Mapping[str, Any]],
) -> list[dict[str, Any]]:
    by_source: dict[str, dict[str, tuple[str, str]]] = defaultdict(dict)
    for key in action_seeds:
        by_source[key[0]][key[1]] = key
    reports: list[dict[str, Any]] = []
    for source_hash, policy_keys in sorted(by_source.items()):
        v3a = next((key for policy, key in policy_keys.items() if "v3a" in policy.casefold()), None)
        max_damage = next((key for policy, key in policy_keys.items() if "max-damage" in policy.casefold()), None)
        if v3a is None or max_damage is None:
            continue
        v3a_actions = action_seeds[v3a]
        max_actions = action_seeds[max_damage]
        common_actions = sorted(set(v3a_actions) & set(max_actions))
        action_means: dict[str, dict[tuple[int, int], float]] = {"v3a": {}, "max_damage": {}}
        common_seed_counts: dict[str, int] = {}
        for action in common_actions:
            v3a_values = {
                seed: float(np.mean(values))
                for seed, values in v3a_actions[action].items()
                if values
            }
            max_values = {
                seed: float(np.mean(values))
                for seed, values in max_actions[action].items()
                if values
            }
            common_seeds = sorted(set(v3a_values) & set(max_values))
            if not common_seeds:
                continue
            common_seed_counts[f"{action[0]},{action[1]}"] = len(common_seeds)
            action_means["v3a"][action] = float(np.mean([v3a_values[seed] for seed in common_seeds]))
            action_means["max_damage"][action] = float(np.mean([max_values[seed] for seed in common_seeds]))
        common_actions = sorted(set(action_means["v3a"]) & set(action_means["max_damage"]))
        if len(common_actions) < 2:
            continue
        v3a_best = _best_set({action: action_means["v3a"][action] for action in common_actions})
        max_best = _best_set({action: action_means["max_damage"][action] for action in common_actions})
        v3a_selected = _selected(v3a_best)
        max_selected = _selected(max_best)
        reports.append(
            {
                **dict(metadata[v3a]),
                "v3a_policy_id": v3a[1],
                "max_damage_policy_id": max_damage[1],
                "common_actions": len(common_actions),
                "common_seed_counts": common_seed_counts,
                "v3a_best_actions": [list(action) for action in sorted(v3a_best)],
                "max_damage_best_actions": [list(action) for action in sorted(max_best)],
                "best_action_agreement": bool(v3a_best & max_best),
                "selected_action_agreement": v3a_selected == max_selected,
                "v3a_best_target_pattern": _target_pattern(v3a_selected) if v3a_selected else None,
                "max_damage_best_target_pattern": _target_pattern(max_selected) if max_selected else None,
                "within_source_spearman": _spearman(
                    [action_means["v3a"][action] for action in common_actions],
                    [action_means["max_damage"][action] for action in common_actions],
                ),
                "mean_absolute_action_value_delta": _mean(
                    abs(action_means["v3a"][action] - action_means["max_damage"][action])
                    for action in common_actions
                ),
            }
        )
    return reports


def analyze_rows(samples: list[ForkSample], *, min_seeds_per_half: int = 2) -> dict[str, Any]:
    """Return reliability summaries for an already-loaded fork artifact."""

    # group -> action -> seed -> list of duplicate row labels
    action_seeds: dict[tuple[str, str], dict[tuple[int, int], dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    row_counts: dict[tuple[str, str], Counter[tuple[int, int]]] = defaultdict(Counter)
    censored_counts: dict[tuple[str, str], Counter[tuple[int, int]]] = defaultdict(Counter)
    metadata: dict[tuple[str, str], dict[str, Any]] = {}
    counts = Counter()
    for sample in samples:
        pair = _action_pair(sample)
        if sample.source is None or pair is None:
            counts["skipped_missing_source_or_candidate"] += 1
            continue
        key = _group_key(sample)
        metadata.setdefault(key, _source_meta(sample))
        row_counts[key][pair] += 1
        counts["rows_with_source_and_candidate"] += 1
        if _valid_terminal(sample):
            action_seeds[key][pair][_seed_key(sample.prng_seed)].append(float(sample.return_value))
            counts["terminal_numeric_rows"] += 1
        else:
            if sample.censored:
                censored_counts[key][pair] += 1
                counts["censored_rows"] += 1
            else:
                counts["nonterminal_or_missing_return_rows"] += 1

    group_reports: list[dict[str, Any]] = []
    action_reports: list[dict[str, Any]] = []
    for key in sorted(metadata):
        group, actions = _build_group_report(
            key=key,
            action_seeds=action_seeds.get(key, {}),
            row_counts=row_counts.get(key, {}),
            censored_counts=censored_counts.get(key, {}),
            meta=metadata[key],
            min_seeds_per_half=min_seeds_per_half,
        )
        group_reports.append(group)
        action_reports.extend(actions)

    rankable = [record for record in group_reports if record.get("rankable")]
    informative = [record for record in rankable if record.get("informative")]
    regrets = [
        float(record[direction])
        for record in informative
        for direction in ("cross_half_regret_a_to_b", "cross_half_regret_b_to_a")
        if record.get(direction) is not None
    ]
    policy_reports = _policy_pair_reports(action_seeds, metadata)
    policy_informative = [record for record in policy_reports if record.get("within_source_spearman") is not None]
    summary = {
        "source_policy_groups": len(group_reports),
        "rankable_groups": len(rankable),
        "informative_groups": len(informative),
        "rankable_fraction": len(rankable) / len(group_reports) if group_reports else None,
        "informative_fraction": len(informative) / len(group_reports) if group_reports else None,
        "best_action_agreement_rate": _mean(record.get("best_action_agreement") for record in informative),
        "selected_action_agreement_rate": _mean(record.get("selected_action_agreement") for record in informative),
        "mean_cross_half_regret": _mean(regrets),
        "mean_half_rank_spearman": _mean(record.get("half_rank_spearman") for record in informative),
        "top_gap_exceeds_95_rate": _mean(record.get("full_top_gap_exceeds_95") for record in informative),
        "v3a_max_damage_source_groups": len(policy_reports),
        "v3a_max_damage_best_action_agreement_rate": _mean(record.get("best_action_agreement") for record in policy_reports),
        "v3a_max_damage_selected_action_agreement_rate": _mean(record.get("selected_action_agreement") for record in policy_reports),
        "v3a_max_damage_mean_spearman": _mean(record.get("within_source_spearman") for record in policy_informative),
        "v3a_max_damage_mean_abs_value_delta": _mean(record.get("mean_absolute_action_value_delta") for record in policy_reports),
        "counts": dict(counts),
    }
    return {
        "summary": summary,
        "groups": group_reports,
        "action_diagnostics": action_reports,
        "continuation_policy_comparisons": policy_reports,
        "by_orientation": _aggregate_groups(group_reports, lambda record: record.get("orientation") or "unknown"),
        "by_opponent_policy": _aggregate_groups(group_reports, lambda record: record.get("opponent_policy_id") or "unknown"),
        "by_request_type": _aggregate_groups(group_reports, lambda record: record.get("request_type") or "unknown"),
        "by_target_pattern": _aggregate_actions(action_reports),
        "policy_comparison_by_orientation": _aggregate_policy_comparisons(policy_reports),
        "policy_comparison_by_target_pattern": _aggregate_policy_comparisons(
            policy_reports,
            lambda record: record.get("v3a_best_target_pattern") or "unknown",
        ),
        "stability_assessment": {
            "interpretation": "descriptive; no promotion gate",
            "recommended_scaling_screen": bool(
                len(informative) >= 20
                and (summary["best_action_agreement_rate"] or 0.0) >= 0.70
                and (summary["mean_cross_half_regret"] or float("inf")) <= 0.10
                and (
                    summary["v3a_max_damage_best_action_agreement_rate"] is None
                    or summary["v3a_max_damage_best_action_agreement_rate"] >= 0.50
                )
            ),
            "criteria": {
                "informative_groups_at_least_20": len(informative) >= 20,
                "best_action_agreement_at_least_70pct": (summary["best_action_agreement_rate"] or 0.0) >= 0.70,
                "mean_cross_half_regret_at_most_0_10": (summary["mean_cross_half_regret"] or float("inf")) <= 0.10,
                "v3a_max_damage_best_action_agreement_at_least_50pct_or_unavailable": (
                    summary["v3a_max_damage_best_action_agreement_rate"] is None
                    or summary["v3a_max_damage_best_action_agreement_rate"] >= 0.50
                ),
            },
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--simulator-pin", type=Path, default=None)
    parser.add_argument("--min-seeds-per-half", type=int, default=2)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.min_seeds_per_half <= 0:
        raise SystemExit("--min-seeds-per-half must be positive")
    args.forks = args.forks.resolve()
    if not args.forks.is_file():
        raise SystemExit(f"fork artifact not found: {args.forks}")
    samples = load_jsonl(args.forks)
    pin_payload: dict[str, Any] | None = None
    if args.simulator_pin is not None:
        args.simulator_pin = args.simulator_pin.resolve()
        if not args.simulator_pin.is_file():
            raise SystemExit(f"simulator pin not found: {args.simulator_pin}")
        pin = SimulatorPin.from_file(args.simulator_pin)
        assert_artifact_simulator_pin(samples, pin)
        pin_payload = {
            "path": str(args.simulator_pin),
            "commit": pin.commit,
            "package_version": pin.package_version,
            "format_id": pin.format_id,
            "dist_sha256": pin.dist_sha256,
        }
    analysis = analyze_rows(samples, min_seeds_per_half=args.min_seeds_per_half)
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "forks": str(args.forks),
        "forks_sha256": _sha256(args.forks),
        "simulator_pin": pin_payload,
        "seed_split": {
            "min_seeds_per_half": args.min_seeds_per_half,
            "method": "sort unique terminal future PRNG seed keys, use equal first/second halves",
            "ranking_label": "terminal return_value only; censored/nonterminal rows excluded",
            "gap_uncertainty": "paired per-seed top-minus-runner-up/action differences; 1.96 standard errors",
        },
        **analysis,
        "promotion": "diagnostic_only_disconnected_from_q_reranking_ppo_and_live_play",
    }
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "source_policy_groups": report["summary"]["source_policy_groups"],
                "rankable_groups": report["summary"]["rankable_groups"],
                "informative_groups": report["summary"]["informative_groups"],
                "best_action_agreement_rate": report["summary"]["best_action_agreement_rate"],
                "mean_cross_half_regret": report["summary"]["mean_cross_half_regret"],
                "v3a_max_damage_best_action_agreement_rate": report["summary"]["v3a_max_damage_best_action_agreement_rate"],
                "recommended_scaling_screen": report["stability_assessment"]["recommended_scaling_screen"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
