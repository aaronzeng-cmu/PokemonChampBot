"""Summarize a matched long-budget frozen/partial dense-dynamics experiment."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any, Mapping


METRICS = (
    "immediate_ranking_regret",
    "family_macro_immediate_ranking_regret",
    "immediate_ranking_hit_rate",
    "next_hp_mse",
    "copy_hp_mse",
    "hp_residual_mse",
    "damage_mse",
    "zero_damage_mse",
    "faint_event_brier",
    "zero_change_faint_brier",
    "status_changed_brier",
    "zero_change_status_brier",
    "next_request_accuracy",
    "next_request_macro_f1",
    "affected_next_hp_mae",
    "affected_damage_mae",
)


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _eval_row(path: Path) -> dict[str, Any]:
    report = _load(path)
    metrics = report.get("metrics") or {}
    seed = report.get("checkpoint_seed") or report.get("seed")
    if seed is None:
        seed = path.stem.rsplit("_", 1)[-1]
    row: dict[str, Any] = {"path": str(path), "seed": str(seed)}
    for key in METRICS:
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            row[key] = float(value)
    hidden = metrics.get("hidden_opponent") or {}
    policy_weighted = (hidden.get("modes") or {}).get("policy_weighted") or {}
    for key in ("regret", "family_macro_regret"):
        value = policy_weighted.get(key)
        if isinstance(value, (int, float)):
            row[f"hidden_policy_weighted_{key}"] = float(value)
    return row


def _numeric_keys(rows: list[Mapping[str, Any]]) -> list[str]:
    return sorted(
        {
            key
            for row in rows
            for key, value in row.items()
            if key not in {"path", "seed"} and isinstance(value, (int, float))
        }
    )


def _describe(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {"seeds": [str(row["seed"]) for row in rows]}
    for key in _numeric_keys(rows):
        values = [float(row[key]) for row in rows if key in row]
        if not values:
            continue
        result[key] = {
            "mean": float(mean(values)),
            "sd": float(stdev(values)) if len(values) > 1 else 0.0,
            "values": values,
        }
    return result


def _paired_delta(
    frozen: list[Mapping[str, Any]], partial: list[Mapping[str, Any]]
) -> dict[str, Any]:
    left = {str(row["seed"]): row for row in frozen}
    right = {str(row["seed"]): row for row in partial}
    common = sorted(set(left) & set(right))
    deltas: dict[str, Any] = {"seeds": common}
    for key in _numeric_keys(frozen + partial):
        values = [
            float(right[seed][key]) - float(left[seed][key])
            for seed in common
            if key in left[seed] and key in right[seed]
        ]
        if values:
            deltas[key] = {
                "partial_minus_frozen_mean": float(mean(values)),
                "values": values,
            }
    return deltas


def _slice_summary(details: list[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for detail in details:
        labels = {
            "all": True,
            "ordinary_move": detail.get("request_type") == "move" and not detail.get("forced_switch"),
            "forced_switch": bool(detail.get("forced_switch")),
            "one_side_endgame": bool(detail.get("one_side_endgame")),
            "mutual_endgame": bool(detail.get("mutual_endgame")),
            "phase_early": detail.get("phase") == "early",
            "phase_middle": detail.get("phase") == "middle",
            "phase_late": detail.get("phase") == "late",
        }
        for label, enabled in labels.items():
            if enabled:
                groups[label].append(detail)
    result: dict[str, Any] = {}
    for label, rows in groups.items():
        by_family: dict[str, list[float]] = defaultdict(list)
        for row in rows:
            value = row.get("regret")
            family = row.get("family_id")
            if isinstance(value, (int, float)) and family is not None:
                by_family[str(family)].append(float(value))
        family_means = [mean(values) for values in by_family.values() if values]
        result[label] = {
            "groups": len(rows),
            "regret": float(mean([float(row["regret"]) for row in rows])) if rows else None,
            "family_macro_regret": float(mean(family_means)) if family_means else None,
            "families": len(family_means),
        }
    return result


def _ensemble_summary(path: Path) -> dict[str, Any]:
    report = _load(path)
    ensemble = report["ensemble"]["summary"]
    hidden = report["hidden_opponent"]["modes"]["policy_weighted"]
    hidden_orientation = hidden.get("orientation", {}).get("regret", {})
    return {
        "path": str(path),
        "ensemble": {
            key: ensemble.get(key)
            for key in (
                "groups",
                "regret",
                "family_macro_regret",
                "hit_rate",
                "by_orientation",
                "forced_switch_groups",
                "one_side_endgame_groups",
                "mutual_endgame_groups",
                "one_side_endgame_pair_both_sides",
                "mutual_endgame_pair_both_sides",
            )
        },
        "hidden_policy_weighted": {
            "groups": hidden.get("groups"),
            "regret": hidden.get("regret"),
            "family_macro_regret": hidden.get("family_macro_regret"),
            "by_orientation": hidden.get("by_orientation"),
            "orientation": {
                key: hidden_orientation.get(key)
                for key in (
                    "p1_value",
                    "p2_value",
                    "regret_delta_p2_minus_p1",
                    "regret_delta_ci95",
                )
            },
            "vs_v3a_family": (hidden.get("paired_regret_deltas") or {})
            .get("vs_v3a", {})
            .get("family"),
            "vs_native_max_damage_family": (hidden.get("paired_regret_deltas") or {})
            .get("vs_native_max_damage", {})
            .get("family"),
            "slices": _slice_summary(hidden.get("details") or []),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frozen-report", type=Path, action="append", required=True)
    parser.add_argument("--partial-report", type=Path, action="append", required=True)
    parser.add_argument("--frozen-ensemble", type=Path, required=True)
    parser.add_argument("--partial-ensemble", type=Path, required=True)
    parser.add_argument("--direct-report", type=Path, required=True)
    parser.add_argument("--drift-report", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    frozen_rows = [_eval_row(path) for path in args.frozen_report]
    partial_rows = [_eval_row(path) for path in args.partial_report]
    report = {
        "schema_version": 1,
        "experiment": "expanded_dense_v3a_long_budget_frozen_vs_final_block_partial",
        "budget": {"updates": 5500, "epochs": 24, "batch_size": 32},
        "frozen": _describe(frozen_rows),
        "partial": _describe(partial_rows),
        "paired_partial_minus_frozen": _paired_delta(frozen_rows, partial_rows),
        "ensemble_frozen": _ensemble_summary(args.frozen_ensemble),
        "ensemble_partial": _ensemble_summary(args.partial_ensemble),
        "direct_partial_minus_frozen": _load(args.direct_report),
        "encoder_drift": _load(args.drift_report),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
