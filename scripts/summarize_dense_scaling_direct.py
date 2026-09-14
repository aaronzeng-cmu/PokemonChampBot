"""Compare two fixed dense-dynamics ensemble reports on aligned groups.

The ensemble action is selected before bootstrap resampling, so this report
keeps the nonlinear fixed-ensemble decisions intact and resamples complete
family or battle clusters.  It is intended for post-hoc, compute-matched
scaling comparisons where both reports use the same candidate surface.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(report: Mapping[str, Any], *, hidden: bool) -> list[Mapping[str, Any]]:
    if hidden:
        return list(
            report["hidden_opponent"]["modes"]["policy_weighted"]["details"]
        )
    return list(report["ensemble"]["details"])


def _macro(values: Mapping[str, list[float]]) -> float | None:
    means = [float(np.mean(items)) for items in values.values() if items]
    return float(np.mean(means)) if means else None


def _group_values(rows: list[Mapping[str, Any]], values: list[float], key: str) -> dict[str, list[float]]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for row, value in zip(rows, values):
        cluster = row.get(key)
        if cluster is not None:
            grouped[str(cluster)].append(float(value))
    return grouped


def _bootstrap(
    rows: list[Mapping[str, Any]],
    values: list[float],
    *,
    key: str,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    clusters: dict[str, list[float]] = defaultdict(list)
    for row, value in zip(rows, values):
        cluster = row.get(key)
        if cluster is not None:
            clusters[str(cluster)].append(float(value))
    cluster_means = np.asarray(
        [float(np.mean(items)) for items in clusters.values() if items], dtype=float
    )
    if not len(cluster_means):
        return {"clusters": 0, "point": None, "ci95": [None, None]}
    rng = np.random.default_rng(seed)
    draws = rng.choice(cluster_means, size=(replicates, len(cluster_means)), replace=True)
    estimates = np.mean(draws, axis=1)
    return {
        "clusters": int(len(cluster_means)),
        "point": float(np.mean(cluster_means)),
        "ci95": [float(np.quantile(estimates, 0.025)), float(np.quantile(estimates, 0.975))],
    }


def _compare(
    original: Mapping[str, Any],
    expanded: Mapping[str, Any],
    *,
    hidden: bool,
    seed: int,
    replicates: int,
) -> dict[str, Any]:
    original_rows = _rows(original, hidden=hidden)
    expanded_rows = _rows(expanded, hidden=hidden)
    original_by_key = {str(row["group_key"]): row for row in original_rows}
    expanded_by_key = {str(row["group_key"]): row for row in expanded_rows}
    common = sorted(set(original_by_key) & set(expanded_by_key))
    if not common:
        raise ValueError("reports have no aligned group keys")

    left = [original_by_key[key] for key in common]
    right = [expanded_by_key[key] for key in common]
    field = "regret"
    deltas = [float(r[field]) - float(l[field]) for l, r in zip(left, right)]

    by_orientation: dict[str, dict[str, Any]] = {}
    for side in ("p1", "p2"):
        indices = [i for i, row in enumerate(left) if row.get("orientation") == side]
        side_rows = [left[i] for i in indices]
        side_values = [deltas[i] for i in indices]
        by_orientation[side] = {
            "groups": len(indices),
            "state_weighted_delta": float(np.mean(side_values)) if side_values else None,
            "family_bootstrap": _bootstrap(
                side_rows,
                side_values,
                key="family_id",
                seed=seed + (1 if side == "p1" else 2),
                replicates=replicates,
            ),
        }

    pair_values: dict[str, list[float]] = defaultdict(list)
    for row, value in zip(left, deltas):
        pair = row.get("orientation_pair_id")
        if pair:
            pair_values[str(pair)].append(value)

    return {
        "hidden_policy_weighted": hidden,
        "groups_original": len(original_rows),
        "groups_expanded": len(expanded_rows),
        "common_groups": len(common),
        "state_weighted_delta_expanded_minus_original": float(np.mean(deltas)),
        "family_macro_delta_expanded_minus_original": _macro(
            _group_values(left, deltas, "family_id")
        ),
        "battle_macro_delta_expanded_minus_original": _macro(
            _group_values(left, deltas, "battle_id")
        ),
        "family_bootstrap": _bootstrap(
            left, deltas, key="family_id", seed=seed, replicates=replicates
        ),
        "battle_bootstrap": _bootstrap(
            left, deltas, key="battle_id", seed=seed + 1, replicates=replicates
        ),
        "by_orientation": by_orientation,
        "orientation_pair_groups": len(pair_values),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--expanded", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    args = parser.parse_args()

    original = json.loads(args.original.read_text(encoding="utf-8"))
    expanded = json.loads(args.expanded.read_text(encoding="utf-8"))
    report = {
        "schema_version": 1,
        "estimand": (
            "expanded-minus-original regret on the aligned fixed-ensemble candidate "
            "surface; action selection is fixed before cluster bootstrap"
        ),
        "reports": {
            "original": str(args.original),
            "expanded": str(args.expanded),
            "original_sha256": _sha256(args.original),
            "expanded_sha256": _sha256(args.expanded),
        },
        "bootstrap": {
            "replicates": int(args.bootstrap_replicates),
            "seed": int(args.seed),
            "units": ["family_id", "battle_id"],
        },
        "overall": _compare(
            original,
            expanded,
            hidden=False,
            seed=args.seed,
            replicates=args.bootstrap_replicates,
        ),
        "hidden_policy_weighted": _compare(
            original,
            expanded,
            hidden=True,
            seed=args.seed + 100,
            replicates=args.bootstrap_replicates,
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
