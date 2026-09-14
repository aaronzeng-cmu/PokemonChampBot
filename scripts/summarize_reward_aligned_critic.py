#!/usr/bin/env python3
"""Summarize multi-seed reward-aligned critic diagnostics and promotion gates."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _resolve(value: Path | str) -> Path:
    path = Path(value)
    return path.resolve()


def _metric(report: dict[str, Any], group: str, name: str) -> float | None:
    value = (report.get(group) or {}).get("metrics", {}).get(name)
    return None if value is None else float(value)


def summarize(reports: list[tuple[str, dict[str, Any]]]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for label, report in reports:
        family_bootstrap = report.get("family_bootstrap") or {}
        family_ev = family_bootstrap.get("explained_variance") or {}
        family_corr = family_bootstrap.get("pearson_return_correlation") or {}
        rows.append(
            {
                "label": label,
                "checkpoint": report.get("checkpoint"),
                "packet_count": report.get("packet_count"),
                "censored_rows": (report.get("row_counts") or {}).get("censored_rows", 0),
                "error_rows": (report.get("row_counts") or {}).get("error_rows", 0),
                "battle_explained_variance": _metric(report, "battle_macro", "explained_variance"),
                "battle_correlation": _metric(
                    report, "battle_macro", "pearson_return_correlation"
                ),
                "family_explained_variance": _metric(
                    report, "family_macro", "explained_variance"
                ),
                "family_correlation": _metric(
                    report, "family_macro", "pearson_return_correlation"
                ),
                "family_ev_lower_95": family_ev.get("lower_95"),
                "family_ev_upper_95": family_ev.get("upper_95"),
                "family_corr_lower_95": family_corr.get("lower_95"),
                "family_corr_upper_95": family_corr.get("upper_95"),
                "actor_packet_parity": bool(
                    (report.get("actor_packet_parity") or {}).get("passed")
                ),
            }
        )
    critic_rows = [row for row in rows if row["label"] != "initializer"]
    positive_point = all(
        all(
            row.get(name) is not None and float(row[name]) > 0.0
            for name in (
                "battle_explained_variance",
                "battle_correlation",
                "family_explained_variance",
                "family_correlation",
            )
        )
        for row in critic_rows
    )
    positive_family_ci = all(
        row.get("family_ev_lower_95") is not None
        and float(row["family_ev_lower_95"]) > 0.0
        and row.get("family_corr_lower_95") is not None
        and float(row["family_corr_lower_95"]) > 0.0
        for row in critic_rows
    )
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "label_definition": "exact transition reward and recorded discount backed up to return_to_go; censored rows excluded",
        "reports": rows,
        "gates": {
            "all_critic_seeds_present": bool(critic_rows),
            "all_actor_packet_parity": all(row["actor_packet_parity"] for row in rows),
            "no_censored_or_error_rows": all(
                row["censored_rows"] == 0 and row["error_rows"] == 0 for row in rows
            ),
            "positive_battle_and_family_point_metrics": positive_point,
            "positive_family_bootstrap_lower_bounds": positive_family_ci,
            "critic_gate_passed": bool(
                critic_rows
                and all(row["actor_packet_parity"] for row in critic_rows)
                and all(
                    row["censored_rows"] == 0 and row["error_rows"] == 0
                    for row in critic_rows
                )
                and positive_point
                and positive_family_ci
            ),
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--initializer",
        type=Path,
        required=True,
        help="Reward-aligned report for the zero-update initializer",
    )
    parser.add_argument(
        "--critic",
        type=Path,
        nargs="+",
        required=True,
        help="One or more reward-aligned critic reports",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = [("initializer", _resolve(args.initializer))] + [
        (f"critic_{index + 1}", _resolve(path))
        for index, path in enumerate(args.critic)
    ]
    for _, path in paths:
        if not path.is_file():
            parser.error(f"report not found: {path}")
    reports = [(label, json.loads(path.read_text(encoding="utf-8"))) for label, path in paths]
    result = summarize(reports)
    output = _resolve(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(output), "gates": result["gates"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
