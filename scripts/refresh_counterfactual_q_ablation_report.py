#!/usr/bin/env python3
"""Bind an immutable validation collection report to a completed Q ablation.

The ablation arms and ranking reports are already complete; this utility only
recomputes the descriptive collection gates from their saved metadata.  It is
useful when a freshly recollected artifact publishes ``recollection_report``
after the training driver was launched.  No model, head, or ranking result is
changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_counterfactual_q_representation_ablation import _collection_gate
from scripts.run_counterfactual_q_confirmation import _confirmation_gate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--validation-collection-report", type=Path, required=True)
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output path; defaults to replacing --report atomically",
    )
    parser.add_argument("--censor-threshold", type=float, default=0.05)
    parser.add_argument("--orientation-gap-threshold", type=float, default=0.10)
    args = parser.parse_args()
    report_path = args.report.resolve()
    collection_path = args.validation_collection_report.resolve()
    if not report_path.is_file() or not collection_path.is_file():
        raise SystemExit("--report and --validation-collection-report must exist")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    collection = _collection_gate(collection_path)
    if collection is None:
        raise SystemExit(f"could not parse collection report: {collection_path}")
    modes = list(report.get("modes") or [])
    arms = list(report.get("arms") or [])
    mode_reports: list[dict[str, Any]] = []
    for mode in modes:
        seed_reports = [arm for arm in arms if arm.get("mode") == mode]
        mode_reports.append(
            {
                "mode": mode,
                "seed_reports": seed_reports,
                "gate": _confirmation_gate(
                    seed_reports,
                    collection,
                    censor_threshold=args.censor_threshold,
                    orientation_gap_threshold=args.orientation_gap_threshold,
                ),
            }
        )
    report["validation_collection_report"] = str(collection_path)
    report["mode_reports"] = mode_reports
    report["report_refresh"] = {
        "kind": "collection_binding_only",
        "source_report": str(report_path),
        "validation_collection_report": str(collection_path),
        "models_retrained": False,
        "ranking_reports_recomputed": False,
        "censor_threshold": args.censor_threshold,
        "orientation_gap_threshold": args.orientation_gap_threshold,
    }
    output_path = (args.out or report_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + ".partial")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    temporary.replace(output_path)
    print(
        json.dumps(
            {
                "out": str(output_path),
                "validation_collection_report": str(collection_path),
                "validation_rows": collection.get("rows_written"),
                "validation_censored_rows": collection.get("censored_rows"),
                "validation_censor_rate": (
                    float(collection.get("censored_rows")) / float(collection.get("rows_written"))
                    if collection.get("rows_written")
                    else None
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
