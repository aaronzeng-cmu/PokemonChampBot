#!/usr/bin/env python3
"""Recompute paired diagnostics for an existing marginal battle canary.

No simulator is started and no rows are changed.  This is useful when report
aggregation logic is tightened after an expensive battle run.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_marginal_simulator_canary import (
    _override_event_rows,
    _paired_arm_comparison,
    _paired_schedule_comparison,
    _summarize_arm,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report_path = args.report.resolve()
    out_path = (args.out or report_path).resolve()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    rows = list(payload.get("rows") or [])
    baseline = [row for row in rows if row.get("arm") == "v3a"]
    candidate = [row for row in rows if row.get("arm") == "v3a_marginal"]
    aa = [row for row in rows if row.get("arm") == "v3a_aa"]
    if not baseline or not candidate:
        raise SystemExit("report must contain both v3a and v3a_marginal rows")
    payload["arms_summary"] = {
        "v3a": _summarize_arm("v3a", baseline),
        "v3a_marginal": _summarize_arm("v3a_marginal", candidate),
        **({"v3a_aa": _summarize_arm("v3a_aa", aa)} if aa else {}),
    }
    paired = _paired_schedule_comparison(baseline, candidate)
    selector_metrics = payload["arms_summary"]["v3a_marginal"]["selector"] or {}
    substantive_bootstrap = paired.get("substantive_opponents", {}).get(
        "family_bootstrap", {}
    )
    reliability = payload["arms_summary"]["v3a_marginal"]["reliability"]
    payload["paired_schedule_comparison"] = paired
    if aa:
        payload["aa_comparison"] = _paired_arm_comparison(
            baseline, aa, left_label="v3a", right_label="v3a_aa"
        )
    payload["promotion_gates"] = {
        "substantive_family_bootstrap_lower_above_zero": bool(
            substantive_bootstrap.get("ci95", {}).get("lower") is not None
            and substantive_bootstrap["ci95"]["lower"] > 0
        ),
        "override_rate_at_most_10_percent": bool(
            selector_metrics.get("ordinary_override_rate") is not None
            and selector_metrics["ordinary_override_rate"] <= 0.10
        ),
        "reliability_clean": all(
            int(reliability.get(key, 0)) == 0
            for key in (
                "timeouts",
                "same_turn_limit_hits",
                "turn_limit_hits",
                "battle_creation_failures",
            )
        ),
        "status": "diagnostic_only; no automatic promotion",
        "score_direction": "positive candidate-minus-V3a score is an improvement",
    }
    override_events = _override_event_rows(candidate)
    event_path = out_path.parent / "override_events.jsonl"
    with event_path.open("w", encoding="utf-8") as handle:
        for event in override_events:
            handle.write(json.dumps(event, default=str) + "\n")
    payload["override_event_artifact"] = {
        "path": str(event_path),
        "rows": len(override_events),
        "common_seed_fork_ready": False,
        "status": (
            "queued_for_snapshot_backed_forks" if override_events else "no_actual_overrides"
        ),
        "note": (
            "The websocket canary exposes model packets but not a raw Showdown "
            "Battle.toJSON snapshot; these rows are a provenance queue, not "
            "completed common-seed forks."
        ),
        "fork_collector": (
            "scripts/collect_marginal_override_forks.py"
            if override_events
            else None
        ),
        "raw_snapshot_format": (
            "showdown_Battle.toJSON_v1" if override_events else None
        ),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(out_path),
                "baseline_rows": len(baseline),
                "candidate_rows": len(candidate),
                "substantive_family_bootstrap": paired["substantive_opponents"][
                    "family_bootstrap"
                ],
                "override_rate": selector_metrics.get("ordinary_override_rate"),
                "promotion_gates": payload["promotion_gates"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
