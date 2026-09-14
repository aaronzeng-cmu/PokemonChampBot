"""Audit an operator-started three-battle V2 live-search validation session."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.regulation import REGULATION

try:
    from scripts.summarize_live_search_canary import (
        EXPECTED_CHECKPOINT_SHA256,
        EXPECTED_DEX_FORMAT,
        EXPECTED_ESTIMATOR,
        EXPECTED_LIMITS,
        _jsonl,
    )
    from scripts.summarize_live_search_shadow import _latest_session, summarize
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    from summarize_live_search_canary import (  # type: ignore[no-redef]
        EXPECTED_CHECKPOINT_SHA256,
        EXPECTED_DEX_FORMAT,
        EXPECTED_ESTIMATOR,
        EXPECTED_LIMITS,
        _jsonl,
    )
    from summarize_live_search_shadow import _latest_session, summarize  # type: ignore[no-redef]

EXPECTED_MODE = "live_lookahead_validation_v1"
EXPECTED_BATTLES = 3
_EXPECTED_BUDGET_FALLBACKS = {
    "canary_fallback:override_budget_exhausted",
    "canary_fallback:decision_budget_exhausted",
}


def _as_session_dir(path: Path) -> Path:
    if path.is_file():
        path = path.parent
    if path.name.startswith("battle_"):
        return path.parent.parent
    return path


def _audit_battle(log_path: Path) -> dict[str, Any]:
    rows = _jsonl(log_path)
    decisions = [row for row in rows if row.get("kind") == "decision"]
    battle_ends = [row for row in rows if row.get("kind") == "battle_end"]
    recoveries = [row for row in rows if row.get("kind") == "recovery"]
    notices = [row for row in rows if row.get("kind") == "control_notice"]
    decision_traces = [
        (row, row.get("live_lookahead_canary"))
        for row in decisions
        if isinstance(row.get("live_lookahead_canary"), dict)
    ]
    traces = [trace for _, trace in decision_traces]
    changes = sum(bool(trace.get("changed")) for trace in traces)
    hard_fallbacks = [
        str(trace.get("reason"))
        for trace in traces
        if str(trace.get("reason", "")).startswith("canary_fallback:")
        and str(trace.get("reason")) not in _EXPECTED_BUDGET_FALLBACKS
    ]
    contexts = _jsonl(log_path.parent / "model_context.jsonl")
    hashes = {
        str((row.get("report") or {}).get("policy_contract", {}).get("checkpoint_sha256"))
        for row in contexts
    }
    brought = [
        tuple((row.get("report") or {}).get("brought") or []) for row in contexts
    ]
    brought_sets = {frozenset(row) for row in brought if row}
    selected_matches = all(
        [int(row.get("ca0", -1)), int(row.get("ca1", -1))]
        == list((row.get("live_lookahead_canary") or {}).get("selected") or [])
        for row in decisions
    )
    timeout_notices = [
        row for row in notices if "timeout" in str(row.get("notice") or "")
    ]
    fallback_notices = [
        row for row in notices if row.get("notice") == "live_lookahead_fallback"
    ]
    input_timeouts = sum(int(row.get("input_timeouts") or 0) for row in battle_ends)
    first_summary = (traces[0].get("canary") or {}) if traces else {}
    end_summary = (
        (battle_ends[0].get("live_lookahead_canary") or {})
        if len(battle_ends) == 1
        else {}
    )
    trace_contracts = [trace.get("canary") or {} for trace in traces]
    gates = {
        "completed_once": len(battle_ends) == 1,
        "has_decisions": bool(decisions),
        "all_decisions_traced": len(traces) == len(decisions),
        "selected_matches_execution": selected_matches,
        "within_per_battle_decision_budget": len(decisions) <= EXPECTED_LIMITS["max_decisions"],
        "within_per_battle_override_budget": changes <= EXPECTED_LIMITS["max_overrides"],
        "counter_reset_at_battle_start": first_summary.get("decisions") == 1,
        "exact_trace_contract": bool(trace_contracts)
        and all(
            summary.get("mode") == EXPECTED_MODE
            and summary.get("estimator") == EXPECTED_ESTIMATOR
            and summary.get("dex_format") == EXPECTED_DEX_FORMAT
            and summary.get("session_battles") == EXPECTED_BATTLES
            and summary.get("limits") == EXPECTED_LIMITS
            for summary in trace_contracts
        ),
        "end_override_count_matches": end_summary.get("overrides") == changes,
        "exact_staged_v6_contexts": len(contexts) == len(decisions)
        and hashes == {EXPECTED_CHECKPOINT_SHA256},
        "brought_lineup_stable_four": len(brought_sets) == 1
        and bool(brought)
        and all(len(row) == 4 for row in brought),
        "no_control_recoveries": not recoveries,
        "no_input_timeouts": input_timeouts == 0 and not timeout_notices,
        "no_hard_fallback": not hard_fallbacks and not fallback_notices,
    }
    return {
        "battle": log_path.parent.name,
        "battle_log": str(log_path),
        "decisions": len(decisions),
        "activations": sum(bool(trace.get("activated")) for trace in traces),
        "overrides": changes,
        "outcome": battle_ends[0].get("outcome") if len(battle_ends) == 1 else None,
        "input_timeouts": input_timeouts,
        "recoveries": len(recoveries),
        "hard_fallbacks": hard_fallbacks,
        "brought_lineups": [list(row) for row in sorted(brought_sets, key=repr)],
        "gates": gates,
        "passed": all(gates.values()),
        "changed_decisions": [
            {
                "decision_index": row.get("decision_index"),
                "reason": trace.get("reason"),
                "baseline_readable": trace.get("baseline_readable"),
                "selected_readable": trace.get("selected_readable"),
                "elapsed_ms": trace.get("elapsed_ms"),
            }
            for row, trace in decision_traces
            if bool(trace.get("changed"))
        ],
    }


def audit_validation(path: Path) -> dict[str, Any]:
    session_dir = _as_session_dir(path)
    base = summarize(session_dir, trace_field="live_lookahead_canary")
    session_path = session_dir / "session.json"
    session = (
        json.loads(session_path.read_text(encoding="utf-8"))
        if session_path.is_file()
        else {}
    )
    metadata = session.get("live_lookahead_canary") or {}
    battle_logs = sorted(session_dir.rglob("battle_log.jsonl"))
    battles = [_audit_battle(log_path) for log_path in battle_logs]
    overridden_battles = sum(row["overrides"] > 0 for row in battles)
    outcomes: dict[str, int] = {}
    for row in battles:
        outcome = str(row.get("outcome") or "unknown")
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    gates = {
        **base["gates"],
        "session_marked_three_battle_validation": metadata.get("mode") == EXPECTED_MODE,
        "exact_type_aware_estimator": metadata.get("estimator") == EXPECTED_ESTIMATOR,
        REGULATION.exact_dex_report_key: metadata.get("dex_format") == EXPECTED_DEX_FORMAT,
        "exact_session_battle_limit": metadata.get("session_battles") == EXPECTED_BATTLES
        and session.get("max_battles") == EXPECTED_BATTLES,
        "exact_per_battle_limits": metadata.get("limits") == EXPECTED_LIMITS,
        "exactly_three_completed_battles": len(battles) == EXPECTED_BATTLES
        and all(row["gates"]["completed_once"] for row in battles),
        "all_battles_operationally_clean": len(battles) == EXPECTED_BATTLES
        and all(row["passed"] for row in battles),
        "search_exercised_in_two_battles": overridden_battles >= 2,
        "aggregate_override_budget": 2 <= base["changes"] <= (
            EXPECTED_BATTLES * EXPECTED_LIMITS["max_overrides"]
        ),
    }
    return {
        **base,
        "session_metadata": metadata,
        "battles": battles,
        "overridden_battles": overridden_battles,
        "outcomes": dict(sorted(outcomes.items())),
        "gates": gates,
        "passed": all(gates.values()),
        "human_review_required": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Three-battle deploy session directory (default: newest session).",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    source = args.path or _latest_session(Path("logs/deploy"))
    report = audit_validation(source)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return
    print(f"Live search validation source: {report['source']}")
    print(
        f"Battles: {len(report['battles'])}/{EXPECTED_BATTLES} | "
        f"record: {report['outcomes']} | overrides: {report['changes']} in "
        f"{report['overridden_battles']} battle(s)"
    )
    for battle in report["battles"]:
        print(
            f"  {battle['battle']}: {battle['outcome']}, "
            f"{battle['decisions']} decisions, {battle['overrides']} override(s), "
            f"{'PASS' if battle['passed'] else 'REVIEW'}"
        )
        for row in battle["changed_decisions"]:
            print(
                f"    decision {row['decision_index']}: "
                f"{row['baseline_readable']} -> {row['selected_readable']} "
                f"({row['reason']}, {row['elapsed_ms']} ms)"
            )
    print(f"Gates: {'PASS' if report['passed'] else 'REVIEW'} {report['gates']}")
    print("Human semantic review of every override is still required.")


if __name__ == "__main__":
    main()
