"""Audit a one-battle live bounded-lookahead canary from deploy logs."""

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
    # Package import used by tests and ``python -m`` invocation.
    from scripts.summarize_live_search_shadow import _latest_session, summarize
except ModuleNotFoundError:  # pragma: no cover - direct script invocation
    # ``python scripts/summarize_live_search_canary.py`` puts scripts/ itself on
    # sys.path, so the sibling module is imported without the package prefix.
    from summarize_live_search_shadow import _latest_session, summarize

EXPECTED_CHECKPOINT_SHA256 = (
    "5d05c8d665632844518031d81252ca0e5d3fbd7a42900c9ae1d55fe598b7dbde"
)
EXPECTED_MODE = "live_lookahead_canary_v2"
EXPECTED_SESSION_BATTLES = 1
EXPECTED_ESTIMATOR = REGULATION.lookahead_estimator_id
EXPECTED_DEX_FORMAT = REGULATION.doubles_format
EXPECTED_LIMITS = {
    "max_overrides": 2,
    "max_decisions": 20,
    "max_elapsed_ms": 150.0,
}
_EXPECTED_BUDGET_FALLBACKS = {
    "canary_fallback:override_budget_exhausted",
    "canary_fallback:decision_budget_exhausted",
}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def audit_canary(path: Path) -> dict[str, Any]:
    base = summarize(path, trace_field="live_lookahead_canary")
    session_dir = path if path.is_dir() else path.parent
    if session_dir.name.startswith("battle_"):
        session_dir = session_dir.parent.parent
    session_path = session_dir / "session.json"
    session = (
        json.loads(session_path.read_text(encoding="utf-8"))
        if session_path.is_file()
        else {}
    )
    metadata = session.get("live_lookahead_canary") or {}

    battle_logs = sorted(session_dir.rglob("battle_log.jsonl"))
    decisions: list[dict[str, Any]] = []
    battle_ends: list[dict[str, Any]] = []
    recoveries: list[dict[str, Any]] = []
    control_notices: list[dict[str, Any]] = []
    for log_path in battle_logs:
        for row in _jsonl(log_path):
            kind = row.get("kind")
            if kind == "decision":
                decisions.append(row)
            elif kind == "battle_end":
                battle_ends.append(row)
            elif kind == "recovery":
                recoveries.append(row)
            elif kind == "control_notice":
                control_notices.append(row)

    traces = [
        row.get("live_lookahead_canary")
        for row in decisions
        if isinstance(row.get("live_lookahead_canary"), dict)
    ]
    hard_fallbacks = [
        str(trace.get("reason"))
        for trace in traces
        if str(trace.get("reason", "")).startswith("canary_fallback:")
        and str(trace.get("reason")) not in _EXPECTED_BUDGET_FALLBACKS
    ]
    selected_matches_execution = all(
        [int(row.get("ca0", -1)), int(row.get("ca1", -1))]
        == list((row.get("live_lookahead_canary") or {}).get("selected") or [])
        for row in decisions
    )

    contexts: list[dict[str, Any]] = []
    for context_path in sorted(session_dir.rglob("model_context.jsonl")):
        contexts.extend(_jsonl(context_path))
    hashes = {
        str((row.get("report") or {}).get("policy_contract", {}).get("checkpoint_sha256"))
        for row in contexts
    }
    brought = [
        tuple((row.get("report") or {}).get("brought") or []) for row in contexts
    ]
    brought_sets = {frozenset(row) for row in brought if row}
    timeout_notices = [
        row
        for row in control_notices
        if "timeout" in str(row.get("notice") or "")
    ]
    fallback_notices = [
        row
        for row in control_notices
        if row.get("notice") == "live_lookahead_fallback"
    ]
    input_timeouts = sum(int(row.get("input_timeouts") or 0) for row in battle_ends)

    gates = {
        **base["gates"],
        "session_marked_live_canary": metadata.get("mode") == EXPECTED_MODE,
        "exact_type_aware_estimator": metadata.get("estimator") == EXPECTED_ESTIMATOR,
        REGULATION.exact_dex_report_key: metadata.get("dex_format") == EXPECTED_DEX_FORMAT,
        # V2 sessions captured before the three-battle mode existed did not
        # duplicate this value inside lookahead metadata. The authoritative
        # deploy-session max_battles remains an exact backward-compatible bound.
        "exact_session_battle_limit": metadata.get(
            "session_battles", session.get("max_battles")
        )
        == EXPECTED_SESSION_BATTLES
        and session.get("max_battles", EXPECTED_SESSION_BATTLES)
        == EXPECTED_SESSION_BATTLES,
        "exact_canary_limits": metadata.get("limits") == EXPECTED_LIMITS,
        "exact_staged_v6_checkpoint": len(contexts) == len(decisions)
        and hashes == {EXPECTED_CHECKPOINT_SHA256},
        "one_completed_battle": len(battle_logs) == 1 and len(battle_ends) == 1,
        "all_decisions_have_canary_trace": bool(decisions) and len(traces) == len(decisions),
        "selected_action_matches_executed_action": selected_matches_execution,
        "at_least_one_search_override": 1 <= base["changes"] <= 2,
        "within_decision_budget": len(decisions) <= 20,
        "brought_lineup_stable_four": len(brought_sets) == 1
        and bool(brought)
        and all(len(row) == 4 for row in brought),
        "no_control_recoveries": not recoveries,
        "no_input_timeouts": input_timeouts == 0 and not timeout_notices,
        "no_hard_fallback": not hard_fallbacks and not fallback_notices,
    }
    return {
        **base,
        "session_metadata": metadata,
        "battle_ends": battle_ends,
        "recoveries": recoveries,
        "control_notices": control_notices,
        "hard_fallbacks": hard_fallbacks,
        "checkpoint_hashes": sorted(hashes),
        "brought_lineups": [list(row) for row in sorted(brought_sets, key=repr)],
        "gates": gates,
        "passed": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Deploy session directory (default: newest session).",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    source = args.path or _latest_session(Path("logs/deploy"))
    report = audit_canary(source)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
        return
    print(f"Live search canary source: {report['source']}")
    print(
        f"Decisions: {report['decisions']} | activations: {report['activations']} | "
        f"executed overrides: {report['changes']}"
    )
    print(
        f"Latency: mean={report['elapsed_ms_mean']} ms | "
        f"max={report['elapsed_ms_max']} ms"
    )
    print(f"Gates: {'PASS' if report['passed'] else 'REVIEW'} {report['gates']}")
    for row in report["changed_decisions"]:
        print(
            f"  decision {row['decision_index']}: {row['baseline_readable']} -> "
            f"{row['selected_readable']} ({row['reason']}, {row['elapsed_ms']} ms)"
        )


if __name__ == "__main__":
    main()
