"""Summarize shadow-only live bounded-lookahead decisions from deploy logs."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from config.regulation import REGULATION

EXPECTED_ESTIMATOR = REGULATION.lookahead_estimator_id


def _latest_session(root: Path) -> Path:
    sessions = [path for path in root.glob("session_*") if path.is_dir()]
    if not sessions:
        raise FileNotFoundError(f"No deploy sessions found under {root}")
    return max(sessions, key=lambda path: path.stat().st_mtime)


def _battle_logs(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(path.rglob("battle_log.jsonl"))


def summarize(
    path: Path,
    *,
    trace_field: str = "shadow_lookahead",
) -> dict[str, Any]:
    logs = _battle_logs(path)
    if not logs:
        raise FileNotFoundError(f"No battle_log.jsonl files found under {path}")

    traces: list[tuple[Path, dict[str, Any], dict[str, Any]]] = []
    duplicate_redecisions: list[dict[str, Any]] = []
    malformed_lines = 0
    raw_applied_our_move_events = 0
    applied_our_move_events = 0
    partial_move_duplicates = 0
    move_overflow_segments: list[dict[str, Any]] = []
    for log_path in logs:
        saw_resolution_since_decision = True
        prior_decision: dict[str, Any] | None = None
        allied_moves_in_segment = 0
        last_our_move: tuple[str, str] | None = None

        def finalize_move_segment() -> None:
            if prior_decision is not None and allied_moves_in_segment > 2:
                move_overflow_segments.append(
                    {
                        "battle_log": str(log_path),
                        "decision_index": prior_decision.get("decision_index"),
                        "applied_allied_moves_before_next_decision": allied_moves_in_segment,
                    }
                )

        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed_lines += 1
                continue
            trace = row.get(trace_field)
            if row.get("kind") == "decision" and isinstance(trace, dict):
                finalize_move_segment()
                if prior_decision is not None and not saw_resolution_since_decision:
                    duplicate_redecisions.append(
                        {
                            "battle_log": str(log_path),
                            "prior_decision_index": prior_decision.get("decision_index"),
                            "decision_index": row.get("decision_index"),
                            "board": row.get("board"),
                            "readable": row.get("readable"),
                        }
                    )
                traces.append((log_path, row, trace))
                prior_decision = row
                saw_resolution_since_decision = False
                allied_moves_in_segment = 0
                last_our_move = None
            event = row.get("event")
            if (
                row.get("kind") == "log"
                and row.get("applied") is True
                and isinstance(event, dict)
                and event.get("type") == "move"
                and event.get("is_opponent") is False
            ):
                raw_applied_our_move_events += 1
                user = str(event.get("user") or "")
                move = str(event.get("move") or "")
                is_partial_duplicate = False
                if last_our_move and user and move and last_our_move[0] == user:
                    previous_move = last_our_move[1]
                    is_partial_duplicate = (
                        move != previous_move
                        and (move in previous_move or previous_move in move)
                    )
                if is_partial_duplicate:
                    partial_move_duplicates += 1
                else:
                    applied_our_move_events += 1
                    allied_moves_in_segment += 1
                    if user and move:
                        last_our_move = (user, move)
            if (
                row.get("kind") == "log"
                and row.get("applied") is True
                and isinstance(event, dict)
                and event.get("type") in {"move", "switch_out", "sent_out", "faint"}
            ):
                saw_resolution_since_decision = True
        finalize_move_segment()

    reasons = Counter(str(trace.get("reason", "missing")) for _, _, trace in traces)
    estimators = Counter(str(trace.get("estimator", "missing")) for _, _, trace in traces)
    elapsed = [
        float(trace["elapsed_ms"])
        for _, _, trace in traces
        if isinstance(trace.get("elapsed_ms"), (int, float))
    ]
    changed = [entry for entry in traces if bool(entry[2].get("changed"))]
    adapter_errors = reasons.get("adapter_error", 0)
    ranking_mismatches = reasons.get("baseline_ranking_mismatch", 0)
    unexpected_estimators = sum(
        count
        for estimator, count in estimators.items()
        if estimator != EXPECTED_ESTIMATOR
    )
    max_streak = max(
        (
            int(trace.get("no_progress_streak_after", 0))
            for _, _, trace in traces
            if isinstance(trace.get("no_progress_streak_after", 0), (int, float))
        ),
        default=0,
    )
    latency_mean = statistics.fmean(elapsed) if elapsed else None
    latency_max = max(elapsed, default=None)
    # Each normal doubles decision can yield at most two allied `move` events.
    # This is a conservative lower bound: switches, flinches, faints, and failed
    # moves can only make the real number of decision windows larger.
    minimum_decisions_from_moves = (applied_our_move_events + 1) // 2
    effective_decisions = len(traces) - len(duplicate_redecisions)
    gates = {
        "has_decisions": bool(traces),
        "decision_coverage_from_moves": effective_decisions >= minimum_decisions_from_moves,
        "no_more_than_two_allied_moves_per_decision": not move_overflow_segments,
        "no_unresolved_redecisions": not duplicate_redecisions,
        "no_adapter_errors": adapter_errors == 0,
        "no_baseline_ranking_mismatches": ranking_mismatches == 0,
        "expected_estimator_only": unexpected_estimators == 0,
        "mean_latency_at_most_50_ms": latency_mean is not None and latency_mean <= 50.0,
        "max_latency_at_most_150_ms": latency_max is not None and latency_max <= 150.0,
        "no_progress_streak_at_most_2": max_streak <= 2,
    }
    return {
        "source": str(path),
        "battle_logs": len(logs),
        "malformed_lines": malformed_lines,
        "decisions": len(traces),
        "effective_decisions": effective_decisions,
        "duplicate_redecisions": duplicate_redecisions,
        "applied_our_move_events": applied_our_move_events,
        "raw_applied_our_move_events": raw_applied_our_move_events,
        "partial_move_duplicates": partial_move_duplicates,
        "move_overflow_segments": move_overflow_segments,
        "minimum_decisions_from_moves": minimum_decisions_from_moves,
        "activations": sum(bool(trace.get("activated")) for _, _, trace in traces),
        "changes": len(changed),
        "reason_counts": dict(sorted(reasons.items())),
        "estimator_counts": dict(sorted(estimators.items())),
        "adapter_errors": adapter_errors,
        "baseline_ranking_mismatches": ranking_mismatches,
        "elapsed_ms_mean": round(latency_mean, 3) if latency_mean is not None else None,
        "elapsed_ms_max": round(latency_max, 3) if latency_max is not None else None,
        "max_no_progress_streak": max_streak,
        "gates": gates,
        "passed": all(gates.values()),
        "changed_decisions": [
            {
                "battle_log": str(log_path),
                "decision_index": row.get("decision_index"),
                "reason": trace.get("reason"),
                "baseline": trace.get("baseline"),
                "selected": trace.get("selected"),
                "baseline_readable": trace.get("baseline_readable"),
                "selected_readable": trace.get("selected_readable"),
                "elapsed_ms": trace.get("elapsed_ms"),
            }
            for log_path, row, trace in changed
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Deploy session directory or one battle_log.jsonl (default: newest session).",
    )
    parser.add_argument("--json", action="store_true", help="Print the full JSON report.")
    args = parser.parse_args()
    source = args.path or _latest_session(Path("logs/deploy"))
    report = summarize(source)
    if args.json:
        print(json.dumps(report, indent=2))
        return

    print(f"Search shadow source: {report['source']}")
    print(
        "Decisions: {decisions} ({effective_decisions} effective) | "
        "activations: {activations} | changes: {changes}".format(**report)
    )
    print(
        "Capture lower bound: {minimum_decisions_from_moves} decisions from "
        "{applied_our_move_events} applied allied move events "
        "({partial_move_duplicates} partial OCR duplicates suppressed)".format(**report)
    )
    print(
        "Latency: mean={elapsed_ms_mean} ms | max={elapsed_ms_max} ms | "
        "max no-progress streak={max_no_progress_streak}".format(**report)
    )
    print(f"Reasons: {report['reason_counts']}")
    print(f"Gates: {'PASS' if report['passed'] else 'REVIEW'} {report['gates']}")
    for row in report["changed_decisions"]:
        print(
            f"  decision {row['decision_index']}: {row['baseline_readable']} -> "
            f"{row['selected_readable']} ({row['reason']}, {row['elapsed_ms']} ms)"
        )


if __name__ == "__main__":
    main()
