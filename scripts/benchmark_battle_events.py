"""Replay captured battle-log text through the event interpretation pipeline.

This is intentionally an event benchmark, not merely a character-error report:
the live policy only cares whether a message becomes the correct canonical event.
Historical ``event`` fields are treated as weak labels because they were produced
by earlier parser versions.  A manually reviewed JSONL can be supplied with
``--annotations`` for authoritative scoring.

Examples::

    python -m scripts.benchmark_battle_events
    python -m scripts.benchmark_battle_events --only-unparsed
    python -m scripts.benchmark_battle_events --model qwen3.5-9b --limit 50
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from poke_env.data import to_id_str

from src.cv_bridge.battle_event_pipeline import (
    BattleEventPipeline,
    BattleTextObservation,
    EventContext,
    LocalModelEventFallback,
    semantic_event_key,
)


def _jsonl(path: Path) -> Iterable[dict[str, Any]]:
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            yield row


def _clean_event(event: Any) -> dict[str, Any] | None:
    if not isinstance(event, dict):
        return None
    cleaned = {key: value for key, value in event.items() if key != "_applied"}
    return cleaned or None


def _load_annotations(path: Path | None) -> dict[str, dict[str, Any] | None]:
    if path is None or not path.is_file():
        return {}
    out: dict[str, dict[str, Any] | None] = {}
    for row in _jsonl(path):
        text = str(row.get("text") or "").strip()
        if text:
            out[text] = _clean_event(row.get("event"))
    return out


def _collect(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.rglob("battle_log.jsonl")):
        for row in _jsonl(path):
            text = str(row.get("text") or "").strip()
            if row.get("kind") != "log" or not text:
                continue
            rows.append(
                {
                    "text": text,
                    "state": row.get("state"),
                    "weak_event": _clean_event(row.get("event")),
                    "path": str(path),
                }
            )
    # Repeated frames add latency without adding benchmark coverage.
    unique: dict[str, dict[str, Any]] = {}
    for row in rows:
        unique.setdefault(row["text"], row)
    return list(unique.values())


def _context(rows: list[dict[str, Any]]) -> EventContext:
    species: set[str] = set()
    moves: set[str] = set()
    allies: set[str] = set()
    opponents: set[str] = set()
    for row in rows:
        event = row.get("weak_event") or {}
        for key in ("target", "user", "holder"):
            value = to_id_str(str(event.get(key) or ""))
            if value:
                species.add(value)
                (opponents if event.get("is_opponent") else allies).add(value)
        for value in event.get("species") or []:
            species_id = to_id_str(str(value))
            if species_id:
                species.add(species_id)
                (opponents if event.get("is_opponent") else allies).add(species_id)
        move = to_id_str(str(event.get("move") or ""))
        if move:
            moves.add(move)
    return EventContext(
        species_hints=tuple(sorted(species)),
        move_hints=tuple(sorted(moves)),
        ally_species=tuple(sorted(allies - opponents)),
        opponent_species=tuple(sorted(opponents - allies)),
    )


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = round((len(ordered) - 1) * percentile)
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("logs/deploy"))
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("data/cv/battle_event_annotations.jsonl"),
        help="Reviewed JSONL labels (including explicit null/no-event labels).",
    )
    parser.add_argument("--only-unparsed", action="store_true")
    parser.add_argument(
        "--only-annotated",
        action="store_true",
        help="Run only rows present in the reviewed annotation file.",
    )
    parser.add_argument(
        "--only-labeled-positive",
        action="store_true",
        help="Run only rows whose reviewed annotation contains an event.",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--model", type=str, default=None, help="LM Studio model id.")
    parser.add_argument("--base-url", default="http://127.0.0.1:1234/v1")
    parser.add_argument("--timeout", type=float, default=5.0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    rows = _collect(args.root)
    annotations = _load_annotations(args.annotations)
    rows_by_battle: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        rows_by_battle[row["path"]].append(row)
    contexts = {
        path: _context(battle_rows)
        for path, battle_rows in rows_by_battle.items()
    }
    if args.only_unparsed:
        probe = BattleEventPipeline()
        rows = [
            row
            for row in rows
            if probe.interpret(
                BattleTextObservation.from_text(row["text"]),
                contexts[row["path"]],
            ).event
            is None
        ]
    if args.only_annotated:
        rows = [row for row in rows if row["text"] in annotations]
    if args.only_labeled_positive:
        rows = [row for row in rows if annotations.get(row["text"]) is not None]
    if args.limit is not None:
        rows = rows[: max(0, args.limit)]

    fallback = (
        LocalModelEventFallback(args.model, base_url=args.base_url, timeout=args.timeout)
        if args.model
        else None
    )
    # Applying here means "eligible benchmark candidate" only; no tracker exists
    # and therefore no live state can be mutated by this script.
    pipeline = BattleEventPipeline(fallback=fallback, apply_fallback=True)
    statuses: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    latencies_ms: list[float] = []
    scored = 0
    exact = 0
    candidate_exact = 0
    results: list[dict[str, Any]] = []

    for row in rows:
        pipeline.reset_window()
        observation = BattleTextObservation.from_text(row["text"], state=row.get("state"))
        start = time.perf_counter()
        decision = pipeline.interpret(observation, contexts[row["path"]])
        latency_ms = (time.perf_counter() - start) * 1000.0
        latencies_ms.append(latency_ms)
        statuses[decision.status] += 1
        sources[decision.source] += 1

        expected = annotations.get(row["text"], row.get("weak_event"))
        authoritative = row["text"] in annotations
        effective_event = decision.event if decision.should_apply else None
        # A reviewed ``null`` is an authoritative negative label, not a missing
        # label.  Count it so hallucinated state changes reduce benchmark
        # precision instead of disappearing from the score.
        if authoritative or expected is not None:
            scored += 1
            if semantic_event_key(expected) == semantic_event_key(effective_event):
                exact += 1
            if semantic_event_key(expected) == semantic_event_key(decision.event):
                candidate_exact += 1
        results.append(
            {
                **row,
                "expected_event": expected,
                "authoritative_label": authoritative,
                "decision": decision.to_record(),
                "candidate_event": decision.event,
                "predicted_event": effective_event,
                "event_match": (
                    semantic_event_key(expected) == semantic_event_key(effective_event)
                    if authoritative or expected is not None
                    else None
                ),
                "candidate_match": (
                    semantic_event_key(expected) == semantic_event_key(decision.event)
                    if authoritative or expected is not None
                    else None
                ),
                "latency_ms": round(latency_ms, 3),
            }
        )

    summary = {
        "records": len(rows),
        "authoritative_labels": sum(text in annotations for text in (row["text"] for row in rows)),
        "weak_or_authoritative_scored": scored,
        "event_exact_matches": exact,
        "event_exact_rate": exact / scored if scored else None,
        "candidate_exact_matches": candidate_exact,
        "candidate_exact_rate": candidate_exact / scored if scored else None,
        "statuses": dict(statuses),
        "sources": dict(sources),
        "latency_ms": {
            "mean": statistics.fmean(latencies_ms) if latencies_ms else 0.0,
            "p50": _percentile(latencies_ms, 0.50),
            "p95": _percentile(latencies_ms, 0.95),
            "max": max(latencies_ms, default=0.0),
        },
        "model": args.model,
    }
    print(json.dumps(summary, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"summary": summary, "records": results}, indent=2, default=str) + "\n",
            encoding="utf-8",
        )
        print(f"Detailed results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
