#!/usr/bin/env python3
"""Merge complete all-row recollection shards without merging old labels.

Sharding is an operational convenience for the expensive Showdown replay. A
shard contains only freshly simulated rows. This command validates the shard
lineage, rejects duplicate rollout keys, concatenates the fresh rows, and
deduplicates self-contained source envelopes. It never reads an old artifact
to fill a missing row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _row_key(row: dict[str, Any]) -> tuple[Any, ...]:
    candidate = row.get("candidate") or row.get("action")
    if not isinstance(candidate, dict):
        raise ValueError("fresh recollection row has no canonical candidate")
    return (
        str(row.get("source_state_hash") or ""),
        str(row.get("agent_policy_id") or ""),
        str(row.get("opponent_policy_id") or ""),
        int(candidate.get("slot0", candidate.get("action_slot0"))),
        int(candidate.get("slot1", candidate.get("action_slot1"))),
        str(candidate.get("choice", candidate.get("showdown_choice") or "")),
        json.dumps(row.get("prng_seed"), sort_keys=True, separators=(",", ":")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--requested-horizon", type=int, required=True)
    parser.add_argument("--input-forks-sha256", required=True)
    parser.add_argument("--expected-rows", type=int, required=True)
    args = parser.parse_args()
    if args.requested_horizon <= 0 or args.expected_rows <= 0:
        raise SystemExit("requested horizon and expected rows must be positive")
    shards = [path.resolve() for path in args.shards]
    for shard in shards:
        if not (shard / "recollection_report.json").is_file():
            raise SystemExit(f"missing recollection_report.json in {shard}")
        if not (shard / "forks.jsonl").is_file() or not (shard / "sources.jsonl").is_file():
            raise SystemExit(f"incomplete recollection shard: {shard}")
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    reports = [json.loads((shard / "recollection_report.json").read_text(encoding="utf-8")) for shard in shards]
    for report, shard in zip(reports, shards):
        if report.get("status") != "completed":
            raise SystemExit(f"recollection shard is not complete: {shard}")
        if report.get("input_forks_sha256") != args.input_forks_sha256:
            raise SystemExit(f"input artifact hash mismatch in shard {shard}")
        if int(report.get("requested_horizon", 0)) != args.requested_horizon:
            raise SystemExit(f"requested horizon mismatch in shard {shard}")

    code_hashes = {str(report.get("corrected_collection_code_sha256")) for report in reports}
    if len(code_hashes) != 1:
        raise SystemExit(f"shards use different collection code hashes: {sorted(code_hashes)}")
    input_unique = {int(report.get("total_unique_rows", report.get("input_unique_rows", 0))) for report in reports}
    if len(input_unique) != 1:
        raise SystemExit("shards disagree on total input unique-row count")
    total_unique = next(iter(input_unique))
    seen: set[tuple[Any, ...]] = set()
    source_payloads: dict[str, dict[str, Any]] = {}
    policy_lineage: dict[str, dict[str, Any]] = {}
    simulator_commits: set[str] = set()
    simulator_dist_hashes: set[str] = set()
    status = Counter()
    row_count = 0
    duplicate_rows = 0
    horizon_counts: Counter[int] = Counter()
    terminal_rows = 0
    censored_rows = 0
    partial_forks = args.out_dir / "forks.jsonl.partial"
    partial_sources = args.out_dir / "sources.jsonl.partial"
    with partial_forks.open("w", encoding="utf-8") as out_handle:
        for shard in shards:
            with (shard / "forks.jsonl").open("r", encoding="utf-8") as in_handle:
                for line_number, line in enumerate(in_handle, 1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if row.get("simulator_commit"):
                        simulator_commits.add(str(row["simulator_commit"]))
                    if row.get("simulator_dist_sha256"):
                        simulator_dist_hashes.add(str(row["simulator_dist_sha256"]))
                    key = _row_key(row)
                    if key in seen:
                        duplicate_rows += 1
                        continue
                    seen.add(key)
                    row_count += 1
                    status[str(row.get("terminal_status") or "<none>")] += 1
                    horizon_counts[int(row.get("requested_horizon") or row.get("horizon") or 0)] += 1
                    if bool(row.get("terminal")) and not bool(row.get("censored")) and row.get("return_value") is not None:
                        terminal_rows += 1
                    if bool(row.get("censored")) or not bool(row.get("terminal")) or row.get("return_value") is None:
                        censored_rows += 1
                    source = row.get("source")
                    if isinstance(source, dict):
                        source_hash = str(source.get("source_state_hash") or row.get("source_state_hash") or "")
                        if source_hash:
                            previous = source_payloads.get(source_hash)
                            if previous is None:
                                source_payloads[source_hash] = source
                            elif previous != source:
                                raise SystemExit(f"source payload mismatch for {source_hash}")
                    policy_id = str(row.get("agent_policy_id") or "")
                    if policy_id:
                        policy_lineage.setdefault(
                            policy_id,
                            {
                                "agent_checkpoint": row.get("agent_checkpoint"),
                                "policy_context": row.get("policy_context"),
                            },
                        )
                    out_handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    if row_count != args.expected_rows or row_count != total_unique:
        raise SystemExit(
            f"merged fresh row count mismatch: got {row_count}, expected {args.expected_rows} (input unique {total_unique})"
        )
    with partial_sources.open("w", encoding="utf-8") as out_handle:
        for source_hash in sorted(source_payloads):
            out_handle.write(json.dumps(source_payloads[source_hash], ensure_ascii=False) + "\n")

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "shards": [str(path) for path in shards],
        "shard_reports": reports,
        "input_forks_sha256": args.input_forks_sha256,
        "corrected_collection_code_sha256": next(iter(code_hashes)),
        "requested_horizon": args.requested_horizon,
        "expected_rows": args.expected_rows,
        "rows_written": row_count,
        "duplicate_rows_rejected": duplicate_rows,
        "source_states": len(source_payloads),
        "policy_lineage": policy_lineage,
        "simulator_commits": sorted(simulator_commits),
        "simulator_dist_sha256": sorted(simulator_dist_hashes),
        "terminal_rows": terminal_rows,
        "censored_rows": censored_rows,
        "terminal_status": dict(sorted(status.items())),
        "requested_horizons": dict(sorted(horizon_counts.items())),
        "historical_terminal_labels_preserved": 0,
        "status": "completed",
        "promotion": "disconnected_from_q_training_promotion_reranking_and_live_play",
    }
    report_path = args.out_dir / "recollection_report.json"
    report["report"] = str(report_path)
    report["partial_forks"] = str(partial_forks)
    report["partial_sources"] = str(partial_sources)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    partial_forks.replace(args.out_dir / "forks.jsonl")
    partial_sources.replace(args.out_dir / "sources.jsonl")
    report["fork_artifact"] = str(args.out_dir / "forks.jsonl")
    report["source_artifact"] = str(args.out_dir / "sources.jsonl")
    report["fork_artifact_sha256"] = _sha256(args.out_dir / "forks.jsonl")
    report["source_artifact_sha256"] = _sha256(args.out_dir / "sources.jsonl")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "rows_written", "duplicate_rows_rejected", "source_states", "terminal_rows", "censored_rows", "requested_horizons")}, indent=2))


if __name__ == "__main__":
    main()
