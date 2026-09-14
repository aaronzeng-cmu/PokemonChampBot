#!/usr/bin/env python3
"""Backfill full roster order into an existing doubles mmap corpus.

This is useful when arrays were already parsed with the same observation
contract but predating roster-aware semantic switch supervision.  It rewrites
only per-row ``meta.json`` files, preserving token/action arrays; measurement
splits should be rebuilt afterwards because their metadata fingerprint changes.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.data.roster_profile import build_match_rosters
from src.core.training.mmap_dataset import _chunk_path


def _atomic_json(path: Path, payload: object) -> None:
    fd, raw = tempfile.mkstemp(prefix=f"{path.name}.", suffix=".tmp", dir=path.parent)
    temp = Path(raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False)
        temp.replace(path)
    finally:
        if temp.exists():
            temp.unlink()


def backfill(mmap_dir: Path, raw_logs: Path) -> dict[str, int]:
    root_path = mmap_dir / "manifest.json"
    root = json.loads(root_path.read_text(encoding="utf-8"))
    chunks = root.get("chunks") or []
    if not chunks or not isinstance(chunks[0], dict):
        chunks = [{"dir": ".", "samples": int(root.get("samples", 0))}]

    roster_cache: dict[str, list[str]] = {}
    changed = 0
    rows = 0
    for chunk in chunks:
        chunk_dir = _chunk_path(mmap_dir, chunk["dir"])
        meta_path = chunk_dir / "meta.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        updated: list[dict] = []
        for row in metadata:
            replay_id = str(row.get("replay_id", ""))
            if replay_id not in roster_cache:
                log_path = raw_logs / f"{replay_id}.log"
                if not log_path.is_file():
                    raise FileNotFoundError(f"Missing replay log for {replay_id}: {log_path}")
                rosters = build_match_rosters(
                    log_path.read_text(encoding="utf-8", errors="replace").splitlines()
                )
                roster_cache[replay_id] = {
                    "p1": list(rosters.p1.entries),
                    "p2": list(rosters.p2.entries),
                }
            side = str(row.get("side", ""))
            roster = list(roster_cache[replay_id].get(side, []))
            new_row = dict(row)
            if new_row.get("roster_species") != roster:
                new_row["roster_species"] = roster
                changed += 1
            updated.append(new_row)
            rows += 1
        _atomic_json(meta_path, updated)
    return {"rows": rows, "replays": len(roster_cache), "changed": changed}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmap-dir", type=Path, required=True)
    parser.add_argument("--raw-logs", type=Path, required=True)
    args = parser.parse_args()
    report = backfill(args.mmap_dir.resolve(), args.raw_logs.resolve())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
