#!/usr/bin/env python
"""Offline helper startup and recorder-cost benchmark; never attaches to a device.

Use --journal <session/events.jsonl> to compare the same recorded event stream
with and without diagnostic sidecars. CPU time covers this Python process only,
not the emulator, Frida, Qt, or Node. Temporary outputs are removed afterwards.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import _path_setup  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]


def import_samples(module: str, repeats: int) -> dict:
    code = (
        "import importlib,json,sys,time; start=time.perf_counter(); "
        f"importlib.import_module({module!r}); "
        "print(json.dumps({'ms':(time.perf_counter()-start)*1000, "
        "'optional_loaded':[n for n in ('torch','cv2','src.cv_bridge.action_executor') if n in sys.modules]}))"
    )
    samples = []
    for _ in range(repeats):
        result = subprocess.run(
            [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
            check=True, timeout=60,
        )
        samples.append(json.loads(result.stdout))
    return {"median_ms": statistics.median(item["ms"] for item in samples), "samples": samples}


def recorder_sample(rows: list[dict], directory: Path, diagnostics: bool) -> dict:
    from src.cv_bridge.direct_battle_log import DirectBattleLogWriter
    from src.cv_bridge.direct_live_canary import DirectLiveCanary
    from src.cv_bridge.direct_native_ids import DirectNativeIdInventory
    from src.cv_bridge.direct_reader import EvidenceJournal

    directory.mkdir()
    canary = DirectLiveCanary(directory / "canary.jsonl", clock_mode="replay") if diagnostics else None
    journal = EvidenceJournal(
        directory / "events.jsonl", compact_journal=True,
        battle_log=DirectBattleLogWriter(directory / "battle.pcb.jsonl", directory / "battle.txt") if diagnostics else None,
        native_ids=DirectNativeIdInventory(directory / "ids.jsonl", directory / "ids.json", directory / "volatiles.jsonl") if diagnostics else None,
        canary=canary,
    )
    started = time.perf_counter()
    cpu_start = time.process_time()
    try:
        # Preserve the captured clock: old native observations must not expire
        # just because this offline benchmark runs days after the recording.
        source_time = 0
        with patch("src.cv_bridge.direct_reader.time.monotonic_ns", new=lambda: source_time):
            for row in rows:
                source_time = row["host_monotonic_ns"]
                journal.write(row["kind"], row.get("payload"))
    finally:
        journal.close()
    cpu_s = time.process_time() - cpu_start
    elapsed_s = time.perf_counter() - started
    digest = hashlib.sha256()
    with (directory / "events.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            digest.update(json.dumps([row["sequence"], row["kind"], row["payload"]], sort_keys=True).encode())
    return {
        "rows": len(rows), "wall_s": elapsed_s, "python_cpu_s": cpu_s,
        "output_bytes": sum(path.stat().st_size for path in directory.iterdir() if path.is_file()),
        "journal_semantic_sha256": digest.hexdigest(),
        "canary_applied": canary.applied if canary is not None else 0,
    }


def ingest_sample(rows: list[dict]) -> dict:
    from src.cv_bridge.direct_policy_source import DirectPolicySource

    source = DirectPolicySource(clock_mode="replay")
    digest = hashlib.sha256()
    packets = 0
    started, cpu = time.perf_counter(), time.process_time()
    for index, row in enumerate(rows):
        result = source.consume_row(row)
        if result is None:
            continue
        source._update_display_latches()
        # Fixed batches make output equality reproducible without a live clock.
        if index % 64 == 0 or index == len(rows) - 1:
            packet = source.helper_packet(result, update_latches=False)
            if packet is not None:
                packets += 1
                digest.update(json.dumps(packet, sort_keys=True).encode())
    return {
        "rows": len(rows), "packets": packets, "packet_sha256": digest.hexdigest(),
        "wall_s": time.perf_counter() - started, "python_cpu_s": time.process_time() - cpu,
        "optional_loaded": [name for name in ("torch", "cv2", "src.cv_bridge.action_executor") if name in sys.modules],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--journal", type=Path)
    parser.add_argument("--max-rows", type=int, default=3000)
    parser.add_argument("--ingest-only", action="store_true", help="measure helper journal ingestion instead of recorder sidecars; requires --journal")
    args = parser.parse_args()
    if not 1 <= args.repeats <= 20 or args.max_rows < 1:
        parser.error("repeats must be 1..20 and max-rows must be positive")
    if args.ingest_only and args.journal is None:
        parser.error("ingest-only requires --journal")
    report = {"imports": {
        module: import_samples(module, args.repeats)
        for module in ("src.battle_helper.direct_ingress", "src.cv_bridge.direct_reader")
    }}
    if args.journal:
        with args.journal.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in itertools.islice(stream, args.max_rows)]
        if args.ingest_only:
            report["ingest"] = [ingest_sample(rows) for _ in range(args.repeats)]
            print(json.dumps(report, indent=2))
            return 0
        (ROOT / "tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="helper-benchmark-", dir=ROOT / "tmp") as temp:
            samples = {"diagnostics": [], "lean": []}
            # Alternate order to reduce filesystem-cache bias.
            for index in range(args.repeats):
                for name in (("diagnostics", "lean") if index % 2 == 0 else ("lean", "diagnostics")):
                    print(f"Recorder {name}, sample {index + 1}/{args.repeats} ({len(rows)} rows)", file=sys.stderr, flush=True)
                    samples[name].append(recorder_sample(rows, Path(temp) / f"{name}-{index}", name == "diagnostics"))
            digests = {sample["journal_semantic_sha256"] for group in samples.values() for sample in group}
            if len(digests) != 1:
                raise RuntimeError("Recorder modes produced different journal events")
            report["recorder"] = {
                "source": str(args.journal), "journal_events_equal": True,
                "modes": {name: {
                    "median_wall_s": statistics.median(item["wall_s"] for item in group),
                    "median_python_cpu_s": statistics.median(item["python_cpu_s"] for item in group),
                    "samples": group,
                } for name, group in samples.items()},
            }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
