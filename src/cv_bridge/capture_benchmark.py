"""Bounded capture/archival benchmark; never runs a battle controller or sends input."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

from src.cv_bridge.capture_codec import CAPTURE_BACKENDS
from src.cv_bridge.emulator_bridge import EmulatorBridge
from src.cv_bridge.frame_replay import RecordedFrames
from src.cv_bridge.frame_stream import FrameArchive, SharedFrameSource
from src.cv_bridge.temporal_observation import select_evidence


class CaptureOnlyBridge(EmulatorBridge):
    def tap(self, *_args, **_kwargs):
        raise RuntimeError("capture benchmark cannot send input")

    swipe = tap


def benchmark_capture(
    bridge: Any, root: Path, *, seconds: float = 15, interval_s: float = 0.2,
    buffer_size: int = 32, max_age_s: float = 2, perception: Any = None,
) -> dict[str, Any]:
    if not math.isfinite(seconds) or seconds <= 0 or not math.isfinite(max_age_s) or max_age_s <= 0:
        raise ValueError("duration and maximum age must be positive and finite")
    if not math.isfinite(interval_s) or interval_s <= 0 or buffer_size < 1:
        raise ValueError("interval and buffer size must be positive")
    archive = FrameArchive(root, queue_size=buffer_size, metadata={
        "capture_interval_s": interval_s, "buffer_size": buffer_size,
        "capture_backend": getattr(bridge, "capture_backend", "custom"),
        "benchmark": True, "execute_taps": False,
        "consumer": "perception_only" if perception is not None else "archive_and_buffer_only",
    })
    source = SharedFrameSource(bridge, archive=archive, interval_s=interval_s, buffer_size=buffer_size)
    after_id, previous_capture = 0, None
    stale_at_finish, peak_batch = 0, 0
    source.start()
    deadline = time.monotonic() + seconds
    try:
        while time.monotonic() < deadline:
            latest = source.latest(after_id=after_id, timeout_s=min(0.5, max(0, deadline - time.monotonic())))
            if latest is None:
                continue
            packets = tuple(p for p in source.buffered_after(after_id) if p.frame_id <= latest.frame_id)
            peak_batch = max(peak_batch, len(packets))
            batch = select_evidence(packets, after_id=after_id, limit=buffer_size,
                                    max_gap_s=max_age_s, previous_capture_s=previous_capture)
            archive.record("evidence_batch", after_id=after_id,
                           selected_ids=[p.frame_id for p in batch.packets],
                           coalesced_ids=batch.coalesced_ids, lost_ids=batch.lost_ids,
                           timing_gaps=batch.timing_gaps)
            for packet in batch.packets:
                observed = time.monotonic()
                archive.record("process_started", **packet.metadata(), observed_at_s=observed,
                               frame_age_s=observed - packet.capture_finished_s)
                result = perception.perceive(packet.image) if perception is not None else None
                finished = time.monotonic()
                age = finished - packet.capture_started_s
                stale_at_finish += age > max_age_s
                archive.record("processed", frame_id=packet.frame_id,
                               processing_duration_s=finished - observed,
                               frame_age_at_finish_s=age,
                               observation={"state": getattr(result, "state", None), "decided": False})
            after_id = latest.frame_id
            previous_capture = latest.capture_finished_s
    finally:
        source.close()
    recording = RecordedFrames(root)
    report = recording.diagnostics()
    report.update(
        backend=getattr(bridge, "capture_backend", "custom"),
        target_fps=1 / interval_s, meets_target_fps=report["capture_fps"] >= 1 / interval_s,
        peak_batch_frames=peak_batch, stale_at_processing_end=stale_at_finish,
        perception_enabled=perception is not None,
        scope="Capture/archival and optional perception only; no policy, battle-state validation, or input.",
    )
    report["capture_and_archive_healthy"] = bool(report["captured_frames"]) and not any((
        report["capture_failures"], report["capture_errors"], report["archive_drops"],
        report["captured_but_unsaved_ids"], not report["archive_closed_cleanly"],
    ))
    (root / "benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New benchmark directory")
    parser.add_argument("--backends", nargs="+", choices=CAPTURE_BACKENDS, default=list(CAPTURE_BACKENDS))
    parser.add_argument("--seconds", type=float, default=15, help="Capture seconds per backend, plus bounded in-flight work")
    parser.add_argument("--interval", type=float, default=0.2)
    parser.add_argument("--buffer-size", type=int, default=32)
    parser.add_argument("--with-perception", action="store_true", help="Measure current-screen perception concurrently; no battle loop")
    parser.add_argument("--ocr-gpu", choices=("auto", "on", "off"), default="auto")
    parser.add_argument("--adb-path")
    parser.add_argument("--device-serial", default="127.0.0.1:5555")
    args = parser.parse_args()
    if (not math.isfinite(args.seconds) or args.seconds <= 0
            or not math.isfinite(args.interval) or args.interval <= 0 or args.buffer_size < 1):
        parser.error("duration, interval, and buffer size must be positive and finite")
    if len(set(args.backends)) != len(args.backends):
        parser.error("each backend may be benchmarked only once per output directory")
    args.output.mkdir(parents=True, exist_ok=False)
    perception = None
    if args.with_perception:
        from src.cv_bridge.perception import PerceptionModule
        perception = PerceptionModule(ocr_gpu={"auto": None, "on": True, "off": False}[args.ocr_gpu])
    reports = []
    for backend in args.backends:
        print(f"Benchmarking {backend} for {args.seconds:g}s (capture only, no input)", flush=True)
        bridge = CaptureOnlyBridge(adb_path=args.adb_path, device_serial=args.device_serial,
                                   capture_backend=backend, auto_connect=False)
        if perception is not None:
            warmup = bridge.get_screen()
            if warmup is not None:
                perception.perceive(warmup)
        report = benchmark_capture(bridge, args.output / backend, seconds=args.seconds,
                                   interval_s=args.interval, buffer_size=args.buffer_size,
                                   perception=perception)
        reports.append(report)
        print(f"{backend}: {report['capture_fps']:.2f} fps; failures={report['capture_failures']}; "
              f"archive drops={report['archive_drops']}; evidence lost={len(report['evidence_lost_ids'])}", flush=True)
    (args.output / "summary.json").write_text(json.dumps(reports, indent=2) + "\n", encoding="utf-8")
    return 0 if all(report["capture_and_archive_healthy"] for report in reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
