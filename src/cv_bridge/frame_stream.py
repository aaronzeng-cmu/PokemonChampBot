"""One capture owner, bounded frame memory, and a replayable lossless archive.

Capture never runs OCR or waits for the PNG writer. Overflow is explicit evidence,
not an invisible loss. A recording contains raw *sampled* frames, not every frame
rendered by the device; capture start/end bound its otherwise unknown screen time.
"""
from __future__ import annotations

import hashlib
import json
import math
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    capture_started_s: float
    capture_finished_s: float
    timestamp_utc: str
    image: np.ndarray
    capture_metrics: dict[str, Any] | None = None

    def metadata(self) -> dict[str, Any]:
        return {
            "frame_id": self.frame_id,
            "capture_started_s": self.capture_started_s,
            "capture_finished_s": self.capture_finished_s,
            "capture_duration_s": self.capture_finished_s - self.capture_started_s,
            "timestamp_utc": self.timestamp_utc,
            "shape": list(self.image.shape),
            **({"capture_metrics": dict(self.capture_metrics)} if self.capture_metrics is not None else {}),
        }


class FrameArchive:
    """Session-wide archive, deliberately outside pruned debug screenshots."""

    def __init__(self, root: Path, *, metadata: dict[str, Any] | None = None,
                 queue_size: int = 32):
        if queue_size < 1:
            raise ValueError("queue_size must be positive")
        self.root = Path(root)
        # Never append a different capture to a previous recording.
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "frames").mkdir()
        (self.root / "recording.json").write_text(json.dumps({
            "schema_version": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
            "timestamp_semantics": "host monotonic capture start/end; screen time is unknown",
            **(metadata or {}),
        }, indent=2), encoding="utf-8")
        self._events = (self.root / "frames.jsonl").open("a", encoding="utf-8")
        self._lock = threading.Lock()
        self._queue: queue.Queue[FramePacket] = queue.Queue(maxsize=queue_size)
        self._stop = threading.Event()
        self._closed = False
        self.error: BaseException | None = None
        self._writer = threading.Thread(target=self._write_frames, name="frame-archive", daemon=True)
        self._writer.start()

    def record(self, kind: str, **fields: Any) -> None:
        with self._lock:
            self._events.write(json.dumps({"kind": kind, **fields}, default=str) + "\n")
            self._events.flush()

    def submit(self, packet: FramePacket) -> None:
        if self.error is not None:
            raise RuntimeError("frame archive writer failed") from self.error
        self.record("capture", **packet.metadata())
        try:
            self._queue.put_nowait(packet)
        except queue.Full:
            self.record("archive_drop", frame_id=packet.frame_id, reason="writer_queue_full")

    def _write_frames(self) -> None:
        try:
            while not self._stop.is_set() or not self._queue.empty():
                try:
                    packet = self._queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                writer_started = time.monotonic()
                encode_started = time.perf_counter()
                path = f"frames/{packet.frame_id:09d}.png"
                ok, encoded = cv2.imencode(".png", packet.image)
                if not ok:
                    raise OSError(f"PNG encoding failed for frame {packet.frame_id}")
                data = encoded.tobytes()
                encoded_at = time.perf_counter()
                (self.root / path).write_bytes(data)
                written_at = time.perf_counter()
                self.record("frame", **packet.metadata(), path=path,
                            archive_metrics={
                                "queue_wait_s": writer_started - packet.capture_finished_s,
                                "encode_s": encoded_at - encode_started,
                                "write_s": written_at - encoded_at,
                                "png_bytes": len(data),
                            },
                            sha256=hashlib.sha256(data).hexdigest())
        except BaseException as exc:
            self.error = exc

    def close(self) -> None:
        if self._closed:
            return
        self._stop.set()
        self._writer.join(timeout=35)
        if self._writer.is_alive():
            raise RuntimeError("frame archive writer did not stop within 35 seconds")
        self._closed = True
        try:
            self.record("archive_end", complete=self.error is None,
                        error=str(self.error) if self.error else None)
        finally:
            self._events.close()
        if self.error is not None:
            raise RuntimeError("frame archive writer failed") from self.error


class SharedFrameSource:
    """Only this worker calls the underlying bridge's get_screen()."""

    def __init__(self, bridge: Any, *, archive: FrameArchive, interval_s: float = 0.15,
                 buffer_size: int = 32):
        if not math.isfinite(interval_s) or interval_s <= 0 or buffer_size < 1:
            raise ValueError("capture interval and buffer size must be positive")
        self.bridge, self.archive, self.interval_s = bridge, archive, interval_s
        self._frames: deque[FramePacket] = deque(maxlen=buffer_size)
        self._condition = threading.Condition()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self._attempt = 0

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._capture, name="shared-frames", daemon=True)
        self._thread.start()

    def _capture(self) -> None:
        attempt = 0
        try:
            while not self._stop.is_set():
                attempt += 1
                with self._condition:
                    self._attempt = attempt
                started = time.monotonic()
                stamp = datetime.now(timezone.utc).isoformat()
                frame = self.bridge.get_screen()
                finished = time.monotonic()
                metrics = dict(getattr(self.bridge, "last_capture_metrics", {}) or {})
                if frame is None:
                    self.archive.record("capture_failure", frame_id=attempt,
                                        capture_started_s=started, capture_finished_s=finished,
                                        capture_metrics=metrics)
                else:
                    # Some backends reuse mutable buffers. Own this frame forever.
                    copy_started = time.perf_counter()
                    owned = frame.copy()
                    owned.setflags(write=False)
                    metrics["copy_s"] = time.perf_counter() - copy_started
                    packet = FramePacket(attempt, started, finished, stamp, owned, metrics)
                    self.archive.submit(packet)
                    with self._condition:
                        self._frames.append(packet)
                        self._condition.notify_all()
                self._stop.wait(max(0.0, self.interval_s - (time.monotonic() - started)))
        except BaseException as exc:
            self.error = exc
        finally:
            self.archive.record("capture_end", complete=self.error is None,
                                error=repr(self.error) if self.error else None)
            with self._condition:
                self._condition.notify_all()

    def latest(self, *, after_id: int = 0, not_before_s: float = 0,
               timeout_s: float = 1.0, max_age_s: float | None = None) -> FramePacket | None:
        deadline = time.monotonic() + timeout_s
        with self._condition:
            while True:
                if self.error is not None or self.archive.error is not None:
                    raise RuntimeError("shared frame source failed") from (self.error or self.archive.error)
                if self._frames:
                    packet = self._frames[-1]
                    fresh = max_age_s is None or time.monotonic() - packet.capture_started_s <= max_age_s
                    if packet.frame_id > after_id and packet.capture_started_s >= not_before_s and fresh:
                        return packet
                remaining = deadline - time.monotonic()
                if self._stop.is_set() or remaining <= 0:
                    return None
                self._condition.wait(remaining)

    def buffered_after(self, frame_id: int) -> tuple[FramePacket, ...]:
        """Ordered recent evidence for the temporal consumer; IDs expose eviction."""
        with self._condition:
            return tuple(packet for packet in self._frames if packet.frame_id > frame_id)

    def get_packet(self) -> FramePacket | None:
        # Action verification must not reuse a capture begun before this request.
        with self._condition:
            after_id = self._attempt
        packet = self.latest(after_id=after_id, not_before_s=time.monotonic(), timeout_s=1.0)
        if packet is not None:
            self.archive.record("verification_read", frame_id=packet.frame_id)
        return packet

    def get_screen(self) -> np.ndarray | None:
        packet = self.get_packet()
        return packet.image if packet is not None else None

    def tap(self, x: int, y: int) -> None:
        self.bridge.tap(x, y)

    def swipe(self, *args: Any, **kwargs: Any) -> None:
        self.bridge.swipe(*args, **kwargs)

    def close(self) -> None:
        self._stop.set()
        with self._condition:
            self._condition.notify_all()
        if self._thread is not None:
            # EmulatorBridge bounds ADB screencap at 30 seconds.
            self._thread.join(timeout=35)
            if self._thread.is_alive():
                raise RuntimeError("capture backend did not stop within 35 seconds")
        self.archive.close()
        if self.error is not None:
            raise RuntimeError("shared frame source failed") from self.error
