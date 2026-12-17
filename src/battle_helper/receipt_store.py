"""Bounded, best-effort local receipt writes on one background thread.

This directory is a sibling of logs, never an upload/export scan input. The
controller is the sole authority for presentation_delivered events. No file I/O
occurs in offer(), status(), or set_enabled().
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import queue
import re
import tempfile
import threading
import time

from .calculation_receipts import CalculationReceipt


@dataclass(frozen=True)
class ReceiptStatus:
    enabled: bool = True
    queued: int = 0
    written: int = 0
    dropped: int = 0
    failed: int = 0
    exported: int = 0
    preference_failed: bool = False
    closed: bool = False


class ReceiptRecorder:
    def __init__(self, root: Path, *, enabled: bool = True, max_bytes: int = 10 * 1024**2,
                 max_age_seconds: float = 7 * 86400, queue_limit: int = 8,
                 queue_bytes: int = 2 * 1024**2, now=time.time):
        self.root = Path(root)
        self.max_bytes = max_bytes
        self.max_age_seconds = max_age_seconds
        self.queue_bytes = queue_bytes
        self.now = now
        self._queue = queue.Queue(maxsize=queue_limit)
        self._status = ReceiptStatus(enabled=enabled)
        self._lock = threading.Lock()
        self._queued_bytes = 0
        self._stop = threading.Event()
        self._thread = None

    def status(self) -> ReceiptStatus:
        with self._lock:
            return self._status

    def note_failure(self) -> None:
        with self._lock:
            self._status = replace(self._status, failed=self._status.failed + 1)

    def _start(self):
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="calculation-receipts", daemon=True)
                self._thread.start()

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._status = replace(self._status, enabled=bool(enabled))
        if not self._enqueue(("preference", bool(enabled), None), 0):
            with self._lock:
                self._status = replace(self._status, preference_failed=True)

    def offer(self, receipt: CalculationReceipt, *, source_kind: str) -> bool:
        status = self.status()
        if source_kind != "live" or not status.enabled or status.closed or not receipt.delivered_at_utc:
            return False
        # Conservative in-memory bound, independent of eventual JSON indentation.
        size = 4 * sum(len(value.encode("utf-8")) for value in (
            receipt.calculation.content_json, receipt.observed_json, receipt.delivery_json,
            *(v for context in receipt.calculation.contexts for v in (context.payload_json, context.report_json, context.facts_json)))) + 4096
        return self._enqueue(("record", receipt, None), size)

    def export(self, receipt: CalculationReceipt, destination: Path) -> bool:
        size = 4 * (len(receipt.calculation.content_json.encode("utf-8"))
                    + sum(len(c.payload_json) + len(c.report_json) + len(c.facts_json) for c in receipt.calculation.contexts)
                    + len(receipt.observed_json) + len(receipt.delivery_json)) + 4096
        return self._enqueue(("export", receipt, Path(destination)), size)

    def _enqueue(self, job, size: int) -> bool:
        with self._lock:
            if self._status.closed or size + self._queued_bytes > self.queue_bytes or self._queue.full():
                self._status = replace(self._status, dropped=self._status.dropped + 1)
                return False
            self._queued_bytes += size
            self._status = replace(self._status, queued=self._status.queued + 1)
            self._queue.put_nowait((job, size))
        self._start()
        return True

    def _run(self):
        while not self._stop.is_set() or not self._queue.empty():
            try:
                (kind, value, destination), size = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if kind == "preference":
                    self._save_preference(value)
                elif kind == "export":
                    if destination.parent.resolve() == (self.root / "calculation_receipts").resolve():
                        self._record(value, destination)
                    else:
                        self._atomic_write(destination, value.export_bytes())
                    with self._lock:
                        self._status = replace(self._status, exported=self._status.exported + 1)
                elif self.status().enabled:
                    self._record(value)
                    with self._lock:
                        self._status = replace(self._status, written=self._status.written + 1)
                else:
                    with self._lock:
                        self._status = replace(self._status, dropped=self._status.dropped + 1)
            except Exception:
                # File permissions, invalid local preference JSON, serialization,
                # and unexpected writer failures must never kill live updates.
                with self._lock:
                    self._status = replace(self._status, failed=self._status.failed + 1,
                                           preference_failed=self._status.preference_failed or kind == "preference")
            finally:
                with self._lock:
                    self._queued_bytes -= size
                    self._status = replace(self._status, queued=self._status.queued - 1)
                self._queue.task_done()

    def _save_preference(self, enabled):
        from .hosted import read_json, atomic_json
        path = self.root / "desktop.json"
        try:
            prefs = read_json(path, 16384)
        except (OSError, ValueError):
            prefs = {}
        if not isinstance(prefs, dict):
            prefs = {}
        prefs["record_calculation_receipts"] = enabled
        atomic_json(path, prefs)

    @staticmethod
    def _atomic_write(destination: Path, encoded: bytes):
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".receipt-", suffix=".part", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(encoded)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def _record(self, receipt, destination=None):
        from .meta_cache import _file_lock
        with _file_lock(self.root / "calculation-receipts.lock"):
            self._record_locked(receipt, destination)

    def _record_locked(self, receipt, destination=None):
        if not re.fullmatch(r"[0-9a-f]{32}", receipt.receipt_id):
            raise ValueError("Invalid local receipt identifier")
        if destination is not None and destination.suffix.lower() != ".json":
            raise ValueError("Local receipt exports must use the JSON extension")
        encoded = receipt.export_bytes()
        if len(encoded) > self.max_bytes:
            raise ValueError("Receipt exceeds local recording quota")
        directory = self.root / "calculation_receipts"
        directory.mkdir(parents=True, exist_ok=True)
        # Refuse junctions/symlinks rather than pruning another directory.
        if directory.is_symlink() or directory.resolve().parent != self.root.resolve():
            raise ValueError("Receipt directory is outside the user root")
        target = destination or directory / f"{receipt.receipt_id}.json"
        if target.resolve().parent != directory.resolve():
            raise ValueError("Receipt destination is outside the receipts directory")
        files = []
        for path in directory.iterdir():
            if path.is_symlink() or path.resolve().parent != directory.resolve():
                continue
            if path.is_file() and path.suffix in (".json", ".part"):
                stat = path.stat()
                files.append((stat.st_mtime, stat.st_size, path))
        files.sort(key=lambda entry: (entry[0], entry[2].name))
        total = sum(size for _, size, _ in files)
        for stamp, size, path in files:
            if path == target:
                continue  # Preserve the previous export until atomic replacement succeeds.
            if self.now() - stamp > self.max_age_seconds or total + len(encoded) > self.max_bytes or path.suffix == ".part":
                path.unlink()
                total -= size
        if total + len(encoded) > self.max_bytes:
            raise ValueError("Local recording quota is unavailable")
        self._atomic_write(target, encoded)

    def close(self, *, timeout: float = 0.5) -> None:
        with self._lock:
            self._status = replace(self._status, closed=True)
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
