"""Opt-in upload of newly completed compact recordings.

The filesystem is the durable queue. Scanning and transport run only when the
desktop UI asks this module to do work; imports and construction stay offline.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time

from .hosted import HostedServices, atomic_json, read_json
from .log_sharing import NoBattleMessages
from .meta_cache import _file_lock
from .recording_archive import recorded_events_path

MAX_SCAN = 1000
MAX_PER_PASS = 4
RETRY_SECONDS = 5 * 60


@dataclass(frozen=True)
class UploadBatch:
    uploaded: int = 0
    pending: int = 0
    failed: int = 0
    skipped: int = 0


class AutoUploader:
    def __init__(self, hosted: HostedServices, logs: Path, *, now=time.time):
        self.hosted = hosted
        self.logs = Path(logs)
        self.now = now
        recipient = hashlib.sha256(hosted.server.encode("utf-8")).hexdigest()[:16]
        self.ledger = hosted.home / f"upload-receipts-{recipient}.json"
        self.lock = hosted.home / f"upload-receipts-{recipient}.lock"

    def _state(self) -> dict:
        try:
            state = read_json(self.ledger, 1024 * 1024)
        except FileNotFoundError:
            state = {"schema_version": 1, "server": self.hosted.server,
                     "completed": {}, "claims": {}, "retry": {}}
        if (state.get("schema_version") != 1 or state.get("server") != self.hosted.server or
                not all(isinstance(state.get(key), dict) for key in ("completed", "claims", "retry"))):
            raise ValueError("Upload receipt ledger is invalid for this destination")
        return state

    def _save(self, state: dict) -> None:
        for key in ("completed", "claims", "retry"):
            if len(state[key]) > 5000:
                state[key] = dict(list(state[key].items())[-5000:])
        atomic_json(self.ledger, state)

    def _eligible(self, folder: Path, enabled_at: float) -> bool:
        try:
            if not folder.is_dir() or folder.is_symlink() or folder.resolve().parent != self.logs.resolve():
                return False
            manifest, summary = (folder / name for name in ("manifest.json", "summary.json"))
            events = recorded_events_path(folder)
            if any(path.is_symlink() or not path.is_file() for path in (manifest, summary, events)):
                return False
            if summary.stat().st_mtime < enabled_at:
                return False
            return (read_json(manifest, 65536).get("compact_journal") is True and
                    type(read_json(summary, 65536).get("exit_code")) is int)
        except (OSError, ValueError):
            return False

    def scan_once(self, *, max_uploads: int = MAX_PER_PASS) -> UploadBatch:
        enabled_at = self.hosted.auto_enabled_at()
        if enabled_at is None or not self.logs.is_dir() or max_uploads < 1:
            return UploadBatch()
        folders = sorted((folder for folder in self.logs.iterdir() if folder.is_dir()),
                         key=lambda folder: folder.name, reverse=True)[:MAX_SCAN]
        uploaded = pending = failed = skipped = 0
        for folder in folders:
            if not self.hosted.upload_allowed():
                break
            if not self._eligible(folder, enabled_at):
                continue
            key = folder.name
            with _file_lock(self.lock):
                state = self._state()
                if key in state["completed"]:
                    continue
                pending += 1
                if (float(state["claims"].get(key, 0)) > self.now() or
                        float(state["retry"].get(key, 0)) > self.now() or
                        uploaded + failed + skipped >= max_uploads):
                    continue
                state["claims"][key] = self.now() + 120
                self._save(state)
            try:
                receipt = self.hosted.upload_session(folder)
            except NoBattleMessages:
                skipped += 1
                with _file_lock(self.lock):
                    state = self._state()
                    state["claims"].pop(key, None)
                    state["retry"].pop(key, None)
                    state["completed"][key] = "skipped-no-battle-text-v2"
                    self._save(state)
                continue
            except (OSError, ValueError, PermissionError, TimeoutError):
                failed += 1
                with _file_lock(self.lock):
                    state = self._state()
                    state["claims"].pop(key, None)
                    state["retry"][key] = self.now() + RETRY_SECONDS
                    self._save(state)
                continue
            with _file_lock(self.lock):
                state = self._state()
                state["claims"].pop(key, None)
                state["retry"].pop(key, None)
                state["completed"][key] = receipt
                self._save(state)
            uploaded += 1
        return UploadBatch(uploaded=uploaded, pending=pending, failed=failed, skipped=skipped)
