"""Fail-closed perception backend selection. Direct canary cannot enable taps."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Mapping

OCR = "ocr"
DIRECT_SHADOW = "direct-shadow"
DIRECT_PRIMARY_NO_INPUT = "direct-primary-no-input"
MODES = (OCR, DIRECT_SHADOW, DIRECT_PRIMARY_NO_INPUT)
DEFAULT_MODE = OCR
PLACEHOLDER_FOLLOW_NAMES = frozenset({
    "session",
    "new_session",
    "unused",
    "placeholder",
})
FAILOVER_SEVERITY = {
    "journal_corrupt": 100,
    "journal_unreadable": 100,
    "journal_truncated": 100,
    "ingest_error": 95,
    "integrity_failed": 90,
    "error": 85,
    "host_error": 85,
    "agent_error": 85,
    "finished_failed": 80,
    "unexpected_detach": 75,
    "sequence_gap": 70,
    "overflow": 70,
    "invalid_message": 70,
    "cleanup_error": 65,
    "storage_limit": 65,
    "interrupted": 60,
    "operator_stop": 40,
    "reader_session_ended": 30,
    "follow_stale": 20,
    "follow_startup_timeout": 20,
}

FAILOVER_KINDS = frozenset({
    "error",
    "integrity_failed",
    "interrupted",
    "operator_stop",
    "host_error",
    "agent_error",
    "overflow",
    "sequence_gap",
    "invalid_message",
    "cleanup_error",
    "storage_limit",
})


def resolve_perception_backend(value: Any) -> str:
    """Unknown or empty values roll back to OCR."""

    if isinstance(value, str) and value in MODES:
        return value
    return DEFAULT_MODE


def production_tracker_source(mode: Any) -> str:
    """A.6 canary uses the private direct clone. OCR remains the tap backend."""

    resolved = resolve_perception_backend(mode)
    if resolved == DIRECT_PRIMARY_NO_INPUT:
        return "direct"
    return OCR


def taps_authorized_for_backend(mode: Any) -> bool:
    """Direct backends cannot send inputs. OCR keeps the existing tap path."""

    return resolve_perception_backend(mode) == OCR


def persist_direct_state_on_ocr_rollback(mode: Any = None) -> bool:
    """OCR rollback must not keep a private direct tracker as production state."""

    return False


def conflict_fail_closed(direct_value: Any, ocr_value: Any) -> Any:
    """Disagreeing Direct/OCR values are unavailable rather than blended."""

    if direct_value == ocr_value:
        return direct_value
    return None


def failover_reason_from_row(row: Mapping[str, Any] | None) -> str | None:
    """Reader-death / integrity rows force an OCR rollback. Field gaps do not."""

    if not isinstance(row, Mapping):
        return None
    kind = row.get("kind")
    payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
    if kind in FAILOVER_KINDS:
        return str(kind)
    if kind == "finished" and payload.get("failed"):
        return "finished_failed"
    if kind == "detached" and payload.get("expected") is not True:
        return "unexpected_detach"
    if kind in {"finished", "detached", "operator_stop"}:
        return "reader_session_ended"
    return None


def resolve_follow_journal_path(path: Path) -> Path:
    """Session directory or events.jsonl. The file may not exist yet when following."""

    path = Path(path)
    if path.suffix == ".jsonl":
        return path
    return path / "events.jsonl"


def is_placeholder_follow_path(path: Path | str | None) -> bool:
    """SESSION / NEW_SESSION placeholders must not be followed as real journals."""

    if path is None:
        return False
    resolved = Path(path)
    names = {resolved.name.lower(), resolved.stem.lower()}
    if resolved.suffix == ".jsonl":
        names.add(resolved.parent.name.lower())
    return bool(names & PLACEHOLDER_FOLLOW_NAMES)


def more_severe_failover(current: str | None, candidate: str | None) -> str | None:
    """Keep the worse reader-death reason when draining a terminal burst."""

    if candidate is None:
        return current
    if current is None:
        return candidate
    if FAILOVER_SEVERITY.get(candidate, 0) >= FAILOVER_SEVERITY.get(current, 0):
        return candidate
    return current


_BATTLE_START_MARKERS = (
    b"An opponent has been found",
    b"Begin Matchmaking",
)


def live_follow_start_offset(path: Path) -> int:
    """Byte offset of the latest battle in a journal.

    A helper opened mid-battle must not replay earlier matches. Those stay
    on screen until catch-up finishes, which is the wrong team for the
    battle actually in progress. The later of the last matchmaking line and
    the last opponent-found line is the current battle. Journals without
    either marker still start at the beginning.
    """

    file_path = Path(path)
    if not file_path.is_file():
        return 0
    best = -1
    overlap = b""
    consumed = 0
    window_keep = max(len(marker) for marker in _BATTLE_START_MARKERS) - 1
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            window = overlap + chunk
            base = consumed - len(overlap)
            for marker in _BATTLE_START_MARKERS:
                start = 0
                while True:
                    found = window.find(marker, start)
                    if found < 0:
                        break
                    best = max(best, base + found)
                    start = found + 1
            overlap = window[-window_keep:] if window_keep else b""
            consumed += len(chunk)
    if best < 0:
        return 0
    line_scan = max(0, best - 65536)
    with file_path.open("rb") as handle:
        handle.seek(line_scan)
        preceding = handle.read(best - line_scan)
    newline = preceding.rfind(b"\n")
    if newline < 0:
        return line_scan
    return line_scan + newline + 1


class DirectJournalTailer:
    """Byte-offset jsonl tail. Safe to poll while the recorder is still appending."""

    def __init__(self, path: Path, *, start_offset: int = 0) -> None:
        self.path = Path(path)
        self.offset = max(0, int(start_offset))
        self.partial = b""
        self.rows_seen = 0
        self.last_progress_s: float | None = None
        self.attached_s = time.monotonic()

    def poll(self, *, max_rows: int | None = None) -> tuple[list[dict[str, Any]], str | None]:
        if not self.path.is_file():
            return [], None
        try:
            size = self.path.stat().st_size
            if size < self.offset:
                # Exclusive create never rewrites, but a replace/truncate
                # must not kill live follow. Resume at the new end.
                self.offset = size
                self.partial = b""
                return [], None
            rows: list[dict[str, Any]] = []
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                while max_rows is None or len(rows) < max_rows:
                    line = handle.readline()
                    if line == b"":
                        break
                    if not line.endswith(b"\n"):
                        self.partial += line
                        break
                    raw = self.partial + line
                    self.partial = b""
                    raw = raw.strip()
                    if not raw:
                        continue
                    try:
                        rows.append(json.loads(raw.decode("utf-8")))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        # A torn UTF-8 flush or one bad line must not freeze
                        # the HUD / ShadowLoop follow for the rest of a match.
                        continue
                self.offset = handle.tell()
        except OSError:
            return [], "journal_unreadable"
        if rows:
            self.rows_seen += len(rows)
            self.last_progress_s = time.monotonic()
        return rows, None

    def stale(self, *, stale_s: float, now_s: float | None = None) -> bool:
        if self.rows_seen <= 0 or self.last_progress_s is None:
            return False
        now = time.monotonic() if now_s is None else now_s
        return now - self.last_progress_s >= stale_s

    def startup_timed_out(self, *, startup_s: float, now_s: float | None = None) -> bool:
        """Missing journals must fail over; do not wait forever for the first row."""

        if self.rows_seen > 0:
            return False
        now = time.monotonic() if now_s is None else now_s
        return now - self.attached_s >= startup_s
