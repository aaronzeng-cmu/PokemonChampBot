"""Streaming writer and validator for PCB Battle Log 1.0 archives.

This module is intentionally independent of capture, OCR, policy, and tracker
code.  Adapters decide whether evidence is an accepted event or an observation;
the archive writer only enforces the common envelope and durable ordering.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable, Mapping, TextIO


SCHEMA = "pcb.battle"
VERSION = "1.0"
_ASSESSMENTS = frozenset({"observed", "candidate", "inferred", "conflicted", "rejected"})
_CAPTURE_STATUSES = frozenset({"complete", "partial", "aborted"})
_OUTCOMES = frozenset({"win", "tie", "unknown"})
_MAX_SAFE_INTEGER = 2**53 - 1


class BattleArchiveError(ValueError):
    """The archive violates the PCB Battle Log 1.0 contract."""


def _is_int(value: object) -> bool:
    return type(value) is int


def _require(record: Mapping[str, Any], *names: str) -> None:
    missing = [name for name in names if name not in record]
    if missing:
        raise BattleArchiveError(
            f"{record.get('kind', 'record')} missing required field(s): {', '.join(missing)}"
        )


def _validate_json_value(value: Any, *, path: str = "record") -> None:
    if type(value) is int:
        if not -_MAX_SAFE_INTEGER <= value <= _MAX_SAFE_INTEGER:
            raise BattleArchiveError(f"{path} integer is outside the exact JSON range")
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise BattleArchiveError(f"{path} must not contain NaN or Infinity")
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise BattleArchiveError(f"{path} contains a non-string object key")
            _validate_json_value(item, path=f"{path}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _validate_json_value(item, path=f"{path}[{index}]")


def validate_record(record: Mapping[str, Any], *, expected_seq: int | None = None) -> None:
    """Validate one record's envelope and kind-specific required fields."""

    _validate_json_value(record)
    _require(record, "seq", "kind", "t_ms")
    seq = record["seq"]
    if not _is_int(seq) or seq < 0:
        raise BattleArchiveError("seq must be a nonnegative integer")
    if expected_seq is not None and seq != expected_seq:
        raise BattleArchiveError(f"expected seq {expected_seq}, found {seq}")
    if not isinstance(record["kind"], str) or not record["kind"]:
        raise BattleArchiveError("kind must be a nonempty string")
    t_ms = record["t_ms"]
    if t_ms is not None and (not _is_int(t_ms) or t_ms < 0):
        raise BattleArchiveError("t_ms must be a nonnegative integer or null")
    if "turn" in record and record["turn"] is not None:
        if not _is_int(record["turn"]) or record["turn"] <= 0:
            raise BattleArchiveError("turn must be a positive integer or null")
    if "summary" in record and not isinstance(record["summary"], str):
        raise BattleArchiveError("summary must be a string")

    kind = record["kind"]
    if kind == "header":
        _require(
            record,
            "schema",
            "version",
            "archive_id",
            "battle_id",
            "session_id",
            "created_utc",
            "producer",
            "format",
            "perspective",
            "visibility",
            "sources",
            "required_features",
        )
        if seq != 0 or t_ms != 0:
            raise BattleArchiveError("header must be seq 0 with t_ms 0")
        if record["schema"] != SCHEMA or record["version"] != VERSION:
            raise BattleArchiveError(f"unsupported archive contract: {record['schema']} {record['version']}")
        if not isinstance(record["sources"], Mapping) or not record["sources"]:
            raise BattleArchiveError("header sources must be a nonempty object")
        if not isinstance(record["required_features"], list):
            raise BattleArchiveError("required_features must be an array")
    elif kind == "event":
        _require(record, "source", "line", "validation")
        if not isinstance(record["line"], str) or "\n" in record["line"] or "\r" in record["line"]:
            raise BattleArchiveError("event line must be one physical protocol line")
    elif kind == "observation":
        _require(record, "source", "topic", "data", "assessment")
        if record["assessment"] not in _ASSESSMENTS:
            raise BattleArchiveError(f"invalid observation assessment: {record['assessment']!r}")
    elif kind == "entity":
        _require(record, "source", "entity", "data", "assessment")
    elif kind == "decision":
        _require(record, "source", "decision_id", "phase", "based_on_seq", "data")
    elif kind == "health":
        _require(record, "source", "status", "reason")
    elif kind == "source":
        _require(record, "source", "descriptor")
    elif kind == "feature":
        _require(record, "id", "version", "required_for_state")
    elif kind == "correction":
        _require(record, "target_seq", "reason", "replacement")
    elif kind == "artifact":
        _require(
            record,
            "id",
            "role",
            "path",
            "media_type",
            "bytes",
            "sha256",
            "retention",
            "availability",
        )
    elif kind == "end":
        _require(
            record,
            "capture_status",
            "outcome",
            "winner",
            "coverage",
            "record_count",
            "content_sha256",
        )
        if record["capture_status"] not in _CAPTURE_STATUSES:
            raise BattleArchiveError(f"invalid capture_status: {record['capture_status']!r}")
        if record["outcome"] not in _OUTCOMES:
            raise BattleArchiveError(f"invalid outcome: {record['outcome']!r}")
    elif not kind.startswith("ext."):
        raise BattleArchiveError(f"unknown record kind: {kind!r}")


def _reject_constant(value: str) -> None:
    raise BattleArchiveError(f"invalid JSON numeric constant: {value}")


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise BattleArchiveError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _open_text(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", newline="")
    return path.open(encoding="utf-8", newline="")


def validate_archive(path: Path, *, allow_open: bool = True) -> list[dict[str, Any]]:
    """Read and semantically validate an archive, including its terminal digest."""

    records: list[dict[str, Any]] = []
    digest = hashlib.sha256()
    ended = False
    declared_sources: set[str] = set()
    previous_t_ms: int | None = None
    with _open_text(path) as source:
        for expected_seq, line in enumerate(source):
            if not line.endswith("\n"):
                raise BattleArchiveError("archive has a truncated final line")
            try:
                record = json.loads(
                    line,
                    object_pairs_hook=_object_without_duplicate_keys,
                    parse_constant=_reject_constant,
                )
            except (json.JSONDecodeError, TypeError) as exc:
                raise BattleArchiveError(f"invalid JSON at record {expected_seq}: {exc}") from exc
            if not isinstance(record, dict):
                raise BattleArchiveError(f"record {expected_seq} is not a JSON object")
            validate_record(record, expected_seq=expected_seq)
            if expected_seq == 0 and record["kind"] != "header":
                raise BattleArchiveError("first record must be header")
            if record["kind"] == "header":
                declared_sources.update(str(value) for value in record["sources"])
            elif record["kind"] == "source":
                source = str(record["source"])
                if source in declared_sources:
                    raise BattleArchiveError(f"source {source!r} was already declared")
                declared_sources.add(source)
            elif "source" in record and record["source"] not in declared_sources:
                raise BattleArchiveError(f"record {expected_seq} uses undeclared source {record['source']!r}")
            current_t_ms = record["t_ms"]
            if current_t_ms is not None:
                if previous_t_ms is not None and current_t_ms < previous_t_ms:
                    raise BattleArchiveError("known t_ms values must be monotonic")
                previous_t_ms = current_t_ms
            if ended:
                raise BattleArchiveError("end must be the final record")
            if record["kind"] == "end":
                ended = True
                if record["record_count"] != expected_seq + 1:
                    raise BattleArchiveError("end record_count does not match the archive")
                if record["content_sha256"] != digest.hexdigest():
                    raise BattleArchiveError("end content_sha256 does not match the archive")
            else:
                digest.update(line.encode("utf-8"))
            records.append(record)
    if not records:
        raise BattleArchiveError("archive is empty")
    if not ended and not allow_open:
        raise BattleArchiveError("archive is missing its end record")
    return records


def _format_context(header: Mapping[str, Any]) -> str:
    value = header.get("format")
    if not isinstance(value, Mapping):
        return "Unknown format"
    parts: list[str] = []
    gametype = value.get("gametype")
    if isinstance(gametype, str) and gametype:
        parts.append(gametype.capitalize())
    regulation = value.get("regulation")
    if isinstance(regulation, str) and regulation:
        parts.append(f"Regulation {regulation}")
    game_version = value.get("game_version")
    build = value.get("build")
    if game_version:
        game = f"Pokémon Champions {game_version}"
        if build:
            game += f" build {build}"
        parts.append(game)
    return "; ".join(parts) or "Unknown format"


def render_transcript(records: Iterable[Mapping[str, Any]]) -> str:
    """Render a deterministic, human-first view without parsing summaries."""

    rows = list(records)
    if not rows or rows[0].get("kind") != "header":
        raise BattleArchiveError("transcript source must begin with a header")
    header = rows[0]
    end = rows[-1] if rows[-1].get("kind") == "end" else None
    created = str(header.get("created_utc") or "unknown").replace("T", " ").replace("+00:00", " UTC")
    if created.endswith("Z"):
        created = created[:-1] + " UTC"
    perspective = header.get("perspective") if isinstance(header.get("perspective"), Mapping) else {}
    viewpoint = perspective.get("viewpoint") or "public"
    view_label = {"p1": "Player 1", "p2": "Player 2", "public": "Public", "omniscient": "Omniscient"}.get(
        str(viewpoint), str(viewpoint)
    )
    if end is None:
        outcome_text = "Unknown; capture not finalized"
    else:
        outcome = str(end.get("outcome", "unknown")).capitalize()
        outcome_text = f"{outcome}; {end.get('capture_status', 'partial')} capture"
    coverage = end.get("coverage") if isinstance(end, Mapping) and isinstance(end.get("coverage"), Mapping) else {}
    if end is None:
        coverage_text = "Open archive"
    elif end.get("capture_status") == "complete":
        coverage_text = "Complete"
    else:
        gaps = coverage.get("known_gaps")
        if isinstance(gaps, list) and gaps:
            coverage_text = "Partial — " + "; ".join(str(item).replace("_", " ") for item in gaps)
        else:
            coverage_text = "Partial"
    rendering = header.get("rendering") if isinstance(header.get("rendering"), Mapping) else {}
    lines = [
        "PokemonChampBot battle history",
        f"Created: {created}",
        f"Format: {_format_context(header)}",
        f"View: {view_label}",
        f"Outcome: {outcome_text}",
        f"Coverage: {coverage_text}",
        f"Source archive: {header.get('archive_id')} | As known through record {rows[-1].get('seq')}",
        f"Rendering: {rendering.get('language', 'en')} | {rendering.get('renderer', 'unknown')}",
        "",
    ]
    current_turn: int | None = None
    for record in rows[1:]:
        if record.get("kind") == "end" or not record.get("summary"):
            continue
        turn = record.get("turn")
        if type(turn) is int and turn != current_turn:
            if lines[-1] != "":
                lines.append("")
            lines.extend([f"Turn {turn}", ""])
            current_turn = turn
        prefix = "  " if current_turn is not None else ""
        lines.append(prefix + str(record["summary"]))
    if end is None:
        lines.extend(["", "This archive is open and is not a complete battle replay."])
    elif end.get("capture_status") != "complete":
        lines.extend(["", "This is a partial capture, not a complete battle replay."])
    return "\n".join(lines).rstrip() + "\n"


def write_transcript(archive_path: Path, transcript_path: Path) -> None:
    records = validate_archive(archive_path, allow_open=True)
    rendered = render_transcript(records)
    temporary = transcript_path.with_name(transcript_path.name + ".tmp")
    temporary.write_text(rendered, encoding="utf-8", newline="\n")
    os.replace(temporary, transcript_path)


def compress_archive(path: Path, *, remove_original: bool = False) -> Path:
    """Create deterministic gzip, verify it byte-for-byte, then install it."""

    target = path.with_name(path.name + ".gz")
    temporary = target.with_name(target.name + ".tmp")
    source_digest = hashlib.sha256()
    with path.open("rb") as source, temporary.open("wb") as raw_target:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_target, mtime=0) as compressed:
            while chunk := source.read(1024 * 1024):
                source_digest.update(chunk)
                compressed.write(chunk)
    restored_digest = hashlib.sha256()
    with gzip.open(temporary, "rb") as restored:
        while chunk := restored.read(1024 * 1024):
            restored_digest.update(chunk)
    if source_digest.digest() != restored_digest.digest():
        temporary.unlink(missing_ok=True)
        raise BattleArchiveError("gzip verification did not reproduce the source archive")
    os.replace(temporary, target)
    if remove_original:
        path.unlink()
    return target


class BattleArchiveWriter:
    """Append-only PCB Battle Log 1.0 writer."""

    def __init__(
        self,
        archive_path: Path,
        transcript_path: Path | None,
        header: Mapping[str, Any],
        *,
        exclusive: bool = True,
    ) -> None:
        self.archive_path = archive_path
        self.transcript_path = transcript_path
        self._file = archive_path.open("x" if exclusive else "w", encoding="utf-8", newline="\n")
        self._digest = hashlib.sha256()
        self._next_seq = 0
        self._last_t_ms: int | None = None
        self.finalized = False
        self.transcript_errors = 0
        header_payload = dict(header)
        record: dict[str, Any] = {"seq": 0, "kind": "header"}
        if "summary" in header_payload:
            record["summary"] = header_payload.pop("summary")
        record["t_ms"] = 0
        record.update(header_payload)
        self._append(record, hash_line=True)
        self._refresh_transcript()

    @property
    def next_seq(self) -> int:
        return self._next_seq

    def _append(self, record: Mapping[str, Any], *, hash_line: bool) -> dict[str, Any]:
        if self.finalized:
            raise BattleArchiveError("cannot append after end")
        value = dict(record)
        validate_record(value, expected_seq=self._next_seq)
        t_ms = value["t_ms"]
        if t_ms is not None:
            if self._last_t_ms is not None and t_ms < self._last_t_ms:
                raise BattleArchiveError("known t_ms values must be monotonic")
            self._last_t_ms = t_ms
        try:
            encoded = json.dumps(
                value,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            ) + "\n"
        except (TypeError, ValueError) as exc:
            raise BattleArchiveError(f"record is not valid JSON: {exc}") from exc
        self._file.write(encoded)
        self._file.flush()
        if hash_line:
            self._digest.update(encoded.encode("utf-8"))
        self._next_seq += 1
        return value

    def write(self, kind: str, *, t_ms: int | None, summary: str | None = None, **payload: Any) -> dict[str, Any]:
        record: dict[str, Any] = {"seq": self._next_seq, "kind": kind}
        if summary is not None:
            record["summary"] = summary
        record["t_ms"] = t_ms
        record.update(payload)
        result = self._append(record, hash_line=True)
        self._refresh_transcript()
        return result

    def finalize(
        self,
        *,
        capture_status: str,
        outcome: str = "unknown",
        winner: str | None = None,
        coverage: Mapping[str, Any],
        **payload: Any,
    ) -> dict[str, Any]:
        record = {
            "seq": self._next_seq,
            "kind": "end",
            "t_ms": payload.pop("t_ms", None),
            "capture_status": capture_status,
            "outcome": outcome,
            "winner": winner,
            "coverage": dict(coverage),
            "record_count": self._next_seq + 1,
            "content_sha256": self._digest.hexdigest(),
            **payload,
        }
        result = self._append(record, hash_line=False)
        self.finalized = True
        self._file.close()
        self._refresh_transcript()
        return result

    def close(self) -> None:
        if not self._file.closed:
            self._file.close()

    def _refresh_transcript(self) -> None:
        if self.transcript_path is None:
            return
        try:
            if not self._file.closed:
                self._file.flush()
            write_transcript(self.archive_path, self.transcript_path)
        except (OSError, ValueError, BattleArchiveError):
            # The transcript is a regenerable view and must never invalidate the
            # canonical append-only archive.
            self.transcript_errors += 1
