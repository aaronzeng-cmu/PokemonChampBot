"""Direct-reader adapter for the PCB Battle Log 1.0 archive.

Native subtitle text is evidence, not an authoritative or replay-ready battle
event.  This adapter therefore retains parsed interpretations as observations
until a separate validator can resolve battle order and persistent identities.
It never applies state or enables input.
"""
from __future__ import annotations

import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from config.regulation import REGULATION
from src.battle_archive import BattleArchiveWriter, compress_archive, validate_archive
from src.cv_bridge.battle_log_parser import parse_ability_item_popup, parse_string
from src.cv_bridge.direct_text import plain_text

_SKIP_PHASES = frozenset({"initial"})
_SKIP_SUBSTRINGS = ("this move",)
_CHOICE_LOCK = re.compile(
    r"The (Choice (?:Scarf|Band|Specs)) only allows the use of (.+?)!"
)
_HEALTH_KINDS = {
    "sequence_gap": ("gap", "source_sequence_gap"),
    "overflow": ("gap", "source_overflow"),
    "detached": ("gap", "source_disconnected"),
    "storage_limit": ("gap", "storage_limit"),
    "agent_error": ("degraded", "source_error"),
    "invalid_message": ("degraded", "invalid_source_message"),
    "host_error": ("degraded", "recorder_host_error"),
    "cleanup_error": ("degraded", "recorder_cleanup_error"),
}


def parse_direct_log_event(text: str, *, language: str = "en") -> dict[str, Any] | None:
    from .game_language import canonical_game_text
    text = canonical_game_text(text, language)
    cleaned = (
        str(text or "")
        .replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("`", "'")
    )
    restriction = _CHOICE_LOCK.fullmatch(cleaned)
    if restriction:
        return {
            "type": "action_restriction",
            "reason": "choice_lock",
            "item_name": restriction[1],
            "allowed_move_name": restriction[2],
            "target": None,
            "ownership": "unresolved",
        }
    event = parse_string(cleaned, raw=True)
    if event is not None:
        return event
    return parse_ability_item_popup(cleaned)


def _ident(event: Mapping[str, Any], key: str) -> str:
    name = event.get(f"{key}_name") or event.get(key) or ""
    side = "p2:" if event.get("is_opponent") else "p1:"
    return f"{side}{name}" if name else side.rstrip(":")


def protocol_line(event: Mapping[str, Any] | None) -> str | None:
    """Render one parser event as a Showdown-like protocol line."""

    if not isinstance(event, Mapping):
        return None
    kind = event.get("type")
    if kind == "move":
        return f"|move|{_ident(event, 'user')}|{event.get('move') or ''}"
    if kind == "protect":
        return f"|-singleturn|{_ident(event, 'target')}|Protect"
    if kind == "protect_fail":
        return "|-fail|Protect"
    if kind == "weather":
        weather = event.get("weather") or "none"
        return f"|-weather|{weather}"
    if kind == "terrain":
        terrain = event.get("terrain") or ""
        return f"|-fieldend|terrain" if terrain == "" else f"|-fieldstart|{terrain}"
    if kind == "field_effect":
        effect = event.get("effect") or ""
        active = event.get("active")
        if not effect:
            return None
        return f"|-fieldstart|{effect}" if active else f"|-fieldend|{effect}"
    if kind == "side_condition":
        condition = event.get("condition") or ""
        side = "p2" if event.get("is_opponent") else "p1"
        if not condition:
            return None
        prefix = "-sidestart" if event.get("active") is not False else "-sideend"
        return f"|{prefix}|{side}|{condition}"
    if kind == "volatile":
        volatile = event.get("volatile") or ""
        if not volatile:
            return None
        prefix = "-start" if event.get("active") is not False else "-end"
        return f"|{prefix}|{_ident(event, 'target')}|{volatile}"
    if kind == "status":
        status = event.get("status") or ""
        if event.get("active") is False:
            return f"|-curestatus|{_ident(event, 'target')}|{status}"
        return f"|-status|{_ident(event, 'target')}|{status}"
    if kind == "faint":
        target = event.get("target_name") or event.get("target")
        if not target and isinstance(event.get("targets"), list) and event["targets"]:
            target = event["targets"][0].get("name") or event["targets"][0].get("species")
        return f"|faint|{target or ''}"
    if kind == "sent_out":
        names = event.get("species_names") or event.get("species") or []
        if isinstance(names, list):
            names = " & ".join(str(name) for name in names)
        side = "p2" if event.get("is_opponent") else "p1"
        return f"|switch|{side}|{names}"
    if kind == "switch_out":
        ident = (
            _ident(event, "user")
            if event.get("user_name") or event.get("user")
            else _ident(event, "target")
        )
        return f"|switch|{ident}|out"
    if kind == "ability_item":
        ability = event.get("ability")
        item = event.get("item")
        target = _ident(event, "target") if event.get("target") or event.get("target_name") else _ident(event, "user")
        if ability:
            return f"|-ability|{target}|{ability}"
        if item:
            return f"|-item|{target}|{item}"
        return None
    if kind == "mega_evolve":
        ident = (
            _ident(event, "target")
            if event.get("target_name") or event.get("target")
            else _ident(event, "user")
        )
        stone = event.get("stone") or ""
        return f"|-mega|{ident}|{stone}"
    if kind == "move_failure":
        return f"|-fail|{event.get('move') or ''}"
    if kind == "flavor":
        return f"|-message|{event.get('kind') or ''}"
    if kind == "action_restriction":
        return f"|cant|{event.get('allowed_move_name') or ''}|choice_lock"
    return None


class DirectBattleLogWriter:
    """Deduplicate direct evidence into one conservative PCB archive."""

    def __init__(
        self,
        archive_path: Path,
        transcript_path: Path | None = None,
        *,
        exclusive: bool = True,
        archive_id: str | None = None,
        battle_id: str | None = None,
        session_id: str | None = None,
        source_epoch: str | None = None,
        recorded_format: str = "unknown",
        game_version: str | None = None,
        build: str | None = None,
        producer_version: str = "1",
        producer_revision: str | None = None,
        agent_sha256: str | None = None,
        capture_started_ns: int | None = None,
        created_utc: str | None = None,
        compress_on_close: bool = False,
        remove_uncompressed: bool = False,
    ) -> None:
        if recorded_format not in {"unknown", "singles", "doubles"}:
            raise ValueError("recorded_format must be unknown, singles, or doubles")
        self.archive_path = archive_path
        self.transcript_path = transcript_path
        self.compressed_path: Path | None = None
        self.compression_error: str | None = None
        self._compress_on_close = compress_on_close
        self._remove_uncompressed = remove_uncompressed
        self._clock_origin_ns = capture_started_ns
        self._live_clock = capture_started_ns is not None
        self._last_t_ms: int | None = None
        self.source_id = "direct-1"
        session_id = session_id or uuid.uuid4().hex
        archive_id = archive_id or uuid.uuid4().hex
        battle_id = battle_id or f"direct-{session_id}"
        source_epoch = source_epoch or session_id
        source_descriptor = {
            "type": "direct",
            "version": producer_version,
            "epoch": source_epoch,
            "clock": "host-monotonic-ns mapped to archive elapsed milliseconds",
        }
        if agent_sha256 is not None:
            source_descriptor["agent_sha256"] = agent_sha256
        header = {
            "summary": "Passive direct-reader capture viewed as Player 1.",
            "schema": "pcb.battle",
            "version": "1.0",
            "archive_id": archive_id,
            "battle_id": battle_id,
            "session_id": session_id,
            "created_utc": created_utc or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "producer": {
                "name": "pokemonchampbot-direct-recorder",
                "version": producer_version,
                "revision": producer_revision,
            },
            "format": {
                "game": "pokemon-champions",
                "game_version": game_version,
                "build": build,
                "gametype": None if recorded_format == "unknown" else recorded_format,
                "regulation": REGULATION.display,
                "showdown_format_id": (
                    REGULATION.singles_format if recorded_format == "singles"
                    else REGULATION.doubles_format if recorded_format == "doubles"
                    else None
                ),
                "format_basis": "operator_annotation" if recorded_format != "unknown" else "unverified",
                "dex_revision": None,
                "rules": None,
            },
            "perspective": {"viewpoint": "p1", "local_side": "p1"},
            "visibility": "p1",
            "sources": {self.source_id: source_descriptor},
            "required_features": [],
            "capabilities": {
                "state_authority": False,
                "command_ready": False,
                "control_enabled": False,
            },
            "rendering": {
                "language": "en",
                "viewpoint": "p1",
                "renderer": "pcb-battle-transcript-v1",
            },
        }
        self._archive = BattleArchiveWriter(
            archive_path,
            transcript_path,
            header,
            exclusive=exclusive,
        )
        self._last_key: tuple[Any, ...] | None = None
        self._closed = False
        self._capture_status = "partial"
        self._known_gaps: list[str] = [
            "battle_start_not_observed",
            "battle_end_not_observed",
            "battle_boundaries_unobserved",
        ]
        self.emitted = 0
        self.skipped = 0
        self.unparsed = 0
        self.health_records = 0

    def _elapsed_ms(self, row: Mapping[str, Any]) -> int | None:
        source_ns = row.get("host_monotonic_ns")
        if not isinstance(source_ns, int) or isinstance(source_ns, bool) or source_ns < 0:
            return None
        if self._clock_origin_ns is None:
            self._clock_origin_ns = source_ns
        if source_ns < self._clock_origin_ns:
            return None
        elapsed = (source_ns - self._clock_origin_ns) // 1_000_000
        self._last_t_ms = elapsed
        return elapsed

    def _write_health(self, row: Mapping[str, Any]) -> dict[str, Any] | None:
        kind = row.get("kind")
        payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
        if kind == "detached" and payload.get("expected") is True:
            return None
        health = _HEALTH_KINDS.get(str(kind))
        if health is None:
            return None
        status, reason = health
        if reason not in self._known_gaps:
            self._known_gaps.append(reason)
        self.health_records += 1
        self.emitted += 1
        return self._archive.write(
            "health",
            summary=f"[Capture gap] {reason.replace('_', ' ')}.",
            t_ms=self._elapsed_ms(row),
            source=self.source_id,
            status=status,
            reason=reason,
            interval=None,
            lost_count=None,
            evidence={"source": self.source_id, "seq": row.get("sequence")},
        )

    def consume_row(self, row: Mapping[str, Any]) -> dict[str, Any] | None:
        health = self._write_health(row)
        if health is not None:
            return health
        if row.get("kind") == "finished":
            payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
            if payload.get("failed") or payload.get("exit_code") not in {None, 0}:
                self._capture_status = "aborted"
                if "recorder_failed" not in self._known_gaps:
                    self._known_gaps.append("recorder_failed")
            return None
        if row.get("kind") != "ui_text_candidate":
            return None
        payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
        phase = payload.get("phase")
        if phase in _SKIP_PHASES:
            self.skipped += 1
            return None
        raw = payload.get("text")
        if not isinstance(raw, str) or not raw:
            return None
        text = plain_text(raw)
        if not text or any(part in text.lower() for part in _SKIP_SUBSTRINGS):
            self.skipped += 1
            return None
        event = parse_direct_log_event(text)
        key = (payload.get("object"), text)
        if key == self._last_key:
            self.skipped += 1
            return None
        self._last_key = key
        if event is None:
            assessment = "observed"
            reason = "unparsed_subtitle"
            summary = f'[Observed subtitle] "{text}"'
            self.unparsed += 1
        else:
            assessment = "candidate"
            reason = "subtitle_only_not_archivally_validated"
            summary = f'[Candidate] Subtitle: "{text}"'
        data: dict[str, Any] = {
            "text": text,
            "interpretation": event,
            "capture": {
                "object": payload.get("object"),
                "phase": phase,
            },
        }
        self.emitted += 1
        return self._archive.write(
            "observation",
            summary=summary,
            t_ms=self._elapsed_ms(row),
            source=self.source_id,
            topic="subtitle",
            assessment=assessment,
            reason=reason,
            data=data,
            evidence={"source": self.source_id, "seq": row.get("sequence")},
        )

    def close(self) -> None:
        if self._closed:
            return
        self._archive.finalize(
            capture_status=self._capture_status,
            outcome="unknown",
            winner=None,
            coverage={
                "start_seen": False,
                "end_seen": False,
                "known_gaps": self._known_gaps,
            },
            t_ms=self._end_time_ms(),
            unknown_event_count=self.unparsed,
        )
        validate_archive(self.archive_path, allow_open=False)
        if self._compress_on_close:
            try:
                self.compressed_path = compress_archive(
                    self.archive_path,
                    remove_original=self._remove_uncompressed,
                )
                validate_archive(self.compressed_path, allow_open=False)
            except (OSError, ValueError) as exc:
                self.compression_error = f"{type(exc).__name__}: {exc}"
        self._closed = True

    def _end_time_ms(self) -> int | None:
        if not self._live_clock or self._clock_origin_ns is None:
            return self._last_t_ms
        now = time.monotonic_ns()
        if now < self._clock_origin_ns:
            return None
        return (now - self._clock_origin_ns) // 1_000_000

    def summary(self) -> dict[str, Any]:
        return {
            "emitted": self.emitted,
            "skipped": self.skipped,
            "unparsed": self.unparsed,
            "health_records": self.health_records,
            "archive": str(self.archive_path) if self.archive_path.exists() else None,
            "compressed_archive": str(self.compressed_path) if self.compressed_path else None,
            "compression_error": self.compression_error,
            "transcript": str(self.transcript_path) if self.transcript_path else None,
            "state_authority": False,
            "command_ready": False,
        }


def export_journal(session: Path) -> dict[str, Any]:
    """Write a PCB Battle Log 1.0 archive beside an existing direct journal."""

    manifest_path = session / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    package_lines = manifest.get("package_metadata") if isinstance(manifest.get("package_metadata"), list) else []

    def package_value(prefix: str) -> str | None:
        line = next((str(value) for value in package_lines if str(value).startswith(prefix + "=")), None)
        if line is None:
            return None
        return line.split("=", 1)[1].split()[0]

    writer = DirectBattleLogWriter(
        session / "battle.pcb.jsonl",
        session / "battle.txt",
        exclusive=False,
        session_id=manifest.get("session_id"),
        source_epoch=manifest.get("session_id"),
        game_version=package_value("versionName"),
        build=package_value("versionCode"),
        producer_version=str(manifest.get("recorder_version") or manifest.get("bridge_version") or "1"),
        producer_revision=None,
        agent_sha256=manifest.get("agent_sha256"),
        compress_on_close=True,
        remove_uncompressed=True,
    )
    try:
        with (session / "events.jsonl").open(encoding="utf-8") as source:
            for line in source:
                writer.consume_row(json.loads(line))
    finally:
        writer.close()
    return writer.summary()
