"""Passive helper ingress from the direct-reader journal.

This module translates ``DirectPolicySource`` helper packets into the
snapshot envelope consumed by ``DirectStreamSnapshotAdapter``. It never
constructs an ``ActionExecutor`` and is the only supported helper path
for live or replayed journal following.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from config.settings import BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS
from config.regulation import REGULATION

from src.battle_helper.observation_adapter import DirectStreamSnapshotAdapter, SnapshotSource, SourceHealth
from src.battle_helper.spec import SpecSnapshot
from src.cv_bridge.direct_backend import (
    DirectJournalTailer,
    failover_reason_from_row,
    is_placeholder_follow_path,
    live_follow_start_offset,
    more_severe_failover,
    resolve_follow_journal_path,
)
from src.battle_helper.own_teams import party_species_from_packet
from src.core.data.roster_profile import roster_species_key
from src.cv_bridge.direct_policy_source import DirectPolicySource
from src.cv_bridge.direct_battle_log import parse_direct_log_event
from src.cv_bridge.direct_text import plain_text

# GUI follow must not ingest an unbounded backlog on one poll: a 10k-row
# catch-up takes ~25s, which both freezes the companion and falsely trips
# follow_stale (15s) before the HUD can paint. helper_packet is also too
# expensive to run on every journal row; emit one envelope per poll.
# A background follower keeps ingesting between GUI ticks so a live match
# cannot stall on the first send-out while the Qt timer is busy painting.
_HELPER_FOLLOW_MAX_ROWS = 256
_HELPER_FOLLOW_CHUNK_ROWS = 64
_HELPER_FOLLOW_BUDGET_S = 0.05
_HELPER_FOLLOW_THREAD_MAX_ROWS = 2048
_HELPER_FOLLOW_THREAD_BUDGET_S = 0.25
# Session death. Torn UTF-8 / one bad jsonl line / transient Frida skips
# must not freeze the HUD for the rest of a match.
_HELPER_FEED_ENDED = frozenset({
    "operator_stop",
    "reader_session_ended",
    "finished_failed",
    "unexpected_detach",
    "interrupted",
    "error",
    "host_error",
    "agent_error",
    "cleanup_error",
    "storage_limit",
    "integrity_failed",
})

_REPLAY_STATE_KEYS = (
    "format_id", "lifecycle_epoch", "battle_identity", "phase", "actives",
    "field", "fainted_species", "mega_used_sides", "preview", "observed_player",
    "player_party", "world_player_slots", "observed_opponent", "text_opponent_slots",
    "observed_speed_order", "world_partial", "world_pending", "match_stage",
    "preview_forms", "blockers", "fail_closed", "integrity_failed", "replacement_slots",
)


def _initial_metadata_fingerprint(events: Path) -> str | None:
    """Read the recorder's early build fingerprint without replaying old battles."""

    try:
        with events.open("rb") as handle:
            for _ in range(256):
                if handle.tell() > 1024 * 1024:
                    break
                line = handle.readline()
                if not line:
                    break
                try:
                    row = json.loads(line)
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if row.get("kind") != "metadata":
                    continue
                payload = row.get("payload")
                fingerprint = payload.get("sha256") if isinstance(payload, Mapping) else None
                if isinstance(fingerprint, str) and re.fullmatch(r"[0-9a-fA-F]{64}", fingerprint):
                    return fingerprint.lower()
    except OSError:
        return None
    return None


def helper_packets_from_journal(
    journal_path: str | Path,
    *,
    clock_mode: str = "replay",
    max_packets: int | None = None,
    language: str = "en",
) -> list[dict[str, Any]]:
    """Replay a journal into helper packets, skipping unusable clones."""

    from .recording_archive import recorded_events_path
    events = recorded_events_path(Path(journal_path))
    if is_placeholder_follow_path(events):
        raise ValueError(
            "direct journal path looks like a placeholder (SESSION / NEW_SESSION); "
            "pass the recorder session directory"
        )
    source = DirectPolicySource(clock_mode=clock_mode, language=language)
    packets: list[dict[str, Any]] = []
    for packet in source.iter_helper_packets(events):
        packets.append(packet)
        if max_packets is not None and len(packets) >= max_packets:
            break
    return packets


@dataclass(frozen=True)
class ReplayBookmark:
    index: int
    label: str


def _replay_marks(journal_path: str | Path, *, language: str = "en") -> tuple[set[int], set[int], dict[int, str]]:
    """Keep battle text transitions; skip successful reader-shutdown packets."""
    from .recording_archive import open_recorded_events

    battle_events: set[int] = set()
    normal_shutdown: set[int] = set()
    labels: dict[int, str] = {}
    with open_recorded_events(Path(journal_path)) as stream:
        for line in stream:
            row = json.loads(line)
            sequence = row.get("sequence")
            if type(sequence) is not int:
                continue
            kind = row.get("kind")
            payload = row.get("payload")
            if not isinstance(payload, Mapping):
                payload = {}
            if kind == "ui_text_candidate" and payload.get("phase") != "initial":
                raw = payload.get("text")
                if isinstance(raw, str):
                    cleaned = plain_text(raw)
                    event = parse_direct_log_event(cleaned, language=language)
                    if event is not None:
                        battle_events.add(sequence)
                        if event.get("type") in {"move", "sent_out", "faint", "mega_evolve"}:
                            labels[sequence] = " ".join(cleaned.split())[:72]
            elif (kind == "operator_stop"
                  or kind == "detached" and payload.get("expected") is True
                  or kind == "finished" and payload.get("failed") is False
                  and payload.get("exit_code") == 0):
                normal_shutdown.add(sequence)
    return battle_events, normal_shutdown, labels


def _replay_bookmarks(
    packets: list[dict[str, Any]], event_labels: Mapping[int, str],
) -> tuple[ReplayBookmark, ...]:
    """Bookmarks refer to compact-step indexes, not raw journal row numbers."""
    marks: list[ReplayBookmark] = []
    previous_stage = ""
    match_number = 0
    seen_stages: set[str] = set()
    for index, packet in enumerate(packets):
        stage = str(packet.get("match_stage") or "")
        # The reader can revise battle_identity within one match. Only a new
        # preview after battle/end is evidence for another match boundary.
        if stage == "preview" and seen_stages.intersection({"battle", "ended"}) and previous_stage != "preview":
            seen_stages.clear()
        if stage == "preview" and stage not in seen_stages:
            if not seen_stages:
                match_number += 1
            marks.append(ReplayBookmark(index, f"Match {match_number}: preview"))
            seen_stages.add(stage)
        elif stage == "battle" and stage not in seen_stages:
            if not seen_stages:
                match_number += 1
            marks.append(ReplayBookmark(index, f"Match {match_number}: battle start"))
            seen_stages.add(stage)
        elif stage == "ended" and stage not in seen_stages:
            marks.append(ReplayBookmark(index, f"Match {max(match_number, 1)}: ended"))
            seen_stages.add(stage)
        sequence = packet.get("sequence")
        if sequence in event_labels and stage == "battle":
            marks.append(ReplayBookmark(index, event_labels[sequence]))
        previous_stage = stage
    return tuple(marks)


def _compact_replay_packets(
    packets: list[dict[str, Any]],
    *,
    battle_events: set[int],
    normal_shutdown: set[int],
) -> list[dict[str, Any]]:
    """Use state changes and battle messages as replay steps, not polling ticks."""
    kept: list[dict[str, Any]] = []
    previous = None
    for packet in packets:
        sequence = packet.get("sequence")
        if sequence in normal_shutdown:
            continue
        state = tuple(packet.get(key) for key in _REPLAY_STATE_KEYS)
        if not kept or state != previous or sequence in battle_events:
            kept.append(packet)
        previous = state
    return kept


def snapshot_from_helper_packet(
    packet: Mapping[str, Any],
    dex,
    *,
    clock=None,
) -> SpecSnapshot | None:
    """Fail closed if the packet is missing timestamps or critical blockers."""

    source_time = packet.get("source_time_ns") if isinstance(packet.get("source_time_ns"), int) else 0
    adapter = DirectStreamSnapshotAdapter(
        lambda: packet,
        dex,
        clock=clock or (lambda: source_time),
        attach_default_own_team=True,
    )
    return adapter.latest()


class DirectJournalSnapshotSource:
    """Recorded journal replay. Pins the helper clock to captured timestamps."""

    def __init__(
        self,
        packets: list[Mapping[str, Any]],
        dex,
        *,
        name: str = "replay:direct_journal",
    ) -> None:
        self._packets = list(packets)
        self.dex = dex
        self.name = name
        self._index = 0
        self.preferred_start_index = 0
        self.bookmarks: tuple[ReplayBookmark, ...] = ()
        self._last: SpecSnapshot | None = None
        self._health = SourceHealth(source=self.name, detail="empty" if not self._packets else "idle")

    def __len__(self) -> int:
        return len(self._packets)

    @property
    def index(self) -> int:
        return self._index

    def latest(self) -> SpecSnapshot | None:
        if not self._packets:
            self._last = None
            self._health = SourceHealth(source=self.name, connected=False, detail="empty journal")
            return None
        packet = self._packets[min(self._index, len(self._packets) - 1)]
        source_time = packet.get("source_time_ns")
        clock_now = source_time if isinstance(source_time, int) else 0
        adapter = DirectStreamSnapshotAdapter(
            lambda: packet,
            self.dex,
            clock=lambda: clock_now,
            attach_default_own_team=True,
        )
        self._last = adapter.latest()
        self._health = adapter.health()
        return self._last

    def advance(self) -> SpecSnapshot | None:
        if self._index + 1 >= len(self._packets):
            return None
        self._index += 1
        return self.latest()

    def seek(self, index: int) -> SpecSnapshot | None:
        if not self._packets:
            self._index = 0
            return self.latest()
        self._index = max(0, min(index, len(self._packets) - 1))
        return self.latest()

    def health(self) -> SourceHealth:
        return self._health


class DirectFollowSnapshotSource:
    """Live journal tail for the helper. Uses the consumption clock. Never taps."""

    def __init__(
        self,
        journal_path: str | Path,
        dex,
        *,
        stale_s: float = 15.0,
        startup_s: float = 20.0,
        max_age_ns: int = BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS,
        max_rows: int = _HELPER_FOLLOW_MAX_ROWS,
        language: str = "en",
    ) -> None:
        if is_placeholder_follow_path(journal_path):
            raise ValueError(
                "direct journal path looks like a placeholder (SESSION / NEW_SESSION); "
                "pass the recorder session directory"
            )
        events = resolve_follow_journal_path(Path(journal_path))
        self.dex = dex
        self.name = f"live:direct:{events.parent.name}"
        self._source = DirectPolicySource(clock_mode="live", language=language)
        self._follow_start_offset = live_follow_start_offset(events)
        self._follow_metadata_fingerprint = (
            _initial_metadata_fingerprint(events) if self._follow_start_offset else None
        )
        self._follow_seeded = False
        self._tailer = DirectJournalTailer(events, start_offset=self._follow_start_offset)
        self._stale_s = float(stale_s)
        self._startup_s = float(startup_s)
        self.max_age_ns = int(max_age_ns)
        self._max_rows = max(1, int(max_rows))
        self._last_packet: dict[str, Any] | None = None
        self._last: SpecSnapshot | None = None
        self._last_sequence: int | None = None
        self._last_epoch: int | None = None
        self._disconnected: str | None = None
        self._health = SourceHealth(source=self.name, connected=False, detail="waiting for journal")
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._follow_loop,
            name="direct-helper-follow",
            daemon=True,
        )
        self._thread.start()

    def __len__(self) -> int:
        return 1

    @property
    def index(self) -> int:
        return 0

    def seek(self, index: int) -> SpecSnapshot | None:
        return self.latest()

    def close(self) -> None:
        self._stop.set()
        thread = getattr(self, "_thread", None)
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
    def latest(self) -> SpecSnapshot | None:
        self._drain(budget_s=_HELPER_FOLLOW_BUDGET_S, max_rows=self._max_rows)
        with self._lock:
            packet = self._last_packet
        if packet is not None and not packet.get("integrity_failed"):
            self._materialize(packet)
        elif packet is not None and packet.get("integrity_failed") and self._last is None:
            return self._disconnect("integrity_failed", packet=packet, integrity_ok=False)
        return self._publish_health()

    def _publish_health(self) -> SpecSnapshot | None:
        packet = self._last_packet if isinstance(self._last_packet, Mapping) else {}
        sequence = packet.get("sequence")
        source_time = packet.get("source_time_ns")
        capture = source_time if isinstance(source_time, int) else None
        seq = int(sequence) if isinstance(sequence, int) else int(self._health.sequence or 0)
        idle = self._tailer.stale(stale_s=self._stale_s)
        waiting = self._tailer.startup_timed_out(startup_s=self._startup_s)
        if self._disconnected:
            self._health = SourceHealth(
                source=self.name,
                connected=False,
                stale=True,
                sequence=seq,
                capture_time_ns=capture,
                integrity_ok=self._disconnected not in {
                    "integrity_failed",
                    "journal_corrupt",
                    "sequence_regression",
                },
                blockers=tuple(str(item) for item in (packet.get("blockers") or ())),
                detail=self._disconnected,
            )
            return self._last
        if self._last is None:
            detail = "waiting for journal" if waiting else "no packet yet"
            self._health = SourceHealth(
                source=self.name,
                connected=False,
                stale=idle or waiting,
                sequence=seq,
                capture_time_ns=capture,
                detail=detail,
            )
            return None
        self._health = SourceHealth(
            source=self.name,
            connected=True,
            stale=idle,
            sequence=seq,
            capture_time_ns=capture,
            integrity_ok=not bool(packet.get("integrity_failed")),
            blockers=tuple(str(item) for item in (packet.get("blockers") or ())),
            detail="accepted" if not idle else "journal idle",
        )
        return self._last

    def _materialize(self, packet: Mapping[str, Any]) -> SpecSnapshot | None:
        epoch = int(packet.get("lifecycle_epoch") or 0)
        sequence = packet.get("sequence")
        if self._last_epoch is not None and epoch < self._last_epoch:
            return self._last
        if (
            self._last_epoch is not None
            and epoch == self._last_epoch
            and isinstance(sequence, int)
            and self._last_sequence is not None
            and sequence < self._last_sequence
        ):
            return self._last
        if sequence == self._last_sequence and self._last is not None:
            return self._last
        source_time = packet.get("source_time_ns")
        # Latest journal envelope is current board state. Wall-clock packet age
        # is not a live-follow reject: catch-up drains would otherwise drop
        # every snapshot before the HUD can paint.
        clock_now = source_time if isinstance(source_time, int) else time.monotonic_ns()
        adapter = DirectStreamSnapshotAdapter(
            lambda: packet,
            self.dex,
            clock=lambda: clock_now,
            max_age_ns=self.max_age_ns,
            attach_default_own_team=True,
        )
        built = adapter.latest()
        if built is None:
            return self._last
        new_board = built.snapshot
        old_board = self._last.snapshot if self._last is not None else None
        if (
            old_board is not None
            and not new_board.actives_for("us")
            and not new_board.actives_for("them")
            and (old_board.actives_for("us") or old_board.actives_for("them"))
            and not _party_replaced_team(packet, self._last)
        ):
            return self._last
        self._last = built
        self._last_sequence = sequence if isinstance(sequence, int) else None
        self._last_epoch = epoch
        return self._last

    def _disconnect(
        self,
        reason: str,
        *,
        packet: Mapping[str, Any] | None = None,
        integrity_ok: bool = True,
    ) -> None:
        self._disconnected = reason
        if reason == "sequence_regression":
            self._last = None
        source_time = packet.get("source_time_ns") if isinstance(packet, Mapping) else None
        self._health = SourceHealth(
            source=self.name,
            connected=False,
            stale=True,
            sequence=int((packet or {}).get("sequence") or 0) if packet else 0,
            capture_time_ns=source_time if isinstance(source_time, int) else None,
            integrity_ok=integrity_ok,
            detail=reason,
        )
        return None

    def health(self) -> SourceHealth:
        return self._health

    def _follow_loop(self) -> None:
        # The UI polls every 400 ms. Batch nearby rows without dropping evidence.
        while not self._stop.wait(0.1):
            if self._disconnected is not None:
                return
            self._drain(
                budget_s=_HELPER_FOLLOW_THREAD_BUDGET_S,
                max_rows=_HELPER_FOLLOW_THREAD_MAX_ROWS,
            )

    def _drain(self, *, budget_s: float, max_rows: int) -> None:
        if not self._lock.acquire(blocking=True, timeout=budget_s):
            return
        try:
            self._drain_locked(budget_s=budget_s, max_rows=max_rows)
        finally:
            self._lock.release()

    def _drain_locked(self, *, budget_s: float, max_rows: int) -> None:
        if self._disconnected is not None:
            return
        deadline = time.perf_counter() + max(0.001, float(budget_s))
        last_result: dict[str, Any] | None = None
        processed = 0
        worst_reason: str | None = None
        limit = max(1, int(max_rows))
        while processed < limit:
            chunk = min(_HELPER_FOLLOW_CHUNK_ROWS, limit - processed)
            rows, io_reason = self._tailer.poll(max_rows=chunk)
            for row in rows:
                if self._follow_start_offset and not self._follow_seeded:
                    first_sequence = row.get("sequence")
                    if type(first_sequence) is int:
                        self._source.seed_live_follow(
                            metadata_fingerprint=self._follow_metadata_fingerprint,
                            first_sequence=first_sequence,
                        )
                    self._follow_seeded = True
                reason = failover_reason_from_row(row)
                if reason and more_severe_failover(worst_reason, reason) == reason:
                    worst_reason = reason
                try:
                    result = self._source.consume_row(row)
                except Exception:
                    if not reason:
                        worst_reason = more_severe_failover(worst_reason, "ingest_error")
                    continue
                if reason or result is None:
                    continue
                self._source._update_display_latches()
                last_result = result
            processed += len(rows)
            if io_reason:
                worst_reason = more_severe_failover(worst_reason, io_reason)
                break
            if len(rows) < chunk:
                break
            if time.perf_counter() >= deadline:
                break
        if last_result is not None:
            packet = self._source.helper_packet(last_result, update_latches=False)
            if packet is not None:
                self._last_packet = packet
        if worst_reason in _HELPER_FEED_ENDED:
            self._disconnected = worst_reason


def _party_replaced_team(packet: Mapping[str, Any], previous: SpecSnapshot) -> bool:
    """True when the live party is no longer the team painted on the last board."""

    named = party_species_from_packet(packet)
    if not named:
        return False
    owned = {roster_species_key(member.species) for member in previous.members}
    owned.discard("")
    if not owned:
        return False
    return not named <= owned


def replay_direct_helper_source(
    journal_path: str | Path,
    dex,
    *,
    max_packets: int | None = None,
    language: str = "en",
) -> SnapshotSource:
    packets = helper_packets_from_journal(
        journal_path,
        clock_mode="replay",
        max_packets=max_packets,
        language=language,
    )
    battle_events, normal_shutdown, event_labels = _replay_marks(journal_path, language=language)
    packets = _compact_replay_packets(
        packets, battle_events=battle_events, normal_shutdown=normal_shutdown,
    )
    verified = [index for index, packet in enumerate(packets)
                if packet.get("format_id") in {REGULATION.singles_format, REGULATION.doubles_format}
                and packet.get("integrity_failed") is not True
                and "format_unverified" not in (packet.get("blockers") or ())]
    if not verified:
        raise ValueError(
            "This journal has no usable battle snapshots. The reader did not verify a "
            "battle format while the match was active. Wait until the LDPlayer status "
            "says connected before starting a new battle, then record again."
        )
    source = DirectJournalSnapshotSource(
        packets,
        dex,
        name=f"replay:direct:{Path(journal_path).name}",
    )
    source.bookmarks = _replay_bookmarks(packets, event_labels)
    source.preferred_start_index = next(
        (index for index in verified if packets[index].get("match_stage") == "battle"),
        verified[0],
    )
    return source
