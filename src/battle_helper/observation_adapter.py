"""Read-only snapshot sources.

Every source produces the same thing — a spec document, converted by
:mod:`src.battle_helper.spec` — so a replayed battle, a manually entered board and
a live feed all travel through one analysis path.

The helper is an observer. Nothing here writes to a tracker, and no adapter may
import or construct the action executor.

Two live adapters exist for the two observation backends:

* :class:`TrackerSnapshotAdapter` reads the existing ``LiveBattleTracker`` state
  that the OCR pipeline already maintains. It is careful about that tracker's
  documented placeholders — opposing HP arrives scaled to ``max_hp = 100``, and a
  bench Pokémon with no memory is filled in at full HP — and downgrades those to
  unknown instead of feeding them to a calculator as facts.
* :class:`DirectStreamSnapshotAdapter` consumes the migrated direct-reader
  stream. The direct-reading migration is running in parallel to this work, so
  the adapter is written against the published shadow contract
  (``DirectTrackerIngest`` / ``project_direct_tracker_shadow``) and fails closed:
  missing ownership, integrity loss or a stale packet produce no snapshot rather
  than a partially real one. Its field mapping needs revalidation when the
  migration reaches its completion gate.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

from config.settings import BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS

from .contracts import BattleSnapshot, Phase
from .dex import ChampionsDex, to_id
from .spec import SpecSnapshot, TeamMember, load_spec_sequence, snapshot_from_spec

# LiveBattleTracker phase strings -> helper phases.
_UI_STATE_TO_PHASE: Mapping[str, Phase] = {
    "UNKNOWN": Phase.UNKNOWN,
    "TEAM_PREVIEW": Phase.TEAM_PREVIEW,
    "TURN_DECISION": Phase.TURN_DECISION,
    "MOVE_SELECTION": Phase.MOVE_SELECTION,
    "TARGET_SELECTION": Phase.TARGET_SELECTION,
    "FORCE_SWITCH": Phase.FORCE_SWITCH,
    "ANIMATION": Phase.ANIMATION,
    "RESULTS": Phase.FINISHED,
}

# FieldState side-condition attributes -> Showdown condition ids.
_SIDE_CONDITION_FIELDS: Mapping[str, str] = {
    "tailwind": "tailwind",
    "reflect": "reflect",
    "light_screen": "lightscreen",
    "aurora_veil": "auroraveil",
    "safeguard": "safeguard",
    "toxic_spikes": "toxicspikes",
}


@dataclass(frozen=True)
class SourceHealth:
    """What the trust strip needs to say about the feed."""

    source: str
    connected: bool = False
    sequence: int = 0
    capture_time_ns: int | None = None
    age_ns: int | None = None
    stale: bool = False
    integrity_ok: bool = True
    blockers: tuple[str, ...] = ()
    detail: str = ""

    def describe(self) -> str:
        if not self.connected:
            return f"{self.source}: not connected"
        age = "unknown age" if self.age_ns is None else f"{self.age_ns / 1e6:.0f} ms old"
        state = "STALE" if self.stale else "live"
        return f"{self.source}: {state}, {age}, seq {self.sequence}"


class SnapshotSource(Protocol):
    """A read-only source of coherent board snapshots."""

    def latest(self) -> SpecSnapshot | None:
        """The newest coherent snapshot, or ``None`` when none is usable."""

    def health(self) -> SourceHealth:
        """Feed status, independent of whether a snapshot is available."""


class SpecSnapshotSource:
    """A source over an in-memory list of specs: manual entry and fixtures."""

    def __init__(self, specs: Sequence[Mapping[str, Any]], dex: ChampionsDex, *, name: str = "manual"):
        self.dex = dex
        self.name = name
        self._specs = list(specs)
        self._index = 0
        self._last: SpecSnapshot | None = None

    def __len__(self) -> int:
        return len(self._specs)

    @property
    def index(self) -> int:
        return self._index

    def latest(self) -> SpecSnapshot | None:
        if not self._specs:
            return None
        position = min(self._index, len(self._specs) - 1)
        self._last = snapshot_from_spec(self._specs[position], self.dex)
        return self._last

    def advance(self) -> SpecSnapshot | None:
        """Step to the next spec; used by replay scrubbing."""
        if self._index + 1 >= len(self._specs):
            return None
        self._index += 1
        return self.latest()

    def seek(self, index: int) -> SpecSnapshot | None:
        self._index = max(0, min(index, len(self._specs) - 1))
        return self.latest()

    def health(self) -> SourceHealth:
        snapshot = self._last.snapshot if self._last else None
        return SourceHealth(
            source=self.name,
            connected=bool(self._specs),
            sequence=snapshot.sequence if snapshot else 0,
            capture_time_ns=snapshot.capture_time_ns if snapshot else None,
            integrity_ok=True,
            detail=f"spec {self._index + 1}/{len(self._specs)}" if self._specs else "empty",
        )


def replay_source(path: Path | str, dex: ChampionsDex) -> SpecSnapshotSource:
    """A replay source over a JSON list, JSON-lines file, or single spec."""
    specs = load_spec_sequence(path)
    return SpecSnapshotSource(specs, dex, name=f"replay:{Path(path).name}")


class TrackerSnapshotAdapter:
    """Snapshots from the existing ``LiveBattleTracker`` board state.

    The tracker is the current single observation owner. This adapter only reads
    it: ``to_battle_log_state()`` returns a copy, and nothing here calls an update
    method or touches the tracker's private state.
    """

    def __init__(
        self,
        tracker: Any,
        dex: ChampionsDex,
        *,
        members: Sequence[TeamMember] = (),
        battle_id: str = "live",
        max_age_ns: int = BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS,
        clock: Callable[[], int] = time.monotonic_ns,
    ):
        self.tracker = tracker
        self.dex = dex
        self.members = tuple(members)
        self.battle_id = battle_id
        self.max_age_ns = max_age_ns
        self.clock = clock
        self._sequence = 0
        self._last_health = SourceHealth(source="live_tracker")

    def latest(self) -> SpecSnapshot | None:
        try:
            state = self.tracker.to_battle_log_state()
        except Exception as exc:  # a broken feed must not take the UI down
            self._last_health = SourceHealth(
                source="live_tracker", connected=False, detail=f"tracker read failed: {exc}"
            )
            return None

        self._sequence += 1
        now = self.clock()
        spec, blockers = self.spec_from_state(
            state,
            ui_state=str(getattr(self.tracker, "last_ui_state", "UNKNOWN")),
            sequence=self._sequence,
            capture_time_ns=now,
        )
        self._last_health = SourceHealth(
            source="live_tracker",
            connected=True,
            sequence=self._sequence,
            capture_time_ns=now,
            age_ns=0,
            stale=False,
            integrity_ok=not blockers,
            blockers=blockers,
        )
        if not spec.get("us") and not spec.get("them"):
            return None
        return snapshot_from_spec(spec, self.dex)

    def health(self) -> SourceHealth:
        return self._last_health

    def spec_from_state(
        self,
        state: Any,
        *,
        ui_state: str = "UNKNOWN",
        sequence: int = 0,
        capture_time_ns: int | None = None,
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        """Convert a ``BattleLogState`` into a spec document."""
        player_side = str(getattr(self.tracker, "player_side", "p1"))
        opponent_side = "p2" if player_side == "p1" else "p1"
        blockers: list[str] = []

        us: dict[str, Any] = {}
        them: dict[str, Any] = {}
        for slot, suffix in (("A", "a"), ("B", "b")):
            ours = self._mon_entry(state, f"{player_side}{suffix}", ours=True, blockers=blockers)
            if ours:
                us[slot] = ours
            theirs = self._mon_entry(state, f"{opponent_side}{suffix}", ours=False, blockers=blockers)
            if theirs:
                them[slot] = theirs

        turn = int(getattr(state, "turn", 0) or 0)
        if turn <= 0:
            # Documented gap: the live CV path does not maintain a turn counter.
            blockers.append("turn_counter_unavailable")

        spec: dict[str, Any] = {
            "battle_id": self.battle_id,
            "sequence": sequence,
            "phase": _UI_STATE_TO_PHASE.get(ui_state, Phase.UNKNOWN).value,
            "capture_time_ns": capture_time_ns,
            "format_id": self.dex.format_id,
            "source": "live_tracker",
            "us": us,
            "them": them,
            "them_preview": list(getattr(self.tracker, "enemy_species", ()) or ()),
            "us_brought": list(getattr(self.tracker, "brought_ally", ()) or ()),
            "field": self._field_spec(state, player_side, opponent_side),
            "blockers": blockers,
            "integrity_ok": not blockers,
        }
        if turn > 0:
            spec["turn"] = turn
        if self.members:
            spec["our_team"] = [
                {
                    "species": member.species,
                    "stat_points": dict(member.spread.values),
                    "nature": member.spread.nature,
                    "item": member.item,
                    "ability": member.ability,
                    "moves": list(member.moves),
                    "tera_type": member.tera_type,
                    "level": member.level,
                }
                for member in self.members
            ]
        return spec, tuple(dict.fromkeys(blockers))

    def _mon_entry(
        self, state: Any, slot_key: str, *, ours: bool, blockers: list[str]
    ) -> dict[str, Any] | None:
        mon = getattr(state, "mons", {}).get(slot_key)
        if mon is None:
            return None
        species = str(getattr(mon, "species", "") or "")
        if not species or to_id(species) in {"", "unknown"}:
            blockers.append(f"species_unknown:{slot_key}")
            return None
        if not getattr(mon, "active", False):
            return None

        entry: dict[str, Any] = {"species": species}
        hp = int(getattr(mon, "hp", 0) or 0)
        max_hp = int(getattr(mon, "max_hp", 0) or 0)
        if getattr(mon, "fainted", False):
            entry["fainted"] = True
        elif ours and max_hp > 0 and max_hp != 100:
            entry["hp"] = hp
            entry["max_hp"] = max_hp
        elif max_hp == 100:
            # The tracker scales an unknown maximum to 100; that is a percentage,
            # not 100 HP, and the helper must not treat it as a maximum.
            entry["hp_percent"] = max(0, min(100, hp))
            if ours:
                blockers.append(f"own_max_hp_unavailable:{slot_key}")
        elif max_hp > 0:
            entry["hp_percent"] = max(0, min(100, round(100.0 * hp / max_hp)))
            blockers.append(f"hp_scale_unverified:{slot_key}")
        else:
            blockers.append(f"hp_unavailable:{slot_key}")

        status = str(getattr(mon, "status", "") or "")
        if status:
            entry["status"] = status
        boosts = dict(getattr(mon, "boosts", {}) or {})
        if boosts:
            entry["boosts"] = boosts
        volatiles = sorted(str(item) for item in (getattr(mon, "volatiles", set()) or set()))
        if volatiles:
            entry["volatiles"] = volatiles
        if getattr(mon, "mega", False):
            entry["mega"] = True

        if ours or getattr(mon, "item_revealed", False):
            item = str(getattr(mon, "item", "") or "")
            entry["item"] = item
        if ours or getattr(mon, "ability_revealed", False):
            ability = str(getattr(mon, "ability", "") or "")
            entry["ability"] = ability

        moves = [str(move) for move in (getattr(mon, "moves", []) or []) if move]
        if moves:
            entry["moves" if ours else "revealed_moves"] = moves
        return entry

    def _field_spec(self, state: Any, player_side: str, opponent_side: str) -> dict[str, Any]:
        field_state = getattr(state, "field", None)
        if field_state is None:
            return {}
        spec: dict[str, Any] = {}
        weather = str(getattr(field_state, "weather", "") or "")
        terrain = str(getattr(field_state, "terrain", "") or "")
        if weather:
            spec["weather"] = {"id": to_id(weather)}
        if terrain:
            spec["terrain"] = {"id": to_id(terrain)}
        trick_room = int(getattr(field_state, "trick_room", 0) or 0)
        if trick_room:
            spec["trick_room"] = {"id": "trickroom", "turns": trick_room if trick_room > 0 else None}
        for side_key, side_id in (("us_side", player_side), ("them_side", opponent_side)):
            payload: dict[str, Any] = {}
            for attribute, condition_id in _SIDE_CONDITION_FIELDS.items():
                value = getattr(field_state, f"{attribute}_{side_id}", 0)
                if value:
                    payload[condition_id] = int(value)
            if payload:
                spec[side_key] = payload
        return spec


@dataclass
class DirectStreamStatus:
    """Everything the direct feed says about its own trustworthiness."""

    sequence: int = 0
    source_time_ns: int | None = None
    lifecycle_epoch: int = 0
    integrity_ok: bool = True
    blockers: tuple[str, ...] = ()
    state_authority: bool = False
    detail: str = ""


class DirectStreamSnapshotAdapter:
    """Snapshots from the migrated direct-memory reader.

    ``read_packet`` returns the migrated shadow/ingest payload. The expected
    shape, which is what the direct-reader work already publishes, is::

        {
          "schema_version": int,
          "sequence": int,                  # strictly increasing
          "lifecycle_epoch": int,
          "source_time_ns": int,
          "integrity_failed": bool,
          "blockers": [str, ...],
          "state_authority": bool,          # False during the migration
          "battle_identity": str,
          "phase": str,                     # helper phase or tracker UI state
          "actives": {                      # keyed "us"/"them" then "A"/"B"
            "us": {"A": {...spec entry...}, "B": {...}},
            "them": {"A": {...}, "B": {...}}
          },
          "field": {...spec field block...},
          "preview": {"them": [species, ...]}
        }

    Because the reader is non-authoritative during the migration, this adapter
    fails closed rather than degrading: integrity loss, an absent sequence, a
    regressed sequence or a stale packet return ``None``. ``state_authority`` is
    deliberately *not* required — the helper only displays analysis, and command
    authority is a separate question — but it is surfaced in the health line so a
    shadow-only feed can never look like a validated one.
    """

    schema_versions_supported = frozenset({1})

    def __init__(
        self,
        read_packet: Callable[[], Mapping[str, Any] | None],
        dex: ChampionsDex,
        *,
        members: Sequence[TeamMember] = (),
        max_age_ns: int = BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS,
        clock: Callable[[], int] = time.monotonic_ns,
        require_state_authority: bool = False,
    ):
        self.read_packet = read_packet
        self.dex = dex
        self.members = tuple(members)
        self.max_age_ns = max_age_ns
        self.clock = clock
        self.require_state_authority = require_state_authority
        self._last_sequence = -1
        self._last_epoch = -1
        self._status = DirectStreamStatus(detail="no packet yet")

    def latest(self) -> SpecSnapshot | None:
        packet = self.read_packet()
        if not packet:
            self._status = DirectStreamStatus(detail="no packet available")
            return None

        version = int(packet.get("schema_version") or 0)
        if version and version not in self.schema_versions_supported:
            self._status = DirectStreamStatus(detail=f"unsupported schema_version {version}", integrity_ok=False)
            return None

        sequence = packet.get("sequence")
        if not isinstance(sequence, int):
            self._status = DirectStreamStatus(detail="packet has no sequence", integrity_ok=False)
            return None
        epoch = int(packet.get("lifecycle_epoch") or 0)
        if epoch < self._last_epoch:
            self._status = DirectStreamStatus(
                sequence=sequence, lifecycle_epoch=epoch, integrity_ok=False, detail="lifecycle epoch regressed"
            )
            return None
        if epoch == self._last_epoch and sequence <= self._last_sequence:
            self._status = DirectStreamStatus(
                sequence=sequence, lifecycle_epoch=epoch, detail="packet is not newer than the last accepted one"
            )
            return None

        blockers = tuple(str(item) for item in (packet.get("blockers") or ()))
        if packet.get("integrity_failed"):
            self._status = DirectStreamStatus(
                sequence=sequence, lifecycle_epoch=epoch, integrity_ok=False, blockers=blockers,
                detail="reader reported integrity loss",
            )
            return None

        source_time = packet.get("source_time_ns")
        age = None
        if isinstance(source_time, int):
            age = max(0, self.clock() - source_time)
            if age > self.max_age_ns:
                self._status = DirectStreamStatus(
                    sequence=sequence, lifecycle_epoch=epoch, blockers=blockers,
                    source_time_ns=source_time, detail=f"packet is {age / 1e6:.0f} ms old",
                )
                return None

        authority = bool(packet.get("state_authority"))
        if self.require_state_authority and not authority:
            self._status = DirectStreamStatus(
                sequence=sequence, lifecycle_epoch=epoch, blockers=blockers, state_authority=False,
                detail="state authority required but not granted",
            )
            return None

        spec = self._spec_from_packet(packet, sequence=sequence, epoch=epoch, source_time_ns=source_time)
        self._last_sequence = sequence
        self._last_epoch = epoch
        self._status = DirectStreamStatus(
            sequence=sequence,
            lifecycle_epoch=epoch,
            source_time_ns=source_time if isinstance(source_time, int) else None,
            integrity_ok=True,
            blockers=blockers,
            state_authority=authority,
            detail="accepted",
        )
        if not spec.get("us") and not spec.get("them"):
            return None
        return snapshot_from_spec(spec, self.dex)

    def health(self) -> SourceHealth:
        status = self._status
        age = None
        if status.source_time_ns is not None:
            age = max(0, self.clock() - status.source_time_ns)
        return SourceHealth(
            source="direct_reader",
            connected=status.detail == "accepted",
            sequence=status.sequence,
            capture_time_ns=status.source_time_ns,
            age_ns=age,
            stale=bool(age is not None and age > self.max_age_ns),
            integrity_ok=status.integrity_ok,
            blockers=status.blockers
            + (() if status.state_authority else ("state_authority_not_granted",)),
            detail=status.detail,
        )

    def _spec_from_packet(
        self,
        packet: Mapping[str, Any],
        *,
        sequence: int,
        epoch: int,
        source_time_ns: Any,
    ) -> dict[str, Any]:
        actives = packet.get("actives") or {}
        spec: dict[str, Any] = {
            "battle_id": str(packet.get("battle_identity") or "direct"),
            "sequence": sequence,
            "lifecycle_epoch": epoch,
            "phase": str(packet.get("phase") or "unknown").lower(),
            "capture_time_ns": self.clock(),
            "source_time_ns": source_time_ns if isinstance(source_time_ns, int) else None,
            "format_id": self.dex.format_id,
            "source": "direct_reader",
            "us": dict(actives.get("us") or {}),
            "them": dict(actives.get("them") or {}),
            "them_preview": list((packet.get("preview") or {}).get("them") or ()),
            "field": dict(packet.get("field") or {}),
            "blockers": list(packet.get("blockers") or ()),
            "integrity_ok": not packet.get("integrity_failed"),
        }
        if isinstance(packet.get("turn"), int):
            spec["turn"] = packet["turn"]
        if self.members:
            spec["our_team"] = [
                {
                    "species": member.species,
                    "stat_points": dict(member.spread.values),
                    "nature": member.spread.nature,
                    "item": member.item,
                    "ability": member.ability,
                    "moves": list(member.moves),
                    "tera_type": member.tera_type,
                    "level": member.level,
                }
                for member in self.members
            ]
        phase = spec["phase"]
        if phase not in {item.value for item in Phase}:
            spec["phase"] = _UI_STATE_TO_PHASE.get(phase.upper(), Phase.UNKNOWN).value
        return spec


@dataclass
class FrozenSource:
    """Wrap a source so the UI can freeze the view without stopping the feed."""

    inner: SnapshotSource
    frozen: bool = False
    _held: SpecSnapshot | None = field(default=None, repr=False)

    def latest(self) -> SpecSnapshot | None:
        if self.frozen:
            return self._held
        self._held = self.inner.latest()
        return self._held

    def freeze(self) -> None:
        if not self.frozen:
            self._held = self._held or self.inner.latest()
        self.frozen = True

    def unfreeze(self) -> None:
        self.frozen = False

    def health(self) -> SourceHealth:
        health = self.inner.health()
        if not self.frozen:
            return health
        return SourceHealth(
            source=health.source,
            connected=health.connected,
            sequence=health.sequence,
            capture_time_ns=health.capture_time_ns,
            age_ns=health.age_ns,
            stale=True,
            integrity_ok=health.integrity_ok,
            blockers=health.blockers + ("view_frozen",),
            detail="frozen view: results describe an earlier board",
        )


def snapshot_or_none(source: SnapshotSource) -> BattleSnapshot | None:
    built = source.latest()
    return built.snapshot if built else None
