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

from config.settings import BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS, ROOT_DIR, SINGLES_BATTLE_FORMAT
from config.regulation import REGULATION

from .contracts import BattleSnapshot, Phase
from .dex import ChampionsDex, get_dex, to_id
from .formats import SUPPORTED
from .own_teams import is_imported_team_path, match_recent_own_team, party_species_from_packet, recent_own_team_pastes
from .spec import SpecSnapshot, TeamMember, load_spec_sequence, load_team_paste, snapshot_from_spec
from .stats import final_stats
from src.core.data.roster_profile import roster_species_key
from src.core.data.species_forms import (
    public_form_alternatives,
    resolve_public_form,
    resolve_public_form_from_types,
)

from config.helper_paths import own_team_file
DEFAULT_HELPER_OWN_TEAM_FILE = own_team_file()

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
_DIRECT_CRITICAL_BLOCKERS = frozenset({
    "ocr_direct_conflict",
    "clone_invalidated",
    "resolver_requires_reset",
    "integrity_failed",
    "sequence_regression",
    "source_time_regression",
    "metadata_fingerprint_mismatch",
    "transport_terminal",
    "format_unverified",
})
_WORLD_CONTRACT_BLOCKERS = frozenset({
    "world_graph_unavailable",
})
_FIELD_ABILITIES: Mapping[str, tuple[str, ...]] = {
    "psychicterrain": ("psychicsurge",),
    "electricterrain": ("electricsurge", "hadronengine"),
    "grassyterrain": ("grassysurge",),
    "mistyterrain": ("mistysurge",),
    "sandstorm": ("sandstream",),
    "snowscape": ("snowwarning",),
    "sunnyday": ("drought", "orichalcumpulse"),
    "raindance": ("drizzle",),
}


def _packet_fainted_species(raw: Any) -> dict[str, list[str]]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, list[str]] = {}
    for side in ("us", "them"):
        names = raw.get(side) or ()
        keys = [
            roster_species_key(item) or to_id(item)
            for item in names
            if item
        ]
        if keys:
            out[side] = list(dict.fromkeys(keys))
    return out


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

        if getattr(mon, "item_absent", False):
            entry["item_absent"] = True
        else:
            item = str(getattr(mon, "item", "") or "")
            if ours:
                if item:
                    entry["item"] = item
            elif getattr(mon, "item_revealed", False):
                if item:
                    entry["item"] = item
                else:
                    entry["item_absent"] = True
        if ours or getattr(mon, "ability_revealed", False):
            ability = str(getattr(mon, "ability", "") or "")
            if ability:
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
        own_team_file: Path | str | None = None,
        attach_default_own_team: bool = False,
        max_age_ns: int = BATTLE_HELPER_MAX_SNAPSHOT_AGE_NS,
        clock: Callable[[], int] = time.monotonic_ns,
        require_state_authority: bool = False,
    ):
        self.read_packet = read_packet
        self.dex = dex
        self.members = tuple(members)
        self._search_recent_teams = bool(attach_default_own_team and own_team_file is None)
        if own_team_file is None and attach_default_own_team and DEFAULT_HELPER_OWN_TEAM_FILE.is_file():
            own_team_file = DEFAULT_HELPER_OWN_TEAM_FILE
        self.own_team_file = Path(own_team_file) if own_team_file else None
        self._matched_team_file: Path | None = self.own_team_file
        self._party_species: set[str] = set()
        self._party_battle: str | None = None
        self._party_format: str | None = None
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
        declared_format = packet.get("format_id")
        if declared_format and declared_format not in SUPPORTED:
            self._status = DirectStreamStatus(
                sequence=sequence, lifecycle_epoch=epoch, integrity_ok=False, blockers=blockers,
                detail=f"unsupported reader format {declared_format}",
            )
            return None
        if packet.get("integrity_failed"):
            self._status = DirectStreamStatus(
                sequence=sequence, lifecycle_epoch=epoch, integrity_ok=False, blockers=blockers,
                detail="reader reported integrity loss",
            )
            return None
        # stale_active_faint is a tap/policy legality warning. The helper HUD
        # still needs the latched board after a KO, or the later half of a
        # battle freezes on the last pre-faint snapshot.
        critical = tuple(code for code in blockers if code in _DIRECT_CRITICAL_BLOCKERS)
        if critical:
            self._status = DirectStreamStatus(
                sequence=sequence, lifecycle_epoch=epoch, integrity_ok=False, blockers=blockers,
                detail="direct clone is fail-closed: " + ",".join(critical[:4]),
            )
            return None

        source_time = packet.get("source_time_ns")
        if not isinstance(source_time, int):
            self._status = DirectStreamStatus(
                sequence=sequence, lifecycle_epoch=epoch, integrity_ok=False, blockers=blockers,
                detail="packet has no source_time_ns",
            )
            return None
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

        if declared_format and declared_format != self.dex.format_id:
            try:
                self.dex = get_dex(format_id=declared_format)
            except (OSError, ValueError, RuntimeError) as exc:
                self._status = DirectStreamStatus(
                    sequence=sequence, lifecycle_epoch=epoch, integrity_ok=False, blockers=blockers,
                    detail=f"cannot load reader format {declared_format}: {exc}",
                )
                return None

        spec = self._spec_from_packet(packet, sequence=sequence, epoch=epoch, source_time_ns=source_time)
        self._last_sequence = sequence
        self._last_epoch = epoch
        world_pending = bool(spec.get("world_pending"))
        self._status = DirectStreamStatus(
            sequence=sequence,
            lifecycle_epoch=epoch,
            source_time_ns=source_time if isinstance(source_time, int) else None,
            integrity_ok=True,
            blockers=tuple(spec.get("blockers") or blockers),
            state_authority=authority,
            detail="world data pending" if world_pending else "accepted",
        )
        return snapshot_from_spec(spec, self.dex)

    def health(self) -> SourceHealth:
        status = self._status
        age = None
        if status.source_time_ns is not None:
            age = max(0, self.clock() - status.source_time_ns)
        return SourceHealth(
            source="direct_reader",
            connected=status.detail in {"accepted", "world data pending"},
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
        self._select_matched_team(packet)
        actives = packet.get("actives") or {}
        blockers = [str(item) for item in (packet.get("blockers") or ())]
        for item in packet.get("fail_closed") or ():
            code = str(item)
            if code not in blockers:
                blockers.append(code)
        field = dict(packet.get("field") or {})
        world_partial = bool(packet.get("world_partial"))
        world_pending = bool(packet.get("world_pending"))
        slots = packet.get("world_player_slots")
        has_player_slots = isinstance(slots, Mapping) and any(
            isinstance(slots.get(label), Mapping)
            and str(slots[label].get("species") or "").strip()
            for label in ("A", "B")
        )
        if not has_player_slots:
            world_pending = world_pending or any(
                code in _WORLD_CONTRACT_BLOCKERS for code in blockers
            )
        if world_pending and not world_partial:
            field = {}
        elif world_partial or world_pending:
            field = {
                key: value
                for key, value in field.items()
                if key in {"weather", "terrain", "trick_room", "pseudo_weather"}
            }
        spec: dict[str, Any] = {
            "battle_id": str(packet.get("battle_identity") or "direct"),
            "sequence": sequence,
            "lifecycle_epoch": epoch,
            "phase": str(packet.get("phase") or "unknown").lower(),
            "replacement_slots": list(packet.get("replacement_slots") or ()),
            "capture_time_ns": self.clock(),
            "source_time_ns": source_time_ns if isinstance(source_time_ns, int) else None,
            "format_id": self.dex.format_id,
            "source": "direct_reader",
            "us": dict(actives.get("us") or {}),
            "them": dict(actives.get("them") or {}),
            # Memory packets do not fill opponent preview. Do not invent a roster.
            "them_preview": [],
            "field": field,
            "blockers": blockers,
            "integrity_ok": not packet.get("integrity_failed"),
            "world_pending": world_pending,
            "match_stage": str(packet.get("match_stage") or "waiting"),
            "fainted_species": _packet_fainted_species(packet.get("fainted_species")),
            "mega_used_sides": [side for side in (packet.get("mega_used_sides") or ())
                                 if side in {"us", "them"}],
            "observed_speed_order": [
                dict(row)
                for row in (packet.get("observed_speed_order") or ())
                if isinstance(row, Mapping)
            ],
        }
        preview_forms = packet.get("preview_forms") or {}
        if isinstance(preview_forms, Mapping) and spec["them"]:
            for label, original in tuple(spec["them"].items()):
                if not isinstance(original, Mapping):
                    continue
                species_id = to_id(original.get("species"))
                alternatives = public_form_alternatives(species_id, dex=self.dex)
                hinted = to_id(preview_forms.get(species_id))
                if hinted not in alternatives:
                    continue
                stronger = resolve_public_form(
                    species_id, ability=original.get("ability") or "",
                    moves=original.get("revealed_moves") or (), candidate_forms=alternatives,
                )
                if stronger not in alternatives and original.get("types"):
                    stronger = resolve_public_form_from_types(
                        species_id, original["types"], candidate_forms=alternatives, dex=self.dex,
                    )
                if stronger not in alternatives:
                    spec["them"][label] = {
                        **original, "species": hinted, "species_candidates": [],
                    }
        clone_us = dict(actives.get("us") or {})
        world_slotted = self._world_slot_entries(packet.get("world_player_slots") or {})
        if world_slotted:
            spec["us"] = self._join_player_slots(world_slotted, clone_us)
        elif clone_us:
            spec["us"] = clone_us
        if not spec.get("them"):
            them_slotted = self._text_opponent_slot_entries(
                packet.get("text_opponent_slots") or {},
                field=field,
                preview_forms=packet.get("preview_forms") or {},
            )
            if them_slotted:
                spec["them"] = them_slotted
            else:
                them_unslotted = self._opponent_unslotted_entries(packet.get("observed_opponent") or ())
                if them_unslotted:
                    spec["them_unslotted"] = them_unslotted
        if not spec.get("us"):
            unslotted = self._unslotted_entries(packet.get("observed_player") or ())
            if unslotted:
                spec["us_unslotted"] = unslotted
        if world_pending:
            spec.setdefault("fields_missing", [])
            if "world_data_pending" not in spec["fields_missing"]:
                spec["fields_missing"] = list(spec.get("fields_missing") or ()) + ["world_data_pending"]
        if isinstance(packet.get("turn"), int):
            spec["turn"] = packet["turn"]
        team_path = self._matched_team_file if self._search_recent_teams else self.own_team_file
        if team_path is not None and team_path.is_file():
            spec["our_team_file"] = str(team_path)
            spec["our_stat_system"] = "champions_points"
            selected_format = packet.get("format_id")
            if selected_format not in (SINGLES_BATTLE_FORMAT, REGULATION.doubles_format):
                selected_format = REGULATION.doubles_format
            team_name = ("current" if team_path == own_team_file(selected_format) else
                         "imported" if is_imported_team_path(team_path) else team_path.stem[:24])
            qualifier = " (pending party)" if not self._party_species and self._search_recent_teams else ""
            spec["notes"] = [f"saved_team:{team_name}{qualifier}"]
        elif self._search_recent_teams:
            spec["notes"] = ["saved_team:unresolved" if self._party_species else "saved_team:pending party"]
        elif self.members and not self._search_recent_teams:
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
        if not spec.get("us") and (
            "stable_battle_slot_mapping_unavailable" in blockers
            or "complete_player_roster_unavailable" in blockers
        ):
            spec.setdefault("fields_missing", [])
            if "player_slots_unresolved" not in spec["fields_missing"]:
                spec["fields_missing"] = list(spec.get("fields_missing") or ()) + ["player_slots_unresolved"]
        phase = spec["phase"]
        if phase not in {item.value for item in Phase}:
            spec["phase"] = _UI_STATE_TO_PHASE.get(phase.upper(), Phase.UNKNOWN).value
        return spec

    def _world_slot_entries(self, slots: Any) -> dict[str, dict[str, Any]]:
        """Player A/B from world array indices 1/2 after a unique live-team match."""

        if not isinstance(slots, Mapping):
            return {}
        filled: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        for label in ("A", "B"):
            entries = self._unslotted_entries([slots.get(label)])
            if len(entries) != 1:
                continue
            species = to_id(entries[0]["species"])
            if not species or species in seen:
                continue
            seen.add(species)
            filled[label] = entries[0]
        return filled

    def _join_player_slots(
        self, world: Mapping[str, Mapping[str, Any]], clone: Mapping[str, Any]
    ) -> dict[str, dict[str, Any]]:
        clone_by: dict[str, Mapping[str, Any]] = {}
        for payload in clone.values():
            if not isinstance(payload, Mapping):
                continue
            key = roster_species_key(to_id(payload.get("species") or ""))
            if key:
                clone_by[key] = payload
        filled: dict[str, dict[str, Any]] = {}
        for label, row in world.items():
            merged = dict(row)
            extra = clone_by.get(roster_species_key(to_id(row.get("species") or "")))
            if extra:
                for key in ("item", "ability", "status"):
                    if key == "item" and merged.get("item_absent"):
                        continue
                    if not merged.get(key) and extra.get(key):
                        merged[key] = extra[key]
                if extra.get("mega"):
                    merged["mega"] = True
                if not merged.get("boosts") and extra.get("boosts"):
                    merged["boosts"] = dict(extra["boosts"])
                if extra.get("moves") and not merged.get("moves"):
                    merged["moves"] = list(extra["moves"])
            filled[label] = merged
        return filled

    def _ability_name_ids(self, species: str) -> set[str]:
        names: set[str] = set()
        tried: set[str] = set()
        key = roster_species_key(species)
        candidates = [species, to_id(species), key]
        if key:
            candidates.extend((f"{key}m", f"{key}f"))
        for name in candidates:
            token = str(name or "").strip()
            if not token or token in tried:
                continue
            tried.add(token)
            names.update(to_id(item) for item in self.dex.species_ability_names(token))
        return names

    def _impute_ability(self, species: str, field: Mapping[str, Any] | None) -> str:
        names = self._ability_name_ids(species)
        raw = field or {}
        terrain = raw.get("terrain")
        weather = raw.get("weather")
        terrain_id = to_id(terrain.get("id") if isinstance(terrain, Mapping) else terrain)
        weather_id = to_id(weather.get("id") if isinstance(weather, Mapping) else weather)
        for effect_id in (terrain_id, weather_id):
            candidates = [
                ability for ability in _FIELD_ABILITIES.get(effect_id, ()) if ability in names
            ]
            if len(candidates) == 1:
                return candidates[0]
        return ""

    def _text_opponent_slot_entries(
        self, slots: Any, *, field: Mapping[str, Any] | None = None,
        preview_forms: Mapping[str, str] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Opponent A/B from native send-out order. Never matched to the live team."""

        if not isinstance(slots, Mapping):
            return {}
        filled: dict[str, dict[str, Any]] = {}
        seen: set[str] = set()
        for label in ("A", "B"):
            row = slots.get(label)
            if not isinstance(row, Mapping):
                continue
            species = str(row.get("species") or "").strip()
            if not species:
                continue
            try:
                self.dex.require_species(to_id(species))
            except KeyError:
                continue
            species_id = to_id(species)
            alternatives = tuple(
                str(item)
                for item in (row.get("species_candidates") or public_form_alternatives(species_id, dex=self.dex))
                if self.dex.species(item) is not None
            )
            resolved_form = resolve_public_form(
                species_id,
                ability=row.get("ability") or "",
                moves=row.get("revealed_moves") or (),
                candidate_forms=alternatives,
            )
            if resolved_form not in alternatives and row.get("types"):
                resolved_form = resolve_public_form_from_types(
                    species_id, row["types"], candidate_forms=alternatives, dex=self.dex
                )
            if resolved_form not in alternatives and alternatives:
                hinted = to_id((preview_forms or {}).get(species_id))
                if hinted in alternatives:
                    resolved_form = hinted
            if alternatives and resolved_form in alternatives:
                species = str(resolved_form)
                species_id = to_id(species)
                alternatives = ()
            roster_key = roster_species_key(species_id) or species_id
            if not species_id or roster_key in seen:
                continue
            seen.add(roster_key)
            entry: dict[str, Any] = {
                "species": species,
                "label": str(row.get("label") or species),
                "fainted": bool(row.get("fainted")),
            }
            if alternatives:
                entry["species_candidates"] = list(alternatives)
            current = str(row.get("current_species") or "").strip()
            if current:
                try:
                    self.dex.require_species(to_id(current))
                    entry["current_species"] = current
                except KeyError:
                    pass
            if row.get("mega"):
                entry["mega"] = True
            if type(row.get("hp_percent")) is int:
                entry["hp_percent"] = row["hp_percent"]
            elif type(row.get("hp")) is int and type(row.get("max_hp")) is int:
                entry["hp"] = row["hp"]
                entry["max_hp"] = row["max_hp"]
            if row.get("types"):
                entry["types"] = [str(item) for item in row["types"] if item]
            if row.get("ability"):
                entry["ability"] = str(row["ability"])
            else:
                imputed = self._impute_ability(species, field)
                if not imputed and current:
                    imputed = self._impute_ability(current, field)
                if imputed:
                    entry["ability"] = imputed
            if row.get("item_absent"):
                entry["item_absent"] = True
            elif row.get("item"):
                entry["item"] = str(row["item"])
            if row.get("revealed_items"):
                entry["revealed_items"] = [str(item) for item in row["revealed_items"] if item]
            if row.get("volatiles"):
                entry["volatiles"] = [str(item) for item in row["volatiles"] if item]
            if row.get("boosts"):
                entry["boosts"] = dict(row["boosts"])
            if row.get("revealed_moves"):
                entry["revealed_moves"] = [str(item) for item in row["revealed_moves"] if item]
            native_identity = row.get("native_identity_candidate")
            if (
                isinstance(native_identity, Mapping)
                and native_identity.get("identity_authority") is False
                and native_identity.get("semantic_mapping_reviewed") is False
            ):
                entry["native_identity_candidate"] = dict(native_identity)
            filled[label] = entry
        return filled

    def _opponent_unslotted_entries(self, observed: Sequence[Any]) -> list[dict[str, Any]]:
        """HUD names and percents. Never matched against the live team paste."""

        entries: list[dict[str, Any]] = []
        for row in observed:
            if not isinstance(row, Mapping):
                continue
            species = str(row.get("species") or "").strip()
            if not species:
                continue
            try:
                self.dex.require_species(to_id(species))
            except KeyError:
                continue
            alternatives = tuple(
                item
                for item in public_form_alternatives(to_id(species), dex=self.dex)
                if self.dex.species(item) is not None
            )
            resolved_form = resolve_public_form(
                species, ability=row.get("ability") or "", candidate_forms=alternatives
            )
            if resolved_form not in alternatives and row.get("types"):
                resolved_form = resolve_public_form_from_types(
                    species, row["types"], candidate_forms=alternatives, dex=self.dex
                )
            if alternatives and resolved_form in alternatives:
                species = str(resolved_form)
                alternatives = ()
            entry: dict[str, Any] = {
                "species": species,
                "label": str(row.get("label") or species),
                "fainted": row.get("fainted"),
            }
            if alternatives:
                entry["species_candidates"] = list(alternatives)
            if type(row.get("hp_percent")) is int:
                entry["hp_percent"] = row["hp_percent"]
            elif type(row.get("hp")) is int and type(row.get("max_hp")) is int:
                entry["hp"] = row["hp"]
                entry["max_hp"] = row["max_hp"]
            else:
                continue
            if row.get("types"):
                entry["types"] = [str(item) for item in row["types"] if item]
            if row.get("ability"):
                entry["ability"] = str(row["ability"])
            if row.get("item"):
                entry["item"] = str(row["item"])
            entries.append(entry)
            if len(entries) == 2:
                break
        return entries

    def _select_matched_team(self, packet: Mapping[str, Any]) -> None:
        """Use a recent paste that contains the party. Otherwise leave sets unset."""

        packet_format = str(packet.get("format_id") or "")
        if packet_format != self._party_format:
            self._party_format = packet_format
            self._party_species.clear()
            self._party_battle = None
        identity = str(packet.get("battle_identity") or "")
        if identity != self._party_battle:
            self._party_battle = identity
            self._party_species = set()
        if not self._search_recent_teams:
            self._matched_team_file = self.own_team_file
            return
        named = party_species_from_packet(packet)
        if len(named) >= 4 or (named and self._party_species and named.isdisjoint(self._party_species)):
            self._party_species = set(named)
        else:
            self._party_species.update(named)
        selected_format = packet_format if packet_format == SINGLES_BATTLE_FORMAT else REGULATION.doubles_format
        chosen = match_recent_own_team(
            self._party_species, recent_own_team_pastes(format_id=selected_format),
        )
        self._matched_team_file = chosen.path if chosen is not None else None

    def _team_members_for_match(self) -> tuple[TeamMember, ...]:
        if self.members and not self._search_recent_teams:
            return self.members
        path = self._matched_team_file if self._search_recent_teams else self.own_team_file
        if path is not None and path.is_file():
            members, _issues = load_team_paste(path, stat_system="champions_points")
            return members
        return ()

    def _unslotted_entries(self, observed: Sequence[Any]) -> list[dict[str, Any]]:
        hp_index: dict[int, list[TeamMember]] = {}
        type_index: dict[frozenset[str], list[TeamMember]] = {}
        for member in self._team_members_for_match():
            try:
                species_id = to_id(member.species)
                stats = final_stats(
                    self.dex.base_stats(species_id),
                    member.spread,
                    max_hp_override=self.dex.require_species(species_id).get("max_hp_override"),
                )
                types = frozenset(to_id(item) for item in self.dex.types_of(species_id))
            except Exception:
                continue
            hp_index.setdefault(int(stats["hp"]), []).append(member)
            type_index.setdefault(types, []).append(member)
        entries: list[dict[str, Any]] = []
        for row in observed:
            if not isinstance(row, Mapping):
                continue
            if type(row.get("hp")) is not int or type(row.get("max_hp")) is not int:
                continue
            species = str(row.get("species") or "").strip()
            if not species:
                hp_matches = hp_index.get(int(row["max_hp"]), [])
                observed_types = frozenset(to_id(item) for item in (row.get("types") or ()) if item)
                type_matches = type_index.get(observed_types, []) if observed_types else []
                if len(hp_matches) == 1:
                    species = hp_matches[0].species
                elif len(type_matches) == 1:
                    species = type_matches[0].species
                else:
                    continue
            try:
                self.dex.require_species(to_id(species))
            except KeyError:
                continue
            entries.append({
                "species": species,
                "hp": row.get("hp"),
                "max_hp": row.get("max_hp"),
                "fainted": row.get("fainted"),
                "label": species,
                **({"types": [str(item) for item in row["types"] if item]}
                   if isinstance(row.get("types"), (list, tuple)) and row.get("types") else {}),
                **({"boosts": dict(row["boosts"])} if row.get("boosts") else {}),
                **({"ability": str(row["ability"])} if row.get("ability") else {}),
                **({"item": str(row["item"])} if row.get("item") else {}),
                **({"item_absent": True} if row.get("item_absent") else {}),
                **({"volatiles": [str(item) for item in row["volatiles"] if item]} if row.get("volatiles") else {}),
                **({"status": str(row["status"])} if row.get("status") else {}),
                **({"mega": True} if row.get("mega") else {}),
            })
        return entries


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
