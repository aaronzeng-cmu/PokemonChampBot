"""Typed, fail-closed bridge from direct-reader packets to tracker-shaped data.

The direct reader is deliberately not allowed to mutate the production
``LiveBattleTracker`` from this module.  ``DirectBattleIdentityResolver`` keeps
its own small amount of continuity state and returns a typed contract containing
both the raw packet boundary and a non-authoritative tracker candidate.

The important distinction here is between:

* raw native evidence (the packet and its native object references),
* resolved identity (canonical roster index and, only when justified, battle
  slot), and
* inferred tracker input (the shape accepted by ``LiveBattleTracker``).

All three are retained separately.  A complete candidate is useful for offline
shadow replay, but ``tracker_apply_authorized`` remains permanently false in
this migration stage.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field, replace
from enum import Enum
import hashlib
import json
import re
import time
from typing import Any, Literal, Mapping

from poke_env.data import to_id_str

from src.core.data.roster_profile import roster_species_key
from src.cv_bridge.direct_field_inference import (
    InferredFieldEffectTracker,
    apply_inferred_field_to_tracker,
)
from src.cv_bridge.direct_field_review import (
    apply_native_field_to_tracker,
    unknown_native_state,
)
from src.cv_bridge.direct_mdid import (
    ability_name_candidate,
    item_empty_reviewed,
    item_name_candidate,
)
from src.cv_bridge.direct_observation import REVIEWED_PLAYER_STATUS_CODES
from src.cv_bridge.state_tracker import LiveBattleTracker


INGEST_SCHEMA_VERSION = 1
A2_FIELD_POLICY_VERSION = "a2-player-active-identity-hp-v1"
A3_FIELD_POLICY_VERSION = "a3-player-active-native-state-v1"
_SLOTS = ("a", "b")
_TEAM_INDICES = frozenset(range(6))
_OBJECT_RE = re.compile(r"0x[0-9a-fA-F]+")
ClockMode = Literal["live", "replay"]
_LIFECYCLE_POISON_CODES = frozenset({
    "integrity_failed",
    "metadata_fingerprint_mismatch",
    "transport_terminal",
    "sequence_regression",
    "source_time_regression",
})
_TERMINAL_JOURNAL_KINDS = frozenset({
    "detached",
    "finished",
    "operator_stop",
    "interrupted",
    "error",
    "overflow",
    "sequence_gap",
    "agent_error",
    "invalid_message",
    "host_error",
    "cleanup_error",
    "storage_limit",
})
_QUARANTINE_FIELDS = (
    "_pending_roster_fingerprint",
    "_pending_roster_scene_generation",
    "_pending_roster_root",
    "_pending_roster_sequence",
    "_pending_roster_source_time_ns",
    "_pending_roster_count",
)
_WORLD_ARRAY_INDEX_TO_SLOT = {1: "a", 2: "b"}
_WORLD_SLOT_FIELDS = (
    "_pending_world_pair",
    "_pending_world_count",
    "_pending_world_root",
    "_pending_world_scene",
    "_pending_world_time_ns",
    "_last_world_root",
    "_world_slots_suppressed",
)


class EvidenceStatus(str, Enum):
    """Status of one direct-reader value or lifecycle issue."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    STALE = "stale"
    CONTRADICTORY = "contradictory"
    INVALID = "invalid"


def _unique(values: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in values if value))


def _valid_int(value: Any, *, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _valid_object_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_OBJECT_RE.fullmatch(value))


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class DirectOwnerIdentity:
    """Canonical identity for a player-owned Pokémon.

    ``object_id`` is retained as provenance only.  It is never used as the
    long-lived identity key because native addresses can be reused after a
    scene transition.  ``team_index`` is the reviewed ``PokemonData.GroupIndex``
    join and is the stable roster identity.
    """

    side: str
    team_index: int
    species_id: str
    display_name: str
    battle_slot: str | None = None
    object_id: str | None = None
    basis: str = ""
    identity_scope: str = "snapshot"

    def __post_init__(self) -> None:
        if self.side != "player":
            raise ValueError("direct ingest only accepts player-owned identities")
        if self.team_index not in _TEAM_INDICES:
            raise ValueError("team index outside the six-member roster")
        if not self.species_id or not self.display_name:
            raise ValueError("owner identity requires a name")
        if self.battle_slot not in (None, *_SLOTS):
            raise ValueError("invalid battle slot")
        if self.object_id is not None and not _valid_object_id(self.object_id):
            raise ValueError("invalid native object identity")

    @property
    def identity_key(self) -> tuple[str, int]:
        return self.side, self.team_index

    def with_slot(self, slot: str | None, *, basis: str | None = None) -> "DirectOwnerIdentity":
        return replace(
            self,
            battle_slot=slot,
            basis=self.basis if basis is None else basis,
            identity_scope="battle_continuity" if slot is not None else self.identity_scope,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "side": self.side,
            "team_index": self.team_index,
            "species_id": self.species_id,
            "display_name": self.display_name,
            "battle_slot": self.battle_slot,
            "object_id": self.object_id,
            "basis": self.basis,
            "identity_scope": self.identity_scope,
        }


@dataclass(frozen=True)
class DirectBattleIdentity:
    """A replay-stable battle identity, scoped by scene and canonical roster."""

    session_id: str | None
    lifecycle_epoch: int
    scene_generation: int
    battle_generation: int
    roster_fingerprint: str
    identity_key: str
    basis: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "lifecycle_epoch": self.lifecycle_epoch,
            "scene_generation": self.scene_generation,
            "battle_generation": self.battle_generation,
            "roster_fingerprint": self.roster_fingerprint,
            "identity_key": self.identity_key,
            "basis": self.basis,
        }


@dataclass(frozen=True)
class DirectEvidenceIssue:
    """A bounded reason a value could not be promoted into the candidate."""

    code: str
    path: str | None = None
    status: EvidenceStatus = EvidenceStatus.UNAVAILABLE
    detail: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "path": self.path,
            "status": self.status.value,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class _WorldSlotView:
    """Fail-closed read of local PositionData occupants. Opponent stays opaque."""

    status: str = "absent"
    mapping: dict[str, DirectOwnerIdentity] = field(default_factory=dict)
    pair: tuple[str, str] | None = None
    root: str | None = None
    world_time_ns: int | None = None
    suppress_carry: bool = False
    issues: tuple[DirectEvidenceIssue, ...] = ()


_UNKNOWN_NATIVE_DETAIL = {
    "unknown_weather_id": "weather_ids",
    "unknown_world_field_effects": "world_effect_md_ids",
    "unknown_side_field_effects": "side_effect_md_ids",
    "unknown_player_volatile_effects": "player_volatile_md_ids",
    "unknown_player_pokemon_field_effects": "player_pokemon_field_effect_md_ids",
}


def _unknown_native_issues(
    world: Mapping[str, Any] | None,
) -> tuple[DirectEvidenceIssue, ...]:
    state = unknown_native_state(world)
    issues: list[DirectEvidenceIssue] = []
    for code in state["blockers"]:
        ids = state.get(_UNKNOWN_NATIVE_DETAIL.get(code, ""), ())
        issues.append(DirectEvidenceIssue(
            code=code,
            path="ui.native_world_candidate",
            status=EvidenceStatus.UNAVAILABLE,
            detail=",".join(str(value) for value in ids) or None,
        ))
    return tuple(issues)


@dataclass(frozen=True)
class DirectFieldEvidence:
    """One typed value with owner, source clock, freshness and provenance."""

    path: str
    value: Any
    owner: DirectOwnerIdentity | None
    status: EvidenceStatus
    source_time_ns: int | None
    observed_at_ns: int | None
    expires_at_ns: int | None
    provenance: tuple[str, ...] = ()
    validation: tuple[str, ...] = ()
    issue: str | None = None

    def is_fresh(self, now_ns: int) -> bool:
        return (
            self.status is EvidenceStatus.AVAILABLE
            and self.expires_at_ns is not None
            and type(now_ns) is int
            and now_ns <= self.expires_at_ns
            and self.source_time_ns is not None
            and now_ns >= self.source_time_ns
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "value": deepcopy(self.value),
            "owner": self.owner.as_dict() if self.owner else None,
            "status": self.status.value,
            "source_time_ns": self.source_time_ns,
            "observed_at_ns": self.observed_at_ns,
            "expires_at_ns": self.expires_at_ns,
            "provenance": list(self.provenance),
            "validation": list(self.validation),
            "issue": self.issue,
        }


@dataclass(frozen=True)
class DirectRawEvidencePacket:
    """The unmodified packet boundary kept apart from tracker inference."""

    sequence: int | None
    observed_at_ns: int | None
    source_time_ns: int | None
    scene_generation: int | None
    snapshot_root: str | None
    metadata_fingerprint: str | None
    packet: Mapping[str, Any]
    clock_mode: ClockMode = "live"
    lifecycle_epoch: int = 0

    def as_dict(self, *, include_packet: bool = False) -> dict[str, Any]:
        result = {
            "sequence": self.sequence,
            "observed_at_ns": self.observed_at_ns,
            "source_time_ns": self.source_time_ns,
            "scene_generation": self.scene_generation,
            "snapshot_root": self.snapshot_root,
            "metadata_fingerprint": self.metadata_fingerprint,
            "clock_mode": self.clock_mode,
            "lifecycle_epoch": self.lifecycle_epoch,
        }
        if include_packet:
            result["packet"] = deepcopy(dict(self.packet))
        return result


@dataclass(frozen=True)
class DirectTrackerIngest:
    """Typed direct-reader -> tracker boundary.

    ``tracker_update_candidate`` is intentionally only a dictionary because it
    is the existing ``LiveBattleTracker.update_from_perception`` shape.  It is
    never authoritative, and the contract carries all validation and lifecycle
    blockers next to it rather than hiding them in the dictionary.
    """

    schema_version: int
    raw: DirectRawEvidencePacket
    source_time_ns: int | None
    observed_at_ns: int | None
    age_ns: int | None
    expires_at_ns: int | None
    battle_identity: DirectBattleIdentity | None
    roster: tuple[DirectOwnerIdentity, ...]
    active_slots: Mapping[str, DirectOwnerIdentity]
    fields: tuple[DirectFieldEvidence, ...]
    unavailable: tuple[DirectEvidenceIssue, ...]
    contradictory: tuple[DirectEvidenceIssue, ...]
    transitions: tuple[str, ...]
    blockers: tuple[str, ...]
    tracker_update_candidate: Mapping[str, Any] | None
    tracker_apply_authorized: bool = False
    state_authority: bool = False
    command_ready: bool = False
    shadow_tracker_applied: bool = False
    clock_mode: ClockMode = "live"
    lifecycle_epoch: int = 0
    resolver_state_valid: bool = False
    resolver_state_committed: bool = False
    integrity_failure_reason: str | None = None
    shadow_field_policy_version: str | None = None
    shadow_applied_fields: tuple[str, ...] = ()
    shadow_withheld_fields: tuple[DirectEvidenceIssue, ...] = ()

    def __post_init__(self) -> None:
        if self.tracker_apply_authorized:
            raise ValueError("direct ingest cannot authorize production tracker mutation")
        if self.state_authority or self.command_ready:
            raise ValueError("direct ingest is non-authoritative during Milestone A")

    @property
    def complete_active_slots(self) -> bool:
        return set(self.active_slots) == set(_SLOTS)

    @property
    def fresh(self) -> bool:
        return (
            self.source_time_ns is not None
            and self.expires_at_ns is not None
            and self.age_ns is not None
            and 0 <= self.age_ns <= self.expires_at_ns - self.source_time_ns
        )

    def field(self, path: str) -> DirectFieldEvidence | None:
        for value in self.fields:
            if value.path == path:
                return value
        return None

    def as_dict(self, *, include_raw_packet: bool = False) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "raw": self.raw.as_dict(include_packet=include_raw_packet),
            "source_time_ns": self.source_time_ns,
            "observed_at_ns": self.observed_at_ns,
            "age_ns": self.age_ns,
            "expires_at_ns": self.expires_at_ns,
            "fresh": self.fresh,
            "battle_identity": self.battle_identity.as_dict() if self.battle_identity else None,
            "roster": [owner.as_dict() for owner in self.roster],
            "active_slots": {
                slot: owner.as_dict() for slot, owner in sorted(self.active_slots.items())
            },
            "fields": [value.as_dict() for value in self.fields],
            "unavailable": [issue.as_dict() for issue in self.unavailable],
            "contradictory": [issue.as_dict() for issue in self.contradictory],
            "transitions": list(self.transitions),
            "blockers": list(self.blockers),
            "tracker_update_candidate": deepcopy(self.tracker_update_candidate),
            "tracker_apply_authorized": False,
            "state_authority": False,
            "command_ready": False,
            "shadow_tracker_applied": self.shadow_tracker_applied,
            "clock_mode": self.clock_mode,
            "lifecycle_epoch": self.lifecycle_epoch,
            "resolver_state_valid": self.resolver_state_valid,
            "resolver_state_committed": self.resolver_state_committed,
            "integrity_failure_reason": self.integrity_failure_reason,
            "shadow_field_policy_version": self.shadow_field_policy_version,
            "shadow_applied_fields": list(self.shadow_applied_fields),
            "shadow_withheld_fields": [
                issue.as_dict() for issue in self.shadow_withheld_fields
            ],
        }


@dataclass
class _RosterExtraction:
    owners: list[DirectOwnerIdentity] = field(default_factory=list)
    rows_by_team: dict[int, dict[str, Any]] = field(default_factory=dict)
    object_to_team: dict[str, int] = field(default_factory=dict)
    unavailable: list[DirectEvidenceIssue] = field(default_factory=list)
    contradictory: list[DirectEvidenceIssue] = field(default_factory=list)


class DirectBattleIdentityResolver:
    """Resolve direct-reader roster and battle slots with continuity guards.

    The resolver accepts a complete observation packet (the output rows from
    ``DirectObservationAdapter.snapshot``).  A slot mapping is promoted only
    from a complete, internally consistent target snapshot, carried across a
    same-scene/same-roster command snapshot while its own source timestamp is
    still inside ``active_mapping_age_ns``, or rebuilt on a command screen when
    player HUD object identities confirm the previous pair or exactly one
    replacement.  Team index, not native address, is the persistent key.
    """

    def __init__(
        self,
        *,
        session_id: str | None = None,
        max_ui_age_ns: int = 2_500_000_000,
        active_mapping_age_ns: int = 2_500_000_000,
        expected_metadata_fingerprint: str | None = None,
        clock_mode: ClockMode = "live",
    ) -> None:
        if type(max_ui_age_ns) is not int or max_ui_age_ns <= 0:
            raise ValueError("max_ui_age_ns must be a positive integer")
        if type(active_mapping_age_ns) is not int or active_mapping_age_ns <= 0:
            raise ValueError("active_mapping_age_ns must be a positive integer")
        if clock_mode not in ("live", "replay"):
            raise ValueError("clock_mode must be 'live' or 'replay'")
        self.session_id = session_id
        self.max_ui_age_ns = max_ui_age_ns
        self.active_mapping_age_ns = active_mapping_age_ns
        self.expected_metadata_fingerprint = expected_metadata_fingerprint
        self.clock_mode: ClockMode = clock_mode
        self.reset()

    def reset(self) -> None:
        """Start a fresh resolver after a restart, detach, or operator reset."""

        self._lifecycle_epoch = getattr(self, "_lifecycle_epoch", 0) + 1
        self._poisoned = False
        self._integrity_failure_reason: str | None = None
        self._scene_generation: int | None = None
        self._last_root: str | None = None
        self._last_sequence: int | None = None
        self._last_source_time_ns: int | None = None
        self._last_causal_time_ns: int | None = None
        self._last_session_id: str | None = self.session_id
        self._battle_generation = 0
        self._roster_fingerprint: str | None = None
        self._identity: DirectBattleIdentity | None = None
        self._object_to_team: dict[str, int] = {}
        self._active_by_slot: dict[str, DirectOwnerIdentity] = {}
        self._active_source_time_ns: int | None = None
        self._active_basis: str | None = None
        self._last_current: dict[int, dict[str, Any]] = {}
        # A same-scene roster change is quarantined until a second matching
        # packet corroborates it.  This is deliberately not used for active
        # slot resolution while it is pending.
        self._pending_roster_fingerprint: str | None = None
        self._pending_roster_scene_generation: int | None = None
        self._pending_roster_root: str | None = None
        self._pending_roster_sequence: int | None = None
        self._pending_roster_source_time_ns: int | None = None
        self._pending_roster_count = 0
        self._pending_world_pair: tuple[str, str] | None = None
        self._pending_world_count = 0
        self._pending_world_root: str | None = None
        self._pending_world_scene: int | None = None
        self._pending_world_time_ns: int | None = None
        self._last_world_root: str | None = None
        self._world_slots_suppressed = False

    @property
    def battle_identity(self) -> DirectBattleIdentity | None:
        return self._identity

    @property
    def lifecycle_epoch(self) -> int:
        return self._lifecycle_epoch

    def resolve(
        self,
        packet: Mapping[str, Any],
        *,
        now_ns: int | None = None,
        clock_mode: ClockMode | None = None,
    ) -> DirectTrackerIngest:
        """Resolve one packet without mutating any production tracker.

        Resolution is transactional for rejected evidence.  The resolver may
        retain a quarantined roster fingerprint so a second matching packet
        can corroborate it, but rejected evidence cannot promote a slot,
        object, identity, sequence, or current-state mapping.

        Live ingestion uses the current monotonic clock when ``now_ns`` is not
        supplied.  Packet timestamps are used as the evaluation clock only
        when the caller explicitly selects ``clock_mode='replay'``.
        """

        effective_clock = self.clock_mode if clock_mode is None else clock_mode
        if effective_clock not in ("live", "replay"):
            raise ValueError("clock_mode must be 'live' or 'replay'")
        # Resolve against a private working copy.  This makes the commit
        # boundary structural: a new resolver field cannot accidentally leak
        # through an ever-growing rejection allowlist.
        working = deepcopy(self)
        contract = working._resolve_packet(
            packet,
            now_ns=now_ns,
            clock_mode=effective_clock,
        )
        if self._contract_is_complete(contract):
            self._adopt_state_from(working)
            return replace(contract, resolver_state_committed=True)

        # Disconnects, integrity failures, and monotonic regressions poison
        # the resolver by design.  They are lifecycle state, not candidate
        # resolution, and must survive until an explicit reset.
        if self._contract_is_lifecycle_poison(contract):
            self._adopt_state_from(working)
            return contract

        # A complete, internally consistent roster can advance resolver
        # continuity even when the current screen cannot form a tracker
        # candidate (for example, a neutral/team screen or an unavailable
        # active HP value).  Commit only the safe resolver fields; active-slot
        # working state still requires a complete tracker candidate.
        if contract.resolver_state_valid:
            self._adopt_resolver_state_from(working)
            return replace(
                contract,
                tracker_update_candidate=None,
                resolver_state_committed=True,
            )

        # A pending same-scene roster fingerprint is quarantine evidence, not
        # committed identity.  Retain only that evidence so a later distinct
        # packet can corroborate it; no active slot, identity, sequence, or
        # current-state mutation from the rejected packet is committed.
        if "uncorroborated_roster_fingerprint" in contract.blockers:
            self._adopt_quarantine_from(working)

        return self._rejected_contract(contract)

    def consume(
        self,
        packet: Mapping[str, Any],
        *,
        now_ns: int | None = None,
        clock_mode: ClockMode | None = None,
    ) -> DirectTrackerIngest:
        return self.resolve(packet, now_ns=now_ns, clock_mode=clock_mode)

    def poison_integrity(
        self,
        packet: Mapping[str, Any],
        *,
        reason: str = "integrity_failed",
        detail: str | None = None,
        now_ns: int | None = None,
        clock_mode: ClockMode | None = None,
    ) -> DirectTrackerIngest:
        """Commit a fail-closed integrity boundary without causal ordering.

        Parser-detected corruption is not an ordinary observation and must
        not be replayed with its potentially regressed sequence or timestamp.
        The offending packet is retained in ``raw`` for provenance, while the
        resolver is invalidated immediately and can recover only through
        ``reset()``.
        """
        effective_clock = self.clock_mode if clock_mode is None else clock_mode
        if effective_clock not in ("live", "replay"):
            raise ValueError("clock_mode must be 'live' or 'replay'")
        raw = self._raw_evidence_packet(
            packet,
            now_ns=now_ns,
            clock_mode=effective_clock,
        )
        working = deepcopy(self)
        working._poisoned = True
        working._remember_integrity_failure(reason)
        working._clear_active()
        issue = working._issue(
            "integrity_failed",
            path="journal",
            status=EvidenceStatus.CONTRADICTORY,
            detail=detail or reason,
        )
        contract = working._blocked(raw, [issue])
        self._adopt_state_from(working)
        return replace(
            contract,
            transitions=("integrity_poisoned",),
            resolver_state_committed=True,
        )

    def _raw_evidence_packet(
        self,
        packet: Any,
        *,
        now_ns: int | None,
        clock_mode: ClockMode,
    ) -> DirectRawEvidencePacket:
        if not isinstance(packet, Mapping):
            return DirectRawEvidencePacket(
                None,
                None,
                None,
                None,
                None,
                None,
                {},
                clock_mode,
                self._lifecycle_epoch,
            )
        observed_at_ns = packet.get("host_monotonic_ns")
        if not _valid_int(observed_at_ns):
            observed_at_ns = now_ns if _valid_int(now_ns) else None
        source_times = packet.get("source_times_ns")
        source_time_ns = source_times.get("ui") if isinstance(source_times, Mapping) else None
        source_time_ns = source_time_ns if _valid_int(source_time_ns) else None
        scene_generation = packet.get("scene_generation")
        scene_generation = scene_generation if _valid_int(scene_generation) else None
        ui = packet.get("ui")
        snapshot_root = ui.get("snapshot_root") if isinstance(ui, Mapping) else None
        snapshot_root = snapshot_root if isinstance(snapshot_root, str) else None
        return DirectRawEvidencePacket(
            sequence=packet.get("sequence") if _valid_int(packet.get("sequence")) else None,
            observed_at_ns=observed_at_ns,
            source_time_ns=source_time_ns,
            scene_generation=scene_generation,
            snapshot_root=snapshot_root,
            metadata_fingerprint=self._metadata_fingerprint(packet),
            packet=deepcopy(dict(packet)),
            clock_mode=clock_mode,
            lifecycle_epoch=self._lifecycle_epoch,
        )

    def _resolve_packet(
        self,
        packet: Mapping[str, Any],
        *,
        now_ns: int | None,
        clock_mode: ClockMode,
    ) -> DirectTrackerIngest:
        """Build a contract against resolver working state."""

        if not isinstance(packet, Mapping):
            raw = self._raw_evidence_packet(
                packet,
                now_ns=now_ns,
                clock_mode=clock_mode,
            )
            return self._blocked(raw, [self._issue("invalid_packet", status=EvidenceStatus.INVALID)])

        raw = self._raw_evidence_packet(
            packet,
            now_ns=now_ns,
            clock_mode=clock_mode,
        )
        observed_at_ns = raw.observed_at_ns
        source_time_ns = raw.source_time_ns
        evaluation_time_ns = now_ns if _valid_int(now_ns) else None
        if evaluation_time_ns is None and clock_mode == "replay":
            evaluation_time_ns = observed_at_ns if observed_at_ns is not None else source_time_ns
        if evaluation_time_ns is None:
            evaluation_time_ns = time.monotonic_ns()
        scene_generation = raw.scene_generation
        snapshot_root = raw.snapshot_root
        ui = packet.get("ui")
        metadata_fingerprint = raw.metadata_fingerprint

        sequence = raw.sequence
        journal_kind = packet.get("journal_kind") or packet.get("kind")
        is_integrity_failure = packet.get("integrity_failed") is True
        is_terminal = journal_kind in _TERMINAL_JOURNAL_KINDS
        metadata_issue = self._check_metadata(metadata_fingerprint)
        is_metadata_mismatch = (
            metadata_issue is not None
            and metadata_issue.code == "metadata_fingerprint_mismatch"
        )
        is_safety_event = is_integrity_failure or is_terminal or is_metadata_mismatch
        causal_time_ns = source_time_ns if source_time_ns is not None else observed_at_ns

        if self._poisoned:
            return self._blocked(raw, [self._issue("resolver_requires_reset")])

        # Every packet must carry an ordered envelope before any lifecycle,
        # scene, roster, or active-slot state can be changed.  Lifecycle
        # packets use the host receipt clock when no UI source clock exists;
        # ordinary UI evidence still uses its source clock for freshness.
        if sequence is None:
            return self._blocked(raw, [self._issue(
                "sequence_unavailable",
                path="sequence",
                status=EvidenceStatus.UNAVAILABLE,
            )])
        if causal_time_ns is None:
            return self._blocked(raw, [self._issue(
                "causal_time_unavailable",
                path="source_times_ns.ui",
                status=EvidenceStatus.UNAVAILABLE,
            )])

        causal_issue = self._committed_causal_issue(
            sequence,
            causal_time_ns=causal_time_ns,
            source_time_ns=source_time_ns,
        )
        if causal_issue is not None:
            # A stale lifecycle marker is evidence about an older journal
            # position, not proof that the current resolver should be
            # poisoned.  Ordinary ordered-stream regressions retain the
            # existing fail-closed poison behavior.
            if not is_safety_event and causal_issue.code in {
                "sequence_regression",
                "source_time_regression",
            }:
                self._poisoned = True
                self._remember_integrity_failure(causal_issue.code)
                self._clear_active()
            return self._blocked(raw, [causal_issue])

        # Lifecycle evidence must also clear the quarantine floor before it
        # can poison the resolver.  A stale detach/error record from before a
        # pending roster candidate is not allowed to invalidate newer state.
        # Roster corroboration remains strictly newer in both dimensions;
        # terminal ordering permits equal causal time when its sequence is
        # newer, which is valid for same-timestamp journal records.
        if self._pending_roster_fingerprint is not None:
            pending_time_ns = causal_time_ns if is_safety_event else source_time_ns
            pending_issue = self._pending_causal_issue(
                sequence,
                pending_time_ns,
                allow_equal_time=is_safety_event,
            )
            if pending_issue is not None:
                return self._blocked(raw, [pending_issue])

        if metadata_issue is not None:
            self._clear_identity()
            if is_metadata_mismatch:
                self._poisoned = True
                self._remember_integrity_failure(metadata_issue.code)
            return self._blocked(raw, [metadata_issue])

        if is_integrity_failure:
            self._poisoned = True
            self._remember_integrity_failure("integrity_failed")
            self._clear_active()
            return self._blocked(raw, [self._issue("integrity_failed")])
        if is_terminal:
            self._poisoned = True
            self._remember_integrity_failure(f"transport_terminal:{journal_kind}")
            self._clear_active()
            return self._blocked(raw, [self._issue(
                "transport_terminal", detail=str(journal_kind)
            )])

        if scene_generation is None:
            return self._blocked(raw, [self._issue("scene_generation_unavailable")])
        if (
            self._scene_generation is not None
            and scene_generation < self._scene_generation
        ):
            return self._blocked(raw, [self._issue(
                "scene_generation_regression",
                path="scene_generation",
                status=EvidenceStatus.CONTRADICTORY,
                detail=f"{scene_generation} < {self._scene_generation}",
            )])
        scene_changed = (
            self._scene_generation is not None
            and scene_generation != self._scene_generation
        )
        root_changed = (
            self._last_root is not None
            and snapshot_root is not None
            and snapshot_root != self._last_root
        )
        if scene_changed or root_changed:
            self._begin_new_identity("scene_or_snapshot_root_changed")
        self._scene_generation = scene_generation
        if snapshot_root is not None:
            self._last_root = snapshot_root

        if source_time_ns is None:
            return self._blocked(raw, [self._issue("ui_source_time_unavailable")])
        if evaluation_time_ns is None or evaluation_time_ns < source_time_ns:
            return self._blocked(raw, [self._issue("ui_source_time_unsequenced")])
        age_ns = evaluation_time_ns - source_time_ns
        if age_ns > self.max_ui_age_ns:
            return self._blocked(
                raw,
                [self._issue("ui_stale", status=EvidenceStatus.STALE)],
                age_ns=age_ns,
            )
        if not isinstance(ui, Mapping):
            return self._blocked(raw, [self._issue("ui_unavailable")], age_ns=age_ns)
        if ui.get("truncated") is not False:
            return self._blocked(raw, [self._issue("ui_graph_truncated_or_unknown")], age_ns=age_ns)

        extraction = self._extract_roster(ui)
        blockers: list[str] = []
        transitions: list[str] = []
        if extraction.contradictory:
            blockers.append("contradictory_roster_identity")
        roster_fingerprint = self._complete_roster_fingerprint(extraction)
        if roster_fingerprint is None:
            blockers.append("complete_player_roster_unavailable")
        elif self._roster_fingerprint is None:
            self._clear_pending_roster()
            self._set_roster_identity(roster_fingerprint, scene_generation)
            transitions.append("battle_identity_established")
        elif roster_fingerprint != self._roster_fingerprint:
            same_pending = (
                self._pending_roster_fingerprint == roster_fingerprint
                and self._pending_roster_scene_generation == scene_generation
                and self._pending_roster_root == snapshot_root
            )
            strictly_newer_than_pending = (
                self._pending_roster_sequence is not None
                and sequence is not None
                and sequence > self._pending_roster_sequence
                and self._pending_roster_source_time_ns is not None
                and source_time_ns > self._pending_roster_source_time_ns
            )
            if same_pending and strictly_newer_than_pending:
                self._pending_roster_count += 1
                self._pending_roster_sequence = sequence
                self._pending_roster_source_time_ns = source_time_ns
            elif self._pending_roster_fingerprint is None and not same_pending:
                self._pending_roster_fingerprint = roster_fingerprint
                self._pending_roster_scene_generation = scene_generation
                self._pending_roster_root = snapshot_root
                self._pending_roster_sequence = sequence
                self._pending_roster_source_time_ns = source_time_ns
                self._pending_roster_count = 1
            elif not same_pending and strictly_newer_than_pending:
                # A different candidate may replace quarantine only when it
                # is newer than every pending candidate in both dimensions.
                self._pending_roster_fingerprint = roster_fingerprint
                self._pending_roster_scene_generation = scene_generation
                self._pending_roster_root = snapshot_root
                self._pending_roster_sequence = sequence
                self._pending_roster_source_time_ns = source_time_ns
                self._pending_roster_count = 1
            else:
                # Preserve the quarantine high-water marks.  In particular,
                # do not let a packet that is newer in only one dimension
                # replace the candidate that still gates identity promotion.
                extraction.contradictory.append(self._issue(
                    "roster_fingerprint_out_of_order",
                    path="ui.native_pokemon",
                    status=EvidenceStatus.CONTRADICTORY,
                    detail="roster corroboration must be strictly newer in sequence and source time",
                ))
                blockers.append("roster_fingerprint_out_of_order")
            if self._pending_roster_count < 2:
                if "roster_fingerprint_out_of_order" not in blockers:
                    extraction.contradictory.append(self._issue(
                        "roster_fingerprint_uncorroborated",
                        path="ui.native_pokemon",
                        status=EvidenceStatus.CONTRADICTORY,
                        detail="same-scene roster change requires a second matching packet",
                    ))
                    blockers.append("uncorroborated_roster_fingerprint")
            else:
                self._begin_new_identity("canonical_roster_changed")
                self._set_roster_identity(roster_fingerprint, scene_generation)
                transitions.append("battle_identity_replaced_by_canonical_roster")
        elif self._pending_roster_fingerprint is not None:
            self._clear_pending_roster()

        object_reuse = self._check_object_reuse(extraction.object_to_team)
        if object_reuse:
            extraction.contradictory.append(object_reuse)
            blockers.append("native_object_reuse_or_conflict")
            self._clear_active()
        elif not extraction.contradictory:
            self._object_to_team.update(extraction.object_to_team)

        previous_active = deepcopy(self._active_by_slot)
        active_slots, active_basis, active_issues, active_transitions = self._resolve_active_slots(
            ui,
            extraction,
            source_time_ns=source_time_ns,
        )
        transitions.extend(active_transitions)
        if active_issues:
            extraction.contradictory.extend(active_issues)
            blockers.append("contradictory_battle_slot_evidence")
        if set(active_slots) != set(_SLOTS):
            blockers.append("stable_battle_slot_mapping_unavailable")

        if self._identity is None:
            blockers.append("stable_battle_identity_unavailable")
        if not active_slots:
            active_basis = None

        resolved_roster = []
        for owner in extraction.owners:
            slot = next((key for key, value in active_slots.items()
                         if value.team_index == owner.team_index), None)
            resolved_roster.append(owner.with_slot(slot, basis=active_basis) if slot else owner)
        resolved_roster.sort(key=lambda owner: owner.team_index)

        fields, field_issues = self._build_fields(
            extraction,
            active_slots,
            source_time_ns=source_time_ns,
            observed_at_ns=observed_at_ns,
        )
        extraction.unavailable.extend(field_issues)
        self._record_current(extraction)

        candidate = self._build_tracker_candidate(
            ui,
            extraction,
            active_slots,
            previous_active=previous_active,
            source_time_ns=source_time_ns,
            active_basis=active_basis,
            blockers=blockers,
            contradictory=extraction.contradictory,
        )
        if candidate is None and set(active_slots) == set(_SLOTS):
            blockers.append("essential_active_hp_or_identity_unavailable")

        resolver_state_valid = (
            roster_fingerprint is not None
            and not extraction.contradictory
            and self._identity is not None
        )
        self._last_sequence = sequence if sequence is not None else self._last_sequence
        self._last_source_time_ns = source_time_ns
        self._last_causal_time_ns = causal_time_ns
        return DirectTrackerIngest(
            schema_version=INGEST_SCHEMA_VERSION,
            raw=raw,
            source_time_ns=source_time_ns,
            observed_at_ns=observed_at_ns,
            age_ns=age_ns,
            expires_at_ns=source_time_ns + self.max_ui_age_ns,
            battle_identity=self._identity,
            roster=tuple(resolved_roster),
            active_slots=deepcopy(active_slots),
            fields=tuple(fields),
            unavailable=tuple(extraction.unavailable),
            contradictory=tuple(extraction.contradictory),
            transitions=_unique(transitions),
            blockers=_unique(blockers),
            tracker_update_candidate=candidate,
            clock_mode=clock_mode,
            lifecycle_epoch=self._lifecycle_epoch,
            resolver_state_valid=resolver_state_valid,
        )

    @staticmethod
    def _contract_is_complete(contract: DirectTrackerIngest) -> bool:
        return (
            contract.tracker_update_candidate is not None
            and not contract.blockers
            and not contract.contradictory
        )

    @staticmethod
    def _contract_is_lifecycle_poison(contract: DirectTrackerIngest) -> bool:
        return any(
            issue.code in _LIFECYCLE_POISON_CODES
            for issue in (*contract.unavailable, *contract.contradictory)
        )

    def _adopt_state_from(self, working: "DirectBattleIdentityResolver") -> None:
        self.__dict__.clear()
        self.__dict__.update(deepcopy(working.__dict__))

    def _adopt_resolver_state_from(self, working: "DirectBattleIdentityResolver") -> None:
        previous_identity_key = (
            self._identity.identity_key if self._identity is not None else None
        )
        previous_sequence = self._last_sequence
        previous_source_time_ns = self._last_source_time_ns
        previous_causal_time_ns = self._last_causal_time_ns
        next_identity_key = (
            working._identity.identity_key if working._identity is not None else None
        )
        for name in (
            "_scene_generation",
            "_last_root",
            "_last_session_id",
            "_battle_generation",
            "_roster_fingerprint",
            "_identity",
            "_object_to_team",
            "_last_current",
            *_QUARANTINE_FIELDS,
            *_WORLD_SLOT_FIELDS,
        ):
            setattr(self, name, deepcopy(getattr(working, name)))
        self._last_sequence = (
            previous_sequence
            if previous_sequence is not None
            and (
                working._last_sequence is None
                or previous_sequence >= working._last_sequence
            )
            else working._last_sequence
        )
        self._last_source_time_ns = (
            previous_source_time_ns
            if previous_source_time_ns is not None
            and (
                working._last_source_time_ns is None
                or previous_source_time_ns >= working._last_source_time_ns
            )
            else working._last_source_time_ns
        )
        self._last_causal_time_ns = (
            previous_causal_time_ns
            if previous_causal_time_ns is not None
            and (
                working._last_causal_time_ns is None
                or previous_causal_time_ns >= working._last_causal_time_ns
            )
            else working._last_causal_time_ns
        )
        if previous_identity_key != next_identity_key:
            # A valid new identity without a tracker candidate still closes
            # the old active mapping; it must not be carried into the next
            # scene or roster epoch.
            self._active_by_slot.clear()
            self._active_source_time_ns = None
            self._active_basis = None
        elif (
            set(working._active_by_slot) == set(_SLOTS)
            and working._active_basis == "world_position_array_index_local_side"
        ):
            # World positions can establish slots before a command-phase
            # tracker candidate exists.  Other incomplete candidates must not
            # leak a mapping through this commit path.
            self._active_by_slot = deepcopy(working._active_by_slot)
            self._active_source_time_ns = working._active_source_time_ns
            self._active_basis = working._active_basis
        elif working._world_slots_suppressed:
            self._active_by_slot.clear()
            self._active_source_time_ns = None
            self._active_basis = None

    def _adopt_quarantine_from(self, working: "DirectBattleIdentityResolver") -> None:
        for name in _QUARANTINE_FIELDS:
            setattr(self, name, deepcopy(getattr(working, name)))

    def _rejected_contract(self, contract: DirectTrackerIngest) -> DirectTrackerIngest:
        return replace(
            contract,
            battle_identity=self._identity,
            active_slots={},
            tracker_update_candidate=None,
            transitions=(),
            blockers=_unique([*contract.blockers, "transaction_rolled_back"]),
        )

    @staticmethod
    def _metadata_fingerprint(packet: Mapping[str, Any]) -> str | None:
        for key in ("metadata_fingerprint", "metadataFingerprint"):
            value = packet.get(key)
            if isinstance(value, str) and value:
                return value
        for key in ("metadata", "source_metadata"):
            value = packet.get(key)
            if isinstance(value, Mapping):
                for nested in ("fingerprint", "sha256", "metadata_fingerprint"):
                    candidate = value.get(nested)
                    if isinstance(candidate, str) and candidate:
                        return candidate
        return None

    def _committed_causal_issue(
        self,
        sequence: int,
        *,
        causal_time_ns: int,
        source_time_ns: int | None,
    ) -> DirectEvidenceIssue | None:
        """Return a causal-ordering blocker against committed evidence."""
        if self._last_sequence is not None:
            if sequence < self._last_sequence:
                return self._issue("sequence_regression")
            if sequence == self._last_sequence:
                return self._issue("duplicate_sequence")
        if (
            self._last_causal_time_ns is not None
            and causal_time_ns < self._last_causal_time_ns
        ):
            return self._issue("source_time_regression")
        if (
            self._last_source_time_ns is not None
            and source_time_ns is not None
            and source_time_ns < self._last_source_time_ns
        ):
            return self._issue("source_time_regression")
        return None

    def _pending_causal_issue(
        self,
        sequence: int,
        time_ns: int | None,
        *,
        allow_equal_time: bool,
    ) -> DirectEvidenceIssue | None:
        """Compare a packet with quarantined roster evidence.

        Roster corroboration passes ``allow_equal_time=False``.  Lifecycle
        packets pass ``True`` because a newer journal sequence can share the
        same source/receipt timestamp as the roster evidence it supersedes.
        """
        if (
            self._pending_roster_sequence is None
            or sequence <= self._pending_roster_sequence
        ):
            return self._issue(
                "roster_fingerprint_out_of_order",
                path="sequence",
                status=EvidenceStatus.CONTRADICTORY,
                detail="packet sequence is not newer than pending roster evidence",
            )
        if (
            self._pending_roster_source_time_ns is None
            or time_ns is None
            or (
                time_ns < self._pending_roster_source_time_ns
                if allow_equal_time
                else time_ns <= self._pending_roster_source_time_ns
            )
        ):
            return self._issue(
                "roster_fingerprint_out_of_order",
                path="source_times_ns.ui",
                status=EvidenceStatus.CONTRADICTORY,
                detail=(
                    "packet causal time is older than pending roster evidence"
                    if allow_equal_time
                    else "packet source time is not strictly newer than pending roster evidence"
                ),
            )
        return None

    def _check_metadata(self, actual: str | None) -> DirectEvidenceIssue | None:
        expected = self.expected_metadata_fingerprint
        if expected is None:
            return None
        if actual is None:
            return self._issue("metadata_fingerprint_unavailable")
        if actual != expected:
            return self._issue(
                "metadata_fingerprint_mismatch",
                status=EvidenceStatus.CONTRADICTORY,
                detail=f"expected {expected}, received {actual}",
            )
        return None

    def _remember_integrity_failure(self, reason: str) -> None:
        # Root-cause provenance is immutable within a lifecycle epoch.  A
        # generic boundary observed later must not erase the specific event
        # that first poisoned the resolver.
        if self._integrity_failure_reason is None:
            self._integrity_failure_reason = reason

    @staticmethod
    def _issue(
        code: str,
        *,
        path: str | None = None,
        status: EvidenceStatus = EvidenceStatus.UNAVAILABLE,
        detail: str | None = None,
    ) -> DirectEvidenceIssue:
        return DirectEvidenceIssue(code=code, path=path, status=status, detail=detail)

    def _blocked(
        self,
        raw: DirectRawEvidencePacket,
        issues: list[DirectEvidenceIssue],
        *,
        age_ns: int | None = None,
    ) -> DirectTrackerIngest:
        blockers = [issue.code for issue in issues]
        if self._identity is None:
            blockers.append("stable_battle_identity_unavailable")
        source_time_ns = raw.source_time_ns
        expires_at_ns = source_time_ns + self.max_ui_age_ns if source_time_ns is not None else None
        return DirectTrackerIngest(
            schema_version=INGEST_SCHEMA_VERSION,
            raw=raw,
            source_time_ns=source_time_ns,
            observed_at_ns=raw.observed_at_ns,
            age_ns=age_ns,
            expires_at_ns=expires_at_ns,
            battle_identity=self._identity,
            roster=(),
            active_slots={},
            fields=(),
            unavailable=tuple(issues),
            contradictory=tuple(issue for issue in issues
                                 if issue.status is EvidenceStatus.CONTRADICTORY),
            transitions=(),
            blockers=_unique(blockers),
            tracker_update_candidate=None,
            clock_mode=raw.clock_mode,
            lifecycle_epoch=raw.lifecycle_epoch,
            integrity_failure_reason=self._integrity_failure_reason,
        )

    def _begin_new_identity(self, reason: str) -> None:
        self._battle_generation += 1
        self._identity = None
        self._roster_fingerprint = None
        self._clear_pending_roster()
        self._clear_pending_world()
        self._object_to_team.clear()
        self._clear_active()
        self._last_current.clear()

    def _clear_identity(self) -> None:
        self._identity = None
        self._roster_fingerprint = None
        self._clear_pending_roster()
        self._clear_pending_world()
        self._object_to_team.clear()
        self._clear_active()
        self._last_current.clear()

    def _clear_pending_roster(self) -> None:
        self._pending_roster_fingerprint = None
        self._pending_roster_scene_generation = None
        self._pending_roster_root = None
        self._pending_roster_sequence = None
        self._pending_roster_source_time_ns = None
        self._pending_roster_count = 0

    def _clear_pending_world(self) -> None:
        self._pending_world_pair = None
        self._pending_world_count = 0
        self._pending_world_root = None
        self._pending_world_scene = None
        self._pending_world_time_ns = None
        self._world_slots_suppressed = False

    def _clear_active(self) -> None:
        self._active_by_slot.clear()
        self._active_source_time_ns = None
        self._active_basis = None

    def _set_roster_identity(self, fingerprint: str, scene_generation: int) -> None:
        if self._battle_generation == 0:
            self._battle_generation = 1
        self._roster_fingerprint = fingerprint
        key = _fingerprint({
            "session_id": self.session_id,
            "lifecycle_epoch": self._lifecycle_epoch,
            "scene_generation": scene_generation,
            "battle_generation": self._battle_generation,
            "roster_fingerprint": fingerprint,
        })
        self._identity = DirectBattleIdentity(
            session_id=self.session_id,
            lifecycle_epoch=self._lifecycle_epoch,
            scene_generation=scene_generation,
            battle_generation=self._battle_generation,
            roster_fingerprint=fingerprint,
            identity_key=key,
            basis="complete_player_group_index_roster_same_scene",
        )

    def _extract_roster(self, ui: Mapping[str, Any]) -> _RosterExtraction:
        result = _RosterExtraction()
        native_rows = ui.get("native_pokemon")
        if not isinstance(native_rows, list):
            result.unavailable.append(self._issue("native_roster_unavailable", path="ui.native_pokemon"))
            return result
        for row_index, row in enumerate(native_rows):
            path = f"ui.native_pokemon[{row_index}]"
            if not isinstance(row, Mapping):
                result.unavailable.append(self._issue("native_row_invalid", path=path,
                                                      status=EvidenceStatus.INVALID))
                continue
            identity = row.get("identity")
            if not isinstance(identity, Mapping):
                result.unavailable.append(self._issue("native_identity_unavailable", path=f"{path}.identity"))
                continue
            team_index = identity.get("team_index")
            name = identity.get("name")
            object_id = identity.get("pokemon_object")
            species_id = roster_species_key(name) if isinstance(name, str) and name.strip() else ""
            if team_index not in _TEAM_INDICES or not species_id or not isinstance(name, str) or not name.strip():
                result.unavailable.append(self._issue("native_identity_invalid", path=f"{path}.identity",
                                                      status=EvidenceStatus.INVALID))
                continue
            if object_id is not None and not _valid_object_id(object_id):
                result.unavailable.append(self._issue("native_object_invalid", path=f"{path}.identity.pokemon_object",
                                                      status=EvidenceStatus.INVALID))
                object_id = None
            if team_index in result.rows_by_team:
                result.contradictory.append(self._issue(
                    "duplicate_team_index", path=f"{path}.identity.team_index",
                    status=EvidenceStatus.CONTRADICTORY,
                ))
                continue
            if object_id is not None and object_id in result.object_to_team and result.object_to_team[object_id] != team_index:
                result.contradictory.append(self._issue(
                    "object_references_multiple_team_indices",
                    path=f"{path}.identity.pokemon_object",
                    status=EvidenceStatus.CONTRADICTORY,
                ))
                continue
            owner = DirectOwnerIdentity(
                side="player",
                team_index=team_index,
                species_id=species_id,
                display_name=name.strip(),
                object_id=object_id,
                basis=str(identity.get("basis") or "native_group_index_identity"),
            )
            result.owners.append(owner)
            result.rows_by_team[team_index] = dict(row)
            if object_id is not None:
                result.object_to_team[object_id] = team_index
        return result

    @staticmethod
    def _complete_roster_fingerprint(extraction: _RosterExtraction) -> str | None:
        if extraction.contradictory or set(extraction.rows_by_team) != _TEAM_INDICES:
            return None
        return _fingerprint([
            (owner.team_index, owner.species_id)
            for owner in sorted(extraction.owners, key=lambda value: value.team_index)
        ])

    def _check_object_reuse(self, current: Mapping[str, int]) -> DirectEvidenceIssue | None:
        for object_id, team_index in current.items():
            old_team_index = self._object_to_team.get(object_id)
            if old_team_index is not None and old_team_index != team_index:
                return self._issue(
                    "native_object_reused_for_different_team_index",
                    path="ui.native_pokemon.identity.pokemon_object",
                    status=EvidenceStatus.CONTRADICTORY,
                    detail=f"{object_id}: {old_team_index} -> {team_index}",
                )
        return None

    def _resolve_active_slots(
        self,
        ui: Mapping[str, Any],
        extraction: _RosterExtraction,
        *,
        source_time_ns: int,
    ) -> tuple[dict[str, DirectOwnerIdentity], str | None, list[DirectEvidenceIssue], list[str]]:
        issues: list[DirectEvidenceIssue] = []
        transitions: list[str] = []
        explicit: list[tuple[str, dict[str, DirectOwnerIdentity]]] = []
        self._world_slots_suppressed = False
        world_view = self._inspect_world_slots(
            ui, extraction, source_time_ns=source_time_ns,
        )
        if (
            world_view.root
            and self._last_world_root is not None
            and world_view.root != self._last_world_root
        ):
            self._clear_active()
            self._clear_pending_world()
            transitions.append("battle_slot_mapping_cleared_by_world_root_replacement")
        if world_view.root:
            self._last_world_root = world_view.root

        target = ui.get("target_selection")
        if isinstance(target, Mapping) and isinstance(target.get("active_player_slots"), Mapping):
            mapping, target_issues = self._slot_mapping_from_values(
                target["active_player_slots"], extraction, basis="active_target_button_array_position"
            )
            if target_issues:
                issues.extend(target_issues)
            elif set(mapping) == set(_SLOTS):
                explicit.append(("explicit_target_snapshot", mapping))

        native_mapping: dict[str, DirectOwnerIdentity] = {}
        for owner in extraction.owners:
            row = extraction.rows_by_team.get(owner.team_index, {})
            identity = row.get("identity") if isinstance(row, Mapping) else None
            slot = identity.get("battle_slot") if isinstance(identity, Mapping) else None
            if slot in _SLOTS:
                if slot in native_mapping:
                    issues.append(self._issue(
                        "duplicate_native_battle_slot", path="ui.native_pokemon.identity.battle_slot",
                        status=EvidenceStatus.CONTRADICTORY,
                    ))
                else:
                    native_mapping[slot] = owner.with_slot(
                        slot, basis="native_snapshot_battle_slot_candidate"
                    )
        if native_mapping:
            if set(native_mapping) == set(_SLOTS):
                explicit.append(("explicit_native_snapshot", native_mapping))
            else:
                issues.append(self._issue(
                    "partial_native_battle_slot_mapping",
                    path="ui.native_pokemon.identity.battle_slot",
                ))

        if len(explicit) >= 2:
            first_name, first = explicit[0]
            for second_name, second in explicit[1:]:
                if {slot: value.team_index for slot, value in first.items()} != {
                    slot: value.team_index for slot, value in second.items()
                }:
                    issues.append(self._issue(
                        "native_battle_slot_sources_disagree",
                        path="ui.target_selection.active_player_slots",
                        status=EvidenceStatus.CONTRADICTORY,
                        detail=f"{first_name} != {second_name}",
                    ))
            if issues:
                self._clear_active()
                self._clear_pending_world()
                return {}, None, issues, transitions

        if explicit and not issues:
            basis, mapping = explicit[0]
            if world_view.status == "ready":
                world_teams = {
                    slot: owner.team_index for slot, owner in world_view.mapping.items()
                }
                explicit_teams = {
                    slot: owner.team_index for slot, owner in mapping.items()
                }
                if world_teams != explicit_teams:
                    issues.append(self._issue(
                        "world_target_slot_sources_disagree",
                        path="ui.native_world_candidate.sides.positions",
                        status=EvidenceStatus.CONTRADICTORY,
                        detail=f"{basis} != world_position_array_index_local_side",
                    ))
                    self._clear_active()
                    self._clear_pending_world()
                    return {}, None, issues, transitions
            self._clear_pending_world()
            transitions.extend(self._record_active_transition(mapping, extraction))
            self._active_by_slot = deepcopy(mapping)
            self._active_source_time_ns = source_time_ns
            self._active_basis = basis
            return deepcopy(mapping), basis, issues, transitions

        if world_view.status == "conflict":
            issues.extend(world_view.issues)
            self._clear_active()
            self._clear_pending_world()
            return {}, None, issues, transitions

        if world_view.status == "ready" and not issues:
            mapping, world_transitions, pending = self._corroborate_world_slots(
                world_view,
            )
            transitions.extend(world_transitions)
            if pending:
                self._world_slots_suppressed = True
                self._clear_active()
                return {}, None, issues, transitions
            if mapping:
                transitions.extend(self._record_active_transition(mapping, extraction))
                self._active_by_slot = deepcopy(mapping)
                self._active_source_time_ns = source_time_ns
                self._active_basis = "world_position_array_index_local_side"
                return deepcopy(mapping), "world_position_array_index_local_side", issues, transitions

        if world_view.status == "incomplete" and world_view.suppress_carry:
            self._world_slots_suppressed = True
            self._clear_pending_world()
            self._clear_active()
            return {}, None, issues, transitions

        # Player HUD object identity can confirm the previous pair or fill exactly
        # one vacated slot after Team Screen / Switch in.  This runs before the
        # TTL carry so a fast replacement cannot keep the outgoing Pokémon.
        hud_mapping, hud_basis, hud_transition = self._slot_mapping_from_player_hud(
            ui, extraction)
        if hud_basis and not issues:
            if hud_mapping:
                transitions.extend(self._record_active_transition(hud_mapping, extraction))
                if hud_transition:
                    transitions.append(hud_transition)
                self._active_by_slot = deepcopy(hud_mapping)
                self._active_source_time_ns = source_time_ns
                self._active_basis = hud_basis
                return deepcopy(hud_mapping), hud_basis, issues, transitions
            # A complete HUD pair that cannot confirm or replace must not carry
            # the previous mapping: both occupants changed, or the join is
            # internally inconsistent.
            self._clear_active()
            if hud_transition:
                transitions.append(hud_transition)
            return {}, None, issues, transitions

        # Never carry an old mapping through the roster/team screen.  The only
        # continuity carry is for a command/top screen with a complete current
        # roster and a recent explicit active mapping from this same identity.
        phase = ui.get("command_phase_candidate")
        can_carry = (
            not issues
            and phase in {"top", "move"}
            and set(self._active_by_slot) == set(_SLOTS)
            and self._active_source_time_ns is not None
            and source_time_ns >= self._active_source_time_ns
            and source_time_ns - self._active_source_time_ns <= self.active_mapping_age_ns
            and self._identity is not None
            and set(extraction.rows_by_team) == _TEAM_INDICES
            and all(owner.team_index in extraction.rows_by_team
                    for owner in self._active_by_slot.values())
        )
        if can_carry:
            carried = {
                slot: self._owner_from_row(extraction, owner.team_index, slot=slot,
                                           basis="continuity_same_scene_and_roster")
                for slot, owner in self._active_by_slot.items()
            }
            if all(value is not None for value in carried.values()):
                transitions.append("battle_slot_mapping_carried_same_scene_and_roster")
                return {slot: value for slot, value in carried.items() if value is not None}, \
                    "continuity_same_scene_and_roster", issues, transitions

        return {}, None, issues, transitions

    def _inspect_world_slots(
        self,
        ui: Mapping[str, Any],
        extraction: _RosterExtraction,
        *,
        source_time_ns: int,
    ) -> "_WorldSlotView":
        world = ui.get("native_world_candidate")
        world_time = ui.get("native_world_source_time_ns")
        empty = _WorldSlotView()
        if not isinstance(world, Mapping) or world.get("partial") is True:
            return empty
        if world.get("truncated") is True or world.get("state_authority") is True:
            return empty
        if type(world_time) is not int:
            return empty
        if abs(source_time_ns - world_time) > self.max_ui_age_ns:
            return empty
        root = world.get("snapshot_root")
        if not _valid_object_id(root):
            return empty
        sides = world.get("sides")
        if not isinstance(sides, list) or len(sides) != 2:
            return empty
        if self._identity is None:
            return _WorldSlotView(status="incomplete", root=root, world_time_ns=world_time)

        local_objects = {
            object_id for object_id in extraction.object_to_team if _valid_object_id(object_id)
        }
        local_sides: list[tuple[int, Mapping[str, Any], dict[int, Mapping[str, Any]]]] = []
        issues: list[DirectEvidenceIssue] = []
        for side_index, side in enumerate(sides):
            if not isinstance(side, Mapping):
                return empty
            positions = side.get("positions")
            if not isinstance(positions, list):
                return empty
            by_index: dict[int, Mapping[str, Any]] = {}
            for row in positions:
                if not isinstance(row, Mapping):
                    continue
                array_index = row.get("array_index")
                if type(array_index) is int:
                    by_index[array_index] = row
            occupants = set()
            for row in by_index.values():
                registered = row.get("registered_pokemon_object")
                if registered in local_objects:
                    occupants.add(registered)
            if occupants:
                local_sides.append((side_index, side, by_index))

        if len(local_sides) > 1:
            issues.append(self._issue(
                "world_local_side_ambiguous",
                path="ui.native_world_candidate.sides",
                status=EvidenceStatus.CONTRADICTORY,
            ))
            return _WorldSlotView(
                status="conflict",
                root=root,
                world_time_ns=world_time,
                issues=tuple(issues),
            )
        if len(local_sides) != 1:
            return _WorldSlotView(
                status="incomplete",
                root=root,
                world_time_ns=world_time,
            )

        _side_index, _side, by_index = local_sides[0]
        if set(by_index) != {0, 1, 2} or len(by_index) != 3:
            return _WorldSlotView(
                status="incomplete",
                root=root,
                world_time_ns=world_time,
                suppress_carry=True,
            )
        index0 = by_index[0]
        if index0.get("registered_pokemon_object") in local_objects:
            issues.append(self._issue(
                "world_position_index_zero_locally_occupied",
                path="ui.native_world_candidate.sides.positions",
                status=EvidenceStatus.CONTRADICTORY,
            ))
            return _WorldSlotView(
                status="conflict",
                root=root,
                world_time_ns=world_time,
                issues=tuple(issues),
            )

        mapping: dict[str, DirectOwnerIdentity] = {}
        pair_objects: list[str] = []
        suppress = False
        for array_index, slot in _WORLD_ARRAY_INDEX_TO_SLOT.items():
            row = by_index[array_index]
            validation = row.get("validation")
            registered = row.get("registered_pokemon_object")
            last_registered = row.get("last_registered_pokemon_object")
            if (
                last_registered
                and registered
                and last_registered != registered
            ):
                suppress = True
                break
            if validation == "fainting" or validation == "empty":
                suppress = True
                break
            if validation != "current" or not _valid_object_id(registered):
                return _WorldSlotView(
                    status="incomplete",
                    root=root,
                    world_time_ns=world_time,
                    suppress_carry=True,
                )
            team_index = extraction.object_to_team.get(registered)
            owner = self._owner_from_row(
                extraction,
                team_index,
                slot=slot,
                basis="world_position_array_index_local_side",
            )
            if owner is None or owner.object_id != registered:
                issues.append(self._issue(
                    "world_position_occupant_not_in_current_roster",
                    path=f"ui.native_world_candidate.sides.positions[{array_index}]",
                    status=EvidenceStatus.CONTRADICTORY,
                ))
                return _WorldSlotView(
                    status="conflict",
                    root=root,
                    world_time_ns=world_time,
                    issues=tuple(issues),
                )
            current = extraction.rows_by_team.get(team_index, {}).get("current")
            if isinstance(current, Mapping) and (
                current.get("fainting") is True or current.get("hp") == 0
            ):
                suppress = True
                break
            mapping[slot] = owner
            pair_objects.append(registered)

        if suppress or set(mapping) != set(_SLOTS):
            return _WorldSlotView(
                status="incomplete",
                root=root,
                world_time_ns=world_time,
                suppress_carry=True,
            )
        if len(set(pair_objects)) != 2:
            issues.append(self._issue(
                "world_position_duplicate_occupant",
                path="ui.native_world_candidate.sides.positions",
                status=EvidenceStatus.CONTRADICTORY,
            ))
            return _WorldSlotView(
                status="conflict",
                root=root,
                world_time_ns=world_time,
                issues=tuple(issues),
            )
        return _WorldSlotView(
            status="ready",
            mapping=mapping,
            pair=(pair_objects[0], pair_objects[1]),
            root=root,
            world_time_ns=world_time,
        )

    def _corroborate_world_slots(
        self,
        world_view: "_WorldSlotView",
    ) -> tuple[dict[str, DirectOwnerIdentity], list[str], bool]:
        mapping = deepcopy(world_view.mapping)
        pair = world_view.pair
        transitions: list[str] = []
        if pair is None or world_view.world_time_ns is None or world_view.root is None:
            return {}, transitions, True
        current_pair = None
        if set(self._active_by_slot) == set(_SLOTS):
            objects = tuple(
                self._active_by_slot[slot].object_id for slot in _SLOTS
            )
            if all(isinstance(value, str) for value in objects):
                current_pair = objects
        if current_pair == pair:
            self._clear_pending_world()
            transitions.append("battle_slot_mapping_confirmed_by_world_positions")
            return mapping, transitions, False
        scene = self._scene_generation
        same_pending = (
            self._pending_world_pair == pair
            and self._pending_world_root == world_view.root
            and self._pending_world_scene == scene
        )
        if same_pending:
            if (
                self._pending_world_time_ns is not None
                and world_view.world_time_ns > self._pending_world_time_ns
            ):
                self._pending_world_count += 1
                self._pending_world_time_ns = world_view.world_time_ns
        else:
            self._pending_world_pair = pair
            self._pending_world_root = world_view.root
            self._pending_world_scene = scene
            self._pending_world_time_ns = world_view.world_time_ns
            self._pending_world_count = 1
        if self._pending_world_count < 2:
            transitions.append("battle_slot_mapping_pending_world_corroboration")
            return {}, transitions, True
        self._clear_pending_world()
        transitions.append("battle_slot_mapping_from_world_positions")
        return mapping, transitions, False

    def _slot_mapping_from_player_hud(
        self,
        ui: Mapping[str, Any],
        extraction: _RosterExtraction,
    ) -> tuple[dict[str, DirectOwnerIdentity], str | None, str | None]:
        if ui.get("command_phase_candidate") not in {"top", "move"}:
            return {}, None, None
        if set(self._active_by_slot) != set(_SLOTS) or self._identity is None:
            return {}, None, None
        if set(extraction.rows_by_team) != _TEAM_INDICES:
            return {}, None, None
        rows = ui.get("hud_player_pokemon_candidates")
        if not isinstance(rows, list) or len(rows) != 2:
            return {}, None, None
        hud_owners: list[DirectOwnerIdentity] = []
        seen_objects: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping):
                return {}, None, None
            object_id = row.get("pokemon_object")
            if not _valid_object_id(object_id) or object_id in seen_objects:
                return {}, None, None
            team_index = extraction.object_to_team.get(object_id)
            owner = self._owner_from_row(
                extraction, team_index, slot=None,
                basis="player_hud_pokemon_object_identity")
            if owner is None or owner.object_id != object_id:
                return {}, None, None
            hud_owners.append(owner)
            seen_objects.add(object_id)
        previous_by_object = {
            owner.object_id: slot
            for slot, owner in self._active_by_slot.items()
            if owner.object_id
        }
        if len(previous_by_object) != 2:
            return {}, None, None
        matched = [
            (owner, previous_by_object[owner.object_id])
            for owner in hud_owners
            if owner.object_id in previous_by_object
        ]
        if len({slot for _owner, slot in matched}) != len(matched):
            return {}, None, None
        if len(matched) == 2:
            mapping = {
                slot: owner.with_slot(
                    slot, basis="player_hud_confirms_previous_battle_slots")
                for owner, slot in matched
            }
            return mapping, "player_hud_confirms_previous_battle_slots", (
                "battle_slot_mapping_confirmed_by_player_hud")
        if len(matched) != 1:
            return {}, "player_hud_unmapped_pair", (
                "battle_slot_mapping_cleared_by_player_hud")
        kept_owner, kept_slot = matched[0]
        vacated = next(slot for slot in _SLOTS if slot != kept_slot)
        incoming = next(
            owner for owner in hud_owners if owner.object_id != kept_owner.object_id)
        if incoming.team_index == kept_owner.team_index:
            return {}, "player_hud_unmapped_pair", (
                "battle_slot_mapping_cleared_by_player_hud")
        mapping = {
            kept_slot: kept_owner.with_slot(
                kept_slot, basis="player_hud_keeps_unreplaced_battle_slot"),
            vacated: incoming.with_slot(
                vacated, basis="player_hud_replacement_fills_vacated_slot"),
        }
        return mapping, "player_hud_single_replacement", (
            "battle_slot_mapping_replaced_from_player_hud")

    def _slot_mapping_from_values(
        self,
        values: Mapping[str, Any],
        extraction: _RosterExtraction,
        *,
        basis: str,
    ) -> tuple[dict[str, DirectOwnerIdentity], list[DirectEvidenceIssue]]:
        mapping: dict[str, DirectOwnerIdentity] = {}
        issues: list[DirectEvidenceIssue] = []
        for slot in _SLOTS:
            value = values.get(slot)
            if not isinstance(value, Mapping):
                issues.append(self._issue(
                    "active_slot_identity_unavailable",
                    path=f"ui.target_selection.active_player_slots.{slot}",
                ))
                continue
            team_index = value.get("team_index")
            owner = self._owner_from_row(extraction, team_index, slot=slot, basis=basis)
            if owner is None:
                issues.append(self._issue(
                    "active_slot_identity_not_in_current_roster",
                    path=f"ui.target_selection.active_player_slots.{slot}",
                    status=EvidenceStatus.CONTRADICTORY,
                ))
                continue
            supplied_object = value.get("pokemon_object") or value.get("object_id")
            if supplied_object is not None and owner.object_id is not None and supplied_object != owner.object_id:
                issues.append(self._issue(
                    "active_slot_object_disagrees_with_roster",
                    path=f"ui.target_selection.active_player_slots.{slot}.pokemon_object",
                    status=EvidenceStatus.CONTRADICTORY,
                ))
                continue
            mapping[slot] = owner
        if len({owner.team_index for owner in mapping.values()}) != len(mapping):
            issues.append(self._issue(
                "active_slot_duplicate_team_index",
                path="ui.target_selection.active_player_slots",
                status=EvidenceStatus.CONTRADICTORY,
            ))
        return mapping, issues

    @staticmethod
    def _owner_from_row(
        extraction: _RosterExtraction,
        team_index: Any,
        *,
        slot: str,
        basis: str,
    ) -> DirectOwnerIdentity | None:
        if team_index not in extraction.rows_by_team:
            return None
        owner = next((value for value in extraction.owners if value.team_index == team_index), None)
        return owner.with_slot(slot, basis=basis) if owner else None

    def _record_active_transition(
        self,
        mapping: Mapping[str, DirectOwnerIdentity],
        extraction: _RosterExtraction,
    ) -> list[str]:
        transitions: list[str] = []
        for slot, owner in mapping.items():
            old = self._active_by_slot.get(slot)
            if old is not None and old.team_index != owner.team_index:
                old_row = extraction.rows_by_team.get(old.team_index, {})
                old_current = old_row.get("current") if isinstance(old_row, Mapping) else None
                if isinstance(old_current, Mapping) and (
                    old_current.get("hp") == 0 or old_current.get("fainting") is True
                ):
                    transitions.append(f"faint_observed_before_replacement:{slot}")
                transitions.append(f"active_occupant_changed:{slot}")
            elif old is not None and old.team_index == owner.team_index:
                previous = self._last_current.get(owner.team_index, {})
                current = extraction.rows_by_team.get(owner.team_index, {}).get("current", {})
                if isinstance(current, Mapping) and any(
                    previous.get(key) != current.get(key) for key in ("mega_mode", "types")
                ):
                    transitions.append(f"form_or_type_change_preserved_slot:{slot}")
        return transitions

    def _owner_for_team(
        self,
        extraction: _RosterExtraction,
        active_slots: Mapping[str, DirectOwnerIdentity],
        team_index: int,
    ) -> DirectOwnerIdentity | None:
        owner = next((value for value in extraction.owners if value.team_index == team_index), None)
        if owner is None:
            return None
        slot = next((key for key, value in active_slots.items() if value.team_index == team_index), None)
        return owner.with_slot(slot, basis="resolved_group_index_and_battle_slot") if slot else owner

    def _build_fields(
        self,
        extraction: _RosterExtraction,
        active_slots: Mapping[str, DirectOwnerIdentity],
        *,
        source_time_ns: int,
        observed_at_ns: int | None,
    ) -> tuple[list[DirectFieldEvidence], list[DirectEvidenceIssue]]:
        fields: list[DirectFieldEvidence] = []
        issues: list[DirectEvidenceIssue] = []
        expires_at_ns = source_time_ns + self.max_ui_age_ns
        provenance = (
            "direct_reader",
            "player_owned_native_pokemon",
            "canonical_group_index",
            f"lifecycle_epoch:{self._lifecycle_epoch}",
        )
        for team_index in sorted(extraction.rows_by_team):
            row = extraction.rows_by_team[team_index]
            owner = self._owner_for_team(extraction, active_slots, team_index)
            current = row.get("current") if isinstance(row, Mapping) else None
            current = current if isinstance(current, Mapping) else {}
            prefix = f"roster[{team_index}]"
            species_valid = owner is not None and bool(owner.species_id)
            fields.append(self._field(
                f"{prefix}.species_id",
                owner.species_id if species_valid else None,
                owner,
                species_valid,
                source_time_ns,
                observed_at_ns,
                expires_at_ns,
                provenance,
                validation=(
                    "complete_player_roster",
                    "canonical_group_index",
                ) if species_valid else (),
                issue=None if species_valid else "species_identity_unavailable",
            ))
            hp = current.get("hp")
            max_hp = current.get("max_hp")
            hp_valid = type(hp) is int and type(max_hp) is int and max_hp > 0 and 0 <= hp <= max_hp
            fields.append(self._field(
                f"{prefix}.hp", hp if hp_valid else None, owner, hp_valid,
                source_time_ns, observed_at_ns, expires_at_ns, provenance,
                validation=("integer", "0<=hp<=max_hp") if hp_valid else (),
                issue=None if hp_valid else "hp_unavailable_or_invalid",
            ))
            fields.append(self._field(
                f"{prefix}.max_hp", max_hp if hp_valid else None, owner, hp_valid,
                source_time_ns, observed_at_ns, expires_at_ns, provenance,
                validation=("positive_integer",) if hp_valid else (),
                issue=None if hp_valid else "max_hp_unavailable_or_invalid",
            ))
            types = current.get("types")
            types_valid = isinstance(types, list) and bool(types) and all(
                isinstance(value, str) and value for value in types
            )
            fields.append(self._field(
                f"{prefix}.types", types if types_valid else None, owner, types_valid,
                source_time_ns, observed_at_ns, expires_at_ns, provenance,
                validation=("screen_reviewed_current_types",) if types_valid else (),
                issue=None if types_valid else "current_types_unavailable",
            ))
            status = current.get("status")
            status_code = current.get("status_code_candidate")
            status_basis = current.get("status_mapping_basis")
            reviewed_statuses = {
                (name, code, basis)
                for code, (name, basis) in REVIEWED_PLAYER_STATUS_CODES.items()
            }
            status_valid = (
                type(status_code) is int
                and (status, status_code, status_basis) in reviewed_statuses
            )
            fields.append(self._field(
                f"{prefix}.status", status if status_valid else None, owner, status_valid,
                source_time_ns, observed_at_ns, expires_at_ns, provenance + (
                    "partial_status_enum" if status_valid and not current.get("status_enum_complete") else "",
                ),
                validation=(
                    "reviewed_status_mapping",
                    str(status_basis),
                ) if status_valid else (),
                issue=None if status_valid else "status_unmapped_or_unavailable",
            ))
            mega_mode = current.get("mega_mode")
            mega_valid = type(mega_mode) is bool
            fields.append(self._field(
                f"{prefix}.mega_mode", mega_mode if mega_valid else None, owner, mega_valid,
                source_time_ns, observed_at_ns, expires_at_ns, provenance,
                validation=("native_bool",) if mega_valid else (),
                issue=None if mega_valid else "mega_mode_unavailable",
            ))
            stages = current.get("stat_stages")
            stage_names = {
                "attack",
                "defense",
                "special_attack",
                "special_defense",
                "speed",
                "accuracy",
                "evasion",
            }
            stages_valid = (
                isinstance(stages, Mapping)
                and set(stages) == stage_names
                and all(
                    type(value) is int and -6 <= value <= 6
                    for value in stages.values()
                )
            )
            fields.append(self._field(
                f"{prefix}.stat_stages", dict(stages) if stages_valid else None, owner, stages_valid,
                source_time_ns, observed_at_ns, expires_at_ns, provenance,
                validation=("native_stage_values",) if stages_valid else (),
                issue=None if stages_valid else "stat_stages_unavailable",
            ))
            ability_md = current.get("ability_md_id_candidate")
            ability_expected = ability_name_candidate(ability_md)
            ability_valid = (
                type(ability_md) is int
                and isinstance(ability_expected, str)
                and current.get("ability_name_candidate") == ability_expected
            )
            fields.append(self._field(
                f"{prefix}.ability",
                to_id_str(ability_expected) if ability_valid else None,
                owner,
                ability_valid,
                source_time_ns,
                observed_at_ns,
                expires_at_ns,
                provenance,
                validation=("reviewed_mdid_name",) if ability_valid else (),
                issue=None if ability_valid else "ability_name_unreviewed",
            ))
            item_md = current.get("item_md_id_candidate")
            item_empty = item_empty_reviewed(item_md)
            item_expected = item_name_candidate(item_md)
            if item_empty:
                item_valid = current.get("item_name_candidate") is None
                item_value = ""
            elif isinstance(item_expected, str):
                item_valid = current.get("item_name_candidate") == item_expected
                item_value = to_id_str(item_expected)
            else:
                item_valid = False
                item_value = None
            fields.append(self._field(
                f"{prefix}.item",
                item_value if item_valid else None,
                owner,
                item_valid,
                source_time_ns,
                observed_at_ns,
                expires_at_ns,
                provenance,
                validation=("reviewed_mdid_name",) if item_valid else (),
                issue=None if item_valid else "item_name_unreviewed",
            ))
            if not hp_valid:
                issues.append(self._issue("essential_hp_unavailable", path=f"{prefix}.hp"))
        return fields, issues

    @staticmethod
    def _field(
        path: str,
        value: Any,
        owner: DirectOwnerIdentity | None,
        valid: bool,
        source_time_ns: int,
        observed_at_ns: int | None,
        expires_at_ns: int,
        provenance: tuple[str, ...],
        *,
        validation: tuple[str, ...] = (),
        issue: str | None = None,
    ) -> DirectFieldEvidence:
        return DirectFieldEvidence(
            path=path,
            value=deepcopy(value),
            owner=owner,
            status=EvidenceStatus.AVAILABLE if valid else EvidenceStatus.UNAVAILABLE,
            source_time_ns=source_time_ns,
            observed_at_ns=observed_at_ns,
            expires_at_ns=expires_at_ns,
            provenance=tuple(value for value in provenance if value),
            validation=validation,
            issue=issue,
        )

    def _record_current(self, extraction: _RosterExtraction) -> None:
        self._last_current = {
            team_index: deepcopy(row.get("current") or {})
            for team_index, row in extraction.rows_by_team.items()
        }

    def _build_tracker_candidate(
        self,
        ui: Mapping[str, Any],
        extraction: _RosterExtraction,
        active_slots: Mapping[str, DirectOwnerIdentity],
        *,
        previous_active: Mapping[str, DirectOwnerIdentity] | None = None,
        source_time_ns: int,
        active_basis: str | None,
        blockers: list[str],
        contradictory: list[DirectEvidenceIssue],
    ) -> dict[str, Any] | None:
        if set(active_slots) != set(_SLOTS) or contradictory or self._identity is None:
            return None
        phase = ui.get("command_phase_candidate")
        state = {
            "top": "TURN_DECISION",
            "move": "MOVE_SELECTION",
            "target": "TARGET_SELECTION",
        }.get(phase)
        if state is None:
            return None
        ocr: dict[str, dict[str, Any]] = {}
        for slot, owner in active_slots.items():
            row = extraction.rows_by_team.get(owner.team_index)
            current = row.get("current") if isinstance(row, Mapping) else None
            current = current if isinstance(current, Mapping) else {}
            hp, max_hp = current.get("hp"), current.get("max_hp")
            if not (
                type(hp) is int
                and type(max_hp) is int
                and max_hp > 0
                and 0 <= hp <= max_hp
            ):
                return None
            fainting = current.get("fainting") is True or hp == 0
            if fainting:
                previous = previous_active.get(slot) if isinstance(previous_active, Mapping) else None
                same_occupant = (
                    previous is not None
                    and previous.team_index == owner.team_index
                )
                if not same_occupant:
                    # A.1.5: a new fainted mapping must not leak into active slots.
                    blockers.append(f"active_slot_fainted_or_fainting:{slot}")
                    return None
            ocr[f"player_slot_{slot}"] = {
                "species_id": owner.species_id,
                "name": owner.display_name,
                "hp": hp,
                "max_hp": max_hp,
                "hp_bar_present": True,
                "fainted": fainting,
                "types": deepcopy(current.get("types")),
                "status": current.get("status"),
                "status_code_candidate": current.get("status_code_candidate"),
                "status_mapping_basis": current.get("status_mapping_basis"),
                "status_enum_complete": current.get("status_enum_complete") is True,
                "mega_mode": current.get("mega_mode"),
                "stat_stages": deepcopy(current.get("stat_stages")),
                "direct_shadow_only": True,
                "direct_source_time_ns": source_time_ns,
                "direct_identity_basis": active_basis,
                "state_authority": False,
            }
        return {
            "state": state,
            "battle_format": "doubles",
            "ocr": ocr,
            "source": "direct_reader_shadow",
            "source_time_ns": source_time_ns,
            "battle_identity": self._identity.identity_key,
            "lifecycle_epoch": self._lifecycle_epoch,
            "direct_shadow_only": True,
            "state_authority": False,
        }


def _preserve_native_faint_memory(tracker: LiveBattleTracker) -> None:
    """Keep native bench faints across ``get_model_inputs`` remember-actives.

    Policy encoding copies living actives into ``_mon_memory``.  A fainted
    roster member can still occupy a stale active slot on non-command packets,
    which would otherwise resurrect bench HP after ``_apply_native_party_faints``.
    This wrap is private-clone only.
    """

    original = tracker._remember_actives

    def remember_without_resurrecting_faints() -> None:
        preserved = {
            key: deepcopy(mon)
            for key, mon in tracker._mon_memory.items()
            if mon.fainted or mon.hp == 0
        }
        original()
        for key, mon in preserved.items():
            current = tracker._mon_memory.get(key)
            if current is None or not current.fainted:
                tracker._mon_memory[key] = mon

    tracker._remember_actives = remember_without_resurrecting_faints


class DirectTrackerShadowAdapter:
    """Apply direct candidates only to a private tracker shadow.

    Passing an existing tracker is supported for convenience, but it is cloned
    before the first update.  The caller's tracker is never mutated, and this
    adapter has no input/tap capability.
    """

    def __init__(
        self,
        tracker: LiveBattleTracker | None = None,
        *,
        resolver: DirectBattleIdentityResolver | None = None,
        clock_mode: ClockMode | None = None,
        apply_a3_reviewed_fields: bool = False,
        apply_inferred_field_effects: bool = False,
        apply_reviewed_mdid_names: bool | None = None,
        apply_reviewed_native_field_effects: bool | None = None,
        advance_inferred_field_on_history_turn: bool = True,
    ) -> None:
        self.resolver = resolver or DirectBattleIdentityResolver()
        self.clock_mode: ClockMode = self.resolver.clock_mode if clock_mode is None else clock_mode
        if self.clock_mode not in ("live", "replay"):
            raise ValueError("clock_mode must be 'live' or 'replay'")
        self.tracker_apply_authorized = False
        self.apply_a3_reviewed_fields = bool(apply_a3_reviewed_fields)
        self.apply_inferred_field_effects = bool(apply_inferred_field_effects)
        self.apply_reviewed_mdid_names = (
            bool(apply_a3_reviewed_fields)
            if apply_reviewed_mdid_names is None
            else bool(apply_reviewed_mdid_names)
        )
        self.apply_reviewed_native_field_effects = (
            bool(apply_a3_reviewed_fields)
            if apply_reviewed_native_field_effects is None
            else bool(apply_reviewed_native_field_effects)
        )
        self.field_policy_version = (
            A3_FIELD_POLICY_VERSION
            if self.apply_a3_reviewed_fields
            else A2_FIELD_POLICY_VERSION
        )
        self.shadow_tracker = deepcopy(tracker) if tracker is not None else LiveBattleTracker(
            battle_format="doubles", player_side="p1"
        )
        _preserve_native_faint_memory(self.shadow_tracker)
        self.last_contract: DirectTrackerIngest | None = None
        self._field_inference = InferredFieldEffectTracker(
            advance_on_turn_clock=advance_inferred_field_on_history_turn,
        )
        self.last_inferred_field_effects = self._field_inference.snapshot()
        self._shadow_identity_key: str | None = None

    def reset(self) -> None:
        self.resolver.reset()
        self.shadow_tracker.reset()
        self.last_contract = None
        self._field_inference.reset()
        self.last_inferred_field_effects = self._field_inference.snapshot()
        self._shadow_identity_key = None

    def poison_integrity(
        self,
        packet: Mapping[str, Any],
        *,
        reason: str = "integrity_failed",
        detail: str | None = None,
        now_ns: int | None = None,
        clock_mode: ClockMode | None = None,
    ) -> DirectTrackerIngest:
        """Invalidate the private shadow without replaying corrupt ordering."""
        effective_clock = self.clock_mode if clock_mode is None else clock_mode
        contract = self.resolver.poison_integrity(
            packet,
            reason=reason,
            detail=detail,
            now_ns=now_ns,
            clock_mode=effective_clock,
        )
        self.shadow_tracker.reset()
        self._shadow_identity_key = None
        self._field_inference.reset()
        self.last_inferred_field_effects = self._field_inference.snapshot()
        self.last_contract = contract
        return contract

    def consume(
        self,
        packet: Mapping[str, Any],
        *,
        now_ns: int | None = None,
        clock_mode: ClockMode | None = None,
    ) -> DirectTrackerIngest:
        effective_clock = self.clock_mode if clock_mode is None else clock_mode
        if effective_clock not in ("live", "replay"):
            raise ValueError("clock_mode must be 'live' or 'replay'")
        contract = self.resolver.resolve(
            packet,
            now_ns=now_ns,
            clock_mode=effective_clock,
        )
        poisoned = self.resolver._poisoned or self.resolver._contract_is_lifecycle_poison(contract)
        if poisoned:
            self.shadow_tracker.reset()
            self._shadow_identity_key = None
            self._field_inference.reset()
            self.last_inferred_field_effects = self._field_inference.snapshot()
            blockers = tuple(dict.fromkeys((*contract.blockers, "clone_invalidated")))
            contract = replace(
                contract,
                blockers=blockers,
                shadow_tracker_applied=False,
                shadow_applied_fields=(),
            )
            self.last_contract = contract
            return contract
        if (
            contract.battle_identity is not None
            and contract.resolver_state_committed
        ):
            identity_key = contract.battle_identity.identity_key
            if (
                identity_key != self._shadow_identity_key
            ):
                # A shadow tracker is stateful too: identity changes must not
                # carry history, effects, opponent state, or bench state over
                # a battle boundary.  This also clears a caller-supplied
                # tracker clone when the first committed identity is observed.
                self.shadow_tracker.reset()
            self._shadow_identity_key = identity_key
        ui = packet.get("ui") if isinstance(packet.get("ui"), Mapping) else None
        self.last_inferred_field_effects = self._field_inference.consume(
            event=packet.get("event"),
            history=ui.get("history") if isinstance(ui, Mapping) else None,
            identity_key=self._shadow_identity_key,
            game_elapsed_turns=(
                ui.get("game_elapsed_turns_candidate")
                if isinstance(ui, Mapping)
                else None
            ),
        )
        applied = False
        applied_fields: tuple[str, ...] = ()
        withheld_fields: tuple[DirectEvidenceIssue, ...] = ()
        if contract.tracker_update_candidate is not None and not contract.blockers:
            candidate, applied_fields, withheld_fields = (
                self._approved_tracker_candidate(contract, now_ns=now_ns)
            )
            if candidate is not None:
                # This call is intentionally against the private clone only.  It
                # contains only A.2-approved identity and exact-HP fields and
                # never reaches the production tracker.
                self.shadow_tracker.update_from_perception(candidate)
                applied = True
                if self.apply_a3_reviewed_fields:
                    extra_applied, extra_withheld = self._apply_a3_fields(
                        contract,
                        now_ns=now_ns,
                    )
                    applied_fields = (*applied_fields, *extra_applied)
                    withheld_fields = (*withheld_fields, *extra_withheld)
                if self.apply_reviewed_mdid_names:
                    name_applied, name_withheld = self._apply_reviewed_mdid_names(
                        contract,
                        now_ns=now_ns,
                    )
                    applied_fields = (*applied_fields, *name_applied)
                    withheld_fields = (*withheld_fields, *name_withheld)
                if self.apply_inferred_field_effects:
                    inferred_applied = apply_inferred_field_to_tracker(
                        self.shadow_tracker,
                        self.last_inferred_field_effects,
                    )
                    applied_fields = (*applied_fields, *inferred_applied)
        if self._shadow_identity_key is not None:
            party_applied = self._apply_native_party_faints(contract, now_ns=now_ns)
            vacated = self._vacate_native_fainted_actives()
            if party_applied or vacated:
                applied = True
                applied_fields = (*applied_fields, *party_applied, *vacated)
        if self.apply_reviewed_native_field_effects:
            world = ui.get("native_world_candidate") if isinstance(ui, Mapping) else None
            native_applied = apply_native_field_to_tracker(
                self.shadow_tracker,
                world,
            )
            applied_fields = (*applied_fields, *native_applied)
            withheld_fields = (*withheld_fields, *_unknown_native_issues(world))
        contract = replace(
            contract,
            shadow_tracker_applied=applied,
            shadow_field_policy_version=self.field_policy_version,
            shadow_applied_fields=applied_fields,
            shadow_withheld_fields=withheld_fields,
        )
        self.last_contract = contract
        return contract

    @staticmethod
    def _approved_tracker_candidate(
        contract: DirectTrackerIngest,
        *,
        now_ns: int | None,
    ) -> tuple[dict[str, Any] | None, tuple[str, ...], tuple[DirectEvidenceIssue, ...]]:
        """Return the narrow A.2 private-tracker payload.

        Identity and exact HP are the only approved fields at this milestone.
        Status, types/forms, stages, items, abilities, effects, and legality
        remain evidence only for later gates.
        """

        source = contract.tracker_update_candidate
        evaluation_time_ns = (
            now_ns
            if _valid_int(now_ns)
            else contract.observed_at_ns
            if _valid_int(contract.observed_at_ns)
            else contract.source_time_ns
        )
        if not isinstance(source, Mapping) or not _valid_int(evaluation_time_ns):
            return None, (), (
                DirectEvidenceIssue(
                    code="field_application_time_unavailable",
                    status=EvidenceStatus.UNAVAILABLE,
                ),
            )

        filtered_ocr: dict[str, dict[str, Any]] = {}
        applied: list[str] = []
        withheld: list[DirectEvidenceIssue] = []
        for slot in _SLOTS:
            owner = contract.active_slots.get(slot)
            if owner is None:
                withheld.append(DirectEvidenceIssue(
                    code="approved_owner_unavailable",
                    path=f"active_slots.{slot}",
                    status=EvidenceStatus.UNAVAILABLE,
                ))
                continue
            if (
                owner.side != "player"
                or owner.battle_slot != slot
                or owner.identity_scope != "battle_continuity"
            ):
                withheld.append(DirectEvidenceIssue(
                    code="approved_owner_scope_invalid",
                    path=f"active_slots.{slot}",
                    status=EvidenceStatus.CONTRADICTORY,
                ))
                continue

            required = {
                "species_id": f"roster[{owner.team_index}].species_id",
                "hp": f"roster[{owner.team_index}].hp",
                "max_hp": f"roster[{owner.team_index}].max_hp",
            }
            values: dict[str, Any] = {}
            for target_key, path in required.items():
                evidence = contract.field(path)
                if evidence is None:
                    withheld.append(DirectEvidenceIssue(
                        code="approved_field_unavailable",
                        path=path,
                        status=EvidenceStatus.UNAVAILABLE,
                    ))
                    continue
                if (
                    evidence.owner is None
                    or evidence.owner.identity_key != owner.identity_key
                    or evidence.owner.battle_slot != slot
                ):
                    withheld.append(DirectEvidenceIssue(
                        code="approved_field_owner_mismatch",
                        path=path,
                        status=EvidenceStatus.CONTRADICTORY,
                    ))
                    continue
                if not evidence.is_fresh(evaluation_time_ns):
                    withheld.append(DirectEvidenceIssue(
                        code="approved_field_not_fresh",
                        path=path,
                        status=(
                            EvidenceStatus.STALE
                            if evidence.status is EvidenceStatus.AVAILABLE
                            else evidence.status
                        ),
                        detail=evidence.issue,
                    ))
                    continue
                values[target_key] = deepcopy(evidence.value)
                applied.append(path)

            if set(values) != set(required):
                continue
            filtered_ocr[f"player_slot_{slot}"] = {
                "species_id": values["species_id"],
                "name": owner.display_name,
                "hp": values["hp"],
                "max_hp": values["max_hp"],
                "hp_bar_present": True,
                "fainted": values["hp"] == 0,
                "direct_shadow_only": True,
                "direct_source_time_ns": contract.source_time_ns,
                "direct_identity_basis": owner.basis,
                "state_authority": False,
            }

        if withheld or set(filtered_ocr) != {
            "player_slot_a",
            "player_slot_b",
        }:
            return None, (), tuple(withheld)
        return {
            "state": source.get("state"),
            "battle_format": "doubles",
            "ocr": filtered_ocr,
            "source": "direct_reader_shadow",
            "source_time_ns": contract.source_time_ns,
            "battle_identity": (
                contract.battle_identity.identity_key
                if contract.battle_identity is not None
                else None
            ),
            "lifecycle_epoch": contract.lifecycle_epoch,
            "direct_shadow_only": True,
            "state_authority": False,
        }, tuple(applied), ()

    def _apply_native_party_faints(
        self,
        contract: DirectTrackerIngest,
        *,
        now_ns: int | None,
    ) -> tuple[str, ...]:
        """Mark player bench members fainted from native hp==0 without slot leak.

        Force-switch replacements often leave the field before a command-phase
        packet still lists the fainted occupant.  Species identity comes from
        the already-resolved player roster, not a new active mapping.
        """

        evaluation_time_ns = (
            now_ns
            if _valid_int(now_ns)
            else contract.observed_at_ns
            if _valid_int(contract.observed_at_ns)
            else contract.source_time_ns
        )
        if not _valid_int(evaluation_time_ns):
            return ()
        applied: list[str] = []
        tracker = self.shadow_tracker
        side = tracker.player_side
        for owner in contract.roster:
            if owner.side != "player" or not owner.species_id:
                continue
            hp_evidence = contract.field(f"roster[{owner.team_index}].hp")
            max_evidence = contract.field(f"roster[{owner.team_index}].max_hp")
            if (
                hp_evidence is None
                or max_evidence is None
                or not hp_evidence.is_fresh(evaluation_time_ns)
                or not max_evidence.is_fresh(evaluation_time_ns)
                or type(hp_evidence.value) is not int
                or type(max_evidence.value) is not int
                or hp_evidence.value != 0
                or max_evidence.value <= 0
            ):
                continue
            key = tracker._mem_key(side, owner.species_id)
            mem = tracker._mon_memory.get(key)
            if mem is None:
                continue
            mem.hp = 0
            mem.max_hp = max_evidence.value
            mem.fainted = True
            mem.focus_sash_survived = False
            tracker._mon_memory[key] = mem
            applied.append(f"roster[{owner.team_index}].fainted")
        return tuple(applied)

    def _vacate_native_fainted_actives(self) -> tuple[str, ...]:
        """Clear a living on-field mapping whose native roster HP is already 0.

        Idle packets can mark bench memory fainted without a command-phase slot
        update, which leaves a zombie active.  Vacate the slot without setting
        ``mon.fainted`` on the slot object: that flag blocks later replacements
        in ``update_from_perception``.  The faint stays in ``_mon_memory``.
        """

        tracker = self.shadow_tracker
        fainted = {
            roster_species_key(mon.species)
            for mon in tracker._mon_memory.values()
            if mon.species and (mon.fainted or mon.hp == 0)
        }
        if not fainted:
            return ()
        applied: list[str] = []
        side = tracker.player_side
        for pos in ("a", "b"):
            slot = f"{side}{pos}"
            mon = tracker.state.mons.get(slot)
            if mon is None or not mon.species:
                continue
            if roster_species_key(mon.species) not in fainted:
                continue
            if mon.fainted or mon.hp == 0:
                continue
            tracker._pending_replacement_slots[slot] = roster_species_key(mon.species)
            tracker._authoritative_active.pop(slot, None)
            tracker._pending_switch_out_species.add(roster_species_key(mon.species))
            mon.active = False
            mon.fainted = False
            mon.hp = 0
            mon.species = ""
            tracker.state.active.pop(slot, None)
            applied.append(f"active_slot_vacated:{pos}")
        return tuple(applied)

    def _apply_reviewed_mdid_names(
        self,
        contract: DirectTrackerIngest,
        *,
        now_ns: int | None,
    ) -> tuple[tuple[str, ...], tuple[DirectEvidenceIssue, ...]]:
        """Copy reviewed ability/item names onto the private clone only."""

        evaluation_time_ns = (
            now_ns
            if _valid_int(now_ns)
            else contract.observed_at_ns
            if _valid_int(contract.observed_at_ns)
            else contract.source_time_ns
        )
        if not _valid_int(evaluation_time_ns):
            return (), (
                DirectEvidenceIssue(
                    code="field_application_time_unavailable",
                    status=EvidenceStatus.UNAVAILABLE,
                ),
            )
        applied: list[str] = []
        withheld: list[DirectEvidenceIssue] = []
        for slot, owner in sorted(contract.active_slots.items()):
            mon = self.shadow_tracker.state.mons.get(f"p1{slot}")
            if mon is None:
                withheld.append(DirectEvidenceIssue(
                    code="approved_tracker_slot_unavailable",
                    path=f"active_slots.{slot}",
                    status=EvidenceStatus.UNAVAILABLE,
                ))
                continue
            for name in ("ability", "item"):
                path = f"roster[{owner.team_index}].{name}"
                evidence = contract.field(path)
                if evidence is None or evidence.status is not EvidenceStatus.AVAILABLE:
                    continue
                if (
                    evidence.owner is None
                    or evidence.owner.identity_key != owner.identity_key
                    or evidence.owner.battle_slot != slot
                ):
                    withheld.append(DirectEvidenceIssue(
                        code="approved_field_owner_mismatch",
                        path=path,
                        status=EvidenceStatus.CONTRADICTORY,
                    ))
                    continue
                if not evidence.is_fresh(evaluation_time_ns):
                    withheld.append(DirectEvidenceIssue(
                        code="approved_field_not_fresh",
                        path=path,
                        status=EvidenceStatus.STALE,
                    ))
                    continue
                if name == "ability":
                    if not isinstance(evidence.value, str) or not evidence.value:
                        withheld.append(DirectEvidenceIssue(
                            code="ability_name_invalid",
                            path=path,
                            status=EvidenceStatus.INVALID,
                        ))
                        continue
                    mon.ability = evidence.value
                    mon.ability_revealed = True
                else:
                    if evidence.value is None or not isinstance(evidence.value, str):
                        withheld.append(DirectEvidenceIssue(
                            code="item_name_invalid",
                            path=path,
                            status=EvidenceStatus.INVALID,
                        ))
                        continue
                    mon.item = evidence.value
                    mon.item_revealed = True
                applied.append(path)
        return tuple(applied), tuple(withheld)

    def _apply_a3_fields(
        self,
        contract: DirectTrackerIngest,
        *,
        now_ns: int | None,
    ) -> tuple[tuple[str, ...], tuple[DirectEvidenceIssue, ...]]:
        """Apply reviewed player status, stages, and Mega state to the clone."""

        evaluation_time_ns = (
            now_ns
            if _valid_int(now_ns)
            else contract.observed_at_ns
            if _valid_int(contract.observed_at_ns)
            else contract.source_time_ns
        )
        if not _valid_int(evaluation_time_ns):
            return (), (
                DirectEvidenceIssue(
                    code="field_application_time_unavailable",
                    status=EvidenceStatus.UNAVAILABLE,
                ),
            )

        stage_names = {
            "attack": "atk",
            "defense": "def",
            "special_attack": "spa",
            "special_defense": "spd",
            "speed": "spe",
            "accuracy": "accuracy",
            "evasion": "evasion",
        }
        applied: list[str] = []
        withheld: list[DirectEvidenceIssue] = []
        for slot, owner in sorted(contract.active_slots.items()):
            mon = self.shadow_tracker.state.mons.get(f"p1{slot}")
            if mon is None:
                withheld.append(DirectEvidenceIssue(
                    code="approved_tracker_slot_unavailable",
                    path=f"active_slots.{slot}",
                    status=EvidenceStatus.UNAVAILABLE,
                ))
                continue
            fields = {
                "status": contract.field(f"roster[{owner.team_index}].status"),
                "stat_stages": contract.field(
                    f"roster[{owner.team_index}].stat_stages"
                ),
                "mega_mode": contract.field(
                    f"roster[{owner.team_index}].mega_mode"
                ),
            }
            for name, evidence in fields.items():
                path = f"roster[{owner.team_index}].{name}"
                if evidence is None or evidence.status is not EvidenceStatus.AVAILABLE:
                    withheld.append(DirectEvidenceIssue(
                        code="approved_field_unavailable",
                        path=path,
                        status=(
                            evidence.status
                            if evidence is not None
                            else EvidenceStatus.UNAVAILABLE
                        ),
                        detail=evidence.issue if evidence is not None else None,
                    ))
                    continue
                if (
                    evidence.owner is None
                    or evidence.owner.identity_key != owner.identity_key
                    or evidence.owner.battle_slot != slot
                ):
                    withheld.append(DirectEvidenceIssue(
                        code="approved_field_owner_mismatch",
                        path=path,
                        status=EvidenceStatus.CONTRADICTORY,
                    ))
                    continue
                if not evidence.is_fresh(evaluation_time_ns):
                    withheld.append(DirectEvidenceIssue(
                        code="approved_field_not_fresh",
                        path=path,
                        status=EvidenceStatus.STALE,
                    ))
                    continue

                if name == "status":
                    if evidence.value not in {
                        name for name, _basis in REVIEWED_PLAYER_STATUS_CODES.values()
                    }:
                        withheld.append(DirectEvidenceIssue(
                            code="status_mapping_not_reviewed",
                            path=path,
                            status=EvidenceStatus.UNAVAILABLE,
                        ))
                        continue
                    mon.status = "" if evidence.value == "none" else evidence.value
                elif name == "stat_stages":
                    values = evidence.value
                    if (
                        not isinstance(values, Mapping)
                        or set(values) != set(stage_names)
                        or any(
                            type(value) is not int or not -6 <= value <= 6
                            for value in values.values()
                        )
                    ):
                        withheld.append(DirectEvidenceIssue(
                            code="stat_stages_invalid",
                            path=path,
                            status=EvidenceStatus.INVALID,
                        ))
                        continue
                    mon.boosts = {
                        target: values[source]
                        for source, target in stage_names.items()
                    }
                else:
                    if type(evidence.value) is not bool:
                        withheld.append(DirectEvidenceIssue(
                            code="mega_mode_invalid",
                            path=path,
                            status=EvidenceStatus.INVALID,
                        ))
                        continue
                    mon.mega = evidence.value
                applied.append(path)
        return tuple(applied), tuple(withheld)

    def comparison_snapshot(self, *, include_policy: bool = True) -> dict[str, Any]:
        """Serialize private state, optionally including non-advancing policy inputs.

        Passive helper consumers only need state/field values. Keep the active
        memory update performed by get_model_inputs, but skip tensor encoding,
        bench reconstruction, and legal-action masks for those consumers.
        """

        policy = None
        if include_policy:
            observation, masks = self.shadow_tracker.get_model_inputs(advance=False)
            policy = {
                "observation_shape": list(observation.shape),
                "observation": observation.tolist(),
                "masks": (
                    {slot: value.tolist() for slot, value in sorted(masks.items())}
                    if masks is not None else None
                ),
                "advance": False,
            }
        else:
            self.shadow_tracker._remember_actives()
        mons = {}
        for slot in ("p1a", "p1b"):
            mon = self.shadow_tracker.state.mons.get(slot)
            if mon is None:
                continue
            mons[slot] = {
                "species": mon.species,
                "hp": mon.hp,
                "max_hp": mon.max_hp,
                "active": mon.active,
                "fainted": mon.fainted,
            }
        snapshot = {
            "schema_version": 1,
            "field_policy_version": self.field_policy_version,
            "state": {
                "ui_state": self.shadow_tracker.last_ui_state,
                "active": dict(sorted(self.shadow_tracker.state.active.items())),
                "mons": mons,
            },
            "policy": policy,
            "applied_fields": (
                list(self.last_contract.shadow_applied_fields)
                if self.last_contract is not None
                else []
            ),
            "tracker_apply_authorized": False,
            "state_authority": False,
            "command_ready": False,
        }
        if self.apply_reviewed_native_field_effects:
            snapshot["field"] = {
                "weather": self.shadow_tracker.state.field.weather,
                "terrain": self.shadow_tracker.state.field.terrain,
                "trick_room": self.shadow_tracker.state.field.trick_room,
                "tailwind_p1": self.shadow_tracker.state.field.tailwind_p1,
                "tailwind_p2": self.shadow_tracker.state.field.tailwind_p2,
                "light_screen_p1": self.shadow_tracker.state.field.light_screen_p1,
                "light_screen_p2": self.shadow_tracker.state.field.light_screen_p2,
                "reflect_p1": self.shadow_tracker.state.field.reflect_p1,
                "reflect_p2": self.shadow_tracker.state.field.reflect_p2,
            }
        return snapshot
