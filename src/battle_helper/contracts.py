"""Versioned input contracts for the battle helper.

The central rule this module exists to enforce is that a precise calculation may
have uncertain inputs. Every value the helper reasons about therefore carries
where it came from (:class:`Provenance`), how long it stays true
(:class:`FactLifetime`), and whether it is known at all. A matched public roster
supplies *candidate* stats; it never becomes an observation.

Nothing here computes anything. :mod:`src.battle_helper.speed` and
:mod:`src.battle_helper.damage` consume these types and emit the result models
in :mod:`src.battle_helper.results`.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Generic, Iterable, Literal, Mapping, TypeVar

from .stats import HpInterval, HpObservation, StatSpread, StatSystem

SCHEMA_VERSION = 1

Side = Literal["us", "them"]
SlotId = Literal["A", "B"]
SIDES: tuple[Side, ...] = ("us", "them")
SLOTS: tuple[SlotId, ...] = ("A", "B")

T = TypeVar("T")


class Provenance(Enum):
    """Where a value came from. Never collapse these into "known"."""

    OBSERVED = "observed"
    """Read from the running game during this battle."""

    OWN_TEAM_PROFILE = "own_team_profile"
    """Our own imported team, which we control and can verify on screen."""

    MANUAL = "manual"
    """A user-entered factual correction about the real board."""

    PUBLISHED_CANDIDATE = "published_candidate"
    """A spread/set from a matched public team. Compatible, not confirmed."""

    META_ASSUMPTION = "meta_assumption"
    """A format-level assumption when no convincing team match exists."""

    INFERRED = "inferred"
    """Derived from evidence by the helper, with the evidence recorded."""

    SCENARIO = "scenario"
    """A hypothetical overlay. Must never be written back to live state."""

    DEFAULT = "default"
    """A structural placeholder. Display as unknown, never as a real value."""


ASSUMED_PROVENANCE: frozenset[Provenance] = frozenset(
    {Provenance.PUBLISHED_CANDIDATE, Provenance.META_ASSUMPTION, Provenance.INFERRED,
     Provenance.SCENARIO, Provenance.DEFAULT}
)
FACTUAL_PROVENANCE: frozenset[Provenance] = frozenset(
    {Provenance.OBSERVED, Provenance.OWN_TEAM_PROFILE, Provenance.MANUAL}
)


class FactLifetime(Enum):
    """How long a value survives without fresh corroboration."""

    SNAPSHOT = "snapshot"
    """Needs evidence in the current snapshot: HP, slot ownership, phase."""

    WHILE_ACTIVE = "while_active"
    """Survives until the Pokémon leaves the field: boosts, volatiles."""

    TURN = "turn"
    """Valid for the current turn only."""

    BATTLE = "battle"
    """Stays known for the rest of the battle: a revealed move."""

    ROSTER = "roster"
    """Stable for the roster: species identity, our imported spread."""


class Phase(Enum):
    UNKNOWN = "unknown"
    TEAM_PREVIEW = "team_preview"
    TURN_DECISION = "turn_decision"
    MOVE_SELECTION = "move_selection"
    TARGET_SELECTION = "target_selection"
    FORCE_SWITCH = "force_switch"
    ANIMATION = "animation"
    FINISHED = "finished"


@dataclass(frozen=True)
class Fact(Generic[T]):
    """A value plus everything needed to decide how much to trust it."""

    value: T | None = None
    provenance: Provenance = Provenance.DEFAULT
    known: bool = False
    lifetime: FactLifetime = FactLifetime.SNAPSHOT
    entity_id: str = ""
    field_name: str = ""
    evidence_id: str = ""
    evidence_time_ns: int | None = None
    valid_until_ns: int | None = None
    interval: tuple[float, float] | None = None
    notes: tuple[str, ...] = ()

    @property
    def is_assumption(self) -> bool:
        return self.provenance in ASSUMED_PROVENANCE

    @property
    def is_factual(self) -> bool:
        return self.known and self.provenance in FACTUAL_PROVENANCE

    def is_fresh(self, now_ns: int | None) -> bool:
        if self.valid_until_ns is None or now_ns is None:
            return True
        return now_ns <= self.valid_until_ns

    def or_default(self, fallback: T) -> T:
        return self.value if self.known and self.value is not None else fallback

    def with_note(self, note: str) -> "Fact[T]":
        if note in self.notes:
            return self
        return replace(self, notes=self.notes + (note,))

    def describe(self) -> str:
        if not self.known:
            return "unknown"
        return f"{self.value} ({self.provenance.value})"


def unknown_fact(
    *,
    entity_id: str = "",
    field_name: str = "",
    lifetime: FactLifetime = FactLifetime.SNAPSHOT,
    notes: Iterable[str] = (),
) -> Fact:
    return Fact(
        value=None,
        provenance=Provenance.DEFAULT,
        known=False,
        lifetime=lifetime,
        entity_id=entity_id,
        field_name=field_name,
        notes=tuple(notes),
    )


def known_fact(
    value: T,
    provenance: Provenance,
    *,
    lifetime: FactLifetime = FactLifetime.SNAPSHOT,
    entity_id: str = "",
    field_name: str = "",
    evidence_id: str = "",
    evidence_time_ns: int | None = None,
    valid_until_ns: int | None = None,
    interval: tuple[float, float] | None = None,
    notes: Iterable[str] = (),
) -> Fact[T]:
    return Fact(
        value=value,
        provenance=provenance,
        known=True,
        lifetime=lifetime,
        entity_id=entity_id,
        field_name=field_name,
        evidence_id=evidence_id,
        evidence_time_ns=evidence_time_ns,
        valid_until_ns=valid_until_ns,
        interval=interval,
        notes=tuple(notes),
    )


def observed(value: T, **kwargs) -> Fact[T]:
    return known_fact(value, Provenance.OBSERVED, **kwargs)


def from_own_team(value: T, **kwargs) -> Fact[T]:
    kwargs.setdefault("lifetime", FactLifetime.ROSTER)
    return known_fact(value, Provenance.OWN_TEAM_PROFILE, **kwargs)


def manual(value: T, **kwargs) -> Fact[T]:
    return known_fact(value, Provenance.MANUAL, **kwargs)


@dataclass(frozen=True)
class RevealedMove:
    """A move we have actually seen used, or read from an open team sheet.

    ``slot_index`` stays ``None`` unless the real move slot is known: seeing a
    move proves membership, not its position in the opponent's move list.
    """

    move_id: str
    provenance: Provenance = Provenance.OBSERVED
    first_seen_turn: int | None = None
    evidence_id: str = ""
    slot_index: int | None = None
    notes: tuple[str, ...] = ()


@dataclass(frozen=True)
class FieldEffect:
    """One weather/terrain/side effect with an honest remaining-turn value.

    ``remaining_turns`` is only set when both the start and the duration are
    established. Otherwise ``remaining_interval`` carries the bound, or both stay
    ``None`` for a plain "active, duration unknown".
    """

    effect_id: str
    active: bool = True
    provenance: Provenance = Provenance.OBSERVED
    remaining_turns: int | None = None
    remaining_interval: tuple[int, int] | None = None
    source_entity_id: str = ""
    layers: int | None = None
    notes: tuple[str, ...] = ()

    def describe_timer(self) -> str:
        if self.remaining_turns is not None:
            return f"{self.remaining_turns} turns"
        if self.remaining_interval is not None:
            low, high = self.remaining_interval
            return f"{low}-{high} turns"
        return "? turns"


@dataclass(frozen=True)
class FieldConditions:
    """Field and per-side conditions as observed, with unknowns left unknown."""

    weather: FieldEffect | None = None
    terrain: FieldEffect | None = None
    pseudo_weather: tuple[FieldEffect, ...] = ()
    side_conditions: Mapping[Side, tuple[FieldEffect, ...]] = field(
        default_factory=lambda: {"us": (), "them": ()}
    )

    @property
    def trick_room(self) -> FieldEffect | None:
        for effect in self.pseudo_weather:
            if effect.effect_id == "trickroom" and effect.active:
                return effect
        return None

    def side_effect(self, side: Side, effect_id: str) -> FieldEffect | None:
        for effect in self.side_conditions.get(side, ()):
            if effect.effect_id == effect_id and effect.active:
                return effect
        return None

    def active_effect_ids(self) -> tuple[str, ...]:
        out: list[str] = []
        for effect in (self.weather, self.terrain):
            if effect is not None and effect.active:
                out.append(effect.effect_id)
        out.extend(effect.effect_id for effect in self.pseudo_weather if effect.active)
        for side in SIDES:
            out.extend(
                f"{side}:{effect.effect_id}"
                for effect in self.side_conditions.get(side, ())
                if effect.active
            )
        return tuple(out)


@dataclass(frozen=True)
class SpeedOrderFact:
    """Equal-priority move order as a comparison of effective Speed.

    ``faster`` acted before ``slower`` after accounting for Trick Room.  That
    proves a non-strict effective-Speed inequality by default: equal Speed can
    win the random tie.  ``strict`` is reserved for evidence which independently
    rules a tie out.

    Boost / Tailwind / paralysis are the known modifiers on each species at
    observation time. Later boards translate through those and the current
    modifiers before clipping displayed ranges.
    """

    faster: str
    slower: str
    trick_room: bool = False
    faster_boost: int = 0
    slower_boost: int = 0
    faster_tailwind: bool = False
    slower_tailwind: bool = False
    faster_paralyzed: bool = False
    slower_paralyzed: bool = False
    strict: bool = False
    trusted: bool = True
    evidence_id: str = ""
    confounders: tuple[str, ...] = ()

    def as_dict(self) -> dict[str, Any]:
        return {
            "faster": self.faster,
            "slower": self.slower,
            "trick_room": self.trick_room,
            "faster_boost": self.faster_boost,
            "slower_boost": self.slower_boost,
            "faster_tailwind": self.faster_tailwind,
            "slower_tailwind": self.slower_tailwind,
            "faster_paralyzed": self.faster_paralyzed,
            "slower_paralyzed": self.slower_paralyzed,
            "strict": self.strict,
            "trusted": self.trusted,
            "evidence_id": self.evidence_id,
            "confounders": list(self.confounders),
        }


def parse_speed_order_fact(raw: Any) -> SpeedOrderFact | None:
    """Accept a packet dict, a SpeedOrderFact, or the older (faster, slower, tr) tuple."""

    if isinstance(raw, SpeedOrderFact):
        return raw

    def _id(value: object) -> str:
        return "".join(char for char in str(value or "").lower() if char.isalnum())

    def _bool(value: object, default: bool = False) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"true", "yes", "1", "on"}:
                return True
            if normalized in {"false", "no", "0", "off", ""}:
                return False
        return default

    def _stage(value: object) -> int:
        try:
            return max(-6, min(6, int(value or 0)))
        except (TypeError, ValueError, OverflowError):
            return 0

    faster = ""
    slower = ""
    trick_room = False
    faster_boost = slower_boost = 0
    faster_tailwind = slower_tailwind = False
    faster_paralyzed = slower_paralyzed = False
    strict = False
    trusted = True
    evidence_id = ""
    confounders: tuple[str, ...] = ()
    if isinstance(raw, Mapping):
        faster = _id(raw.get("faster"))
        slower = _id(raw.get("slower"))
        trick_room = _bool(raw.get("trick_room"))
        faster_boost = _stage(raw.get("faster_boost"))
        slower_boost = _stage(raw.get("slower_boost"))
        faster_tailwind = _bool(raw.get("faster_tailwind"))
        slower_tailwind = _bool(raw.get("slower_tailwind"))
        faster_paralyzed = _bool(raw.get("faster_paralyzed"))
        slower_paralyzed = _bool(raw.get("slower_paralyzed"))
        strict = _bool(raw.get("strict"))
        trusted = _bool(raw.get("trusted"), True)
        evidence_id = str(raw.get("evidence_id") or "")
        raw_confounders = raw.get("confounders")
        if isinstance(raw_confounders, (list, tuple)):
            confounders = tuple(str(item) for item in raw_confounders if str(item))
    elif isinstance(raw, (list, tuple)) and len(raw) >= 2:
        faster = _id(raw[0])
        slower = _id(raw[1])
        trick_room = _bool(raw[2]) if len(raw) > 2 else False
    else:
        return None
    if not faster or not slower or faster == slower:
        return None
    return SpeedOrderFact(
        faster=faster,
        slower=slower,
        trick_room=trick_room,
        faster_boost=_stage(faster_boost),
        slower_boost=_stage(slower_boost),
        faster_tailwind=faster_tailwind,
        slower_tailwind=slower_tailwind,
        faster_paralyzed=faster_paralyzed,
        slower_paralyzed=slower_paralyzed,
        strict=strict,
        trusted=trusted and not confounders,
        evidence_id=evidence_id,
        confounders=confounders,
    )


@dataclass(frozen=True)
class PokemonState:
    """One Pokémon's observed state, keyed by a stable roster identity.

    ``entity_id`` identifies the Pokémon for the whole battle; ``slot`` is where
    it currently stands and can move or become ``None``. Keeping them apart is
    what stops a switch from silently retargeting a cached calculation.
    """

    entity_id: str
    side: Side
    roster_index: int | None = None
    slot: SlotId | None = None
    species: Fact[str] = field(default_factory=unknown_fact)
    base_species: Fact[str] = field(default_factory=unknown_fact)
    types: Fact[tuple[str, ...]] = field(default_factory=unknown_fact)
    level: int = 50
    item: Fact[str] = field(default_factory=unknown_fact)
    original_item: Fact[str] = field(default_factory=unknown_fact)
    ability: Fact[str] = field(default_factory=unknown_fact)
    status: Fact[str] = field(default_factory=unknown_fact)
    hp: Fact[HpObservation] = field(default_factory=unknown_fact)
    boosts: Fact[Mapping[str, int]] = field(default_factory=unknown_fact)
    volatiles: Fact[tuple[str, ...]] = field(default_factory=unknown_fact)
    fainted: Fact[bool] = field(default_factory=unknown_fact)
    revealed_moves: tuple[RevealedMove, ...] = ()
    final_stats: Fact[Mapping[str, int]] = field(default_factory=unknown_fact)
    spread: StatSpread | None = None
    mega_evolved: Fact[bool] = field(default_factory=unknown_fact)
    mega_capable: Fact[bool] = field(default_factory=unknown_fact)
    tera_type: Fact[str] = field(default_factory=unknown_fact)
    display_name: str = ""
    species_candidates: tuple[str, ...] = ()
    native_identity_candidate: Mapping[str, Any] | None = None
    notes: tuple[str, ...] = ()
    gender: Fact[str] = field(default_factory=unknown_fact)

    @property
    def is_active(self) -> bool:
        return self.slot is not None

    @property
    def is_ours(self) -> bool:
        return self.side == "us"

    @property
    def revealed_move_ids(self) -> tuple[str, ...]:
        return tuple(move.move_id for move in self.revealed_moves)

    @property
    def has_exact_stats(self) -> bool:
        """True only when the stats are factual, not candidate-derived."""
        return self.final_stats.is_factual

    def label(self) -> str:
        species = self.species.value or self.base_species.value or "?"
        return self.display_name or str(species)

    def hp_interval(self, max_hp: int | None = None) -> HpInterval | None:
        """Resolve the HP observation against a candidate's maximum HP.

        An opposing percentage only becomes an interval once some candidate
        supplies a maximum, which is why ``max_hp`` is a parameter here.
        """
        if self.hp.known and isinstance(self.hp.value, HpObservation):
            return self.hp.value.resolve(max_hp)
        if max_hp:
            return HpInterval(low=max_hp, high=max_hp, max_hp=max_hp, exact=False,
                              notes=("hp_unobserved_assumed_full",))
        return None


@dataclass(frozen=True)
class Coverage:
    """Which parts of a snapshot were actually resolved by the reader."""

    fields_present: tuple[str, ...] = ()
    fields_missing: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    integrity_ok: bool = True

    @property
    def complete(self) -> bool:
        return self.integrity_ok and not self.fields_missing and not self.blockers


@dataclass(frozen=True)
class BattleSnapshot:
    """One coherent, immutable view of the board.

    Consumers must treat a snapshot as atomic: mixing two sequences produces
    results that describe no real board state.
    """

    schema_version: int = SCHEMA_VERSION
    battle_id: str = ""
    session_id: str = ""
    sequence: int = 0
    lifecycle_epoch: int = 0
    turn: Fact[int] = field(default_factory=unknown_fact)
    phase: Phase = Phase.UNKNOWN
    capture_time_ns: int | None = None
    source_time_ns: int | None = None
    format_id: str = ""
    ruleset_hash: str = ""
    our_side: Side = "us"
    mons: Mapping[str, PokemonState] = field(default_factory=dict)
    actives: Mapping[tuple[Side, SlotId], str] = field(default_factory=dict)
    preview_roster: Mapping[Side, tuple[str, ...]] = field(default_factory=dict)
    brought: Mapping[Side, tuple[str, ...]] = field(default_factory=dict)
    field_conditions: FieldConditions = field(default_factory=FieldConditions)
    accepted_event_ids: tuple[str, ...] = ()
    coverage: Coverage = field(default_factory=Coverage)
    source: str = "unknown"
    state_authority: bool = False
    notes: tuple[str, ...] = ()
    observed_speed_order: tuple[SpeedOrderFact, ...] = ()
    match_stage: str = "waiting"
    replacement_slots: tuple[SlotId, ...] = ()
    fainted_species: Mapping[Side, tuple[str, ...]] = field(default_factory=dict)
    mega_used_sides: tuple[Side, ...] = ()

    def active_entity(self, side: Side, slot: SlotId) -> str | None:
        return self.actives.get((side, slot))

    def active(self, side: Side, slot: SlotId) -> PokemonState | None:
        entity_id = self.active_entity(side, slot)
        return self.mons.get(entity_id) if entity_id else None

    def actives_for(self, side: Side) -> tuple[PokemonState, ...]:
        out = []
        for slot in SLOTS:
            mon = self.active(side, slot)
            if mon is not None:
                out.append(mon)
        return tuple(out)

    def bench_for(self, side: Side) -> tuple[PokemonState, ...]:
        active_ids = set(self.actives.values())
        return tuple(
            mon
            for mon in self.mons.values()
            if mon.side == side and mon.entity_id not in active_ids
        )

    def age_ns(self, now_ns: int | None) -> int | None:
        if now_ns is None or self.capture_time_ns is None:
            return None
        return max(0, now_ns - self.capture_time_ns)

    def is_stale(self, now_ns: int | None, max_age_ns: int) -> bool:
        age = self.age_ns(now_ns)
        return age is not None and age > max_age_ns

    def identity_key(self) -> str:
        return f"{self.battle_id}:{self.lifecycle_epoch}:{self.sequence}"

    def context_fingerprint(self) -> str:
        """Stable hash of everything a calculation depends on.

        Two snapshots with the same fingerprint produce identical analysis, so
        this is what the service caches on and what rejects a late result that
        belongs to a board that no longer exists.
        """
        payload = {
            "format": self.format_id,
            "ruleset": self.ruleset_hash,
            "actives": sorted(f"{side}{slot}={entity}" for (side, slot), entity in self.actives.items()),
            "field": list(self.field_conditions.active_effect_ids()),
            "fainted": {
                side: list(self.fainted_species.get(side) or ())
                for side in ("us", "them")
            },
            "mega_used_sides": list(self.mega_used_sides),
            "speed_order": [
                fact.as_dict()
                for raw in self.observed_speed_order
                if (fact := parse_speed_order_fact(raw)) is not None
            ],
            "mons": sorted(
                json.dumps(
                    {
                        "id": mon.entity_id,
                        "species": mon.species.value,
                        "species_candidates": list(mon.species_candidates),
                        "native_identity_candidate": (
                            dict(mon.native_identity_candidate)
                            if mon.native_identity_candidate is not None
                            else None
                        ),
                        "item": mon.item.value if mon.item.known else None,
                        "ability": mon.ability.value if mon.ability.known else None,
                        **({"gender": mon.gender.value} if mon.gender.known else {}),
                        "status": mon.status.value if mon.status.known else None,
                        "boosts": dict(sorted((mon.boosts.value or {}).items())) if mon.boosts.known else None,
                        "volatiles": sorted(mon.volatiles.value or ()) if mon.volatiles.known else None,
                        "hp": [
                            mon.hp.value.current,
                            mon.hp.value.maximum,
                            mon.hp.value.percent,
                            mon.hp.value.fainted,
                        ]
                        if mon.hp.known and isinstance(mon.hp.value, HpObservation)
                        else None,
                        "stats": dict(sorted((mon.final_stats.value or {}).items()))
                        if mon.final_stats.known
                        else None,
                        "moves": list(mon.revealed_move_ids),
                        "mega": mon.mega_evolved.value if mon.mega_evolved.known else None,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                )
                for mon in self.mons.values()
            ),
        }
        blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CandidateSource:
    """Where a candidate set came from, including how to re-check it."""

    kind: Literal["published_team", "meta_marginal", "meta_featured_set", "manual", "unknown"]
    name: str = ""
    url: str = ""
    retrieved_at: str = ""
    content_hash: str = ""
    population: str = ""
    """Which population the numbers describe: ladder, tournament selection, etc."""
    notes: tuple[str, ...] = ()


UNKNOWN_SOURCE = CandidateSource(kind="unknown", name="unlisted", population="none")


@dataclass(frozen=True)
class SetCandidate:
    """A complete or partial set the opponent *might* be running."""

    candidate_id: str
    species: str
    spread: StatSpread | None = None
    item: str | None = None
    ability: str | None = None
    moves: tuple[str, ...] = ()
    tera_type: str | None = None
    level: int = 50
    mega_species: str | None = None
    source: CandidateSource = UNKNOWN_SOURCE
    derived_stats: Mapping[str, int] | None = None
    weight: float | None = None
    weight_basis: Literal["none", "uniform", "usage_frequency", "match_rank"] = "none"
    supporting_evidence: tuple[str, ...] = ()
    contradicting_evidence: tuple[str, ...] = ()
    is_unknown_alternative: bool = False
    notes: tuple[str, ...] = ()

    @property
    def stat_system(self) -> StatSystem:
        return self.spread.system if self.spread else StatSystem.UNKNOWN

    @property
    def has_spread(self) -> bool:
        return self.spread is not None and self.spread.is_complete

    @property
    def completeness(self) -> float:
        """Fraction of the fields a damage calculation would like to have."""
        present = sum(
            [
                bool(self.species),
                self.has_spread,
                self.item is not None,
                self.ability is not None,
                len(self.moves) >= 4,
            ]
        )
        return present / 5.0

    def missing_fields(self) -> tuple[str, ...]:
        missing = []
        if not self.has_spread:
            missing.append("spread")
        if self.item is None:
            missing.append("item")
        if self.ability is None:
            missing.append("ability")
        if len(self.moves) < 4:
            missing.append("moves")
        return tuple(missing)

    def describe(self) -> str:
        bits = [self.species]
        if self.item:
            bits.append(f"@ {self.item}")
        if self.ability:
            bits.append(f"[{self.ability}]")
        if self.spread:
            bits.append(self.spread.describe())
        return " ".join(bits)


def unknown_alternative(species: str, *, candidate_id: str = "") -> SetCandidate:
    """The always-retained "not one of the listed builds" hypothesis."""
    return SetCandidate(
        candidate_id=candidate_id or f"unknown:{species}",
        species=species,
        source=UNKNOWN_SOURCE,
        is_unknown_alternative=True,
        notes=("custom_or_unlisted_build",),
    )


@dataclass(frozen=True)
class TeamHypothesis:
    """A joint hypothesis about the opposing team.

    Members are kept together deliberately: six independently chosen favourites
    are not a team, and mixing them destroys the correlations that make a public
    roster match informative in the first place.
    """

    hypothesis_id: str
    roster: tuple[str, ...]
    members: tuple[SetCandidate, ...] = ()
    source: CandidateSource = UNKNOWN_SOURCE
    match_category: Literal[
        "exact_roster", "partial_roster", "same_roster_other_spread", "species_overlap", "unlisted"
    ] = "unlisted"
    match_reasons: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    rank: int | None = None
    weight: float | None = None
    is_unknown_alternative: bool = False
    notes: tuple[str, ...] = ()

    def member_for(self, species: str) -> SetCandidate | None:
        for member in self.members:
            if member.species == species:
                return member
        return None

    @property
    def coverage(self) -> float:
        if not self.members:
            return 0.0
        return sum(member.completeness for member in self.members) / len(self.members)


WEIGHT_BASES_WITH_MEANING: frozenset[str] = frozenset({"usage_frequency"})


@dataclass(frozen=True)
class CandidateBundle:
    """One joint assignment of candidate sets to the opposing side.

    Bundles, not individual sets, are the unit of calculation: an ability such as
    Beads of Ruin changes what the *partner's* attack does, so the two opposing
    slots have to be assumed together. A bundle with no assignment means "use
    observed values only".

    ``weight`` is only usable for probability arithmetic when ``weight_basis``
    says where it came from; a match ranking is not a frequency.
    """

    bundle_id: str
    label: str
    provenance: Provenance
    assignment: Mapping[str, SetCandidate] = field(default_factory=dict)
    weight: float | None = None
    weight_basis: Literal["none", "uniform", "usage_frequency", "match_rank"] = "none"
    source: CandidateSource = UNKNOWN_SOURCE
    hypothesis_id: str = ""
    is_unknown_alternative: bool = False
    notes: tuple[str, ...] = ()

    @property
    def has_defensible_weight(self) -> bool:
        return (
            self.weight is not None
            and self.weight > 0
            and self.weight_basis in WEIGHT_BASES_WITH_MEANING
        )


OBSERVED_ONLY_BUNDLE = CandidateBundle(
    bundle_id="observed_only",
    label="observed values only",
    provenance=Provenance.OBSERVED,
)


@dataclass(frozen=True)
class Correction:
    """A user-entered factual correction with explicit scope and reversibility."""

    correction_id: str
    entity_id: str
    field_name: str
    value: object
    scope: FactLifetime = FactLifetime.WHILE_ACTIVE
    created_at_ns: int | None = None
    reason: str = ""
    undone: bool = False
    conflicts_with_observation: bool = False

    def as_fact(self) -> Fact:
        return manual(
            self.value,
            lifetime=self.scope,
            entity_id=self.entity_id,
            field_name=self.field_name,
            evidence_id=self.correction_id,
            evidence_time_ns=self.created_at_ns,
            notes=("manual_correction",) + (("conflicts_with_observation",) if self.conflicts_with_observation else ()),
        )


@dataclass(frozen=True)
class ScenarioChange:
    """One hypothetical edit. Scenarios overlay a snapshot, never mutate it."""

    kind: Literal[
        "add_volatile", "remove_volatile", "set_boost", "set_field", "clear_field",
        "set_item", "set_ability", "set_hp", "mega_evolve", "switch_in", "set_status",
    ]
    entity_id: str = ""
    effect_id: str = ""
    stat: str = ""
    value: object = None

    def describe(self) -> str:
        target = self.entity_id or self.effect_id or "field"
        return f"{self.kind}({target}={self.value})"


@dataclass(frozen=True)
class Scenario:
    """A named what-if built from explicit changes on one input snapshot."""

    scenario_id: str
    label: str = ""
    changes: tuple[ScenarioChange, ...] = ()
    base_sequence: int | None = None
    unsupported: tuple[str, ...] = ()

    @property
    def is_live(self) -> bool:
        return not self.changes

    def describe(self) -> str:
        if self.is_live:
            return "live board"
        return self.label or ", ".join(change.describe() for change in self.changes)


LIVE_SCENARIO = Scenario(scenario_id="live", label="live board")
