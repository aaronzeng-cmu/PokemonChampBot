"""Result models the helper renders and a future bot adapter would consume.

These are deliberately explicit about what a number means. A damage roll
describes an attack that connects; whether it connects at all lives in
:class:`Feasibility`. A KO claim says which candidate set it holds against, and
never upgrades "guaranteed against every set I modelled" into "guaranteed".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

from .contracts import Provenance, Scenario, SlotId, Side
from .stats import HpInterval
from .calculation_receipts import CalculationInputs, QueryCalculation

ROLL_COUNT = 16

SpeedVerdict = Literal["faster", "slower", "tie", "uncertain", "unavailable"]
ThreatKind = Literal["revealed", "candidate_possible", "meta_possible", "scenario"]
TargetScope = Literal["single", "spread", "self", "ally", "unknown"]
CoverageUnit = Literal["none", "candidates", "species_spreads", "joint_pairs"]


@dataclass(frozen=True)
class RollDistribution:
    """Engine-returned equally likely rolls of one connecting hit.

    Normal and critical distributions are separate. Keep the returned count;
    fixed damage and unavailable mechanics need not supply a 16-roll ladder.
    """

    rolls: tuple[int, ...]
    max_hp: int

    def __post_init__(self) -> None:
        if self.max_hp <= 0:
            raise ValueError("max_hp must be positive")

    @property
    def low(self) -> int:
        return min(self.rolls) if self.rolls else 0

    @property
    def high(self) -> int:
        return max(self.rolls) if self.rolls else 0

    @property
    def mean(self) -> float:
        return sum(self.rolls) / len(self.rolls) if self.rolls else 0.0

    def percent(self, value: float) -> float:
        return 100.0 * value / self.max_hp

    @property
    def percent_range(self) -> tuple[float, float]:
        return (self.percent(self.low), self.percent(self.high))

    def ko_roll_count(self, remaining_hp: int) -> int:
        return sum(1 for roll in self.rolls if roll >= remaining_hp)

    def ko_fraction(self, remaining_hp: int) -> float:
        """Share of rolls that reach ``remaining_hp``, given the hit connects."""
        if not self.rolls:
            return 0.0
        return self.ko_roll_count(remaining_hp) / len(self.rolls)

    def hits_to_ko(self, remaining_hp: int) -> tuple[int | None, int | None]:
        """(best case, worst case) hit counts, ignoring healing and residuals."""
        if not self.rolls or self.high <= 0:
            return (None, None)
        best = -(-remaining_hp // self.high)
        worst = -(-remaining_hp // self.low) if self.low > 0 else None
        return (best, worst)

    def describe(self) -> str:
        low, high = self.percent_range
        return f"{self.low}-{self.high} ({low:.1f}-{high:.1f}%)"


@dataclass(frozen=True)
class Feasibility:
    """Whether an attack can reach its target, kept apart from its damage."""

    type_immune: bool = False
    ability_immune: bool = False
    immune_reason: str = ""
    protect_available: bool = False
    protect_active: bool = False
    breaks_protect: bool = False
    substitute_present: bool = False
    accuracy: int | None = None
    priority_block_candidates: tuple[str, ...] = ()
    redirect_candidates: tuple[str, ...] = ()
    survival_modifiers: tuple[str, ...] = ()
    unmodeled_intercepts: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def immune(self) -> bool:
        return self.type_immune or self.ability_immune

    @property
    def connection_uncertain(self) -> bool:
        return bool(
            self.protect_available
            or self.redirect_candidates
            or self.unmodeled_intercepts
            or (self.accuracy is not None and self.accuracy < 100)
        )

    def caveats(self) -> tuple[str, ...]:
        out: list[str] = []
        if self.accuracy is not None and self.accuracy < 100:
            out.append(f"{self.accuracy}% accuracy")
        if self.protect_active:
            out.append("protection active")
        elif self.protect_available:
            out.append("protection possible")
        if self.substitute_present:
            out.append("substitute absorbs the hit")
        if self.redirect_candidates:
            out.append("redirection possible: " + ", ".join(self.redirect_candidates))
        if self.priority_block_candidates:
            out.append("priority blocked by " + ", ".join(self.priority_block_candidates))
        if self.survival_modifiers:
            out.append("survival effect: " + ", ".join(self.survival_modifiers))
        if self.unmodeled_intercepts:
            out.append("unmodelled interception: " + ", ".join(self.unmodeled_intercepts))
        return tuple(out)


@dataclass(frozen=True)
class KoAssessment:
    """A KO claim with the scope it holds in.

    ``guaranteed_across_candidates`` means every modelled candidate dies on every
    roll. It says nothing about a set that was never modelled, which is why
    ``unknown_alternative_retained`` travels with it.
    """

    possible: bool = False
    guaranteed_across_candidates: bool = False
    probability: float | None = None
    probability_basis: Literal["none", "uniform_candidates", "weighted_candidates", "single_candidate"] = "none"
    candidate_count: int = 0
    candidate_coverage: float = 0.0
    coverage_unit: CoverageUnit = "none"
    unknown_alternative_retained: bool = True
    conditions: tuple[str, ...] = ()

    def describe(self) -> str:
        if not self.possible:
            return "no KO in modelled candidates"
        if self.guaranteed_across_candidates:
            scope = "guaranteed across modelled candidates"
            if self.unknown_alternative_retained:
                scope += " (unlisted sets not excluded)"
            return scope
        if self.probability is not None:
            text = f"{100.0 * self.probability:.0f}% KO if it connects ({self.probability_basis}"
            # A frequency-weighted probability is conditional on the opponent
            # running one of the spreads that were modelled, so the share of the
            # population those cover travels with the number.
            if self.probability_basis == "weighted_candidates" and self.candidate_coverage < 1.0:
                text += f", covering {100.0 * self.candidate_coverage:.0f}% of observed spreads"
            return text + ")"
        return "KO possible on some rolls"


@dataclass(frozen=True)
class CandidateDamage:
    """Damage against one specific candidate set."""

    candidate_id: str
    candidate_label: str
    provenance: Provenance
    distribution: RollDistribution | None
    crit_distribution: RollDistribution | None = None
    target_hp: HpInterval | None = None
    ko_fraction_best_case: float = 0.0
    ko_fraction_worst_case: float = 0.0
    weight: float | None = None
    immune: bool = False
    notes: tuple[str, ...] = ()
    calculation: QueryCalculation | None = None

    @property
    def percent_range(self) -> tuple[float, float] | None:
        return self.distribution.percent_range if self.distribution else None


@dataclass(frozen=True)
class MoveDamageResult:
    """One attacker/move/target cell of the damage grid."""

    attacker_id: str
    attacker_label: str
    target_id: str
    target_label: str
    move_id: str
    move_label: str
    category: str = ""
    move_type: str = ""
    base_power: int | None = None
    type_effectiveness: float | None = None
    is_spread: bool = False
    target_scope: TargetScope = "unknown"
    selected: CandidateDamage | None = None
    candidates: tuple[CandidateDamage, ...] = ()
    envelope_percent: tuple[float, float] | None = None
    ko: KoAssessment = field(default_factory=KoAssessment)
    feasibility: Feasibility = field(default_factory=Feasibility)
    status_move: bool = False
    unsupported: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()

    @property
    def has_damage(self) -> bool:
        return bool(self.selected and self.selected.distribution)

    def describe(self) -> str:
        if self.status_move:
            return f"{self.move_label}: status move"
        if self.feasibility.immune:
            return f"{self.move_label}: no effect ({self.feasibility.immune_reason or 'immune'})"
        if not self.has_damage:
            return f"{self.move_label}: unavailable"
        assert self.selected is not None and self.selected.distribution is not None
        text = f"{self.move_label}: {self.selected.distribution.describe()}"
        if self.envelope_percent and self.candidates and len(self.candidates) > 1:
            low, high = self.envelope_percent
            text += f" | across candidates {low:.1f}-{high:.1f}%"
        return text


@dataclass(frozen=True)
class IncomingThreatResult:
    """An opposing attack against one of ours, labelled by how we know of it."""

    kind: ThreatKind
    result: MoveDamageResult
    source_label: str = ""

    @property
    def is_revealed(self) -> bool:
        return self.kind == "revealed"


@dataclass(frozen=True)
class SurvivalEstimate:
    """Can this Pokémon survive what the opposing side can throw at it?"""

    entity_id: str
    label: str
    hp: HpInterval | None
    worst_single_hit_percent: float | None = None
    worst_single_hit_label: str = ""
    survives_worst_single_hit: bool | None = None
    survives_worst_focused_pair: bool | None = None
    revealed_only: bool = True
    considered_threats: int = 0
    notes: tuple[str, ...] = ()

    def describe(self) -> str:
        if self.survives_worst_single_hit is None:
            return f"{self.label}: survival unknown"
        verb = "survives" if self.survives_worst_single_hit else "can be KOed by"
        detail = f" {self.worst_single_hit_label}" if self.worst_single_hit_label else ""
        return f"{self.label}: {verb}{detail}"


@dataclass(frozen=True)
class SpeedProfile:
    """Effective Speed for one active Pokémon, exact or as an interval."""

    entity_id: str
    label: str
    side: Side
    slot: SlotId | None
    raw_speed: int | None = None
    raw_speed_interval: tuple[int, int] | None = None
    effective_speed: int | None = None
    effective_speed_interval: tuple[int, int] | None = None
    provenance: Provenance = Provenance.DEFAULT
    boost_stage: int = 0
    modifiers: tuple[str, ...] = ()
    candidate_count: int = 0
    prior_candidate_count: int = 0
    notes: tuple[str, ...] = ()

    @property
    def is_exact(self) -> bool:
        return self.effective_speed is not None and self.effective_speed_interval is None

    @property
    def bounds(self) -> tuple[int, int] | None:
        if self.effective_speed_interval is not None:
            return self.effective_speed_interval
        if self.effective_speed is not None:
            return (self.effective_speed, self.effective_speed)
        return None

    def describe(self) -> str:
        bounds = self.bounds
        if bounds is None:
            return f"{self.label}: Speed unknown"
        low, high = bounds
        value = str(low) if low == high else f"{low}-{high}"
        extra = f" [{', '.join(self.modifiers)}]" if self.modifiers else ""
        return f"{self.label}: {value}{extra}"


@dataclass(frozen=True)
class SpeedRelationship:
    """Who moves first between two Pokémon at equal priority."""

    left_id: str
    right_id: str
    left_label: str
    right_label: str
    verdict: SpeedVerdict
    tie_possible: bool = False
    margin: int | None = None
    margin_interval: tuple[int, int] | None = None
    trick_room: bool = False
    basis: str = ""
    notes: tuple[str, ...] = ()

    def describe(self) -> str:
        symbol = {
            "faster": ">",
            "slower": "<",
            "tie": "=",
            "uncertain": "?",
            "unavailable": "-",
        }[self.verdict]
        suffix = " (tie possible)" if self.tie_possible and self.verdict != "tie" else ""
        return f"{self.left_label} {symbol} {self.right_label}{suffix}"


@dataclass(frozen=True)
class ActionOrderPrediction:
    """Order for two *selected* actions, where priority can beat raw Speed."""

    first_id: str | None
    second_id: str | None
    left_id: str = ""
    right_id: str = ""
    left_move: str = ""
    right_move: str = ""
    left_priority: int = 0
    right_priority: int = 0
    decided_by: Literal["priority", "speed", "tie", "uncertain", "unavailable"] = "unavailable"
    tie_possible: bool = False
    trick_room: bool = False
    notes: tuple[str, ...] = ()

    def describe(self) -> str:
        if self.decided_by in ("uncertain", "unavailable"):
            return "action order uncertain"
        if self.decided_by == "tie":
            return "speed tie: order is random"
        return f"{self.first_id} moves first (by {self.decided_by})"


@dataclass(frozen=True)
class SpeedView:
    """The four-Pokémon speed panel."""

    profiles: tuple[SpeedProfile, ...] = ()
    relationships: tuple[SpeedRelationship, ...] = ()
    trick_room: bool = False
    trick_room_turns: str = ""
    prior_bundle_count: int = 0
    posterior_bundle_count: int = 0
    posterior_bundle_ids: tuple[str, ...] = ()
    analyzed_bundle_ids: tuple[str, ...] = ()
    rejected_bundle_ids: tuple[str, ...] = ()
    evidence_count: int = 0
    posterior_contradiction: bool = False
    notes: tuple[str, ...] = ()

    def profile(self, entity_id: str) -> SpeedProfile | None:
        for profile in self.profiles:
            if profile.entity_id == entity_id:
                return profile
        return None


@dataclass(frozen=True)
class ConditionSummary:
    """The battle-condition strip: what is up, and for how long if known."""

    entries: tuple[tuple[str, str, str], ...] = ()
    """(scope, label, timer) triples, e.g. ("field", "Trick Room", "3 turns")."""

    def describe(self) -> str:
        if not self.entries:
            return "no conditions observed"
        return "; ".join(f"{label} {timer}".strip() for _, label, timer in self.entries)


@dataclass(frozen=True)
class Assumption:
    """One visible assumption behind the numbers on screen."""

    scope: str
    text: str
    provenance: Provenance
    entity_id: str = ""
    source_url: str = ""

    def describe(self) -> str:
        return f"[{self.provenance.value}] {self.scope}: {self.text}"


@dataclass(frozen=True)
class AnalysisSnapshot:
    """Everything derived from one input snapshot under one scenario.

    ``input_sequence`` and ``input_fingerprint`` exist so a late result can be
    rejected instead of being drawn over a board that has already changed.
    """

    schema_version: int = 1
    battle_id: str = ""
    input_sequence: int = 0
    input_fingerprint: str = ""
    scenario: Scenario | None = None
    engine_version: str = ""
    dex_version: str = ""
    candidate_version: str = ""
    computed_at_ns: int | None = None
    input_age_ns: int | None = None
    stale: bool = False
    speed: SpeedView = field(default_factory=SpeedView)
    outgoing: tuple[MoveDamageResult, ...] = ()
    incoming: tuple[IncomingThreatResult, ...] = ()
    survival: tuple[SurvivalEstimate, ...] = ()
    conditions: ConditionSummary = field(default_factory=ConditionSummary)
    hypotheses: tuple[object, ...] = ()
    assumptions: tuple[Assumption, ...] = ()
    unsupported: tuple[str, ...] = ()
    blockers: tuple[str, ...] = ()
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    calculation_inputs: CalculationInputs | None = None

    def outgoing_for(self, attacker_id: str) -> tuple[MoveDamageResult, ...]:
        return tuple(cell for cell in self.outgoing if cell.attacker_id == attacker_id)

    def incoming_for(self, target_id: str) -> tuple[IncomingThreatResult, ...]:
        return tuple(threat for threat in self.incoming if threat.result.target_id == target_id)

    def best_outgoing(self, attacker_id: str) -> MoveDamageResult | None:
        cells = [cell for cell in self.outgoing_for(attacker_id) if cell.has_damage]
        if not cells:
            return None
        return max(
            cells,
            key=lambda cell: cell.selected.distribution.mean if cell.selected and cell.selected.distribution else 0.0,
        )


def envelope(distributions: Sequence[RollDistribution | None]) -> tuple[float, float] | None:
    """Percentage envelope across candidate distributions."""
    ranges = [dist.percent_range for dist in distributions if dist is not None]
    if not ranges:
        return None
    return (min(low for low, _ in ranges), max(high for _, high in ranges))
