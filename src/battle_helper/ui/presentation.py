"""Immutable UI delivery envelope and honest formatting helpers.

Widgets bind to these types. They must not parse ``render_analysis()`` text or
reach into the engine. Every visible claim has a typed source; missing values
stay missing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal, Mapping, Sequence

from config.regulation import REGULATION
from src.core.data.roster_profile import roster_species_key
from src.core.data.species_forms import public_form_base

from ..contracts import (
    ASSUMED_PROVENANCE,
    FACTUAL_PROVENANCE,
    BattleSnapshot,
    CandidateBundle,
    Coverage,
    FieldConditions,
    FieldEffect,
    PokemonState,
    Provenance,
    SLOTS,
    SetCandidate,
    Side,
    SlotId,
    TeamHypothesis,
    unknown_fact,
)
from ..dex import DESCRIPTION_UNAVAILABLE, DexUnavailable, to_id
from ..mega_scenarios import MegaChoice, MegaSpeedVariant
from ..switch_preview import SwitchOption
from ..observation_adapter import SourceHealth
from ..results import (
    AnalysisSnapshot,
    IncomingThreatResult,
    KoAssessment,
    MoveDamageResult,
    SpeedProfile,
    SpeedRelationship,
    SpeedVerdict,
    SurvivalEstimate,
)
from ..stats import HpObservation
from ..calculation_receipts import CalculationReceipt, explanation_lines
from .damage_details import HitMode, inspect_rolls

SourceKind = Literal["none", "recorded", "replay", "manual", "live"]
UiMode = Literal["companion", "compact"]
DisplayState = Literal[
    "empty",
    "ready",
    "calculating",
    "frozen",
    "stale",
    "engine_unavailable",
    "integrity_lost",
]
CalculationMode = Literal["published_team", "in_game_spreads", "meta_fallback", "observed_only"]
TimerSource = Literal["board", "estimated", "unknown"]

SOURCE_BADGES: Mapping[SourceKind, str] = {
    "none": "No source",
    "recorded": "Recorded",
    "replay": "Replay",
    "manual": "Manual",
    "live": "Live",
}

MATCH_STAGE_LABELS: Mapping[str, str] = {
    "waiting": "Waiting for battle",
    "preview": "Preview",
    "battle": "In battle",
    "ended": "Battle ended",
}

PROVENANCE_LABELS: Mapping[Provenance, str] = {
    Provenance.OBSERVED: "Observed",
    Provenance.OWN_TEAM_PROFILE: "Your team",
    Provenance.MANUAL: "Entered",
    Provenance.PUBLISHED_CANDIDATE: "Public set",
    Provenance.META_ASSUMPTION: "Meta assumption",
    Provenance.INFERRED: "Estimated",
    Provenance.SCENARIO: "What-if",
    Provenance.DEFAULT: "Unverified default",
}

CALCULATION_MODE_LABELS: Mapping[CalculationMode, str] = {
    "published_team": "Published team",
    "in_game_spreads": "In-game spreads",
    "meta_fallback": "Meta fallback",
    "observed_only": "Observed only",
}

_CONDITION_LABELS: Mapping[str, str] = {
    "sunnyday": "Sun",
    "raindance": "Rain",
    "sandstorm": "Sandstorm",
    "snowscape": "Snow",
    "snow": "Snow",
    "grassyterrain": "Grassy Terrain",
    "mistyterrain": "Misty Terrain",
    "electricterrain": "Electric Terrain",
    "psychicterrain": "Psychic Terrain",
    "trickroom": "Trick Room",
    "gravity": "Gravity",
    "tailwind": "Tailwind",
    "reflect": "Reflect",
    "lightscreen": "Light Screen",
    "auroraveil": "Aurora Veil",
    "safeguard": "Safeguard",
    "spikes": "Spikes",
    "toxicspikes": "Toxic Spikes",
    "stealthrock": "Stealth Rock",
    "stickyweb": "Sticky Web",
}

_SPEED_WORDS: Mapping[SpeedVerdict, str] = {
    "faster": "Before",
    "slower": "After",
    "tie": "Tie",
    "uncertain": "Uncertain",
    "unavailable": "Unavailable",
}

_INVERTED_VERDICT: Mapping[SpeedVerdict, SpeedVerdict] = {
    "faster": "slower",
    "slower": "faster",
    "tie": "tie",
    "uncertain": "uncertain",
    "unavailable": "unavailable",
}

_SCOPE_SIDE: Mapping[str, str] = {"us": "Your side", "them": "Opponent", "field": "Field"}

POKEMON_ICON_DIR = Path(__file__).resolve().parents[2] / "cv_bridge" / "assets" / "pokemon_icons"
STAT_LABELS: tuple[str, ...] = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
_SUPPRESSED_ABILITY_VOLATILES = frozenset({"gastroacid", "neutralizinggas"})
HIGHER_SPEED_CAPTION = "Earlier within the same priority → Higher Speed · ties possible"
TRICK_ROOM_CAPTION = "Earlier within the same priority → Lower Speed (Trick Room) · ties possible"


def provenance_label(provenance: Provenance) -> str:
    return PROVENANCE_LABELS.get(provenance, provenance.value.replace("_", " ").title())


def format_species_form(species: str) -> str:
    """Keep forme distinctions visible: ``Ninetales-Alola`` → ``Ninetales (Alola)``."""
    text = str(species or "").strip()
    if not text or text == "?":
        return text or "Unknown"
    if to_id(text) == "goodrahisui":
        return "Goodra (Hisui)"
    if to_id(text) == "goodra":
        return "Goodra"
    if "-" not in text:
        return text
    base, form = text.split("-", 1)
    return f"{base} ({form.replace('-', ' ')})"


def side_slot_label(side: Side, slot: SlotId | None, *, short: bool = False) -> str:
    prefix = "Your" if side == "us" else ("Opp." if short else "Opponent")
    if slot is None:
        return f"{prefix} field"
    return f"{prefix} {slot}"


def actor_label(side: Side, slot: SlotId | None, species: str, *, short: bool = True) -> str:
    return f"{side_slot_label(side, slot, short=short)} · {species}"


def format_move_label(move_id: str, move_label: str = "", dex=None) -> str:
    pretty = (move_label or "").strip()
    if pretty and pretty not in _UNNAMED_MOVE_LABELS and (" " in pretty or pretty[:1].isupper()):
        return pretty
    if dex is not None:
        entry = dex.move(move_id or pretty)
        if entry:
            name = str(entry.get("name") or "").strip()
            if name:
                return name
    return pretty or move_id


def format_percent_range(low: float, high: float) -> str:
    if abs(low - high) < 0.05:
        return f"{low:.1f}%"
    return f"{low:.1f}–{high:.1f}%"


def format_hp_text(mon: PokemonState) -> str:
    if mon.fainted.known and mon.fainted.value:
        return "Fainted"
    if not mon.hp.known or not isinstance(mon.hp.value, HpObservation):
        return "HP unknown"
    observation = mon.hp.value
    if observation.fainted:
        return "Fainted"
    if observation.is_exact:
        return f"{observation.current} / {observation.maximum} HP"
    if observation.percent is not None:
        return f"{observation.percent}% displayed"
    return "HP unknown"


def format_speed_value(profile: SpeedProfile | None) -> str:
    if profile is None or profile.bounds is None:
        return "Unavailable"
    low, high = profile.bounds
    return str(low) if low == high else f"{low}–{high}"


def pokemon_icon_key(species: str) -> str:
    """Form-aware local asset stem. ``Ninetales-Alola`` → ``ninetalesalola``."""
    return to_id(species)


def pokemon_icon_path(species: str) -> Path | None:
    key = pokemon_icon_key(species)
    if not key:
        return None
    path = POKEMON_ICON_DIR / f"{key}.png"
    return path if path.is_file() else None


def pokemon_icon_missing(species: str) -> bool:
    """True when the exact form asset is absent. Never substitute another form."""
    return pokemon_icon_path(species) is None


def format_ko_line(ko: KoAssessment) -> str:
    """KO text that keeps probability, connection, and coverage in one claim."""
    if not ko.possible:
        return ""
    coverage_pct = 100.0 * ko.candidate_coverage
    if ko.probability is not None and ko.probability_basis == "weighted_candidates":
        return (
            f"{100.0 * ko.probability:.0f}% KO if it connects · "
            f"modeled spread pairs cover {coverage_pct:.1f}%"
        )
    if ko.probability is not None and ko.probability_basis == "single_candidate":
        if ko.probability >= 1.0:
            return "KO if it connects · selected candidate"
        if ko.probability > 0:
            return f"{100.0 * ko.probability:.0f}% KO if it connects · selected candidate"
        return ""
    if ko.guaranteed_across_candidates:
        extra = " (unlisted sets not excluded)" if ko.unknown_alternative_retained else ""
        return f"KO across modeled candidates{extra}"
    return "KO possible in modeled sets"


def envelope_differs(
    selected: tuple[float, float] | None, envelope: tuple[float, float] | None
) -> bool:
    if selected is None or envelope is None:
        return False
    return abs(selected[0] - envelope[0]) > 0.05 or abs(selected[1] - envelope[1]) > 0.05


def infer_source_kind(source_name: str = "", snapshot_source: str = "") -> SourceKind:
    text = f"{source_name} {snapshot_source}".lower()
    if "live" in text:
        return "live"
    if "reviewed" in text or "recorded" in text:
        return "recorded"
    if source_name.startswith("replay:") or "replay" in text:
        return "replay"
    if not source_name and not snapshot_source:
        return "none"
    return "manual"


def infer_calculation_mode(bundles: Sequence[CandidateBundle], selected_id: str) -> CalculationMode:
    if not bundles:
        return "observed_only"
    selected = next((bundle for bundle in bundles if bundle.bundle_id == selected_id), bundles[0])
    if selected.bundle_id == "observed_only" or not selected.assignment:
        return "observed_only"
    if selected.source.kind == "published_team":
        return "published_team"
    if selected.has_defensible_weight:
        return "in_game_spreads"
    if selected.source.kind in {"meta_marginal", "meta_featured_set"}:
        return "meta_fallback"
    if selected.provenance is Provenance.PUBLISHED_CANDIDATE:
        return "published_team"
    if selected.provenance is Provenance.META_ASSUMPTION:
        return "meta_fallback"
    return "observed_only"


def format_display_name(format_id: str) -> tuple[str, bool]:
    """Human format label plus whether it matches the configured regulation."""
    text = str(format_id or "").strip()
    if text == REGULATION.singles_format:
        return f"{REGULATION.display} singles", True
    if text == REGULATION.doubles_format or not text:
        return f"{REGULATION.display} doubles", True
    if text:
        return text, False
    return f"{REGULATION.display} doubles", True


def chip_species_label(mon: PokemonState) -> str:
    species = str(mon.species.value or mon.base_species.value or "?")
    form = format_species_form(species)
    if len(mon.species_candidates) > 1:
        form = f"{form} (form unresolved)"
    display = (mon.display_name or "").strip()
    if display and to_id(display) not in {
        to_id(species), to_id(form), to_id(species.split("-")[0]), public_form_base(species),
    }:
        return f"{display} · {form}"
    return form


def condition_label(effect_id: str) -> str:
    key = to_id(effect_id)
    return _CONDITION_LABELS.get(key, str(effect_id).replace("_", " ").title())


def timer_source_for(effect: FieldEffect) -> TimerSource:
    if effect.remaining_turns is None and effect.remaining_interval is None:
        return "unknown"
    if effect.provenance is Provenance.INFERRED:
        return "estimated"
    if effect.provenance in FACTUAL_PROVENANCE:
        return "board"
    if effect.provenance is Provenance.DEFAULT:
        return "unknown"
    return "estimated"


@dataclass(frozen=True)
class BoardChip:
    entity_id: str
    side: Side
    slot: SlotId | None
    species: str
    form_label: str
    hp_text: str
    provenance_label: str
    assumed_mega: bool = False
    assumed_mega_label: str = ""
    fainted: bool = False
    status: str = ""
    accessible_name: str = ""

    @property
    def title(self) -> str:
        return actor_label(self.side, self.slot, self.form_label)

    @property
    def slot_title(self) -> str:
        return side_slot_label(self.side, self.slot, short=True)


@dataclass(frozen=True)
class ConditionChip:
    scope: str
    effect: str
    timer: str
    timer_source: TimerSource
    label: str
    provenance_label: str
    accessible_name: str = ""


@dataclass(frozen=True)
class SpeedValueView:
    entity_id: str
    side: Side
    slot: SlotId | None
    value_text: str
    provenance_label: str
    assumed: bool = False
    modifiers: tuple[str, ...] = ()
    is_exact: bool = False
    accessible_name: str = ""
    low: int | None = None
    high: int | None = None
    unknown: bool = False
    form_label: str = ""
    species: str = ""
    icon_key: str = ""
    icon_missing: bool = False
    potential_mega: bool = False
    parent_entity_id: str = ""


@dataclass(frozen=True)
class PokemonReference:
    """Hover/focus card payload, keyed by entity and displayed form."""

    entity_id: str
    reference_key: str
    side: Side
    slot: SlotId | None
    species: str
    form_label: str
    observed_form: str
    displayed_form: str
    assumed_form: str = ""
    icon_key: str = ""
    icon_missing: bool = False
    ability_name: str = "Unknown"
    ability_effect: str = DESCRIPTION_UNAVAILABLE
    ability_provenance: str = ""
    ability_assumed: bool = False
    ability_unknown: bool = True
    ability_changed: bool = False
    ability_suppressed: bool = False
    possible_abilities: tuple[str, ...] = ()
    base_stats: tuple[tuple[str, int | None], ...] = ()
    assumed_mega: bool = False
    assumed_mega_label: str = ""
    assumed_mega_stats: tuple[tuple[str, int | None], ...] = ()
    dex_version: str = ""
    description_version: str = ""
    effective_speed_text: str = ""
    effective_speed_modifiers: tuple[str, ...] = ()
    accessible_name: str = ""

    @property
    def side_slot_text(self) -> str:
        return side_slot_label(self.side, self.slot, short=False)


@dataclass(frozen=True)
class SpeedCellView:
    view_id: str
    our_id: str
    opp_id: str
    our_slot: SlotId | None
    opp_slot: SlotId | None
    verdict: SpeedVerdict
    display: str
    tie_possible: bool = False
    basis: str = ""
    notes: tuple[str, ...] = ()
    accessible_name: str = ""


@dataclass(frozen=True)
class DamageCellView:
    view_id: str
    attacker_id: str
    target_id: str
    move_id: str
    move_label: str
    move_type: str
    attacker_label: str
    target_label: str
    target_scope: str
    status_move: bool = False
    is_spread: bool = False
    primary_text: str = ""
    envelope_text: str = ""
    ko_text: str = ""
    selected_label: str = ""
    has_numeric_damage: bool = False
    range_low_pct: float | None = None
    range_high_pct: float | None = None
    actual_high_pct: float | None = None
    unsupported: tuple[str, ...] = ()
    feasibility_notes: tuple[str, ...] = ()
    hp_text: str = ""
    copy_text: str = ""
    accessible_name: str = ""


@dataclass(frozen=True)
class DamageRowView:
    view_id: str
    move_id: str
    move_label: str
    move_type: str
    target_scope: str
    is_spread: bool = False
    cells: tuple[DamageCellView, ...] = ()
    shared_ko_caption: str = ""
    spread_label: str = ""


@dataclass(frozen=True)
class ThreatRowView:
    view_id: str
    kind: str
    attacker_id: str
    target_id: str
    move_id: str
    title: str
    subtitle: str
    damage_text: str
    source_kind_label: str
    max_percent: float | None = None
    accessible_name: str = ""


@dataclass(frozen=True)
class ThreatGroupView:
    defender: BoardChip
    survival_text: str
    revealed: tuple[ThreatRowView, ...] = ()
    possible: tuple[ThreatRowView, ...] = ()
    empty_revealed_label: str = "No opposing attacks revealed in this board"


@dataclass(frozen=True)
class BundleMemberView:
    entity_id: str
    slot: SlotId | None
    species: str
    spread_text: str
    item: str = ""
    ability: str = ""
    assumed_mega: bool = False
    assumed_mega_label: str = ""
    missing: tuple[str, ...] = ()
    provenance_label: str = ""


@dataclass(frozen=True)
class BundleView:
    bundle_id: str
    label: str
    mode: CalculationMode
    members: tuple[BundleMemberView, ...] = ()
    weight_text: str = ""
    coverage_note: str = ""
    notes: tuple[str, ...] = ()
    selected: bool = False
    source_name: str = ""
    source_url: str = ""
    retrieved_at: str = ""
    is_unknown_alternative: bool = False


@dataclass(frozen=True)
class HypothesisView:
    hypothesis_id: str
    roster_name: str
    match_category: str
    match_reasons: tuple[str, ...] = ()
    contradictions: tuple[str, ...] = ()
    members_summary: str = ""


@dataclass(frozen=True)
class SetsView:
    mode: CalculationMode
    mode_label: str
    mode_blurb: str
    hypotheses: tuple[HypothesisView, ...] = ()
    bundles: tuple[BundleView, ...] = ()
    source_attribution: str = ""


@dataclass(frozen=True)
class DetailView:
    title: str
    primary: str
    body_lines: tuple[str, ...] = ()
    copy_text: str = ""
    assumptions: tuple[str, ...] = ()
    unsupported: tuple[str, ...] = ()
    source_url: str = ""


@dataclass(frozen=True)
class HelperPresentation:
    """One atomic UI frame: board context plus optional analysis."""

    request_revision: int = 0
    source_generation: int = 0
    source_kind: SourceKind = "none"
    source_badge: str = "No source"
    source_label: str = ""
    source_health: SourceHealth = field(default_factory=lambda: SourceHealth(source="none"))
    replay_index: int = 0
    replay_count: int = 0
    ui_mode: UiMode = "companion"
    display_state: DisplayState = "empty"
    frozen: bool = False
    previous_board_updating: bool = False
    session_id: str = ""
    battle_id: str = ""
    lifecycle_epoch: int = 0
    sequence: int = 0
    fingerprint: str = ""
    turn_text: str = ""
    match_stage: str = "waiting"
    match_stage_label: str = "Waiting for battle"
    format_label: str = ""
    format_id: str = ""
    format_matches_current: bool = True
    current_regulation_label: str = ""
    chips_them: tuple[BoardChip, ...] = ()
    chips_us: tuple[BoardChip, ...] = ()
    conditions: tuple[ConditionChip, ...] = ()
    conditions_empty_label: str = "No conditions reported"
    speed_values: tuple[SpeedValueView, ...] = ()
    mega_options: Mapping[str, tuple[MegaChoice, ...]] = field(default_factory=dict)
    mega_selected: Mapping[str, str] = field(default_factory=dict)
    mega_scenario_label: str = ""
    switch_options: Mapping[str, tuple[SwitchOption, ...]] = field(default_factory=dict)
    switch_selected: Mapping[str, str] = field(default_factory=dict)
    switch_preview_label: str = ""
    speed_cells: tuple[SpeedCellView, ...] = ()
    pokemon_references: Mapping[str, PokemonReference] = field(default_factory=dict)
    trick_room: bool = False
    trick_room_text: str = ""
    priority_caption: str = HIGHER_SPEED_CAPTION
    analysis: AnalysisSnapshot | None = None
    engine_error: str = ""
    damage_by_attacker: Mapping[str, tuple[DamageRowView, ...]] = field(default_factory=dict)
    threats_by_defender: Mapping[str, ThreatGroupView] = field(default_factory=dict)
    sets: SetsView = field(
        default_factory=lambda: SetsView(
            mode="observed_only",
            mode_label=CALCULATION_MODE_LABELS["observed_only"],
            mode_blurb="Observed values only.",
        )
    )
    selected_bundle_id: str = ""
    calculation_mode: CalculationMode = "observed_only"
    population_coverage: float | None = None
    population_coverage_unit: str = "none"
    population_coverage_caption: str = ""
    assumption_count: int = 0
    assumptions: tuple[str, ...] = ()
    footer_left: str = "No board loaded"
    footer_right: str = ""
    engine_version: str = ""
    receipt: CalculationReceipt | None = None
    timings_ms: Mapping[str, float] = field(default_factory=dict)
    issues: tuple[str, ...] = ()
    synthetic: bool = False
    synthetic_label: str = ""
    world_pending: bool = False
    opponents_unobserved: bool = False
    advice_blocked: bool = False
    damage_empty_label: str = "No outgoing moves on this board."
    speed_empty_label: str = "Speed comparisons need both sides."
    vacant_them_label: str = "Empty"
    vacant_them_meta: str = "No Pokémon"
    vacant_us_label: str = "Empty"
    vacant_us_meta: str = "No Pokémon"
    player_unresolved: bool = False

    @property
    def identity(self) -> tuple[str, str, int, int, str]:
        return (self.session_id, self.battle_id, self.lifecycle_epoch, self.sequence, self.fingerprint)

    @property
    def board_identity(self) -> tuple[str, str, int, str]:
        """Board contents, not journal sequence. Sequence-only ticks must not rebuild the HUD."""

        return (self.session_id, self.battle_id, self.lifecycle_epoch, self.fingerprint)

    @property
    def our_chips(self) -> tuple[BoardChip, ...]:
        return self.chips_us

    def chip(self, entity_id: str) -> BoardChip | None:
        for chip in (*self.chips_us, *self.chips_them):
            if chip.entity_id == entity_id:
                return chip
        return None

    def default_attacker_id(self) -> str:
        return self.chips_us[0].entity_id if self.chips_us else ""

    def default_defender_id(self) -> str:
        return self.chips_us[0].entity_id if self.chips_us else ""

    def damage_rows(self, attacker_id: str) -> tuple[DamageRowView, ...]:
        return tuple(self.damage_by_attacker.get(attacker_id, ()))

    def threat_group(self, defender_id: str) -> ThreatGroupView | None:
        return self.threats_by_defender.get(defender_id)

    def find_cell(self, view_id: str) -> DamageCellView | None:
        for rows in self.damage_by_attacker.values():
            for row in rows:
                for cell in row.cells:
                    if cell.view_id == view_id:
                        return cell
        if self.analysis is not None and not self.advice_blocked:
            for threat in self.analysis.incoming:
                result = threat.result
                identity = f"threat:{result.attacker_id}:{result.move_id}:{result.target_id}:{threat.kind}"
                attacker, target = self.chip(result.attacker_id), self.chip(result.target_id)
                if identity == view_id and attacker is not None:
                    cell = _damage_cell_view(result, attacker, target,
                        result.selected.candidate_label if result.selected else "", result.target_scope)
                    return replace(cell, view_id=view_id)
        return None

    def result_for_cell(self, view_id: str) -> MoveDamageResult | None:
        if self.analysis is None or self.advice_blocked:
            return None
        for threat in self.analysis.incoming:
            result = threat.result
            if view_id == f"threat:{result.attacker_id}:{result.move_id}:{result.target_id}:{threat.kind}":
                return result
        cell = self.find_cell(view_id)
        if cell is None:
            return None
        return next((result for result in self.analysis.outgoing
                     if (result.attacker_id, result.move_id, result.target_id) ==
                     (cell.attacker_id, cell.move_id, cell.target_id)), None)

    def find_speed_cell(self, view_id: str) -> SpeedCellView | None:
        for cell in self.speed_cells:
            if cell.view_id == view_id:
                return cell
        return None

    def reference_for(self, entity_id: str) -> PokemonReference | None:
        return self.pokemon_references.get(entity_id)

    def reference_by_key(self, key: str) -> PokemonReference | None:
        for item in self.pokemon_references.values():
            if item.reference_key == key:
                return item
        return None


def chrome_badge(presentation: HelperPresentation) -> str:
    """One health and activity badge for both companion views."""

    if presentation.display_state == "integrity_lost" or not presentation.source_health.integrity_ok:
        return "Integrity lost"
    if presentation.display_state == "stale" or presentation.source_health.stale:
        return "Stale"
    if presentation.frozen or presentation.display_state == "frozen":
        return "Frozen"
    if presentation.engine_error or presentation.display_state == "engine_unavailable":
        return "Engine unavailable"
    if presentation.previous_board_updating or presentation.display_state == "calculating":
        return "Updating"
    return presentation.source_badge


def build_presentation(
    *,
    snapshot: BattleSnapshot | None,
    analysis: AnalysisSnapshot | None = None,
    bundles: Sequence[CandidateBundle] = (),
    hypotheses: Sequence[TeamHypothesis] = (),
    selected_bundle_id: str = "",
    mega_options: Mapping[str, tuple[MegaChoice, ...]] | None = None,
    mega_selected: Mapping[str, str] | None = None,
    mega_speed_variants: Sequence[MegaSpeedVariant] = (),
    switch_options: Mapping[str, tuple[SwitchOption, ...]] | None = None,
    switch_selected: Mapping[str, str] | None = None,
    source_health: SourceHealth | None = None,
    source_kind: SourceKind | None = None,
    source_name: str = "",
    replay_index: int = 0,
    replay_count: int = 0,
    request_revision: int = 0,
    source_generation: int = 0,
    frozen: bool = False,
    ui_mode: UiMode = "companion",
    engine_error: str = "",
    issues: Sequence[str] = (),
    previous_board_updating: bool = False,
    calculating: bool = False,
    synthetic: bool = False,
    synthetic_label: str = "",
    dex=None,
) -> HelperPresentation:
    """Assemble one UI frame from the same snapshot and resolved bundles."""
    health = source_health or SourceHealth(source=source_name or "none", connected=snapshot is not None)
    kind = source_kind or infer_source_kind(source_name or health.source, snapshot.source if snapshot else "")
    fingerprint = snapshot.context_fingerprint() if snapshot else ""
    if snapshot is not None and _match_stage_id(snapshot) == "ended":
        # End packets can retain the final field roster and speed data. Preserve
        # the real identity for the controller while presenting no battle board.
        snapshot = replace(
            snapshot, mons={}, actives={}, preview_roster={}, brought={},
            field_conditions=FieldConditions(), turn=unknown_fact(),
            coverage=Coverage(), observed_speed_order=(), fainted_species={},
            mega_used_sides=(),
        )
        analysis = None
        bundles = ()
        hypotheses = ()
        selected_bundle_id = ""
        mega_options = {}
        mega_selected = {}
        mega_speed_variants = ()
        switch_options = {}
        switch_selected = {}
        previous_board_updating = False
        calculating = False
    selected = selected_bundle_id or (bundles[0].bundle_id if bundles else "")
    mode = infer_calculation_mode(bundles, selected)
    scenario_bits = []
    for entity_id, choice_id in (mega_selected or {}).items():
        if choice_id == "base":
            continue
        option = next((entry for entry in (mega_options or {}).get(entity_id, ())
                       if entry.choice_id == choice_id), None)
        mon = snapshot.mons.get(entity_id) if snapshot else None
        if option is not None and mon is not None:
            scenario_bits.append(f"{'Your' if mon.side == 'us' else 'Opp.'} {option.label}")
    mega_scenario_label = (
        "Mega scenario: " + (", ".join(scenario_bits) if scenario_bits else "current forms")
        if mega_options else ""
    )
    format_label, format_matches = format_display_name(snapshot.format_id if snapshot else "")
    switch_preview_label = ""
    if switch_selected and snapshot:
        switch_preview_label = "Bench preview: " + ", ".join(
            f"Your {slot} → {snapshot.mons[entity].label()}"
            for slot, entity in switch_selected.items() if entity in snapshot.mons
        )
    chips_us = _board_chips(snapshot, "us", bundles, selected, mega_selected or {}) if snapshot else ()
    preview_entities = set((switch_selected or {}).values())
    chips_us = tuple(replace(chip, form_label=f"{chip.form_label} (preview)",
                            accessible_name=chip.accessible_name + "; hypothetical bench preview")
                     if chip.entity_id in preview_entities else chip for chip in chips_us)
    chips_them = _board_chips(snapshot, "them", bundles, selected, mega_selected or {}) if snapshot else ()
    world_pending = _world_pending(snapshot, issues, source_health)
    opponents_unobserved = snapshot is not None and not snapshot.actives_for("them")
    player_unresolved = snapshot is not None and not snapshot.actives_for("us")
    opponent_slots_unresolved = bool(
        opponents_unobserved and snapshot is not None and _unslotted_mons(snapshot, "them:unslotted:")
    )
    advice_blocked = world_pending or opponents_unobserved or player_unresolved
    conditions = _condition_chips(snapshot) if snapshot else ()
    coverage, coverage_unit, coverage_caption = _population_coverage(bundles)
    sets = _sets_view(mode, bundles, hypotheses, selected, coverage, coverage_unit)
    retain_advice = (
        previous_board_updating
        and analysis is not None
        and snapshot is not None
        and bool(snapshot.actives_for("us"))
        and bool(snapshot.actives_for("them"))
    )
    hide_advice = advice_blocked and not retain_advice
    resolved_dex = _resolve_dex(dex, snapshot)
    if hide_advice:
        coverage, coverage_unit, coverage_caption = None, "none", ""
        sets = SetsView(
            mode="observed_only",
            mode_label=CALCULATION_MODE_LABELS["observed_only"],
            mode_blurb=(
                "World data pending; field-sensitive advice is suppressed."
                if world_pending
                else "Opponent field slots are unresolved; sets are not invented."
                if opponent_slots_unresolved
                else "Opponent side is not observed from memory; sets are not invented."
                if opponents_unobserved
                else "Player field slots are unresolved."
            ),
        )
    damage_by_attacker = (
        {} if hide_advice else _damage_grids(
            snapshot, analysis, chips_us, chips_them, selected, bundles, resolved_dex
        )
    )
    threats = {} if hide_advice else _threat_groups(snapshot, analysis, chips_us, chips_them)
    speed_values, speed_cells, trick_room, trick_room_text = (
        ((), (), False, "") if hide_advice else _speed_panel(
            snapshot, analysis, mega_options or {}, mega_selected or {}, mega_speed_variants,
        )
    )
    priority_caption = TRICK_ROOM_CAPTION if trick_room else HIGHER_SPEED_CAPTION
    references = _pokemon_references(
        snapshot,
        (*chips_us, *chips_them),
        bundles,
        selected,
        speed_values,
        resolved_dex,
    )
    assumptions = () if hide_advice else tuple(item.describe() for item in (analysis.assumptions if analysis else ()))
    if switch_preview_label:
        assumptions = (*assumptions, "Bench preview uses the current field; entry effects are not simulated.")
    if world_pending and not conditions:
        conditions_empty_label = "World data pending"
    else:
        conditions_empty_label = "No conditions reported"
    damage_empty_label = (
        "World data pending — field-sensitive advice suppressed."
        if world_pending
        else "Opponent field slots are unresolved."
        if opponent_slots_unresolved
        else "Opponent side is not observed from memory."
        if opponents_unobserved
        else "Player field slots are unresolved."
        if player_unresolved
        else "No outgoing moves on this board."
    )
    speed_empty_label = (
        "World data pending — speed advice suppressed."
        if world_pending
        else "Opponent field slots are unresolved."
        if opponent_slots_unresolved
        else "Opponent side is not observed from memory."
        if opponents_unobserved
        else "Speed comparisons need both sides."
    )
    state = _display_state(
        snapshot=snapshot,
        kind=kind,
        frozen=frozen,
        calculating=calculating,
        engine_error=engine_error,
        health=health,
    )
    footer_left, footer_right = _footer(
        kind=kind,
        health=health,
        snapshot=snapshot,
        replay_index=replay_index,
        replay_count=replay_count,
        mode=mode,
        frozen=frozen,
        engine_error=engine_error,
        previous_board_updating=previous_board_updating,
    )
    source_label = _source_label(kind, snapshot, replay_index, replay_count, health)
    if switch_preview_label:
        source_label += " · Bench preview"
    return HelperPresentation(
        request_revision=request_revision,
        source_generation=source_generation,
        source_kind=kind,
        source_badge="Frozen" if frozen else SOURCE_BADGES[kind],
        source_label=source_label,
        source_health=health,
        replay_index=replay_index,
        replay_count=replay_count,
        ui_mode=ui_mode,
        display_state=state,
        frozen=frozen,
        previous_board_updating=previous_board_updating,
        session_id=snapshot.session_id if snapshot else "",
        battle_id=snapshot.battle_id if snapshot else "",
        lifecycle_epoch=snapshot.lifecycle_epoch if snapshot else 0,
        sequence=snapshot.sequence if snapshot else 0,
        fingerprint=fingerprint,
        turn_text=_turn_text(snapshot),
        match_stage=_match_stage_id(snapshot),
        match_stage_label=_match_stage_label(snapshot),
        format_label=format_label,
        format_id=snapshot.format_id if snapshot else "",
        format_matches_current=format_matches,
        current_regulation_label=REGULATION.display,
        chips_them=chips_them,
        chips_us=chips_us,
        conditions=conditions,
        conditions_empty_label=conditions_empty_label,
        speed_values=speed_values,
        mega_options=mega_options or {},
        mega_selected=mega_selected or {},
        mega_scenario_label=mega_scenario_label,
        switch_options=switch_options or {},
        switch_selected=switch_selected or {},
        switch_preview_label=switch_preview_label,
        speed_cells=speed_cells,
        pokemon_references=references,
        trick_room=trick_room,
        trick_room_text=trick_room_text,
        priority_caption=priority_caption,
        analysis=analysis,
        engine_error=engine_error,
        damage_by_attacker=damage_by_attacker,
        threats_by_defender=threats,
        sets=sets,
        selected_bundle_id=selected,
        calculation_mode=mode,
        population_coverage=coverage,
        population_coverage_unit=coverage_unit,
        population_coverage_caption=coverage_caption,
        assumption_count=len(assumptions),
        assumptions=assumptions,
        footer_left=footer_left,
        footer_right=footer_right,
        engine_version=analysis.engine_version if analysis else "",
        timings_ms=dict(analysis.timings_ms) if analysis else {},
        issues=tuple(issues),
        synthetic=synthetic,
        synthetic_label=synthetic_label,
        world_pending=world_pending,
        opponents_unobserved=opponents_unobserved,
        advice_blocked=hide_advice,
        damage_empty_label=damage_empty_label,
        speed_empty_label=speed_empty_label,
        vacant_them_label=(
            "Field slots unresolved"
            if opponent_slots_unresolved
            else "Not observed" if opponents_unobserved else "Empty"
        ),
        vacant_them_meta=(
            "HUD names are not A/B"
            if opponent_slots_unresolved
            else "Unknown from memory" if opponents_unobserved else "No Pokémon"
        ),
        vacant_us_label="Field slots unresolved" if player_unresolved else "Empty",
        vacant_us_meta="Identity pending" if player_unresolved else "No Pokémon",
        player_unresolved=player_unresolved,
    )


def detail_for_cell(presentation: HelperPresentation, view_id: str, hit_mode: HitMode = "normal") -> DetailView | None:
    cell = presentation.find_cell(view_id)
    if cell is None:
        return None
    body = [line for line in (cell.hp_text, *cell.feasibility_notes, *cell.unsupported) if line]
    if cell.has_numeric_damage and presentation.receipt is None:
        terrain = next((chip.effect for chip in presentation.conditions
                        if chip.scope == "Field" and chip.effect.endswith("Terrain")), "")
        body.append(f"Terrain in this calculation: {terrain or 'none reported'}.")
    if cell.target_scope == "unknown":
        body.append("Target scope unknown; applicability is not inferred from duplicated cells.")
    if cell.is_spread:
        body.append("Both opponents. Damage is per target if the move connects.")
    if presentation.population_coverage_caption and cell.ko_text:
        body.append(presentation.population_coverage_caption.replace("\n", " "))
    assumptions = presentation.assumptions
    inputs = explanation_lines(presentation.receipt, cell.attacker_id, cell.target_id, cell.move_id) if presentation.receipt else ("Calculation inputs unavailable",)
    body.extend(inputs)
    primary, copy_text = cell.primary_text, "\n".join((cell.copy_text, *inputs))
    result = presentation.result_for_cell(view_id)
    if result is not None:
        rolls = inspect_rolls(result, hit_mode)
        primary = rolls.primary
        body = [*rolls.lines, *cell.feasibility_notes, *cell.unsupported]
        if cell.target_scope == "unknown":
            body.append("Target scope unknown; applicability is not inferred from duplicated cells.")
        if presentation.population_coverage_caption:
            body.append(presentation.population_coverage_caption.replace("\n", " "))
        body.extend(inputs)
        copy_text = "\n".join((f"{cell.attacker_label} · {cell.move_label} → {cell.target_label}", primary, *body))
    elif hit_mode == "critical":
        primary = "Critical damage unavailable"
        body = ["Critical damage unavailable", *cell.feasibility_notes, *cell.unsupported, *inputs]
        copy_text = "\n".join((f"{cell.attacker_label} · {cell.move_label} → {cell.target_label}", primary, *body))
    return DetailView(
        title=f"{cell.move_label} → {cell.target_label}",
        primary=primary,
        body_lines=tuple(body),
        copy_text=copy_text,
        assumptions=assumptions,
        unsupported=cell.unsupported,
        source_url=next((bundle.source_url for bundle in presentation.sets.bundles if bundle.selected), ""),
    )


def detail_for_speed(presentation: HelperPresentation, view_id: str) -> DetailView | None:
    cell = presentation.find_speed_cell(view_id)
    if cell is None:
        return None
    our = presentation.chip(cell.our_id)
    opp = presentation.chip(cell.opp_id)
    body = [f"Basis: {cell.basis or 'unavailable'}"]
    if cell.tie_possible and cell.verdict != "tie":
        body.append("Ranges overlap, so a tie is possible.")
    if presentation.trick_room:
        body.append(presentation.trick_room_text or "Trick Room is active; equal-priority order is reversed.")
    body.append("Comparisons are at equal priority.")
    if cell.notes:
        body.extend(cell.notes)
    title = f"{our.title if our else cell.our_id} vs {opp.title if opp else cell.opp_id}"
    return DetailView(
        title=title,
        primary=cell.display,
        body_lines=tuple(body),
        copy_text="\n".join((title, cell.display, *body)),
        assumptions=tuple(
            value.accessible_name
            for value in presentation.speed_values
            if value.assumed
        ),
    )


def empty_presentation(*, request_revision: int = 0, source_generation: int = 0) -> HelperPresentation:
    return build_presentation(
        snapshot=None,
        request_revision=request_revision,
        source_generation=source_generation,
        source_kind="none",
        source_name="none",
    )


# --- synthetic fixtures (labeled; not reviewed game mechanics) --------------


def synthetic_recorded_layout() -> HelperPresentation:
    """Layout-only frame. Numbers are invented; do not treat as reviewed."""
    from ..contracts import BattleSnapshot, FieldConditions, FieldEffect, observed
    from ..stats import hp_observed_exact, hp_observed_percent

    snapshot = BattleSnapshot(
        battle_id="synthetic_layout",
        session_id="synthetic",
        sequence=73,
        format_id=REGULATION.doubles_format,
        source="reviewed_recording",
        mons={
            "us:0": _synthetic_mon("us:0", "us", "A", "Milotic", hp=hp_observed_exact(202, 202)),
            "us:1": _synthetic_mon("us:1", "us", "B", "Incineroar", hp=hp_observed_exact(200, 200)),
            "them:0": _synthetic_mon("them:0", "them", "A", "Milotic", hp=hp_observed_percent(100)),
            "them:1": _synthetic_mon(
                "them:1", "them", "B", "Ninetales-Alola", hp=hp_observed_percent(100), display="Ninetales"
            ),
        },
        actives={("us", "A"): "us:0", ("us", "B"): "us:1", ("them", "A"): "them:0", ("them", "B"): "them:1"},
        field_conditions=FieldConditions(
            weather=FieldEffect(effect_id="snowscape", remaining_turns=5, provenance=Provenance.OBSERVED)
        ),
        turn=observed(1, field_name="turn"),
    )
    from ..results import AnalysisSnapshot, SpeedProfile, SpeedRelationship, SpeedView

    profiles = (
        SpeedProfile("us:0", "Milotic", "us", "A", effective_speed=103, provenance=Provenance.OWN_TEAM_PROFILE),
        SpeedProfile("us:1", "Incineroar", "us", "B", effective_speed=96, provenance=Provenance.OWN_TEAM_PROFILE),
        SpeedProfile(
            "them:0",
            "Milotic",
            "them",
            "A",
            effective_speed_interval=(101, 115),
            provenance=Provenance.META_ASSUMPTION,
        ),
        SpeedProfile("them:1", "Ninetales", "them", "B", effective_speed=177, provenance=Provenance.META_ASSUMPTION),
    )
    relationships = (
        SpeedRelationship("us:0", "them:0", "Your A", "Opp A", "uncertain", tie_possible=True, basis="candidate_interval"),
        SpeedRelationship("us:0", "them:1", "Your A", "Opp B", "slower", basis="exact_speeds"),
        SpeedRelationship("us:1", "them:0", "Your B", "Opp A", "slower", basis="exact_speeds"),
        SpeedRelationship("us:1", "them:1", "Your B", "Opp B", "slower", basis="exact_speeds"),
    )
    analysis = AnalysisSnapshot(
        battle_id=snapshot.battle_id,
        input_sequence=73,
        input_fingerprint=snapshot.context_fingerprint(),
        speed=SpeedView(profiles=profiles, relationships=relationships),
    )
    return replace(
        build_presentation(
            snapshot=snapshot,
            analysis=analysis,
            source_kind="recorded",
            source_name="spec:synthetic_layout.json",
            source_health=SourceHealth(source="spec:synthetic_layout.json", connected=True, sequence=73, integrity_ok=True),
            synthetic=True,
            synthetic_label="synthetic layout fixture; speed numbers match the UI-plan reference board, not reviewed damage",
        ),
        source_label="Snow match · sequence 73",
    )


def synthetic_stale_live() -> HelperPresentation:
    base = synthetic_recorded_layout()
    return replace(
        base,
        source_kind="live",
        source_badge="Live",
        display_state="stale",
        source_label="Stale live feed",
        footer_left="Source stale · not current",
        synthetic=True,
        synthetic_label="synthetic stale live fixture",
        source_health=SourceHealth(source="live", connected=True, stale=True, sequence=73, integrity_ok=True),
    )


def synthetic_engine_failure() -> HelperPresentation:
    base = synthetic_recorded_layout()
    return replace(
        base,
        display_state="engine_unavailable",
        engine_error="Champions engine is unavailable. Install Node and the pinned Showdown checkout, then retry.",
        footer_left="Engine unavailable · board retained",
        synthetic=True,
        synthetic_label="synthetic engine-failure fixture",
    )


def synthetic_assumed_mega() -> HelperPresentation:
    from ..contracts import BattleSnapshot, observed
    from ..stats import hp_observed_percent

    snapshot = BattleSnapshot(
        battle_id="synthetic_mega",
        sequence=1,
        format_id=REGULATION.doubles_format,
        source="fixture",
        mons={
            "us:0": _synthetic_mon("us:0", "us", "A", "Milotic", hp=hp_observed_percent(100)),
            "them:0": _synthetic_mon("them:0", "them", "A", "Charizard", hp=hp_observed_percent(100)),
        },
        actives={("us", "A"): "us:0", ("them", "A"): "them:0"},
        turn=observed(1, field_name="turn"),
    )
    candidate = SetCandidate(
        candidate_id="mega",
        species="Charizard",
        mega_species="Charizard-Mega-Y",
        notes=("mega_assumed:Charizard-Mega-Y",),
    )
    bundle = CandidateBundle(
        bundle_id="synthetic_mega",
        label="synthetic assumed mega",
        provenance=Provenance.META_ASSUMPTION,
        assignment={"them:0": candidate},
    )
    return build_presentation(
        snapshot=snapshot,
        bundles=(bundle,),
        selected_bundle_id="synthetic_mega",
        source_kind="manual",
        source_name="spec:synthetic_mega.json",
        synthetic=True,
        synthetic_label="synthetic assumed-mega fixture; not a reviewed stone event",
    )


def synthetic_long_names() -> HelperPresentation:
    from ..contracts import BattleSnapshot
    from ..stats import hp_observed_percent

    snapshot = BattleSnapshot(
        battle_id="synthetic_long",
        sequence=2,
        source="fixture",
        mons={
            "us:0": _synthetic_mon("us:0", "us", "A", "Indeedee-F", hp=hp_observed_percent(100)),
            "them:0": _synthetic_mon("them:0", "them", "A", "Tauros-Paldea-Aqua", hp=hp_observed_percent(100)),
        },
        actives={("us", "A"): "us:0", ("them", "A"): "them:0"},
    )
    return build_presentation(
        snapshot=snapshot,
        source_kind="manual",
        source_name="spec:synthetic_long.json",
        synthetic=True,
        synthetic_label="synthetic long-name fixture",
    )


def synthetic_trick_room() -> HelperPresentation:
    return replace(
        synthetic_recorded_layout(),
        trick_room=True,
        trick_room_text="Trick Room · 4 turns",
        priority_caption=TRICK_ROOM_CAPTION,
        synthetic=True,
        synthetic_label="synthetic Trick Room fixture; slower Pokémon sit on the right",
    )


def synthetic_unknown_speed() -> HelperPresentation:
    base = synthetic_recorded_layout()
    values = []
    for item in base.speed_values:
        if item.entity_id == "them:1":
            values.append(
                replace(
                    item,
                    unknown=True,
                    low=None,
                    high=None,
                    is_exact=False,
                    value_text="Unavailable",
                    accessible_name=item.accessible_name.replace("177", "Unavailable"),
                )
            )
        else:
            values.append(item)
    return replace(
        base,
        speed_values=tuple(values),
        synthetic=True,
        synthetic_label="synthetic unknown Speed fixture",
    )


def _synthetic_mon(
    entity_id: str,
    side: Side,
    slot: SlotId,
    species: str,
    *,
    hp,
    display: str = "",
    ability: str = "",
) -> PokemonState:
    from ..contracts import observed, unknown_fact

    ability_fact = (
        observed(ability, entity_id=entity_id, field_name="ability")
        if ability
        else unknown_fact(entity_id=entity_id, field_name="ability")
    )
    return PokemonState(
        entity_id=entity_id,
        side=side,
        slot=slot,
        species=observed(species, entity_id=entity_id, field_name="species"),
        base_species=observed(species.split("-")[0], entity_id=entity_id, field_name="base_species"),
        hp=observed(hp, entity_id=entity_id, field_name="hp"),
        ability=ability_fact,
        display_name=display,
    )


# --- internals --------------------------------------------------------------


def _world_pending(
    snapshot: BattleSnapshot | None,
    issues: Sequence[str] = (),
    health: SourceHealth | None = None,
) -> bool:
    if snapshot is not None:
        blockers = snapshot.coverage.blockers
        missing = snapshot.coverage.fields_missing
        if "world_graph_unavailable" in blockers or "world_data_pending" in missing:
            return True
    if health is not None and (
        health.detail == "world data pending" or "world_graph_unavailable" in health.blockers
    ):
        return True
    return any("world data pending" in str(item).lower() for item in issues)


def analysis_ready(
    snapshot: BattleSnapshot | None,
    issues: Sequence[str] = (),
    health: SourceHealth | None = None,
) -> bool:
    """True only when both sides are present and world data is locked."""

    return not board_advice_block_reason(snapshot, issues, health)


_UNNAMED_MOVE_LABELS = frozenset({"", "%", "—", "-", "Unavailable"})


def _named_move_label(result: MoveDamageResult) -> str:
    return (result.move_label or result.move_id or "").strip()


def analysis_has_confirmed_matchup(analysis: AnalysisSnapshot | None) -> bool:
    """True when the last calc named real moves, not empty percent cells."""

    if analysis is None:
        return False
    return any(_named_move_label(cell) not in _UNNAMED_MOVE_LABELS for cell in analysis.outgoing)


def _matchup_species_key(*labels: str) -> str:
    for label in labels:
        key = roster_species_key(to_id(label))
        if key:
            return key
    return ""


def _match_active(
    snapshot: BattleSnapshot,
    *,
    side: Side,
    slot: SlotId | None,
    species_key: str,
    used: set[str],
) -> PokemonState | None:
    actives = [mon for mon in snapshot.actives_for(side) if mon.entity_id not in used]
    if slot is not None:
        slotted = next((mon for mon in actives if mon.slot == slot), None)
        if slotted is not None:
            current_key = _matchup_species_key(
                str(slotted.species.value or ""),
                str(slotted.base_species.value or ""),
                slotted.display_name,
            )
            if not species_key or not current_key or current_key == species_key:
                return slotted
    if not species_key:
        return None
    keyed = [
        mon
        for mon in actives
        if _matchup_species_key(
            str(mon.species.value or ""),
            str(mon.base_species.value or ""),
            mon.display_name,
        )
        == species_key
    ]
    return keyed[0] if len(keyed) == 1 else None


def matchup_entity_map(analysis: AnalysisSnapshot, snapshot: BattleSnapshot) -> dict[str, str]:
    """Map last-calc entity ids onto the current field by slot, then species."""

    mapping: dict[str, str] = {}
    used: set[str] = set()
    profiles = {profile.entity_id: profile for profile in analysis.speed.profiles}
    old_ids: list[tuple[str, SpeedProfile | None, str]] = []
    seen: set[str] = set()
    for profile in analysis.speed.profiles:
        old_ids.append((profile.entity_id, profile, _matchup_species_key(profile.label)))
        seen.add(profile.entity_id)
    for cell in analysis.outgoing:
        if cell.attacker_id not in seen:
            old_ids.append((cell.attacker_id, profiles.get(cell.attacker_id), _matchup_species_key(cell.attacker_label)))
            seen.add(cell.attacker_id)
        if cell.target_id and cell.target_id not in seen:
            old_ids.append((cell.target_id, profiles.get(cell.target_id), _matchup_species_key(cell.target_label)))
            seen.add(cell.target_id)

    for old_id, profile, species_key in old_ids:
        side: Side | None = profile.side if profile is not None else None
        if side is None:
            if old_id.startswith("us:"):
                side = "us"
            elif old_id.startswith("them:"):
                side = "them"
        if side is None:
            continue
        match = _match_active(
            snapshot,
            side=side,
            slot=profile.slot if profile is not None else None,
            species_key=species_key,
            used=used,
        )
        if match is None:
            continue
        mapping[old_id] = match.entity_id
        used.add(match.entity_id)
    return mapping


def remap_analysis_to_snapshot(
    analysis: AnalysisSnapshot, snapshot: BattleSnapshot
) -> AnalysisSnapshot | None:
    """Attach a confirmed calc to the current field when those Pokémon are still there."""

    mapping = matchup_entity_map(analysis, snapshot)
    if not mapping:
        return None
    us_now = {mon.entity_id for mon in snapshot.actives_for("us")}
    them_now = {mon.entity_id for mon in snapshot.actives_for("them")}
    if not (us_now & set(mapping.values()) and them_now & set(mapping.values())):
        return None

    def mapped(entity_id: str) -> str | None:
        return mapping.get(entity_id)

    outgoing: list[MoveDamageResult] = []
    for cell in analysis.outgoing:
        if _named_move_label(cell) in _UNNAMED_MOVE_LABELS:
            continue
        attacker_id = mapped(cell.attacker_id)
        if not attacker_id:
            continue
        if cell.target_scope in {"self", "ally"}:
            target_id = mapped(cell.target_id) or attacker_id
        else:
            target_id = mapped(cell.target_id)
            if not target_id:
                continue
        outgoing.append(replace(cell, attacker_id=attacker_id, target_id=target_id))
    if not outgoing:
        return None

    incoming: list[IncomingThreatResult] = []
    for threat in analysis.incoming:
        result = threat.result
        attacker_id = mapped(result.attacker_id)
        target_id = mapped(result.target_id)
        if not attacker_id or not target_id:
            continue
        incoming.append(replace(threat, result=replace(result, attacker_id=attacker_id, target_id=target_id)))

    survival = tuple(
        replace(item, entity_id=mapped(item.entity_id) or item.entity_id)
        for item in analysis.survival
        if mapped(item.entity_id)
    )
    profiles = tuple(
        replace(profile, entity_id=mapped(profile.entity_id) or profile.entity_id)
        for profile in analysis.speed.profiles
        if mapped(profile.entity_id)
    )
    relationships = tuple(
        replace(
            rel,
            left_id=mapped(rel.left_id) or rel.left_id,
            right_id=mapped(rel.right_id) or rel.right_id,
        )
        for rel in analysis.speed.relationships
        if mapped(rel.left_id) and mapped(rel.right_id)
    )
    speed = replace(analysis.speed, profiles=profiles, relationships=relationships)
    return replace(
        analysis,
        outgoing=tuple(outgoing),
        incoming=tuple(incoming),
        survival=survival,
        speed=speed,
    )


def _unslotted_mons(snapshot: BattleSnapshot, prefix: str):
    return tuple(
        mon for mon in snapshot.mons.values() if str(mon.entity_id).startswith(prefix)
    )


def board_advice_block_reason(
    snapshot: BattleSnapshot | None,
    issues: Sequence[str] = (),
    health: SourceHealth | None = None,
) -> str:
    if snapshot is None:
        if _world_pending(snapshot, issues, health):
            return "World data pending · HP only"
        return "No snapshot"
    if _match_stage_id(snapshot) == "ended":
        return "Battle ended"
    if _world_pending(snapshot, issues, health):
        return "World data pending · HP only"
    if not snapshot.actives_for("them"):
        if _unslotted_mons(snapshot, "them:unslotted:"):
            return "Opponent field slots unresolved"
        return "Opponent side not observed from memory"
    if not snapshot.actives_for("us"):
        return "Player field slots unresolved"
    return ""


def format_hp_only_report(
    snapshot: BattleSnapshot | None,
    *,
    issues: Sequence[str] = (),
    health: SourceHealth | None = None,
) -> str:
    """CLI/text stand-in when damage, speed and threats must not run."""

    lines: list[str] = []
    if snapshot is None:
        reason = board_advice_block_reason(snapshot, issues, health)
        return reason or "No snapshot"
    for side, title in (("us", "Your field"), ("them", "Opponent field")):
        lines.append(f"{title}:")
        mons = snapshot.actives_for(side)
        if side == "us":
            mons = mons + _unslotted_mons(snapshot, "us:unslotted:")
        elif side == "them":
            mons = mons + _unslotted_mons(snapshot, "them:unslotted:")
        if not mons:
            lines.append("  (none observed)")
            continue
        for mon in mons:
            slot = mon.slot or "field"
            lines.append(f"  {slot} {chip_species_label(mon)} {format_hp_text(mon)}")
    reason = board_advice_block_reason(snapshot, issues, health)
    if reason:
        lines.append(reason)
    return "\n".join(lines)


def refresh_health(
    presentation: HelperPresentation,
    health: SourceHealth,
    *,
    snapshot: BattleSnapshot | None = None,
    kind: SourceKind | None = None,
    frozen: bool = False,
    engine_error: str = "",
    previous_board_updating: bool = False,
) -> HelperPresentation:
    """Update footer/health without rerunning the engine."""

    resolved_kind = kind or presentation.source_kind
    footer_left, footer_right = _footer(
        kind=resolved_kind,
        health=health,
        snapshot=snapshot,
        replay_index=presentation.replay_index,
        replay_count=presentation.replay_count,
        mode=presentation.calculation_mode,
        frozen=frozen,
        engine_error=engine_error,
        previous_board_updating=previous_board_updating,
    )
    has_board = bool(presentation.chips_us or presentation.chips_them)
    if snapshot is None and has_board:
        if not health.integrity_ok:
            display_state = "integrity_lost"
        elif resolved_kind == "live" and health.stale:
            display_state = "stale"
        else:
            display_state = presentation.display_state
        if display_state == "empty":
            display_state = "ready"
    else:
        display_state = _display_state(
            snapshot=snapshot,
            kind=resolved_kind,
            frozen=frozen,
            calculating=False,
            engine_error=engine_error,
            health=health,
        )
    return replace(
        presentation,
        source_health=health,
        sequence=snapshot.sequence if snapshot is not None else presentation.sequence,
        footer_left=footer_left,
        footer_right=footer_right,
        display_state=display_state,
        source_label=_source_label(
            resolved_kind,
            snapshot,
            presentation.replay_index,
            presentation.replay_count,
            health,
        ),
        previous_board_updating=previous_board_updating,
        world_pending=_world_pending(snapshot, presentation.issues, health) if snapshot is not None else presentation.world_pending,
        match_stage=_match_stage_id(snapshot) if snapshot is not None else presentation.match_stage,
        match_stage_label=_match_stage_label(snapshot) if snapshot is not None else presentation.match_stage_label,
    )


def _display_state(
    *,
    snapshot: BattleSnapshot | None,
    kind: SourceKind,
    frozen: bool,
    calculating: bool,
    engine_error: str,
    health: SourceHealth,
) -> DisplayState:
    if snapshot is None:
        return "empty"
    if engine_error:
        return "engine_unavailable"
    if not health.integrity_ok:
        return "integrity_lost"
    if frozen:
        return "frozen"
    if calculating:
        return "calculating"
    if kind == "live" and health.stale:
        return "stale"
    return "ready"


def _turn_text(snapshot: BattleSnapshot | None) -> str:
    if snapshot is None:
        return ""
    if _match_stage_id(snapshot) == "ended":
        return ""
    if snapshot.turn.known and snapshot.turn.value is not None:
        return f"Turn {snapshot.turn.value} ({provenance_label(snapshot.turn.provenance)})"
    return "Turn unknown"


def _match_stage_id(snapshot: BattleSnapshot | None) -> str:
    if snapshot is None:
        return "waiting"
    stage = str(getattr(snapshot, "match_stage", "") or "waiting")
    return stage if stage in MATCH_STAGE_LABELS else "waiting"


def _match_stage_label(snapshot: BattleSnapshot | None) -> str:
    return MATCH_STAGE_LABELS[_match_stage_id(snapshot)]


def _source_label(
    kind: SourceKind,
    snapshot: BattleSnapshot | None,
    replay_index: int,
    replay_count: int,
    health: SourceHealth,
) -> str:
    if snapshot is None:
        return "Open a board spec or replay"
    team_note = next((note.removeprefix("saved_team:") for note in snapshot.notes
                      if note.startswith("saved_team:")), "")
    team_label = f" · team {team_note}" if team_note else ""
    if kind == "replay" and replay_count:
        return f"Replay {replay_index + 1}/{replay_count} · seq {snapshot.sequence}{team_label}"
    if kind == "recorded":
        return f"Recorded board · seq {snapshot.sequence}"
    if health.detail:
        return health.detail + team_label
    return f"{SOURCE_BADGES[kind]} · seq {snapshot.sequence}{team_label}"


def _footer(
    *,
    kind: SourceKind,
    health: SourceHealth,
    snapshot: BattleSnapshot | None,
    replay_index: int,
    replay_count: int,
    mode: CalculationMode,
    frozen: bool,
    engine_error: str,
    previous_board_updating: bool,
) -> tuple[str, str]:
    if engine_error:
        left = "Engine unavailable · board retained"
    elif frozen:
        left = "Frozen · source still monitored"
    elif previous_board_updating:
        left = "Previous board · updating"
    elif snapshot is not None and snapshot.match_stage == "ended":
        left = "Battle ended · waiting for next battle"
    elif _world_pending(snapshot, (), health):
        left = "World data pending · HP only"
    elif snapshot is None:
        if not health.integrity_ok:
            left = "Integrity lost · board rejected"
        elif health.stale:
            left = health.detail or health.describe() or "Stale · no usable snapshot"
        else:
            left = "No board loaded · no live connection"
    elif not snapshot.actives_for("them") or not snapshot.actives_for("us"):
        reasons = []
        if not snapshot.actives_for("them"):
            if _unslotted_mons(snapshot, "them:unslotted:"):
                reasons.append("Opponent field slots unresolved")
            else:
                reasons.append("Opponent side not observed from memory")
        if not snapshot.actives_for("us"):
            reasons.append("Player field slots unresolved")
        left = " · ".join(reasons)
    elif kind == "live":
        left = health.describe()
    elif kind == "replay" and replay_count:
        left = f"Replay {replay_index + 1}/{replay_count} · no live connection"
    elif kind == "recorded":
        left = f"Board loaded · seq {snapshot.sequence} · no live connection"
    else:
        left = f"Board loaded · no live connection"
    right = f"Selected set: {CALCULATION_MODE_LABELS[mode].lower()}"
    return left, right


def _board_chips(
    snapshot: BattleSnapshot,
    side: Side,
    bundles: Sequence[CandidateBundle],
    selected_id: str,
    mega_selected: Mapping[str, str] | None = None,
) -> tuple[BoardChip, ...]:
    chips: list[BoardChip] = []
    selected = next((bundle for bundle in bundles if bundle.bundle_id == selected_id), None)
    for slot in SLOTS:
        mon = snapshot.active(side, slot)
        if mon is None:
            continue
        chips.append(_chip_from_mon(mon, side, slot, selected, (mega_selected or {}).get(mon.entity_id, "base")))
    if side == "us":
        for mon in snapshot.mons.values():
            if not str(mon.entity_id).startswith("us:unslotted:"):
                continue
            chips.append(_chip_from_mon(mon, side, None, selected))
    elif side == "them":
        for mon in snapshot.mons.values():
            if not str(mon.entity_id).startswith("them:unslotted:"):
                continue
            chips.append(_chip_from_mon(mon, side, None, selected))
    return tuple(chips)


def _chip_from_mon(
    mon: PokemonState,
    side: Side,
    slot: SlotId | None,
    selected: CandidateBundle | None,
    scenario_choice: str = "base",
) -> BoardChip:
    form = chip_species_label(mon)
    mega_label, assumed = _assumed_mega(mon, selected)
    if scenario_choice != "base":
        mega_label = mega_label.replace("Assumed Mega", "Scenario Mega", 1) if mega_label else "Scenario Mega"
        assumed = True
    return BoardChip(
        entity_id=mon.entity_id,
        side=side,
        slot=slot,
        species=str(mon.species.value or form),
        form_label=form,
        hp_text=format_hp_text(mon),
        provenance_label=provenance_label(mon.species.provenance if mon.species.known else Provenance.DEFAULT),
        assumed_mega=assumed,
        assumed_mega_label=mega_label,
        fainted=bool(mon.fainted.known and mon.fainted.value),
        status=str(mon.status.value or "") if mon.status.known else "",
        accessible_name=f"{actor_label(side, slot, form)}; {format_hp_text(mon)}"
        + (f"; {mega_label}" if mega_label else ""),
    )


def _assumed_mega(mon: PokemonState, bundle: CandidateBundle | None) -> tuple[str, bool]:
    observed_mega = bool(mon.mega_evolved.known and mon.mega_evolved.value)
    if observed_mega:
        return "", False
    if bundle is None:
        return "", False
    candidate = bundle.assignment.get(mon.entity_id)
    if candidate is None or not candidate.mega_species:
        return "", False
    label = f"Assumed Mega {format_species_form(candidate.mega_species)}"
    return label, True


def _condition_chips(snapshot: BattleSnapshot) -> tuple[ConditionChip, ...]:
    chips: list[ConditionChip] = []
    conditions = snapshot.field_conditions
    for effect in (conditions.weather, conditions.terrain, *conditions.pseudo_weather):
        if effect is not None and effect.active:
            chips.append(_chip_from_effect("field", effect))
    for side in ("us", "them"):
        for effect in conditions.side_conditions.get(side, ()):
            if effect.active:
                chips.append(_chip_from_effect(side, effect))
    return tuple(chips)


def _chip_from_effect(scope: str, effect: FieldEffect) -> ConditionChip:
    source = timer_source_for(effect)
    timer = effect.describe_timer()
    if source == "unknown":
        timer_text = "?"
        source_word = ""
    elif source == "estimated":
        timer_text = timer
        source_word = "estimated"
    else:
        timer_text = timer
        source_word = "board"
    effect_name = condition_label(effect.effect_id)
    scope_label = _SCOPE_SIDE.get(scope, scope)
    parts = [scope_label, effect_name]
    if timer_text:
        parts.append(f"{timer_text}" + (f" ({source_word})" if source_word else ""))
    label = " · ".join(parts)
    return ConditionChip(
        scope=scope_label,
        effect=effect_name,
        timer=timer_text,
        timer_source=source,
        label=label,
        provenance_label=provenance_label(effect.provenance),
        accessible_name=label,
    )


def _resolve_dex(dex, snapshot: BattleSnapshot | None = None):
    if dex is not None:
        return dex
    try:
        from ..dex import get_dex

        return get_dex(format_id=snapshot.format_id if snapshot else None)
    except DexUnavailable:
        return None


def _empty_stats() -> tuple[tuple[str, int | None], ...]:
    return tuple((label, None) for label in STAT_LABELS)


def _stat_pairs(dex, species: str) -> tuple[tuple[str, int | None], ...]:
    if dex is None or not species or species == "?":
        return _empty_stats()
    try:
        return tuple((label, value) for label, value in dex.base_stat_pairs(species))
    except Exception:
        return _empty_stats()


def _pokemon_references(
    snapshot: BattleSnapshot | None,
    chips: Sequence[BoardChip],
    bundles: Sequence[CandidateBundle],
    selected_id: str,
    speed_values: Sequence[SpeedValueView],
    dex,
) -> dict[str, PokemonReference]:
    if snapshot is None:
        return {}
    selected = next((bundle for bundle in bundles if bundle.bundle_id == selected_id), None)
    if selected is None and bundles:
        selected = bundles[0]
    speeds = {item.entity_id: item for item in speed_values}
    out: dict[str, PokemonReference] = {}
    for chip in chips:
        mon = snapshot.mons.get(chip.entity_id)
        if mon is None:
            continue
        out[chip.entity_id] = _pokemon_reference(mon, chip, selected, speeds.get(chip.entity_id), dex)
    return out


def _pokemon_reference(
    mon: PokemonState,
    chip: BoardChip,
    bundle: CandidateBundle | None,
    speed: SpeedValueView | None,
    dex,
) -> PokemonReference:
    observed_species = str(mon.species.value or chip.species or chip.form_label)
    displayed_form = chip.form_label
    candidate = bundle.assignment.get(mon.entity_id) if bundle is not None else None
    assumed_form = ""
    if chip.assumed_mega and candidate is not None and candidate.mega_species:
        assumed_form = candidate.mega_species
    icon_species = observed_species
    icon_key = pokemon_icon_key(icon_species)
    icon_missing = pokemon_icon_missing(icon_species)
    possible = tuple(dex.species_ability_names(observed_species)) if dex is not None else ()
    ability_name, ability_effect, ability_prov, assumed, unknown, changed, suppressed = _ability_fields(
        mon, candidate, dex, possible, bundle
    )
    dex_version = getattr(dex, "version", "") if dex is not None else ""
    description_version = dex.description_version() if dex is not None else ""
    speed_text = speed.value_text if speed else "Unavailable"
    modifiers = speed.modifiers if speed else ()
    return PokemonReference(
        entity_id=mon.entity_id,
        reference_key=f"{mon.entity_id}::{to_id(displayed_form) or to_id(observed_species)}",
        side=chip.side,
        slot=chip.slot,
        species=observed_species,
        form_label=displayed_form,
        observed_form=observed_species,
        displayed_form=displayed_form,
        assumed_form=assumed_form,
        icon_key=icon_key,
        icon_missing=icon_missing,
        ability_name=ability_name,
        ability_effect=ability_effect,
        ability_provenance=ability_prov,
        ability_assumed=assumed,
        ability_unknown=unknown,
        ability_changed=changed,
        ability_suppressed=suppressed,
        possible_abilities=possible if unknown or changed or suppressed else (),
        base_stats=_stat_pairs(dex, observed_species),
        assumed_mega=chip.assumed_mega,
        assumed_mega_label=chip.assumed_mega_label,
        assumed_mega_stats=_stat_pairs(dex, assumed_form) if assumed_form else (),
        dex_version=dex_version,
        description_version=description_version,
        effective_speed_text=speed_text,
        effective_speed_modifiers=modifiers,
        accessible_name=(
            f"{chip.accessible_name}; ability {ability_name}; base stats"
        ),
    )


def _ability_fields(
    mon: PokemonState,
    candidate: SetCandidate | None,
    dex,
    possible: Sequence[str],
    bundle: CandidateBundle | None,
) -> tuple[str, str, str, bool, bool, bool, bool]:
    volatiles = tuple(str(item).lower() for item in (mon.volatiles.value or ())) if mon.volatiles.known else ()
    suppressed = any(item in _SUPPRESSED_ABILITY_VOLATILES for item in volatiles)
    legal_ids = {to_id(name) for name in possible}
    observed_name = str(mon.ability.value or "").strip() if mon.ability.known else ""
    if observed_name:
        changed = bool(legal_ids) and to_id(observed_name) not in legal_ids
        effect = dex.ability_effect(observed_name) if dex is not None else DESCRIPTION_UNAVAILABLE
        return (
            observed_name,
            effect,
            provenance_label(mon.ability.provenance),
            mon.ability.provenance in ASSUMED_PROVENANCE,
            False,
            changed,
            suppressed,
        )
    if candidate is not None and candidate.ability:
        name = candidate.ability
        effect = dex.ability_effect(name) if dex is not None else DESCRIPTION_UNAVAILABLE
        assumed_from = bundle.provenance if bundle is not None else Provenance.META_ASSUMPTION
        return (
            name,
            effect,
            f"Assumed · {provenance_label(assumed_from)}",
            True,
            False,
            False,
            suppressed,
        )
    return (
        "Unknown",
        "No confirmed active ability.",
        "Unknown",
        False,
        True,
        False,
        suppressed,
    )


def _speed_panel(
    snapshot: BattleSnapshot | None, analysis: AnalysisSnapshot | None,
    mega_options: Mapping[str, tuple[MegaChoice, ...]] | None = None,
    mega_selected: Mapping[str, str] | None = None,
    mega_speed_variants: Sequence[MegaSpeedVariant] = (),
) -> tuple[tuple[SpeedValueView, ...], tuple[SpeedCellView, ...], bool, str]:
    if snapshot is None:
        return (), (), False, ""
    profiles = {profile.entity_id: profile for profile in (analysis.speed.profiles if analysis else ())}
    mega_options = mega_options or {}
    mega_selected = mega_selected or {}
    values: list[SpeedValueView] = []
    for side in ("us", "them"):
        for slot in SLOTS:
            mon = snapshot.active(side, slot)  # type: ignore[arg-type]
            if mon is None:
                continue
            profile = profiles.get(mon.entity_id)
            assumed = bool(profile and profile.provenance in ASSUMED_PROVENANCE)
            exact_number = bool(profile and profile.is_exact)
            label = provenance_label(profile.provenance) if profile else "Unavailable"
            # An exact meta Speed is still a meta assumption.
            if assumed and exact_number:
                label = provenance_label(profile.provenance)
            if profile and "unknown_speed_spread" in profile.notes:
                label = "Spread unknown"
                if "observed_speed_order" in profile.notes:
                    label += " · observed move order"
            choice = next((entry for entry in mega_options.get(mon.entity_id, ())
                           if entry.choice_id == mega_selected.get(mon.entity_id, "base")), None)
            scenario_mega = bool(choice and choice.choice_id != "base")
            scenario_switch = "bench_preview" in mon.notes
            form = choice.label if scenario_mega else chip_species_label(mon)
            if scenario_switch:
                form += " (preview)"
                label = "Hypothetical bench placement · " + label
            species = choice.species if scenario_mega else str(mon.species.value or form)
            unknown = profile is None or profile.bounds is None
            low = high = None
            if profile is not None and profile.bounds is not None:
                low, high = profile.bounds
            values.append(
                SpeedValueView(
                    entity_id=mon.entity_id,
                    side=side,  # type: ignore[arg-type]
                    slot=slot,
                    value_text=format_speed_value(profile),
                    provenance_label=label,
                    assumed=assumed or scenario_mega or scenario_switch,
                    modifiers=profile.modifiers if profile else (),
                    is_exact=exact_number,
                    accessible_name=(
                        f"{actor_label(side, slot, form)} Speed "
                        f"{format_speed_value(profile)} ({label})"
                    ),
                    low=low,
                    high=high,
                    unknown=unknown,
                    form_label=form,
                    species=species,
                    icon_key=pokemon_icon_key(species),
                    icon_missing=pokemon_icon_missing(species),
                    potential_mega=scenario_mega,
                )
            )
    active_ids = {mon.entity_id for side in ("us", "them") for mon in snapshot.actives_for(side)}
    for variant in mega_speed_variants:
        if variant.entity_id not in active_ids:
            continue
        mon = snapshot.mons[variant.entity_id]
        label = "Base" if variant.choice_id == "base" else variant.label
        values.append(SpeedValueView(
            entity_id=f"{variant.entity_id}|mega|{variant.choice_id}",
            parent_entity_id=variant.entity_id,
            side=mon.side,
            slot=mon.slot,
            value_text=f"{label}: {variant.effective_speed}",
            provenance_label="Hypothetical Mega scenario",
            assumed=True,
            is_exact=True,
            accessible_name=f"Potential {label} effective Speed {variant.effective_speed}",
            low=variant.effective_speed,
            high=variant.effective_speed,
            form_label=label,
            species=variant.species,
            icon_key=pokemon_icon_key(variant.species),
            icon_missing=pokemon_icon_missing(variant.species),
            potential_mega=True,
        ))
    cells: list[SpeedCellView] = []
    relationships = analysis.speed.relationships if analysis else ()
    for our_slot in SLOTS:
        our = snapshot.active("us", our_slot)
        if our is None:
            continue
        for opp_slot in SLOTS:
            opp = snapshot.active("them", opp_slot)
            if opp is None:
                continue
            verdict, relationship = _cross_verdict(relationships, our.entity_id, opp.entity_id)
            display = _SPEED_WORDS[verdict]
            if relationship and relationship.tie_possible and verdict == "uncertain":
                display = "Uncertain"
            view_id = f"speed:{our.entity_id}:{opp.entity_id}"
            tie = bool(relationship.tie_possible) if relationship else False
            cells.append(
                SpeedCellView(
                    view_id=view_id,
                    our_id=our.entity_id,
                    opp_id=opp.entity_id,
                    our_slot=our_slot,
                    opp_slot=opp_slot,
                    verdict=verdict,
                    display=display,
                    tie_possible=tie,
                    basis=relationship.basis if relationship else "",
                    notes=relationship.notes if relationship else (),
                    accessible_name=(
                        f"{actor_label('us', our_slot, chip_species_label(our))} is {display.lower()} "
                        f"{actor_label('them', opp_slot, chip_species_label(opp))} at equal priority"
                        + (" · tie possible" if tie and verdict != "tie" else "")
                    ),
                )
            )
    trick_room = bool(analysis and analysis.speed.trick_room)
    timer = analysis.speed.trick_room_turns if analysis else ""
    trick_text = ""
    if trick_room:
        trick_text = f"Trick Room · {timer}" if timer else "Trick Room active"
    return tuple(values), tuple(cells), trick_room, trick_text


def _cross_verdict(
    relationships: Sequence[SpeedRelationship], our_id: str, opp_id: str
) -> tuple[SpeedVerdict, SpeedRelationship | None]:
    for relationship in relationships:
        if relationship.left_id == our_id and relationship.right_id == opp_id:
            return relationship.verdict, relationship
        if relationship.left_id == opp_id and relationship.right_id == our_id:
            return _INVERTED_VERDICT[relationship.verdict], relationship
    return "unavailable", None


def _population_coverage(
    bundles: Sequence[CandidateBundle],
) -> tuple[float | None, str, str]:
    modeled = [bundle for bundle in bundles if bundle.has_defensible_weight]
    if not modeled:
        return None, "none", ""
    total = min(1.0, sum(float(bundle.weight or 0.0) for bundle in modeled))
    caption = (
        f"{len(modeled)} modeled spread pairs · {100.0 * total:.1f}% population coverage.\n"
        "Opposing spreads treated as independent; unlisted sets remain possible."
    )
    return total, "joint_pairs", caption


def _sets_view(
    mode: CalculationMode,
    bundles: Sequence[CandidateBundle],
    hypotheses: Sequence[TeamHypothesis],
    selected_id: str,
    coverage: float | None,
    coverage_unit: str,
) -> SetsView:
    blurbs = {
        "published_team": "A published roster is selected for calculation. It is compatible, not confirmed.",
        "in_game_spreads": (
            "No published team selected for this board. Custom or unlisted team retained. "
            "Source: championsbattledata.com. Pikalytics is not the source of these Champions spreads."
        ),
        "meta_fallback": "Metagame fallback sets. Weights are not usage frequencies.",
        "observed_only": "Observed values only. Missing stats stay unknown.",
    }
    hypothesis_views = tuple(
        HypothesisView(
            hypothesis_id=item.hypothesis_id,
            roster_name=item.source.name or item.hypothesis_id,
            match_category=item.match_category,
            match_reasons=item.match_reasons,
            contradictions=item.contradictions,
            members_summary=", ".join(item.roster),
        )
        for item in hypotheses
        if not item.is_unknown_alternative
    )
    bundle_views = []
    for bundle in bundles:
        members = []
        for entity_id, candidate in bundle.assignment.items():
            members.append(_bundle_member(entity_id, candidate, bundle.provenance))
        weight_text = ""
        if bundle.has_defensible_weight and bundle.weight is not None:
            weight_text = f"{100.0 * bundle.weight:.1f}% of spread pairs before normalization"
        coverage_note = ""
        for note in bundle.notes:
            if note.startswith("bundles_cover="):
                coverage_note = note.replace("bundles_cover=", "").replace("_", " ")
        modeled = [item for item in bundles if item.has_defensible_weight]
        if bundle.bundle_id == selected_id and coverage is not None:
            coverage_note = coverage_note or (
                f"{len(modeled)} modeled pairs together cover {100.0 * coverage:.1f}%"
            )
        short_label = bundle.label.split("):", 1)[0] + ")" if "):" in bundle.label else bundle.label
        bundle_views.append(
            BundleView(
                bundle_id=bundle.bundle_id,
                label=short_label,
                mode=mode,
                members=tuple(members),
                weight_text=weight_text,
                coverage_note=coverage_note,
                notes=bundle.notes,
                selected=bundle.bundle_id == selected_id,
                source_name=bundle.source.name,
                source_url=bundle.source.url,
                retrieved_at=bundle.source.retrieved_at,
                is_unknown_alternative=bundle.is_unknown_alternative,
            )
        )
    attribution = ""
    if mode == "in_game_spreads":
        attribution = "championsbattledata.com"
    elif mode == "meta_fallback":
        attribution = "Metagame fallback (not Champions in-game frequencies)"
    return SetsView(
        mode=mode,
        mode_label=CALCULATION_MODE_LABELS[mode],
        mode_blurb=blurbs[mode],
        hypotheses=hypothesis_views,
        bundles=tuple(bundle_views),
        source_attribution=attribution,
    )


def _bundle_member(entity_id: str, candidate: SetCandidate, provenance: Provenance) -> BundleMemberView:
    slot: SlotId | None = None
    if entity_id.endswith(":0") or entity_id.endswith("A"):
        slot = "A"
    elif entity_id.endswith(":1") or entity_id.endswith("B"):
        slot = "B"
    assumed = bool(candidate.mega_species)
    return BundleMemberView(
        entity_id=entity_id,
        slot=slot,
        species=format_species_form(candidate.species),
        spread_text=candidate.spread.describe() if candidate.spread else "spread unknown",
        item=candidate.item or "",
        ability=candidate.ability or "",
        assumed_mega=assumed,
        assumed_mega_label=f"Assumed Mega {format_species_form(candidate.mega_species)}" if assumed else "",
        missing=candidate.missing_fields(),
        provenance_label=provenance_label(provenance),
    )


def _damage_grids(
    snapshot: BattleSnapshot | None,
    analysis: AnalysisSnapshot | None,
    chips_us: Sequence[BoardChip],
    chips_them: Sequence[BoardChip],
    selected_id: str,
    bundles: Sequence[CandidateBundle],
    dex=None,
) -> dict[str, tuple[DamageRowView, ...]]:
    if snapshot is None or analysis is None:
        return {}
    selected_bundle = next((bundle for bundle in bundles if bundle.bundle_id == selected_id), None)
    selected_label = selected_bundle.label if selected_bundle else "selected candidate"
    them_order = [chip.entity_id for chip in chips_them]
    out: dict[str, tuple[DamageRowView, ...]] = {}
    for attacker in chips_us:
        cells = [cell for cell in analysis.outgoing if cell.attacker_id == attacker.entity_id]
        out[attacker.entity_id] = _rows_for_attacker(
            attacker, cells, chips_them, them_order, selected_label, dex
        )
    return out


def _rows_for_attacker(
    attacker: BoardChip,
    cells: Sequence[MoveDamageResult],
    chips_them: Sequence[BoardChip],
    them_order: Sequence[str],
    selected_label: str,
    dex=None,
) -> tuple[DamageRowView, ...]:
    order: list[str] = []
    grouped: dict[str, list[MoveDamageResult]] = {}
    for cell in cells:
        if _named_move_label(cell) in _UNNAMED_MOVE_LABELS:
            continue
        grouped.setdefault(cell.move_id, []).append(cell)
        if cell.move_id not in order:
            order.append(cell.move_id)
    rows: list[DamageRowView] = []
    for move_id in order:
        group = grouped[move_id]
        head = group[0]
        scope = head.target_scope
        if scope == "unknown" and head.is_spread:
            scope = "spread"
        if scope == "unknown" and all(item.status_move for item in group) and head.move_id in {"protect", "detect", "coil"}:
            # Do not invent self-target from duplicated renderer cells; dex should have said.
            scope = "unknown"
        views: list[DamageCellView] = []
        if scope in {"self", "ally"}:
            views.append(_damage_cell_view(head, attacker, None, selected_label, scope, dex))
        else:
            by_target = {item.target_id: item for item in group}
            for target_id in them_order:
                item = by_target.get(target_id)
                target = next((chip for chip in chips_them if chip.entity_id == target_id), None)
                if item is None:
                    continue
                views.append(_damage_cell_view(item, attacker, target, selected_label, scope, dex))
        ko_texts = [view.ko_text for view in views if view.ko_text]
        shared = ko_texts[0] if ko_texts and len(set(ko_texts)) == 1 else ""
        spread_label = "Both opponents" if scope == "spread" or head.is_spread else ""
        if scope == "unknown":
            spread_label = ""
        rows.append(
            DamageRowView(
                view_id=f"row:{attacker.entity_id}:{move_id}",
                move_id=move_id,
                move_label=format_move_label(move_id, head.move_label, dex),
                move_type=head.move_type,
                target_scope=scope,
                is_spread=head.is_spread or scope == "spread",
                cells=tuple(views),
                shared_ko_caption=shared,
                spread_label=spread_label,
            )
        )
    return tuple(rows)


def _damage_cell_view(
    result: MoveDamageResult,
    attacker: BoardChip,
    target: BoardChip | None,
    selected_label: str,
    scope: str,
    dex=None,
) -> DamageCellView:
    target_label = (
        "Self"
        if scope == "self"
        else ("Ally" if scope == "ally" else (target.title if target else result.target_label))
    )
    primary, numeric, low, high, actual_high = _primary_damage_text(result)
    envelope_text = ""
    if result.envelope_percent and envelope_differs(result.selected.percent_range if result.selected else None, result.envelope_percent):
        envelope_text = f"Across modeled sets: {format_percent_range(*result.envelope_percent)}"
    ko_text = format_ko_line(result.ko)
    hp_text = ""
    if result.selected and result.selected.distribution is not None:
        hp_text = (
            f"{result.selected.distribution.low}–{result.selected.distribution.high} HP "
            "against the selected candidate"
        )
    feasibility = result.feasibility.caveats()
    unsupported = result.unsupported
    if result.unsupported:
        primary = f"Unavailable · {result.unsupported[0]}"
        numeric = False
    copy_lines = [
        f"{attacker.title} · {result.move_label} → {target_label}",
        primary,
    ]
    if envelope_text:
        copy_lines.append(envelope_text)
    if ko_text:
        copy_lines.append(ko_text)
    if hp_text:
        copy_lines.append(hp_text)
    copy_lines.extend(feasibility)
    if selected_label:
        copy_lines.append(f"Selected candidate: {selected_label}")
    return DamageCellView(
        view_id=f"cell:{result.attacker_id}:{result.move_id}:{result.target_id}",
        attacker_id=result.attacker_id,
        target_id=result.target_id,
        move_id=result.move_id,
        move_label=format_move_label(result.move_id, result.move_label, dex),
        move_type=result.move_type,
        attacker_label=attacker.title,
        target_label=target_label,
        target_scope=scope,
        status_move=result.status_move,
        is_spread=result.is_spread,
        primary_text=primary,
        envelope_text=envelope_text,
        ko_text=ko_text,
        selected_label=selected_label,
        has_numeric_damage=numeric,
        range_low_pct=low,
        range_high_pct=high,
        actual_high_pct=actual_high,
        unsupported=unsupported,
        feasibility_notes=feasibility,
        hp_text=hp_text,
        copy_text="\n".join(copy_lines),
        accessible_name=(
            f"{result.move_label}, {target_label}, {primary}, selected candidate"
        ),
    )


def _primary_damage_text(
    result: MoveDamageResult,
) -> tuple[str, bool, float | None, float | None, float | None]:
    if result.status_move:
        extra = result.feasibility.caveats()
        accuracy = next((note for note in extra if "accuracy" in note), "")
        return ("Status" if not accuracy else f"Status · {accuracy}"), False, None, None, None
    if result.feasibility.immune:
        reason = result.feasibility.immune_reason or "immune"
        return f"No effect · {reason}", False, None, None, None
    if not result.has_damage or result.selected is None or result.selected.distribution is None:
        if result.unsupported:
            return f"Unavailable · {result.unsupported[0]}", False, None, None, None
        return "Unavailable", False, None, None, None
    low, high = result.selected.distribution.percent_range
    drawn_high = min(high, 100.0)
    return format_percent_range(low, high), True, low, drawn_high, high


def _threat_groups(
    snapshot: BattleSnapshot | None,
    analysis: AnalysisSnapshot | None,
    chips_us: Sequence[BoardChip],
    chips_them: Sequence[BoardChip],
) -> dict[str, ThreatGroupView]:
    if snapshot is None:
        return {}
    incoming = analysis.incoming if analysis else ()
    survival = {item.entity_id: item for item in (analysis.survival if analysis else ())}
    out: dict[str, ThreatGroupView] = {}
    for defender in chips_us:
        rows = [threat for threat in incoming if threat.result.target_id == defender.entity_id]
        revealed = [_threat_row(threat, chips_them, defender) for threat in rows if threat.is_revealed]
        possible = [_threat_row(threat, chips_them, defender) for threat in rows if not threat.is_revealed]
        possible.sort(key=lambda row: (-(row.max_percent or -1.0), row.view_id))
        out[defender.entity_id] = ThreatGroupView(
            defender=defender,
            survival_text=_survival_text(survival.get(defender.entity_id)),
            revealed=tuple(revealed),
            possible=tuple(possible),
        )
    return out


def _threat_row(
    threat: IncomingThreatResult, chips_them: Sequence[BoardChip], defender: BoardChip
) -> ThreatRowView:
    result = threat.result
    attacker = next((chip for chip in chips_them if chip.entity_id == result.attacker_id), None)
    attacker_label = attacker.title if attacker else result.attacker_label
    primary, numeric, low, high, actual_high = _primary_damage_text(result)
    source_label = {
        "revealed": "Revealed",
        "candidate_possible": "Public set",
        "meta_possible": "Metagame",
        "scenario": "What-if",
    }.get(threat.kind, threat.kind)
    if threat.kind != "revealed" and "meta" in (threat.source_label or "").lower():
        source_label = "Metagame"
    subtitle_parts = [source_label]
    if threat.source_label and threat.kind != "revealed":
        compact = threat.source_label
        if "champions_points" in compact or " / " in compact:
            compact = ""
        if compact and compact not in subtitle_parts:
            subtitle_parts.append(compact)
    subtitle_parts.extend(result.feasibility.caveats()[:1])
    return ThreatRowView(
        view_id=f"threat:{result.attacker_id}:{result.move_id}:{result.target_id}:{threat.kind}",
        kind=threat.kind,
        attacker_id=result.attacker_id,
        target_id=result.target_id,
        move_id=result.move_id,
        title=f"{attacker_label} · {result.move_label}",
        subtitle=" · ".join(part for part in subtitle_parts if part),
        damage_text=primary,
        source_kind_label=source_label,
        max_percent=actual_high if numeric else high,
        accessible_name=f"{source_label}: {attacker_label} {result.move_label} vs {defender.title}: {primary}",
    )


def _survival_text(estimate: SurvivalEstimate | None) -> str:
    if estimate is None or estimate.survives_worst_single_hit is None:
        return "Survival unknown under modeled sets"
    if estimate.survives_worst_single_hit:
        label = estimate.worst_single_hit_label or "modeled single hits"
        return f"Survives modeled single hits ({label})"
    label = estimate.worst_single_hit_label or "a modeled hit"
    return f"KO possible from {label}"
