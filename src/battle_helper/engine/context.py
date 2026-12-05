"""Turn a snapshot plus a candidate assignment into one engine battle context.

A context is the board the engine will answer questions about. Building it is
where observed facts, own-team data, published candidate sets and metagame
assumptions meet, so every substitution made here is recorded as an
:class:`~src.battle_helper.results.Assumption` rather than being absorbed
silently into a number.

Field-by-field precedence: an observation always wins over a candidate value.
A candidate only fills what was never observed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence
from config.regulation import REGULATION

from src.core.data.species_key import roster_species_key

from ..contracts import (
    BattleSnapshot,
    FieldConditions,
    PokemonState,
    Provenance,
    SetCandidate,
    Side,
    SLOTS,
)
from ..dex import ChampionsDex, to_id
from ..results import Assumption
from ..stats import STAT_IDS, StatSpread, StatSystem, final_stats

_SIDE_TO_PLAYER: Mapping[Side, str] = {"us": "p1", "them": "p2"}

# Side conditions the engine applies from a plain turn counter. Anything else is
# reported as unsupported instead of being dropped.
SUPPORTED_SIDE_CONDITIONS: frozenset[str] = frozenset(
    {
        "tailwind", "reflect", "lightscreen", "auroraveil", "safeguard", "mist",
        "spikes", "toxicspikes", "stealthrock", "stickyweb", "wideguard",
        "quickguard", "craftyshield", "matblock", "luckychant",
    }
)
SUPPORTED_PSEUDO_WEATHER: frozenset[str] = frozenset(
    {"trickroom", "gravity", "magicroom", "wonderroom", "mudsport", "watersport"}
)


@dataclass(frozen=True)
class ContextEntity:
    """One Pokémon as the engine needs it: a set plus its current state."""

    entity_id: str
    side: Side
    species: str
    level: int = 50
    nature: str = ""
    stat_points: Mapping[str, int] | None = None
    final_stats: Mapping[str, int] | None = None
    item: str | None = None
    ability: str | None = None
    moves: tuple[str, ...] = ()
    types: tuple[str, ...] = ()
    tera_type: str | None = None
    hp: int | None = None
    hp_percent: int | None = None
    hp_rounding: str = "unverified"
    hp_preference: str = "high"
    status: str | None = None
    boosts: Mapping[str, int] | None = None
    volatiles: tuple[str, ...] = ()
    fainted: bool = False
    mega: bool = False
    current_species: str | None = None
    stat_provenance: Provenance = Provenance.DEFAULT
    candidate_id: str = ""
    notes: tuple[str, ...] = ()
    gender: str | None = None

    def to_payload(self) -> dict[str, Any]:
        set_payload: dict[str, Any] = {
            "species": self.species,
            "level": self.level,
            "nature": self.nature or "Serious",
            "moves": list(self.moves) or ["Splash"],
        }
        if self.stat_points is not None:
            set_payload["stat_points"] = {stat: int(self.stat_points.get(stat, 0)) for stat in STAT_IDS}
        if self.item:
            set_payload["item"] = self.item
        if self.ability:
            set_payload["ability"] = self.ability
        if self.gender:
            set_payload["gender"] = self.gender
        if self.tera_type:
            set_payload["tera_type"] = self.tera_type

        state_payload: dict[str, Any] = {}
        if self.final_stats is not None:
            state_payload["final_stats"] = {
                stat: int(value) for stat, value in self.final_stats.items() if stat in STAT_IDS
            }
        if self.hp is not None:
            state_payload["hp"] = int(self.hp)
        elif self.hp_percent is not None:
            # The engine owns the inversion because only it knows maximum HP.
            state_payload["hp_percent"] = int(self.hp_percent)
            state_payload["hp_rounding"] = self.hp_rounding
            state_payload["hp_preference"] = self.hp_preference
        if self.status is not None:
            state_payload["status"] = self.status
        if self.boosts is not None:
            state_payload["boosts"] = {key: int(value) for key, value in self.boosts.items()}
        if self.types:
            state_payload["types"] = list(self.types)
        if self.volatiles:
            state_payload["volatiles"] = list(self.volatiles)
        if self.fainted:
            state_payload["fainted"] = True
        if self.mega:
            state_payload["mega"] = True
        if self.current_species:
            state_payload["species"] = self.current_species

        return {"entity_id": self.entity_id, "set": set_payload, "state": state_payload}


@dataclass(frozen=True)
class EngineContextHandle:
    """A live worker context, valid only for the engine generation that made it."""

    context_id: int
    generation: int
    input_fingerprint: str
    entities: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    field_report: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[Mapping[str, Any], ...] = ()
    unsupported: tuple[Mapping[str, Any], ...] = ()
    assumptions: tuple[Assumption, ...] = ()
    payload_json: str = ""
    facts_json: str = ""

    def entity_stats(self, entity_id: str) -> Mapping[str, int]:
        return (self.entities.get(entity_id) or {}).get("stored_stats") or {}

    def max_hp(self, entity_id: str) -> int | None:
        value = (self.entities.get(entity_id) or {}).get("max_hp")
        return int(value) if value is not None else None

    def is_valid_for(self, generation: int) -> bool:
        return self.generation == generation

    def unsupported_codes(self) -> tuple[str, ...]:
        out = []
        for entry in self.unsupported:
            code = str(entry.get("code") or "unsupported")
            value = entry.get("value")
            out.append(f"{code}:{value}" if value else code)
        return tuple(dict.fromkeys(out))


@dataclass(frozen=True)
class BundleContext:
    """A candidate bundle paired with the engine context that realizes it."""

    bundle: Any
    handle: EngineContextHandle

    @property
    def bundle_id(self) -> str:
        return str(getattr(self.bundle, "bundle_id", ""))


def _field_payload(conditions: FieldConditions) -> tuple[dict[str, Any], list[str]]:
    unsupported: list[str] = []
    payload: dict[str, Any] = {}
    if conditions.weather is not None and conditions.weather.active:
        payload["weather"] = to_id(conditions.weather.effect_id)
        payload["weather_duration"] = conditions.weather.remaining_turns
    if conditions.terrain is not None and conditions.terrain.active:
        payload["terrain"] = to_id(conditions.terrain.effect_id)
        payload["terrain_duration"] = conditions.terrain.remaining_turns
    pseudo: dict[str, Any] = {}
    for effect in conditions.pseudo_weather:
        if not effect.active:
            continue
        effect_id = to_id(effect.effect_id)
        if effect_id not in SUPPORTED_PSEUDO_WEATHER:
            unsupported.append(f"pseudo_weather:{effect_id}")
            continue
        pseudo[effect_id] = effect.remaining_turns
    payload["pseudo_weather"] = pseudo
    return payload, unsupported


def _side_conditions_payload(
    conditions: FieldConditions, side: Side
) -> tuple[dict[str, Any], list[str]]:
    unsupported: list[str] = []
    payload: dict[str, Any] = {}
    for effect in conditions.side_conditions.get(side, ()):
        if not effect.active:
            continue
        effect_id = to_id(effect.effect_id)
        if effect_id not in SUPPORTED_SIDE_CONDITIONS:
            unsupported.append(f"side_condition:{side}:{effect_id}")
            continue
        if effect.layers is not None:
            payload[effect_id] = int(effect.layers)
        elif effect.remaining_turns is not None:
            payload[effect_id] = int(effect.remaining_turns)
        else:
            payload[effect_id] = 1
    return payload, unsupported


def build_context_payload(
    entities: Sequence[ContextEntity],
    *,
    actives: Mapping[Side, Sequence[str]],
    conditions: FieldConditions,
    format_id: str,
    picked_team_size: int = 4,
    faint_counts: Mapping[str, int] | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Assemble the ``context.create`` request body.

    The format brings four of six, and team preview truncates the simulator's
    side to those four. Each side therefore carries its actives first and only as
    many bench Pokémon as the rules allow; anything dropped is reported.
    """
    field_payload, unsupported = _field_payload(conditions)
    sides: list[dict[str, Any]] = []
    for side in ("us", "them"):
        side_entities = [entity for entity in entities if entity.side == side]
        if not side_entities:
            raise ValueError(f"Context is missing every Pokémon for side {side!r}")
        side_conditions, side_unsupported = _side_conditions_payload(conditions, side)  # type: ignore[arg-type]
        unsupported.extend(side_unsupported)
        active_ids = [entity_id for entity_id in actives.get(side, ()) if entity_id]  # type: ignore[arg-type]
        known_ids = {entity.entity_id for entity in side_entities}
        missing = [entity_id for entity_id in active_ids if entity_id not in known_ids]
        if missing:
            raise ValueError(f"Active {missing} for side {side!r} has no context entity")

        by_id = {entity.entity_id: entity for entity in side_entities}
        ordered = [by_id[entity_id] for entity_id in active_ids]
        for entity in side_entities:
            if entity.entity_id not in active_ids:
                ordered.append(entity)
        included, dropped = ordered[:picked_team_size], ordered[picked_team_size:]
        unsupported.extend(f"outside_picked_team:{entity.entity_id}" for entity in dropped)

        sides.append(
            {
                "player": _SIDE_TO_PLAYER[side],  # type: ignore[index]
                "actives": active_ids,
                "side_conditions": side_conditions,
                "total_fainted": int((faint_counts or {}).get(side) or 0),
                "team": [entity.to_payload() for entity in included],
            }
        )
    payload = {"format_id": format_id, "sides": sides, "field": field_payload}
    return payload, tuple(unsupported)


def own_profile_for(
    mon: PokemonState,
    own_sets: Mapping[str, Mapping[str, Any]] | None,
) -> Mapping[str, Any]:
    """Own-team paste for this Pokémon, by entity id or roster species."""

    own_sets = own_sets or {}
    profile = own_sets.get(mon.entity_id)
    if profile:
        return profile
    species = to_id(mon.base_species.value or mon.species.value or "")
    if not species:
        return {}
    keyed = own_sets.get(species)
    if keyed:
        return keyed
    key = roster_species_key(species)
    if key and key in own_sets:
        return own_sets[key]
    return {}


def own_moves_for(
    mon: PokemonState,
    own_sets: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[str, ...]:
    """Paste moves first so the damage grid is not empty before a reveal."""

    profile = own_profile_for(mon, own_sets)
    paste = tuple(to_id(move) for move in (profile.get("moves") or ()) if move)[:4]
    if paste:
        return paste
    return tuple(move_id for move_id in mon.revealed_move_ids if move_id)[:4]


class ContextBuilder:
    """Build engine contexts from snapshots, our team and candidate sets."""

    def __init__(self, dex: ChampionsDex):
        self.dex = dex

    def entity_for_own_mon(
        self,
        mon: PokemonState,
        *,
        spread: StatSpread | None = None,
        moves: Sequence[str] | None = None,
        item: str | None = None,
        ability: str | None = None,
    ) -> tuple[ContextEntity, tuple[Assumption, ...]]:
        """Our Pokémon: own-team profile for the set, observation for the state."""
        assumptions: list[Assumption] = []
        species = mon.base_species.value or mon.species.value
        if not species:
            raise ValueError(f"{mon.entity_id}: our Pokémon has no species")

        resolved_spread = spread if spread is not None else mon.spread
        stat_points: Mapping[str, int] | None = None
        exact_stats: Mapping[str, int] | None = None
        provenance = Provenance.DEFAULT
        notes: list[str] = []
        resolved_item = self._resolve_own_set_field(
            mon.item, item, absent="item_absent" in mon.notes
        )
        mega, mega_species = self._mega_for_own(mon, resolved_item)
        current_species = mega_species if mega and mega_species else (mon.species.value or species)
        resolved_ability = self._ability_after_mega(
            observed_or_paste=self._resolve_own_set_field(mon.ability, ability),
            base_species=mon.base_species.value or species,
            mega_species=mega_species,
            mega=mega,
        )

        # Only genuinely exact numbers override the engine's own derivation. A
        # profile-derived stat set is the same arithmetic the engine will redo
        # from the spread, and passing it would fight the Mega forme change.
        if mon.final_stats.known and mon.final_stats.provenance is Provenance.MANUAL and mon.final_stats.value:
            exact_stats = dict(mon.final_stats.value)
            provenance = Provenance.MANUAL
        if resolved_spread is not None and resolved_spread.system is StatSystem.CHAMPIONS_POINTS:
            stat_points = dict(resolved_spread.as_points())
            if provenance is Provenance.DEFAULT:
                provenance = Provenance.OWN_TEAM_PROFILE
            if exact_stats:
                derived = final_stats(
                    self.dex.base_stats(current_species),
                    resolved_spread,
                    max_hp_override=self.dex.require_species(current_species).get("max_hp_override"),
                )
                mismatch = {
                    stat: (derived[stat], exact_stats[stat])
                    for stat in STAT_IDS
                    if stat in exact_stats and derived.get(stat) != exact_stats[stat]
                }
                if mismatch:
                    notes.append("imported_spread_disagrees_with_displayed_stats")
                    assumptions.append(
                        Assumption(
                            scope="our team",
                            text=(
                                f"{mon.label()}: imported spread implies "
                                + ", ".join(f"{stat} {pair[0]}" for stat, pair in sorted(mismatch.items()))
                                + "; displayed stats say "
                                + ", ".join(f"{stat} {pair[1]}" for stat, pair in sorted(mismatch.items()))
                                + ". Using the displayed values."
                            ),
                            provenance=Provenance.MANUAL,
                            entity_id=mon.entity_id,
                        )
                    )
        elif resolved_spread is not None:
            notes.append(f"spread_system_not_champions:{resolved_spread.system.value}")
            assumptions.append(
                Assumption(
                    scope="our team",
                    text=f"{mon.label()}: spread is tagged {resolved_spread.system.value}, not Champions stat points.",
                    provenance=Provenance.DEFAULT,
                    entity_id=mon.entity_id,
                )
            )

        if stat_points is None and exact_stats is None:
            assumptions.append(
                Assumption(
                    scope="our team",
                    text=f"{mon.label()}: no spread or displayed stats available; stats default to zero investment.",
                    provenance=Provenance.DEFAULT,
                    entity_id=mon.entity_id,
                )
            )

        hp_exact, hp_percent, hp_rounding = self._hp_for(mon, prefer="high")
        profile_moves = tuple(to_id(move) for move in (moves or ()) if move)
        observed_moves = tuple(move_id for move_id in mon.revealed_move_ids if move_id)
        entity = ContextEntity(
            entity_id=mon.entity_id,
            side="us",
            species=species,
            level=mon.level,
            nature=(resolved_spread.nature if resolved_spread else ""),
            stat_points=stat_points,
            final_stats=exact_stats,
            item=resolved_item,
            ability=resolved_ability,
            gender=mon.gender.value if mon.gender.known else None,
            moves=profile_moves or observed_moves,
            # The board's base-form types must not override a hypothetical
            # Mega forme's type chart. A live type change is retained when
            # the calculated species is the observed one.
            types=(
                tuple(mon.types.value or ())
                if mon.types.is_factual and to_id(current_species) == to_id(mon.species.value or species)
                else ()
            ),
            tera_type=mon.tera_type.value if mon.tera_type.known else None,
            hp=hp_exact,
            hp_percent=hp_percent,
            hp_rounding=hp_rounding,
            status=mon.status.value if mon.status.known else None,
            boosts=dict(mon.boosts.value or {}) if mon.boosts.known else None,
            volatiles=self._volatiles_for(mon, ability=resolved_ability, item=resolved_item),
            fainted=bool(mon.fainted.value) if mon.fainted.known else False,
            mega=mega,
            current_species=current_species if mega or mon.species.known else None,
            stat_provenance=provenance,
            notes=tuple(notes),
        )
        return entity, tuple(assumptions)

    def entity_for_candidate(
        self,
        mon: PokemonState,
        candidate: SetCandidate | None,
        *,
        hp_preference: str = "high",
    ) -> tuple[ContextEntity, tuple[Assumption, ...]]:
        """An opposing Pokémon calculated under one candidate set."""
        assumptions: list[Assumption] = []
        species = mon.base_species.value or mon.species.value or (candidate.species if candidate else "")
        if not species:
            raise ValueError(f"{mon.entity_id}: opposing Pokémon has no species")

        notes: list[str] = []
        stat_points: Mapping[str, int] | None = None
        nature = ""
        provenance = Provenance.DEFAULT

        allowed_forms = {to_id(item) for item in mon.species_candidates if item}
        candidate_form = to_id(candidate.species) if candidate is not None else ""
        candidate_selects_public_form = bool(candidate_form and candidate_form in allowed_forms)
        if candidate_selects_public_form and candidate is not None:
            species = candidate.species
            notes.append(f"public_form_hypothesis:{candidate_form}")
            assumptions.append(
                Assumption(
                    scope="opposing form",
                    text=f"{mon.label()}: public name does not distinguish the form; calculating this candidate as {candidate.species}.",
                    provenance=Provenance.META_ASSUMPTION,
                    entity_id=mon.entity_id,
                )
            )
        elif candidate is not None and candidate.species and to_id(candidate.species) != to_id(species):
            notes.append(f"candidate_species_mismatch:{candidate.species}")

        if candidate is not None and candidate.spread is not None:
            spread = candidate.spread
            if spread.system is StatSystem.CHAMPIONS_POINTS:
                stat_points = dict(spread.as_points())
                nature = spread.nature
                if candidate.source.kind == "manual":
                    provenance = Provenance.MANUAL
                elif candidate.source.kind.startswith("meta"):
                    provenance = Provenance.META_ASSUMPTION
                else:
                    provenance = Provenance.PUBLISHED_CANDIDATE
                assumptions.append(
                    Assumption(
                        scope="opposing spread",
                        text=f"{mon.label()}: {spread.describe()} from {candidate.source.name or candidate.source.kind}",
                        provenance=provenance,
                        entity_id=mon.entity_id,
                        source_url=candidate.source.url,
                    )
                )
            else:
                notes.append(f"candidate_spread_system:{spread.system.value}")
                assumptions.append(
                    Assumption(
                        scope="opposing spread",
                        text=f"{mon.label()}: candidate spread is {spread.system.value}; not used for stats.",
                        provenance=Provenance.DEFAULT,
                        entity_id=mon.entity_id,
                    )
                )
        if stat_points is None:
            notes.append("no_candidate_spread")
            assumptions.append(
                Assumption(
                    scope="opposing spread",
                    text=(
                        f"{mon.label()}: no spread available, so it is calculated at zero investment. "
                        "Damage dealt to it is therefore an over-estimate and damage from it an "
                        "under-estimate."
                    ),
                    provenance=Provenance.DEFAULT,
                    entity_id=mon.entity_id,
                )
            )

        item_absent = "item_absent" in mon.notes
        if item_absent:
            item = ""
        else:
            item = self._resolve_field(mon.item, candidate.item if candidate else None)
        if not item_absent and not mon.item.known and candidate is not None and candidate.item:
            assumptions.append(
                Assumption(
                    scope="opposing item",
                    text=f"{mon.label()}: assuming {candidate.item} (unrevealed)",
                    provenance=provenance if provenance is not Provenance.DEFAULT else Provenance.META_ASSUMPTION,
                    entity_id=mon.entity_id,
                )
            )

        eligible_species = species if candidate_selects_public_form else (mon.species.value or species)
        mega, mega_species = self._mega_for_candidate(mon, candidate, eligible_species)
        if mega and mega_species:
            stone_note = next(
                (note for note in (candidate.notes if candidate else ()) if note.startswith("mega_stone_usage=")),
                "",
            )
            usage = stone_note.split("=", 1)[1] if stone_note else "unrevealed"
            if not (mon.mega_evolved.known and mon.mega_evolved.value):
                assumptions.append(
                    Assumption(
                        scope="opposing mega",
                        text=(
                            f"{mon.label()}: calculated as {mega_species} because "
                            f"{item or 'its Mega stone'} is used {usage}."
                        ),
                        provenance=provenance if provenance is not Provenance.DEFAULT else Provenance.META_ASSUMPTION,
                        entity_id=mon.entity_id,
                    )
                )

        # Mega overwrites the base ability. Passing Blaze after Mega Charizard Y
        # would clobber Drought, so an unrevealed base ability is dropped here.
        if mon.ability.known:
            ability = mon.ability.value or ""
        elif mega:
            ability = None
        else:
            ability = candidate.ability if candidate else None
            if ability:
                assumptions.append(
                    Assumption(
                        scope="opposing ability",
                        text=f"{mon.label()}: assuming {ability} (unrevealed)",
                        provenance=provenance if provenance is not Provenance.DEFAULT else Provenance.META_ASSUMPTION,
                        entity_id=mon.entity_id,
                    )
                )
        ability = self._ability_after_mega(
            observed_or_paste=ability,
            base_species=species,
            mega_species=mega_species,
            mega=mega,
        )

        # Revealed moves come first so a UI that truncates keeps the proven ones.
        revealed = list(mon.revealed_move_ids)
        candidate_moves = [move for move in (candidate.moves if candidate else ()) if to_id(move) not in {to_id(m) for m in revealed}]
        moves = tuple(revealed + candidate_moves)[:4]

        current_species = mon.species.value if mon.species.known else None
        if candidate_selects_public_form:
            current_species = species
        if mega and mega_species:
            observed = self.dex.species(current_species) if current_species else None
            if not (observed and observed.get("is_mega")):
                current_species = mega_species

        hp_exact, hp_percent, hp_rounding = self._hp_for(mon, prefer=hp_preference)
        entity = ContextEntity(
            entity_id=mon.entity_id,
            side="them",
            species=species,
            level=mon.level,
            nature=nature,
            stat_points=stat_points,
            final_stats=dict(mon.final_stats.value) if mon.final_stats.is_factual and mon.final_stats.value else None,
            item=item,
            ability=ability,
            gender=mon.gender.value if mon.gender.known else None,
            moves=moves,
            types=(
                tuple(mon.types.value or ())
                if mon.types.is_factual and not candidate_selects_public_form
                and to_id(current_species or species) == to_id(mon.species.value or species)
                else ()
            ),
            tera_type=(candidate.tera_type if candidate else None),
            hp=hp_exact,
            hp_percent=hp_percent,
            hp_rounding=hp_rounding,
            hp_preference=hp_preference,
            status=mon.status.value if mon.status.known else None,
            boosts=dict(mon.boosts.value or {}) if mon.boosts.known else None,
            volatiles=self._volatiles_for(mon, ability=ability, item=item),
            fainted=bool(mon.fainted.value) if mon.fainted.known else False,
            mega=mega,
            current_species=current_species,
            stat_provenance=provenance,
            candidate_id=candidate.candidate_id if candidate else "",
            notes=tuple(notes),
        )
        return entity, tuple(assumptions)

    def build(
        self,
        snapshot: BattleSnapshot,
        *,
        own_sets: Mapping[str, Mapping[str, Any]] | None = None,
        candidates: Mapping[str, SetCandidate] | None = None,
        hp_preference: str = "high",
    ) -> tuple[dict[str, Any], tuple[Assumption, ...], tuple[str, ...]]:
        """Full context payload for a snapshot under one candidate assignment."""
        own_sets = own_sets or {}
        candidates = candidates or {}
        entities: list[ContextEntity] = []
        assumptions: list[Assumption] = []

        for mon in snapshot.mons.values():
            if mon.side == "us":
                profile = own_profile_for(mon, own_sets)
                entity, notes = self.entity_for_own_mon(
                    mon,
                    spread=profile.get("spread"),
                    moves=profile.get("moves"),
                    item=profile.get("item"),
                    ability=profile.get("ability"),
                )
            else:
                entity, notes = self.entity_for_candidate(
                    mon, candidates.get(mon.entity_id), hp_preference=hp_preference
                )
            entities.append(entity)
            assumptions.extend(notes)

        actives: dict[Side, list[str]] = {"us": [], "them": []}
        for side in ("us", "them"):
            for slot in SLOTS:
                entity_id = snapshot.active_entity(side, slot)  # type: ignore[arg-type]
                if entity_id:
                    actives[side].append(entity_id)  # type: ignore[index]

        payload, unsupported = build_context_payload(
            entities,
            actives=actives,
            conditions=snapshot.field_conditions,
            format_id=snapshot.format_id or self.dex.format_id,
            picked_team_size=3 if self.dex.format_id == REGULATION.singles_format else 4,
            faint_counts=self._faint_counts(snapshot, entities),
        )
        return payload, tuple(assumptions), unsupported

    @staticmethod
    def _faint_counts(
        snapshot: BattleSnapshot,
        entities: Sequence[ContextEntity],
    ) -> dict[str, int]:
        """Fainted allies for Last Respects, including Pokémon that already switched out."""

        totals: dict[str, int] = {}
        for side in ("us", "them"):
            keys = {
                roster_species_key(item) or to_id(item)
                for item in (snapshot.fainted_species.get(side) or ())
                if item
            }
            for entity in entities:
                if entity.side != side or not entity.fainted:
                    continue
                token = roster_species_key(entity.species) or to_id(entity.species)
                if token:
                    keys.add(token)
            totals[side] = len(keys)
        return totals

    # --- helpers ------------------------------------------------------------

    def _forme_is_mega(self, species: str | None) -> bool:
        if not species:
            return False
        entry = self.dex.species(species)
        return bool(entry and entry.get("is_mega"))

    def _primary_ability(self, species: str | None) -> str | None:
        names = self.dex.species_ability_names(species or "")
        return names[0] if names else None

    def _ability_after_mega(
        self,
        *,
        observed_or_paste: str | None,
        base_species: str | None,
        mega_species: str | None,
        mega: bool,
    ) -> str | None:
        """Keep copied abilities; replace a leftover base ability after Mega."""
        if not mega:
            return observed_or_paste
        mega_ability = self._primary_ability(mega_species)
        if not mega_ability:
            return observed_or_paste
        current = (observed_or_paste or "").strip()
        if not current:
            return mega_ability
        mega_ids = {to_id(name) for name in self.dex.species_ability_names(mega_species or "")}
        if to_id(current) in mega_ids:
            return current
        base_ids = {to_id(name) for name in self.dex.species_ability_names(base_species or "")}
        if to_id(current) in base_ids:
            return mega_ability
        return current

    def _mega_for_own(
        self, mon: PokemonState, item: str | None
    ) -> tuple[bool, str | None]:
        current = mon.species.value if mon.species.known else None
        if self._forme_is_mega(current):
            return True, current
        if not (mon.mega_evolved.known and mon.mega_evolved.value):
            return False, None
        eligible_species = current or mon.base_species.value
        forme = self.dex.mega_species_for(eligible_species, item) if item else None
        return True, forme or current

    def _mega_for_candidate(
        self,
        mon: PokemonState, candidate: SetCandidate | None, eligible_species: str
    ) -> tuple[bool, str | None]:
        """Whether this candidate is calculated as Mega, and which forme.

        An observed Mega always wins. An unrevealed Mega stone on the candidate
        is treated as Mega because that is the set the stone is for.
        """
        if mon.mega_evolved.known:
            mega = bool(mon.mega_evolved.value)
            forme = candidate.mega_species if candidate and mega else None
            if mega and mon.species.known and self._forme_is_mega(mon.species.value):
                return True, mon.species.value
            if mega:
                observed_item = mon.item.value if mon.item.known else None
                if observed_item:
                    mapped = self.dex.mega_species_for(eligible_species, observed_item)
                    if mapped:
                        return True, mapped
            return mega, forme if mega else None
        if candidate and candidate.mega_species:
            possible = {
                to_id(self.dex.mega_species_for(eligible_species, stone))
                for stone in self.dex.mega_stones_for(eligible_species)
            }
            if to_id(candidate.mega_species) in possible:
                return True, candidate.mega_species
        return False, None

    def _volatiles_for(
        self,
        mon: PokemonState,
        *,
        ability: str | None,
        item: str | None,
    ) -> tuple[str, ...]:
        """Observed volatiles, plus Unburden after a consumed item."""

        raw = tuple(str(item) for item in (mon.volatiles.value or ()) if item) if mon.volatiles.known else ()
        if self._should_apply_unburden(mon, ability=ability, item=item):
            if "unburden" not in {to_id(item) for item in raw}:
                raw = raw + ("unburden",)
        return raw

    @staticmethod
    def _should_apply_unburden(
        mon: PokemonState,
        *,
        ability: str | None,
        item: str | None,
    ) -> bool:
        if to_id(ability or "") != "unburden":
            return False
        if (item or "").strip():
            return False
        if "item_absent" in mon.notes:
            return True
        if mon.item.known and not (mon.item.value or "").strip():
            return True
        volatiles = mon.volatiles.value or () if mon.volatiles.known else ()
        return "unburden" in {to_id(str(item)) for item in volatiles}

    @staticmethod
    def _resolve_field(observed_fact, candidate_value: str | None) -> str | None:
        """Observation first, candidate second, unknown last."""
        if observed_fact.known:
            return observed_fact.value or ""
        return candidate_value

    @staticmethod
    def _resolve_own_set_field(
        observed_fact, candidate_value: str | None, *, absent: bool = False
    ) -> str | None:
        """Paste fills our unrevealed item/ability. Consumed items stay empty."""
        if absent:
            return ""
        observed = (observed_fact.value or "").strip() if observed_fact.known else ""
        if observed:
            return observed_fact.value
        return candidate_value or None

    @staticmethod
    def _hp_for(mon: PokemonState, *, prefer: str) -> tuple[int | None, int | None, str]:
        """(exact hp, displayed percent, rounding) for the engine payload."""
        observation = mon.hp.value if mon.hp.known else None
        if observation is None:
            return None, None, "unverified"
        if observation.fainted:
            return 0, None, "unverified"
        if observation.is_exact:
            return observation.current, None, "unverified"
        if observation.percent is not None:
            return None, observation.percent, observation.rounding
        return None, None, "unverified"


def assumption_texts(assumptions: Iterable[Assumption]) -> tuple[str, ...]:
    return tuple(assumption.describe() for assumption in assumptions)
