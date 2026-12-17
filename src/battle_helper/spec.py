"""Human-writable battle specifications.

A *spec* is the offline input format for the helper: a small JSON/dict document
describing our team, the four active Pokémon, what has been revealed about the
opposing ones, and the field. It is what test fixtures, recorded replays and the
CLI use, and it is what the live observation adapters produce so that offline and
live analysis run through exactly one code path.

Specs are also where stat-system provenance is established: a Champions paste
lists stat points under an ``EVs:`` label, so the numbers are read with the
declared system and flagged when they cannot be that system.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from src.core.data.species_key import roster_species_key

from .contracts import (
    BattleSnapshot,
    Coverage,
    FactLifetime,
    FieldConditions,
    FieldEffect,
    Phase,
    PokemonState,
    Provenance,
    RevealedMove,
    SLOTS,
    Side,
    SlotId,
    SpeedOrderFact,
    from_own_team,
    known_fact,
    manual,
    observed,
    parse_speed_order_fact,
    unknown_fact,
)
from .dex import ChampionsDex, to_id
from .stats import (
    HpObservation,
    STAT_IDS,
    StatSpread,
    StatSystem,
    champions_points_spread,
    classify_spread_system,
    final_stats,
    hp_observed_exact,
    hp_observed_percent,
    normalize_nature,
    validate_spread,
)

SPEC_VERSION = 1

_SIDE_KEYS: Mapping[str, Side] = {"us": "us", "them": "them", "ours": "us", "opponent": "them"}
_TIMED_SIDE_CONDITIONS = frozenset({"tailwind", "reflect", "lightscreen", "auroraveil", "safeguard", "mist"})
_LAYERED_SIDE_CONDITIONS = frozenset({"spikes", "toxicspikes"})


def _speed_order_facts(raw: Any) -> tuple[SpeedOrderFact, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[SpeedOrderFact] = []
    seen: set[tuple[Any, ...]] = set()
    for row in raw:
        fact = parse_speed_order_fact(row)
        if fact is None:
            continue
        key = (
            fact.faster,
            fact.slower,
            fact.trick_room,
            fact.faster_boost,
            fact.slower_boost,
            fact.faster_tailwind,
            fact.slower_tailwind,
            fact.faster_paralyzed,
            fact.slower_paralyzed,
            fact.strict,
            fact.trusted,
            fact.evidence_id,
            fact.confounders,
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(fact)
    return tuple(out)


class SpecError(ValueError):
    """A spec cannot be turned into a snapshot."""


@dataclass(frozen=True)
class TeamMember:
    """One Pokémon of our own team, with its spread and stat system recorded."""

    species: str
    spread: StatSpread
    item: str = ""
    ability: str = ""
    moves: tuple[str, ...] = ()
    tera_type: str = ""
    level: int = 50
    nickname: str = ""
    raw_block: str = ""

    def as_own_set(self) -> dict[str, Any]:
        return {
            "spread": self.spread,
            "moves": list(self.moves),
            "item": self.item,
            "ability": self.ability,
        }


def normalize_team_paste(text: str) -> str:
    """Accept common clipboard line endings and spacing without changing sets."""

    lines = str(text).lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines = lines.replace("\u00a0", " ").replace("\u202f", " ").split("\n")
    normalized = []
    for line in lines:
        line = line.strip()
        line = re.sub(r"^(?:evs?|stat\s+points?)\s*:", "EVs:", line, flags=re.IGNORECASE)
        normalized.append(line)
    return "\n".join(normalized).strip() + "\n"


def parse_team_paste(
    text: str,
    *,
    stat_system: str = "auto",
) -> tuple[tuple[TeamMember, ...], tuple[str, ...]]:
    """Parse a Showdown export into members whose stat system is explicit.

    ``stat_system="auto"`` keeps Champions stat points when the numbers fit and
    flags the record otherwise; it never rescales a spread to make it fit.
    """
    text = normalize_team_paste(text)
    if not text.strip():
        raise SpecError("Paste a team before importing")
    try:
        from poke_env.teambuilder import Teambuilder

        parsed = Teambuilder.parse_showdown_team(text)
    except Exception as exc:  # poke-env raises bare exceptions here
        raise SpecError(f"Invalid Showdown export: {exc}") from exc

    issues: list[str] = []
    members: list[TeamMember] = []
    blocks = [block.strip() for block in re.split(r"\n\s*\n+", text.strip()) if block.strip()]
    if len(parsed) != len(blocks):
        raise SpecError("Team entries could not be separated; leave one blank line between Pokémon")
    for index, mon in enumerate(parsed):
        species = str(mon.species or mon.nickname or "").strip()
        if not species:
            raise SpecError(f"Team entry {index + 1} has no species")
        values = {stat: int((mon.evs or [0] * 6)[position]) for position, stat in enumerate(STAT_IDS)}
        declared = stat_system
        if declared == "auto":
            guessed, guess_notes = classify_spread_system(values)
            if guessed is StatSystem.CLASSIC_EV:
                system = StatSystem.CLASSIC_EV
                issues.append(f"{species}:classic_ev_spread_detected")
            else:
                # A Champions paste labels stat points as EVs; keep that reading
                # and carry the ambiguity note rather than re-deriving it later.
                system = StatSystem.CHAMPIONS_POINTS
                if "ambiguous" in ",".join(guess_notes):
                    issues.append(f"{species}:spread_system_assumed_champions_points")
        else:
            system = StatSystem(declared)

        spread = StatSpread(
            system=system,
            values=values,
            nature=normalize_nature(mon.nature),
            level=int(mon.level or 50),
            raw_text=blocks[index] if index < len(blocks) else "",
        )
        validation = validate_spread(spread)
        if not validation.legal:
            issues.extend(f"{species}:{problem}" for problem in validation.problems)
            spread = spread.with_issue("illegal_spread")
        members.append(
            TeamMember(
                species=species,
                spread=spread,
                item=str(mon.item or ""),
                ability=str(mon.ability or ""),
                moves=tuple(str(move) for move in (mon.moves or ())),
                tera_type=str(mon.tera_type or ""),
                level=int(mon.level or 50),
                nickname=str(mon.nickname or ""),
                raw_block=blocks[index] if index < len(blocks) else "",
            )
        )
    return tuple(members), tuple(issues)


def load_team_paste(path: Path | str, **kwargs) -> tuple[tuple[TeamMember, ...], tuple[str, ...]]:
    return parse_team_paste(Path(path).read_text(encoding="utf-8"), **kwargs)


def _members_from_spec(spec: Mapping[str, Any]) -> tuple[tuple[TeamMember, ...], tuple[str, ...]]:
    stat_system = str(spec.get("our_stat_system") or "auto")
    if spec.get("our_team_paste"):
        return parse_team_paste(str(spec["our_team_paste"]), stat_system=stat_system)
    if spec.get("our_team_file"):
        return load_team_paste(Path(spec["our_team_file"]), stat_system=stat_system)
    members: list[TeamMember] = []
    issues: list[str] = []
    for entry in spec.get("our_team") or ():
        spread = champions_points_spread(
            entry.get("stat_points") or entry.get("evs") or {},
            nature=str(entry.get("nature") or ""),
        )
        validation = validate_spread(spread)
        if not validation.legal:
            issues.extend(f"{entry.get('species')}:{problem}" for problem in validation.problems)
        members.append(
            TeamMember(
                species=str(entry["species"]),
                spread=spread,
                item=str(entry.get("item") or ""),
                ability=str(entry.get("ability") or ""),
                moves=tuple(str(move) for move in (entry.get("moves") or ())),
                tera_type=str(entry.get("tera_type") or ""),
                level=int(entry.get("level") or 50),
            )
        )
    return tuple(members), tuple(issues)


def _field_effect(entry: Any, effect_id: str = "", *, provenance: Provenance) -> FieldEffect | None:
    if entry in (None, False, ""):
        return None
    if isinstance(entry, str):
        return FieldEffect(effect_id=to_id(entry), provenance=provenance)
    if isinstance(entry, bool):
        return FieldEffect(effect_id=to_id(effect_id), provenance=provenance) if entry else None
    if isinstance(entry, int):
        return FieldEffect(
            effect_id=to_id(effect_id),
            provenance=provenance,
            remaining_turns=int(entry) if entry > 0 else None,
            layers=int(entry) if to_id(effect_id) in _LAYERED_SIDE_CONDITIONS else None,
        )
    if isinstance(entry, Mapping):
        resolved = to_id(entry.get("id") or effect_id)
        if not resolved:
            return None
        turns = entry.get("turns")
        interval = entry.get("turns_interval")
        return FieldEffect(
            effect_id=resolved,
            active=bool(entry.get("active", True)),
            provenance=provenance,
            remaining_turns=int(turns) if isinstance(turns, int) else None,
            remaining_interval=tuple(interval) if isinstance(interval, (list, tuple)) and len(interval) == 2 else None,
            layers=int(entry["layers"]) if isinstance(entry.get("layers"), int) else None,
            source_entity_id=str(entry.get("source") or ""),
            notes=tuple(entry.get("notes") or ()),
        )
    raise SpecError(f"Cannot read field effect from {entry!r}")


def _fainted_species(raw: Any) -> dict[str, tuple[str, ...]]:
    """Species that have fainted on each side, including ones that already left."""

    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, tuple[str, ...]] = {}
    for side in ("us", "them"):
        names = raw.get(side) or ()
        if isinstance(names, str):
            names = (names,)
        keys = tuple(dict.fromkeys(
            roster_species_key(item) or to_id(item)
            for item in names
            if item
        ))
        if keys:
            out[side] = keys
    return out


def _field_conditions(spec: Mapping[str, Any]) -> FieldConditions:
    raw = spec.get("field") or {}
    provenance = Provenance.OBSERVED
    pseudo: list[FieldEffect] = []
    for entry in raw.get("pseudo_weather") or ():
        effect = _field_effect(entry, provenance=provenance)
        if effect is not None:
            pseudo.append(effect)
    if raw.get("trick_room"):
        effect = _field_effect(raw["trick_room"], "trickroom", provenance=provenance)
        if effect is not None and not any(item.effect_id == "trickroom" for item in pseudo):
            pseudo.append(effect)

    side_conditions: dict[Side, tuple[FieldEffect, ...]] = {"us": (), "them": ()}
    for key, side in (("us_side", "us"), ("them_side", "them"), ("our_side", "us"), ("opponent_side", "them")):
        payload = raw.get(key) or {}
        effects = []
        for effect_id, value in payload.items():
            effect = _field_effect(value, effect_id, provenance=provenance)
            if effect is not None:
                effects.append(effect)
        if effects:
            side_conditions[side] = side_conditions[side] + tuple(effects)  # type: ignore[index]

    return FieldConditions(
        weather=_field_effect(raw.get("weather"), provenance=provenance),
        terrain=_field_effect(raw.get("terrain"), provenance=provenance),
        pseudo_weather=tuple(pseudo),
        side_conditions=side_conditions,
    )


def _hp_observation(entry: Mapping[str, Any], *, ours: bool) -> HpObservation | None:
    if entry.get("fainted"):
        return HpObservation(fainted=True)
    if entry.get("hp") is not None and entry.get("max_hp") is not None:
        return hp_observed_exact(int(entry["hp"]), int(entry["max_hp"]))
    if entry.get("hp_percent") is not None:
        return hp_observed_percent(
            int(entry["hp_percent"]), rounding=str(entry.get("hp_rounding") or "unverified")
        )
    if ours and entry.get("hp") is not None:
        # Our own HP without a maximum is still a percentage-free reading, but we
        # cannot invent the maximum; keep it unresolved rather than assuming.
        return HpObservation(current=int(entry["hp"]))
    return None


def _boost_map(entry: Mapping[str, Any]) -> Mapping[str, int] | None:
    boosts = entry.get("boosts")
    if boosts is None:
        return None
    return {str(key): int(value) for key, value in boosts.items()}


def _gender_fact(entry: Mapping[str, Any], entity_id: str):
    gender = entry.get("gender")
    if gender is None or gender == "":
        return unknown_fact(entity_id=entity_id, field_name="gender")
    if gender not in ("M", "F", "N"):
        raise SpecError(f"{entity_id}: gender must be M, F or N")
    return observed(gender, lifetime=FactLifetime.ROSTER, entity_id=entity_id, field_name="gender")


def _pokemon_state_for_us(
    entity_id: str,
    member: TeamMember | None,
    entry: Mapping[str, Any],
    *,
    slot: SlotId | None,
    roster_index: int | None,
    dex: ChampionsDex,
) -> PokemonState:
    species = str(entry.get("species") or (member.species if member else ""))
    if not species:
        raise SpecError(f"{entity_id}: our Pokémon needs a species")
    current_species = str(entry.get("current_species") or "")
    mega = bool(entry.get("mega"))
    if mega and not current_species and member is not None:
        resolved = dex.mega_species_for(species, member.item)
        current_species = resolved or ""

    displayed = entry.get("displayed_stats")
    stats_fact = unknown_fact(entity_id=entity_id, field_name="final_stats")
    if displayed:
        stats_fact = manual(
            {stat: int(displayed[stat]) for stat in STAT_IDS if stat in displayed},
            lifetime=FactLifetime.ROSTER,
            entity_id=entity_id,
            field_name="final_stats",
            notes=("typed_from_summary_screen",),
        )
    elif member is not None and member.spread.system is StatSystem.CHAMPIONS_POINTS:
        stats_fact = from_own_team(
            final_stats(
                dex.base_stats(current_species or species),
                member.spread,
                max_hp_override=dex.require_species(current_species or species).get("max_hp_override"),
            ),
            entity_id=entity_id,
            field_name="final_stats",
            notes=("derived_from_imported_spread",),
        )

    hp = _hp_observation(entry, ours=True)
    if hp is None and stats_fact.known and stats_fact.value:
        max_hp = int(stats_fact.value.get("hp") or 0)
        if max_hp:
            hp = hp_observed_exact(max_hp, max_hp)

    paste_moves = tuple(str(move) for move in (member.moves if member else ()) if str(move).strip())
    observed_moves = tuple(str(move) for move in (entry.get("moves") or ()) if str(move).strip())
    moves = paste_moves or observed_moves
    item_absent = bool(entry.get("item_absent"))
    paste_item = str(member.item) if member and member.item else ""
    observed_item = str(entry.get("item") or "").strip()
    paste_ability = str(member.ability) if member and member.ability else ""
    observed_ability = str(entry.get("ability") or "").strip()
    notes = ("item_absent",) if item_absent else ()
    if item_absent:
        item_fact = observed("", entity_id=entity_id, field_name="item")
    elif observed_item:
        item_fact = from_own_team(observed_item, entity_id=entity_id, field_name="item")
    elif paste_item:
        item_fact = from_own_team(paste_item, entity_id=entity_id, field_name="item")
    else:
        item_fact = unknown_fact(entity_id=entity_id, field_name="item")
    if observed_ability:
        ability_fact = from_own_team(observed_ability, entity_id=entity_id, field_name="ability")
    elif paste_ability:
        ability_fact = from_own_team(paste_ability, entity_id=entity_id, field_name="ability")
    else:
        ability_fact = unknown_fact(entity_id=entity_id, field_name="ability")
    return PokemonState(
        entity_id=entity_id,
        side="us",
        roster_index=roster_index,
        slot=slot,
        species=from_own_team(current_species or species, entity_id=entity_id, field_name="species"),
        base_species=from_own_team(species, entity_id=entity_id, field_name="base_species"),
        types=(
            observed(tuple(to_id(item) for item in entry["types"] if item), entity_id=entity_id, field_name="types")
            if isinstance(entry.get("types"), (list, tuple)) and entry.get("types")
            else from_own_team(dex.types_of(current_species or species), entity_id=entity_id, field_name="types")
        ),
        level=int(entry.get("level") or (member.level if member else 50)),
        item=item_fact,
        original_item=from_own_team(paste_item, entity_id=entity_id, field_name="original_item"),
        ability=ability_fact,
        gender=_gender_fact(entry, entity_id),
        status=observed(str(entry.get("status") or ""), entity_id=entity_id, field_name="status"),
        hp=observed(hp, entity_id=entity_id, field_name="hp") if hp else unknown_fact(entity_id=entity_id, field_name="hp"),
        boosts=observed(_boost_map(entry) or {}, entity_id=entity_id, field_name="boosts"),
        volatiles=observed(tuple(str(item) for item in (entry.get("volatiles") or ())), entity_id=entity_id, field_name="volatiles"),
        fainted=observed(bool(entry.get("fainted")), entity_id=entity_id, field_name="fainted"),
        revealed_moves=tuple(
            RevealedMove(move_id=to_id(move), provenance=Provenance.OWN_TEAM_PROFILE, slot_index=index)
            for index, move in enumerate(moves)
        ),
        final_stats=stats_fact,
        spread=member.spread if member else None,
        mega_evolved=observed(mega, entity_id=entity_id, field_name="mega_evolved"),
        mega_capable=from_own_team(
            bool(dex.mega_stones_for(species)) and bool(member and dex.mega_species_for(species, member.item)),
            entity_id=entity_id,
            field_name="mega_capable",
        ),
        tera_type=from_own_team(member.tera_type if member else "", entity_id=entity_id, field_name="tera_type"),
        display_name=str(entry.get("label") or (member.nickname if member else "") or species),
        notes=notes,
    )


def _pokemon_state_for_them(
    entity_id: str,
    entry: Mapping[str, Any],
    *,
    slot: SlotId | None,
    roster_index: int | None,
    dex: ChampionsDex,
) -> PokemonState:
    species = str(entry.get("species") or "")
    if not species:
        raise SpecError(f"{entity_id}: opposing Pokémon needs a species")
    current_species = str(entry.get("current_species") or "")
    mega = bool(entry.get("mega"))
    if mega and not current_species and entry.get("item"):
        current_species = dex.mega_species_for(species, entry["item"]) or ""

    hp = _hp_observation(entry, ours=False)
    revealed = tuple(
        RevealedMove(
            move_id=to_id(move),
            provenance=Provenance.OBSERVED,
            first_seen_turn=entry.get("first_seen_turn"),
        )
        for move in (entry.get("revealed_moves") or ())
    )
    sheet_moves = tuple(
        RevealedMove(move_id=to_id(move), provenance=Provenance.OBSERVED, notes=("open_team_sheet",))
        for move in (entry.get("team_sheet_moves") or ())
        if to_id(move) not in {item.move_id for item in revealed}
    )

    def optional(field_name: str) -> Any:
        if field_name not in entry or entry[field_name] is None:
            return unknown_fact(entity_id=entity_id, field_name=field_name)
        return observed(str(entry[field_name]), entity_id=entity_id, field_name=field_name)

    item_absent = bool(entry.get("item_absent"))
    notes = ("item_absent",) if item_absent else ()
    if item_absent:
        item_fact = observed("", entity_id=entity_id, field_name="item")
    else:
        item_fact = optional("item")
    revealed_items = tuple(str(item) for item in (entry.get("revealed_items") or ()) if item)
    if "original_item" in entry and entry.get("original_item"):
        original_item = optional("original_item")
    elif revealed_items:
        original_item = observed(revealed_items[0], entity_id=entity_id, field_name="original_item")
    elif item_absent:
        original_item = unknown_fact(entity_id=entity_id, field_name="original_item")
    else:
        original_item = optional("item")

    displayed = entry.get("displayed_stats")
    stats_fact = unknown_fact(entity_id=entity_id, field_name="final_stats")
    if displayed:
        stats_fact = manual(
            {stat: int(displayed[stat]) for stat in STAT_IDS if stat in displayed},
            lifetime=FactLifetime.ROSTER,
            entity_id=entity_id,
            field_name="final_stats",
            notes=("typed_from_summary_screen",),
        )

    species_candidates = tuple(
        dict.fromkeys(
            to_id(item)
            for item in (entry.get("species_candidates") or ())
            if item and dex.species(item) is not None
        )
    )
    if current_species:
        species_candidates = ()

    raw_types = entry.get("types")
    if raw_types:
        type_ids = tuple(to_id(item) for item in raw_types if item)
        types_fact = (
            observed(type_ids, entity_id=entity_id, field_name="types")
            if type_ids
            else unknown_fact(entity_id=entity_id, field_name="types")
        )
    elif len({dex.types_of(item) for item in species_candidates}) > 1:
        types_fact = unknown_fact(entity_id=entity_id, field_name="types")
    else:
        types_fact = observed(dex.types_of(current_species or species), entity_id=entity_id, field_name="types")

    return PokemonState(
        entity_id=entity_id,
        side="them",
        roster_index=roster_index,
        slot=slot,
        species=observed(current_species or species, entity_id=entity_id, field_name="species"),
        base_species=observed(species, entity_id=entity_id, field_name="base_species"),
        types=types_fact,
        level=int(entry.get("level") or 50),
        item=item_fact,
        original_item=original_item,
        ability=optional("ability"),
        gender=_gender_fact(entry, entity_id),
        status=observed(str(entry.get("status") or ""), entity_id=entity_id, field_name="status"),
        hp=observed(hp, entity_id=entity_id, field_name="hp") if hp else unknown_fact(entity_id=entity_id, field_name="hp"),
        boosts=observed(_boost_map(entry) or {}, entity_id=entity_id, field_name="boosts"),
        volatiles=observed(tuple(str(item) for item in (entry.get("volatiles") or ())), entity_id=entity_id, field_name="volatiles"),
        fainted=observed(bool(entry.get("fainted")), entity_id=entity_id, field_name="fainted"),
        revealed_moves=revealed + sheet_moves,
        final_stats=stats_fact,
        mega_evolved=observed(mega, entity_id=entity_id, field_name="mega_evolved"),
        mega_capable=unknown_fact(entity_id=entity_id, field_name="mega_capable"),
        display_name=str(entry.get("label") or species),
        species_candidates=species_candidates,
        native_identity_candidate=(
            dict(entry["native_identity_candidate"])
            if isinstance(entry.get("native_identity_candidate"), Mapping)
            else None
        ),
        notes=notes,
    )


@dataclass(frozen=True)
class SpecSnapshot:
    """A snapshot plus the own-team sets needed to calculate with it."""

    snapshot: BattleSnapshot
    own_sets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    members: tuple[TeamMember, ...] = ()
    issues: tuple[str, ...] = ()


def _own_member_lookup(members: Sequence[TeamMember]) -> dict[str, TeamMember]:
    lookup: dict[str, TeamMember] = {}
    for member in members:
        sid = to_id(member.species)
        lookup[sid] = member
        key = roster_species_key(sid)
        if key:
            lookup.setdefault(key, member)
    return lookup


def _own_member_for(species: str, lookup: Mapping[str, TeamMember]) -> TeamMember | None:
    sid = to_id(species)
    if sid in lookup:
        return lookup[sid]
    key = roster_species_key(sid)
    return lookup.get(key) if key else None


def _store_own_set(own_sets: dict[str, Mapping[str, Any]], entity_id: str, member: TeamMember) -> None:
    payload = member.as_own_set()
    own_sets[entity_id] = payload
    sid = to_id(member.species)
    if sid:
        own_sets.setdefault(sid, payload)
    key = roster_species_key(sid)
    if key:
        own_sets.setdefault(key, payload)


def snapshot_from_spec(spec: Mapping[str, Any], dex: ChampionsDex) -> SpecSnapshot:
    """Build a :class:`BattleSnapshot` from a spec document."""
    members, issues = _members_from_spec(spec)
    lookup = _own_member_lookup(members)

    mons: dict[str, PokemonState] = {}
    actives: dict[tuple[Side, SlotId], str] = {}
    own_sets: dict[str, Mapping[str, Any]] = {}

    us_entries = spec.get("us") or {}
    them_entries = spec.get("them") or {}

    # Our roster keeps its paste order so entity ids stay stable across turns
    # and mega/gender formes still resolve to the same us:N id.
    for slot in SLOTS:
        entry = us_entries.get(slot)
        if not entry:
            continue
        species = str(entry.get("species") or "")
        member = _own_member_for(species, lookup)
        roster_index = members.index(member) if member is not None else None
        entity_id = f"us:{roster_index}" if roster_index is not None else f"us:slot{slot}"
        mons[entity_id] = _pokemon_state_for_us(
            entity_id, member, entry, slot=slot, roster_index=roster_index, dex=dex
        )
        actives[("us", slot)] = entity_id
        if member is not None:
            _store_own_set(own_sets, entity_id, member)

    for index, entry in enumerate(spec.get("us_unslotted") or ()):
        if not isinstance(entry, Mapping):
            continue
        species = str(entry.get("species") or "")
        if not species:
            continue
        member = _own_member_for(species, lookup)
        entity_id = f"us:unslotted:{index}"
        roster_index = members.index(member) if member is not None else None
        try:
            mons[entity_id] = _pokemon_state_for_us(
                entity_id, member, entry, slot=None, roster_index=roster_index, dex=dex
            )
        except (SpecError, KeyError):
            continue
        if member is not None:
            _store_own_set(own_sets, entity_id, member)

    for index, member in enumerate(members):
        entity_id = f"us:{index}"
        if entity_id in mons:
            continue
        bench_entry = (spec.get("us_bench") or {}).get(member.species) or {}
        mons[entity_id] = _pokemon_state_for_us(
            entity_id, member, bench_entry, slot=None, roster_index=index, dex=dex
        )
        _store_own_set(own_sets, entity_id, member)

    preview = tuple(str(name) for name in (spec.get("them_preview") or ()))
    preview_ids = {to_id(name): f"them:{index}" for index, name in enumerate(preview)}
    next_index = len(preview)
    for slot in SLOTS:
        entry = them_entries.get(slot)
        if not entry:
            continue
        species = to_id(entry.get("species") or "")
        entity_id = preview_ids.get(species)
        if entity_id is None:
            entity_id = f"them:{next_index}"
            preview_ids[species] = entity_id
            next_index += 1
        roster_index = int(entity_id.split(":")[1]) if entity_id.split(":")[1].isdigit() else None
        mons[entity_id] = _pokemon_state_for_them(
            entity_id, entry, slot=slot, roster_index=roster_index, dex=dex
        )
        actives[("them", slot)] = entity_id

    for index, entry in enumerate(spec.get("them_unslotted") or ()):
        if not isinstance(entry, Mapping):
            continue
        species = to_id(entry.get("species") or "")
        if not species:
            continue
        entity_id = f"them:unslotted:{index}"
        try:
            mons[entity_id] = _pokemon_state_for_them(
                entity_id, entry, slot=None, roster_index=None, dex=dex
            )
        except (SpecError, KeyError):
            continue

    for entry in spec.get("them_bench") or ():
        species = to_id(entry.get("species") or "")
        entity_id = preview_ids.get(species)
        if entity_id is None:
            entity_id = f"them:{next_index}"
            preview_ids[species] = entity_id
            next_index += 1
        if entity_id in mons:
            continue
        mons[entity_id] = _pokemon_state_for_them(entity_id, entry, slot=None, roster_index=None, dex=dex)

    turn = spec.get("turn")
    snapshot = BattleSnapshot(
        battle_id=str(spec.get("battle_id") or "spec"),
        session_id=str(spec.get("session_id") or ""),
        sequence=int(spec.get("sequence") or 0),
        lifecycle_epoch=int(spec.get("lifecycle_epoch") or 0),
        turn=observed(int(turn), lifetime=FactLifetime.TURN, field_name="turn")
        if isinstance(turn, int)
        else unknown_fact(field_name="turn"),
        phase=Phase(str(spec.get("phase") or "unknown")),
        capture_time_ns=spec.get("capture_time_ns"),
        source_time_ns=spec.get("source_time_ns"),
        format_id=str(spec.get("format_id") or dex.format_id),
        ruleset_hash=dex.provenance.content_sha256[:16],
        mons=mons,
        actives=actives,
        preview_roster={
            "us": tuple(member.species for member in members),
            "them": preview,
        },
        brought={
            "us": tuple(str(name) for name in (spec.get("us_brought") or ())),
            "them": tuple(str(name) for name in (spec.get("them_brought") or ())),
        },
        field_conditions=_field_conditions(spec),
        coverage=Coverage(
            fields_present=tuple(spec.get("fields_present") or ()),
            fields_missing=tuple(spec.get("fields_missing") or ()),
            blockers=tuple(spec.get("blockers") or ()),
            integrity_ok=bool(spec.get("integrity_ok", True)),
        ),
        source=str(spec.get("source") or "spec"),
        notes=tuple(spec.get("notes") or ()),
        observed_speed_order=_speed_order_facts(spec.get("observed_speed_order")),
        match_stage=str(spec.get("match_stage") or "waiting"),
        replacement_slots=tuple(slot for slot in (spec.get("replacement_slots") or ())
                                if slot in SLOTS),
        fainted_species=_fainted_species(spec.get("fainted_species")),
        mega_used_sides=tuple(side for side in (spec.get("mega_used_sides") or ())
                              if side in ("us", "them")),
    )
    return SpecSnapshot(snapshot=snapshot, own_sets=own_sets, members=members, issues=issues)


def load_spec(path: Path | str) -> Mapping[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise SpecError(f"{path}: spec must be a JSON object")
    return payload


def load_spec_sequence(path: Path | str) -> tuple[Mapping[str, Any], ...]:
    """Load a replay: either a JSON list, a JSON-lines file, or one spec."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if not text:
        return ()
    if text.startswith("["):
        payload = json.loads(text)
        return tuple(payload)
    if text.startswith("{") and "\n{" not in text:
        return (json.loads(text),)
    return tuple(json.loads(line) for line in text.splitlines() if line.strip())


def snapshots_from_specs(
    specs: Iterable[Mapping[str, Any]], dex: ChampionsDex
) -> tuple[SpecSnapshot, ...]:
    return tuple(snapshot_from_spec(spec, dex) for spec in specs)
