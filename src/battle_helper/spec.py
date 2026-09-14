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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping

from poke_env.teambuilder import Teambuilder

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
    from_own_team,
    known_fact,
    manual,
    observed,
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


def parse_team_paste(
    text: str,
    *,
    stat_system: str = "auto",
) -> tuple[tuple[TeamMember, ...], tuple[str, ...]]:
    """Parse a Showdown export into members whose stat system is explicit.

    ``stat_system="auto"`` keeps Champions stat points when the numbers fit and
    flags the record otherwise; it never rescales a spread to make it fit.
    """
    try:
        parsed = Teambuilder.parse_showdown_team(text)
    except Exception as exc:  # poke-env raises bare exceptions here
        raise SpecError(f"Invalid Showdown export: {exc}") from exc

    issues: list[str] = []
    members: list[TeamMember] = []
    blocks = [block.strip() for block in text.strip().split("\n\n") if block.strip()]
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

    moves = tuple(str(move) for move in (entry.get("moves") or (member.moves if member else ())))
    return PokemonState(
        entity_id=entity_id,
        side="us",
        roster_index=roster_index,
        slot=slot,
        species=from_own_team(current_species or species, entity_id=entity_id, field_name="species"),
        base_species=from_own_team(species, entity_id=entity_id, field_name="base_species"),
        types=from_own_team(dex.types_of(current_species or species), entity_id=entity_id, field_name="types"),
        level=int(entry.get("level") or (member.level if member else 50)),
        item=from_own_team(
            str(entry["item"]) if "item" in entry else (member.item if member else ""),
            entity_id=entity_id,
            field_name="item",
        ),
        original_item=from_own_team(member.item if member else "", entity_id=entity_id, field_name="original_item"),
        ability=from_own_team(
            str(entry["ability"]) if "ability" in entry else (member.ability if member else ""),
            entity_id=entity_id,
            field_name="ability",
        ),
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

    return PokemonState(
        entity_id=entity_id,
        side="them",
        roster_index=roster_index,
        slot=slot,
        species=observed(current_species or species, entity_id=entity_id, field_name="species"),
        base_species=observed(species, entity_id=entity_id, field_name="base_species"),
        types=observed(dex.types_of(current_species or species), entity_id=entity_id, field_name="types"),
        level=int(entry.get("level") or 50),
        item=optional("item"),
        original_item=optional("original_item") if "original_item" in entry else optional("item"),
        ability=optional("ability"),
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
    )


@dataclass(frozen=True)
class SpecSnapshot:
    """A snapshot plus the own-team sets needed to calculate with it."""

    snapshot: BattleSnapshot
    own_sets: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    members: tuple[TeamMember, ...] = ()
    issues: tuple[str, ...] = ()


def snapshot_from_spec(spec: Mapping[str, Any], dex: ChampionsDex) -> SpecSnapshot:
    """Build a :class:`BattleSnapshot` from a spec document."""
    members, issues = _members_from_spec(spec)
    by_species = {to_id(member.species): member for member in members}

    mons: dict[str, PokemonState] = {}
    actives: dict[tuple[Side, SlotId], str] = {}
    own_sets: dict[str, Mapping[str, Any]] = {}

    us_entries = spec.get("us") or {}
    them_entries = spec.get("them") or {}

    # Our roster keeps its paste order so entity ids stay stable across turns.
    member_entity = {to_id(member.species): f"us:{index}" for index, member in enumerate(members)}
    for slot in SLOTS:
        entry = us_entries.get(slot)
        if not entry:
            continue
        species = to_id(entry.get("species") or "")
        member = by_species.get(species)
        entity_id = member_entity.get(species) or f"us:slot{slot}"
        roster_index = members.index(member) if member is not None else None
        mons[entity_id] = _pokemon_state_for_us(
            entity_id, member, entry, slot=slot, roster_index=roster_index, dex=dex
        )
        actives[("us", slot)] = entity_id
        if member is not None:
            own_sets[entity_id] = member.as_own_set()

    for index, member in enumerate(members):
        entity_id = f"us:{index}"
        if entity_id in mons:
            continue
        bench_entry = (spec.get("us_bench") or {}).get(member.species) or {}
        mons[entity_id] = _pokemon_state_for_us(
            entity_id, member, bench_entry, slot=None, roster_index=index, dex=dex
        )
        own_sets[entity_id] = member.as_own_set()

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
