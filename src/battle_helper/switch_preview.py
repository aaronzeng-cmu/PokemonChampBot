"""Reversible bench placement for passive replacement calculations."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Mapping, Sequence

from config.regulation import REGULATION
from src.core.data.roster_profile import roster_species_key
from .contracts import BattleSnapshot, Phase, PokemonState, Fact, Provenance
from .stats import HpObservation


@dataclass(frozen=True)
class SwitchOption:
    entity_id: str
    label: str
    brought_known: bool = False


def is_fainted(mon: PokemonState, snapshot: BattleSnapshot) -> bool:
    hp = mon.hp.value if mon.hp.known else None
    known_faints = {roster_species_key(name) for name in snapshot.fainted_species.get(mon.side, ())}
    return bool(
        mon.fainted.known and mon.fainted.value
        or isinstance(hp, HpObservation) and (hp.fainted or hp.current == 0 or hp.percent == 0)
        or roster_species_key(str(mon.species.value or "")) in known_faints
    )


def available_switch_options(snapshot: BattleSnapshot | None) -> dict[str, tuple[SwitchOption, ...]]:
    if snapshot is None or snapshot.match_stage != "battle" or snapshot.phase != Phase.FORCE_SWITCH:
        return {}
    if snapshot.source == "direct_reader" and not snapshot.replacement_slots:
        # A stale tracker phase cannot reopen a closed native switch menu.
        return {}
    slots = ("A",) if snapshot.format_id == REGULATION.singles_format else ("A", "B")
    vacancies = ([slot for slot in slots if slot in snapshot.replacement_slots]
                 if snapshot.replacement_slots else
                 [slot for slot in slots if snapshot.active("us", slot) is None
                  or is_fainted(snapshot.active("us", slot), snapshot)])
    if not vacancies:
        vacancies = list(slots)
    active_ids = set(snapshot.actives.values())
    brought = {roster_species_key(name) for name in snapshot.brought.get("us", ())}
    options = tuple(
        SwitchOption(mon.entity_id, mon.label(), bool(brought))
        for mon in snapshot.bench_for("us")
        if mon.entity_id not in active_ids and mon.roster_index is not None
        and not mon.entity_id.startswith("us:unslotted:")
        and mon.final_stats.known and mon.species.known and not is_fainted(mon, snapshot)
        and (not brought or roster_species_key(str(mon.species.value)) in brought)
    )
    return {slot: options for slot in vacancies} if options else {}


def selected_switch_choices(
    options: Mapping[str, Sequence[SwitchOption]], requested: Mapping[str, str],
) -> dict[str, str]:
    selected = {}
    used = set()
    for slot, entries in options.items():
        entity = requested.get(slot)
        if entity and entity not in used and any(option.entity_id == entity for option in entries):
            selected[slot] = entity
            used.add(entity)
    return selected


def apply_switch_choices(snapshot: BattleSnapshot, selected: Mapping[str, str]) -> BattleSnapshot:
    # Validate against the observed board every time, including after send-out.
    selected = selected_switch_choices(available_switch_options(snapshot), selected)
    if not selected:
        return snapshot
    mons = dict(snapshot.mons)
    actives = dict(snapshot.actives)
    for slot, entity in selected.items():
        previous = actives.get(("us", slot))
        if previous in mons:
            mons[previous] = replace(mons[previous], slot=None)
        mon = mons[entity]
        mons[entity] = replace(mon, slot=slot, notes=(*mon.notes, "bench_preview"),
            boosts=Fact(value={}, known=True, provenance=Provenance.SCENARIO,
                        entity_id=entity, field_name="boosts"),
            volatiles=Fact(value=(), known=True, provenance=Provenance.SCENARIO,
                          entity_id=entity, field_name="volatiles"))
        actives[("us", slot)] = entity
    # Previous move-order evidence belongs to the observed occupants.
    return replace(snapshot, mons=mons, actives=actives, observed_speed_order=(),
                   notes=(*snapshot.notes, "bench_preview:current_field_no_entry_effects"))
