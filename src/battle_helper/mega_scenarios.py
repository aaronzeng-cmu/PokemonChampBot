"""Explicit, reversible Mega scenarios for passive helper calculations."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

from .contracts import BattleSnapshot, CandidateBundle, Fact, PokemonState, Provenance, SetCandidate
from .dex import ChampionsDex, to_id
from .engine.context import own_profile_for


@dataclass(frozen=True)
class MegaChoice:
    choice_id: str
    label: str
    species: str
    stone: str = ""


@dataclass(frozen=True)
class MegaSpeedVariant:
    entity_id: str
    choice_id: str
    label: str
    species: str
    effective_speed: int


def available_mega_choices(
    snapshot: BattleSnapshot,
    dex: ChampionsDex,
    own_sets: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, tuple[MegaChoice, ...]]:
    """Offer only forms still possible for each active Pokémon this battle."""

    used = {
        side: side in snapshot.mega_used_sides or any(
            (mon.mega_evolved.known and mon.mega_evolved.value) or _is_mega_form(mon, dex)
            for mon in snapshot.mons.values() if mon.side == side
        )
        for side in ("us", "them")
    }
    choices: dict[str, tuple[MegaChoice, ...]] = {}
    for side in ("us", "them"):
        if used[side]:
            continue
        for mon in snapshot.actives_for(side):
            if _is_mega_form(mon, dex) or "item_absent" in mon.notes:
                continue
            species = mon.species.value or mon.base_species.value or ""
            if not species:
                continue
            item = _held_item(mon, own_sets if side == "us" else None)
            if side == "us" and not item:
                continue
            stones = (item,) if item else dex.mega_stones_for(species)
            forms: list[MegaChoice] = []
            seen: set[str] = set()
            for stone in stones:
                form = dex.mega_species_for(species, stone)
                if not form or not dex.is_legal_here(dex.species(form)) or to_id(form) in seen:
                    continue
                seen.add(to_id(form))
                forms.append(MegaChoice(to_id(form), _form_label(form), form, stone))
            if forms:
                choices[mon.entity_id] = (
                    MegaChoice("base", "Current form", str(mon.species.value or species)),
                    *forms,
                )
    return choices


def selected_mega_choices(
    options: Mapping[str, Sequence[MegaChoice]], requested: Mapping[str, str] | None,
    snapshot: BattleSnapshot | None = None,
) -> dict[str, str]:
    requested = requested or {}
    selected = {
        entity_id: requested.get(entity_id, "base")
        if requested.get(entity_id, "base") in {option.choice_id for option in entries} else "base"
        for entity_id, entries in options.items()
    }
    if snapshot is not None:
        for side in ("us", "them"):
            mega_seen = False
            for mon in snapshot.actives_for(side):
                if selected.get(mon.entity_id, "base") == "base":
                    continue
                if mega_seen:
                    selected[mon.entity_id] = "base"
                mega_seen = True
    return selected


def apply_mega_choices(
    snapshot: BattleSnapshot,
    bundles: Sequence[CandidateBundle],
    options: Mapping[str, Sequence[MegaChoice]],
    selected: Mapping[str, str],
) -> tuple[BattleSnapshot, tuple[CandidateBundle, ...]]:
    """Overlay a hypothetical form without changing the observed snapshot."""

    mons = dict(snapshot.mons)
    replacements: dict[str, MegaChoice] = {}
    hypothetical = False
    for entity_id, entries in options.items():
        mon = mons.get(entity_id)
        if mon is None:
            continue
        choice = next((entry for entry in entries if entry.choice_id == selected.get(entity_id, "base")), entries[0])
        mega = choice.choice_id != "base"
        if mega:
            hypothetical = True
        # A known base-state observation must not be mistaken for an observed
        # Mega after this overlay. Opposing candidates are also held at base.
        mons[entity_id] = replace(mon, mega_evolved=Fact(
            value=mega, known=True, provenance=Provenance.SCENARIO,
            entity_id=entity_id, field_name="mega_evolved",
        ))
        if mon.side == "them":
            replacements[entity_id] = choice
    calculated = replace(
        snapshot, mons=mons,
        observed_speed_order=() if hypothetical else snapshot.observed_speed_order,
    )
    changed: list[CandidateBundle] = []
    for bundle in bundles:
        assignment = dict(bundle.assignment)
        for entity_id, choice in replacements.items():
            mon = mons[entity_id]
            candidate = assignment.get(entity_id) or SetCandidate(
                candidate_id=f"mega_scenario:{entity_id}",
                species=str(mon.base_species.value or mon.species.value or ""),
            )
            if choice.choice_id == "base":
                assignment[entity_id] = replace(candidate, mega_species=None)
            else:
                assignment[entity_id] = replace(
                    candidate, item=choice.stone, mega_species=choice.species,
                    notes=tuple(dict.fromkeys((*candidate.notes, f"mega_scenario:{choice.species}"))),
                )
        changed.append(replace(bundle, assignment=assignment))
    return calculated, tuple(changed)


def calculate_mega_speed_variants(
    service: Any,
    snapshot: BattleSnapshot,
    bundle: CandidateBundle | None,
    own_sets: Mapping[str, Mapping[str, Any]],
    options: Mapping[str, Sequence[MegaChoice]],
    selected: Mapping[str, str],
) -> tuple[MegaSpeedVariant, ...]:
    """Ask the pinned engine for each unselected form's effective Speed."""

    if bundle is None:
        return ()
    variants: list[MegaSpeedVariant] = []
    for entity_id, entries in options.items():
        for choice in entries:
            if choice.choice_id == selected.get(entity_id, "base"):
                continue
            scenario = {**selected, entity_id: choice.choice_id}
            variant_snapshot, (variant_bundle,) = apply_mega_choices(
                snapshot, (bundle,), options, scenario,
            )
            try:
                contexts, _failures = service.damage.open_contexts(
                    variant_snapshot, (variant_bundle,), own_sets=own_sets,
                )
            except (KeyError, TypeError, ValueError):
                continue
            try:
                samples, _trick_room, _problems = service.speed.samples(contexts)
                values = samples.get(entity_id, ())
                if values:
                    variants.append(MegaSpeedVariant(
                        entity_id, choice.choice_id, choice.label, choice.species,
                        values[0].effective_spe,
                    ))
            finally:
                service.damage.close_contexts(contexts)
    return tuple(variants)


def _is_mega_form(mon: PokemonState, dex: ChampionsDex) -> bool:
    entry = dex.species(mon.species.value or "")
    return bool(entry and entry.get("is_mega"))


def _held_item(mon: PokemonState, own_sets: Mapping[str, Mapping[str, Any]] | None) -> str:
    if mon.item.known:
        return str(mon.item.value or "")
    if mon.original_item.known:
        return str(mon.original_item.value or "")
    if own_sets is not None:
        return str(own_profile_for(mon, own_sets).get("item") or "")
    return ""


def _form_label(form: str) -> str:
    parts = form.split("-Mega")
    if len(parts) == 2:
        suffix = parts[1].lstrip("-")
        return f"Mega {parts[0]}{' ' + suffix if suffix else ''}"
    return form
