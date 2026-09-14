"""Shared roster identity rules used before de-duplication and state updates."""

from collections.abc import Iterable
from typing import Any

from src.core.data.roster_profile import roster_species_key


def canonicalize_event_side(
    event: dict[str, Any],
    *,
    ally_species: Iterable[str],
    opponent_species: Iterable[str],
) -> dict[str, Any]:
    """Correct a side flag only when the named species identify a unique side.

    Mirrored species and events naming both sides retain their original flag.
    This is the tracker's roster correction, also applied before event keys are
    generated so OCR variants cannot bypass de-duplication after correction.
    """
    if event.get("type") not in {
        "move", "move_failure", "faint", "status", "volatile", "ability_item",
        "item_lost", "mega_evolve", "sent_out", "switch_out", "protect",
        "stat_boost", "transform",
    }:
        return event
    values = [str(event[key]) for key in ("target", "user", "holder", "source") if event.get(key)]
    species = event.get("species") or []
    if isinstance(species, str):
        species = [species]
    values.extend(str(value) for value in species if value)
    keys = {roster_species_key(value) for value in values}
    allies = {roster_species_key(value) for value in ally_species if value}
    opponents = {roster_species_key(value) for value in opponent_species if value}
    ally_hit = bool(keys & allies)
    opponent_hit = bool(keys & opponents)
    if ally_hit and not opponent_hit:
        event["is_opponent"] = False
    elif opponent_hit and not ally_hit:
        event["is_opponent"] = True
    return event
