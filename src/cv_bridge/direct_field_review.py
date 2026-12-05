"""Accumulate-only native weather / field-effect joins for the private clone."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from config.helper_paths import review_table, standalone
_TABLE_PATH = review_table("champions_field_effect_review_v1.json")
_SIDE_ATTRS = {
    ("tailwind", "player"): "tailwind_p1",
    ("tailwind", "opponent"): "tailwind_p2",
    ("lightscreen", "player"): "light_screen_p1",
    ("lightscreen", "opponent"): "light_screen_p2",
    ("reflect", "player"): "reflect_p1",
    ("reflect", "opponent"): "reflect_p2",
}


@lru_cache(maxsize=1)
def reviewed_field_table() -> dict:
    if not _TABLE_PATH.is_file():
        if standalone():
            raise ValueError("Required reviewed field data is missing; reinstall the complete helper bundle")
        return {"promotion": False, "weather": [], "effects": []}
    return json.loads(_TABLE_PATH.read_text(encoding="utf-8"))


def remaining_turns_candidate(life: Any, elapsed: Any) -> int | None:
    if type(life) is not int or type(elapsed) is not int or life < 0 or elapsed < 0:
        return None
    if life == 0:
        return None
    value = life - elapsed
    return value if value > 0 else 1


def weather_name_candidate(weather_id: Any) -> str | None:
    if type(weather_id) is not int:
        return None
    table = reviewed_field_table()
    if table.get("promotion") is True:
        return None
    if weather_id == 0:
        return ""
    for row in table.get("weather") or []:
        if row.get("weather_id") == weather_id and isinstance(row.get("name"), str):
            return row["name"]
    return None


def effect_review(md_id: Any) -> dict | None:
    if type(md_id) is not int:
        return None
    table = reviewed_field_table()
    if table.get("promotion") is True:
        return None
    for row in table.get("effects") or []:
        if row.get("md_id") == md_id and isinstance(row.get("name"), str):
            return row
    return None


_UNKNOWN_WEATHER = "unknown_weather_id"
_UNKNOWN_WORLD = "unknown_world_field_effects"
_UNKNOWN_SIDE = "unknown_side_field_effects"
_UNKNOWN_VOLATILE = "unknown_player_volatile_effects"
_UNKNOWN_POKE_FIELD = "unknown_player_pokemon_field_effects"


def _unknown_effect_ids(rows: Any) -> list[int]:
    ids: list[int] = []
    if not isinstance(rows, list):
        return ids
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        md_id = row.get("effect_md_id_candidate")
        if type(md_id) is int and effect_review(md_id) is None:
            ids.append(md_id)
    return ids


def unknown_native_state(world: Mapping[str, Any] | None) -> dict[str, Any]:
    """Inventory unreviewed native IDs so they can block affected decisions."""

    empty: dict[str, Any] = {
        "weather_ids": [],
        "world_effect_md_ids": [],
        "side_effect_md_ids": [],
        "player_volatile_md_ids": [],
        "player_pokemon_field_effect_md_ids": [],
        "blockers": [],
    }
    if not isinstance(world, Mapping) or world.get("truncated"):
        return empty

    weather_ids: list[int] = []
    weather_id = world.get("weather_id_candidate")
    if type(weather_id) is int and weather_name_candidate(weather_id) is None:
        weather_ids.append(weather_id)

    world_ids = _unknown_effect_ids(world.get("world_effects"))
    side_ids: list[int] = []
    for side in world.get("sides") or ():
        if isinstance(side, Mapping):
            side_ids.extend(_unknown_effect_ids(side.get("effects")))

    volatile_ids: list[int] = []
    poke_field_ids: list[int] = []
    for team in world.get("teams") or ():
        if not isinstance(team, Mapping) or team.get("local_player_candidate") is not True:
            continue
        pokemon = list(team.get("pokemon") or ()) + list(team.get("entry_pokemon") or ())
        for poke in pokemon:
            if not isinstance(poke, Mapping) or poke.get("expanded") is not True:
                continue
            volatile_ids.extend(_unknown_effect_ids(poke.get("volatile_effects")))
            poke_field_ids.extend(_unknown_effect_ids(poke.get("pokemon_field_effects")))

    weather_ids = sorted(set(weather_ids))
    world_ids = sorted(set(world_ids))
    side_ids = sorted(set(side_ids))
    volatile_ids = sorted(set(volatile_ids))
    poke_field_ids = sorted(set(poke_field_ids))
    blockers: list[str] = []
    if weather_ids:
        blockers.append(_UNKNOWN_WEATHER)
    if world_ids:
        blockers.append(_UNKNOWN_WORLD)
    if side_ids:
        blockers.append(_UNKNOWN_SIDE)
    if volatile_ids:
        blockers.append(_UNKNOWN_VOLATILE)
    if poke_field_ids:
        blockers.append(_UNKNOWN_POKE_FIELD)
    return {
        "weather_ids": weather_ids,
        "world_effect_md_ids": world_ids,
        "side_effect_md_ids": side_ids,
        "player_volatile_md_ids": volatile_ids,
        "player_pokemon_field_effect_md_ids": poke_field_ids,
        "blockers": blockers,
    }


def apply_native_field_to_tracker(tracker: Any, world: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Copy reviewed native field names onto a private tracker clone."""
    if not isinstance(world, Mapping) or world.get("state_authority"):
        return ()
    field = getattr(getattr(tracker, "state", None), "field", None)
    if field is None:
        return ()
    applied: list[str] = []
    weather = weather_name_candidate(world.get("weather_id_candidate"))
    if weather is not None and field.weather != weather:
        field.weather = weather
        applied.append("field.weather")
    terrains = []
    for row in world.get("world_effects") or ():
        if not isinstance(row, Mapping):
            continue
        review = effect_review(row.get("effect_md_id_candidate"))
        if review and review.get("kind") == "terrain":
            terrains.append(review["name"])
    if len(set(terrains)) == 1:
        terrain = terrains[0]
        if getattr(field, "terrain", "") != terrain:
            field.terrain = terrain
            applied.append("field.terrain")
    elif isinstance(world.get("world_effects"), list) and not terrains:
        if getattr(field, "terrain", ""):
            field.terrain = ""
            applied.append("field.terrain")
    local = world.get("local_player_team_index_candidate")
    if type(local) is int and world.get("partial") is not True:
        for side in world.get("sides") or ():
            if not isinstance(side, Mapping):
                continue
            index = side.get("side_index_candidate")
            if type(index) is not int:
                continue
            owner = "player" if index == local else "opponent"
            found: dict[str, int] = {}
            for row in side.get("effects") or ():
                if not isinstance(row, Mapping):
                    continue
                review = effect_review(row.get("effect_md_id_candidate"))
                if not review or review.get("kind") != "side":
                    continue
                remaining = remaining_turns_candidate(
                    row.get("life_span_turn_candidate"),
                    row.get("elapsed_turn_candidate"),
                )
                if remaining is None:
                    continue
                found[review["name"]] = remaining
            for name, who in list(_SIDE_ATTRS):
                if who != owner:
                    continue
                attr = _SIDE_ATTRS[(name, who)]
                remaining = found.get(name, 0)
                if getattr(field, attr, 0) != remaining:
                    setattr(field, attr, remaining)
                    applied.append(f"field.{attr}")
    return tuple(applied)
