"""Aggregate already-reviewed negative legality. Never marks command_ready."""
from __future__ import annotations

from typing import Any, Mapping

from src.cv_bridge.direct_field_review import unknown_native_state


def _option_name(row: Mapping[str, Any]) -> Any:
    owner = row.get("owner")
    if isinstance(owner, Mapping) and owner.get("name"):
        return owner.get("name")
    identity = row.get("identity")
    if isinstance(identity, Mapping) and identity.get("name"):
        return identity.get("name")
    return row.get("name")


def _display_name(row: Mapping[str, Any]) -> str | None:
    ident = row.get("identity") if isinstance(row.get("identity"), Mapping) else {}
    name = ident.get("name")
    return name if isinstance(name, str) and name else None


def _fainted_names(ui: Mapping[str, Any]) -> set[str]:
    """Packet-local faint identities from UI Pokémon and joined world rows."""

    names: set[str] = set()
    objects: dict[str, str] = {}
    for pokemon in ui.get("native_pokemon") or []:
        if not isinstance(pokemon, Mapping):
            continue
        name = _display_name(pokemon)
        object_id = pokemon.get("object")
        if isinstance(object_id, str) and name:
            objects[object_id] = name
        current = pokemon.get("current") if isinstance(pokemon.get("current"), Mapping) else {}
        if name and (current.get("fainting") is True or current.get("hp") == 0):
            names.add(name)
    world = ui.get("native_world_candidate")
    if not isinstance(world, Mapping) or world.get("truncated"):
        return names
    for team in world.get("teams") or []:
        if not isinstance(team, Mapping) or team.get("local_player_candidate") is not True:
            continue
        pokemon = list(team.get("pokemon") or []) + list(team.get("entry_pokemon") or [])
        for poke in pokemon:
            if not isinstance(poke, Mapping) or poke.get("expanded") is not True:
                continue
            if poke.get("fainting") is not True and poke.get("hp") != 0:
                continue
            object_id = poke.get("object")
            name = objects.get(object_id) if isinstance(object_id, str) else None
            if name:
                names.add(name)
    return names


def _append_unique_negative(
    rows: list[dict[str, Any]],
    *,
    name: Any,
    reason: str,
) -> None:
    record = {"name": name, "reason": reason}
    if record not in rows:
        rows.append(record)


def _snapshot(
    *,
    blockers: list[str],
    move_negatives: list[dict[str, Any]] | None = None,
    switch_negatives: list[dict[str, Any]] | None = None,
    unknown_native: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    native = unknown_native if isinstance(unknown_native, Mapping) else unknown_native_state(None)
    return {
        "command_ready": False,
        "complete": False,
        "state_authority": False,
        "persistent": False,
        "reset_scope": "packet",
        "move_positives": [],
        "switch_positives": [],
        "move_negatives": list(move_negatives or []),
        "switch_negatives": list(switch_negatives or []),
        "unknown_native": {
            "weather_ids": list(native.get("weather_ids") or []),
            "world_effect_md_ids": list(native.get("world_effect_md_ids") or []),
            "side_effect_md_ids": list(native.get("side_effect_md_ids") or []),
            "player_volatile_md_ids": list(native.get("player_volatile_md_ids") or []),
            "player_pokemon_field_effect_md_ids": list(
                native.get("player_pokemon_field_effect_md_ids") or []
            ),
        },
        "blockers": blockers,
        "note": (
            "Negatives are reviewed facts. Missing positives keep the mask "
            "incomplete. Unknown native IDs block affected decisions. "
            "Choice lock, PP, status, faint, and switch-error rows do not persist "
            "across packets."
        ),
    }


def legality_snapshot(
    ui: Mapping[str, Any] | None,
    *,
    restriction: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed A.4 sketch from existing observation fields."""

    blockers = [
        "complete_game_legality_unavailable",
        "input_acknowledgement_unavailable",
        "phase_visibility_unverified",
    ]
    move_negatives: list[dict[str, Any]] = []
    switch_negatives: list[dict[str, Any]] = []
    if not isinstance(ui, Mapping) or ui.get("truncated"):
        return _snapshot(blockers=[*blockers, "ui_unavailable_or_truncated"])

    if restriction is None:
        restriction = ui.get("action_restriction")
    if isinstance(restriction, Mapping) and restriction.get("reason") == "choice_lock":
        for row in restriction.get("move_legality") or []:
            if isinstance(row, Mapping) and row.get("legal") is False:
                move_negatives.append({
                    "name": row.get("name"),
                    "reason": row.get("reason") or "choice_lock",
                })

    for move in ui.get("moves") or []:
        if not isinstance(move, Mapping):
            continue
        if move.get("game_legal") is False and "zero_pp" in (move.get("legality_evidence") or []):
            move_negatives.append({
                "name": move.get("name"),
                "reason": "zero_pp",
            })

    fainted_names = _fainted_names(ui)
    if fainted_names:
        for move in ui.get("moves") or []:
            if not isinstance(move, Mapping):
                continue
            owner = move.get("owner")
            owner_name = owner.get("name") if isinstance(owner, Mapping) else None
            if owner_name in fainted_names:
                _append_unique_negative(
                    move_negatives,
                    name=move.get("name"),
                    reason="fainted",
                )

    switch = ui.get("switch_selection") or ui.get("team_context_menu")
    unknown_switch_codes: list[int] = []
    if isinstance(switch, Mapping):
        for row in switch.get("options") or switch.get("rows") or []:
            if not isinstance(row, Mapping):
                continue
            if row.get("game_legal") is False:
                evidence = row.get("legality_evidence")
                reason = (
                    evidence[0]
                    if isinstance(evidence, list) and evidence
                    else row.get("select_error_semantic_candidate")
                    or "reviewed_switch_error"
                )
                _append_unique_negative(
                    switch_negatives,
                    name=_option_name(row),
                    reason=reason,
                )
            elif (
                row.get("game_legal") is None
                and type(row.get("select_error_code_candidate")) is int
            ):
                unknown_switch_codes.append(row["select_error_code_candidate"])
    if unknown_switch_codes:
        blockers.append("unknown_switch_error_code")
    switch_selection = ui.get("switch_selection")
    if fainted_names and isinstance(switch_selection, Mapping):
        for row in switch_selection.get("options") or switch_selection.get("rows") or []:
            if not isinstance(row, Mapping):
                continue
            option_name = _option_name(row)
            if option_name in fainted_names:
                _append_unique_negative(
                    switch_negatives,
                    name=option_name,
                    reason="fainted",
                )

    native = unknown_native_state(ui.get("native_world_candidate"))
    blockers.extend(native["blockers"])
    return _snapshot(
        blockers=blockers,
        move_negatives=move_negatives,
        switch_negatives=switch_negatives,
        unknown_native=native,
    )
