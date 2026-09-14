"""Shared, auditable strata for counterfactual source-state coverage."""

from __future__ import annotations

from typing import Any, Mapping

from poke_env.battle.move import Move
from poke_env.data import to_id_str


COVERAGE_STRATA = (
    "ordinary",
    "single_forced_switch",
    "double_forced_switch",
    "voluntary_switch_eligible",
    "one_side_endgame",
    "mutual_endgame",
    # Historical alias.  New reports should use the explicit labels above.
    "endgame",
    "low_hp",
    "speed_order_sensitive",
    "type_immunity_present",
    "choice_lock",
    "uncertain_observation",
    "pivot_history",
)

_IMMUNITY_ATTACK_TYPES = {
    "ghost": {"normal", "fighting"},
    "ground": {"electric"},
    "flying": {"ground"},
    "dark": {"psychic"},
    "steel": {"poison"},
    "fairy": {"dragon"},
    "normal": {"ghost"},
}


def _active_pokemon(snapshot: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    active: list[tuple[str, dict[str, Any]]] = []
    for side in snapshot.get("sides") or []:
        if not isinstance(side, dict):
            continue
        side_id = str(side.get("id") or "")
        for mon in side.get("pokemon") or []:
            if isinstance(mon, dict) and mon.get("isActive") and not mon.get("fainted"):
                active.append((side_id, mon))
    return active


def _move_type(move_id: object) -> str:
    try:
        return to_id_str(Move(to_id_str(str(move_id)), gen=9).type.name)
    except Exception:
        return ""


def _has_type_immunity(snapshot: dict[str, Any]) -> bool:
    active = _active_pokemon(snapshot)
    for attacker_side, attacker in active:
        attack_types = {
            _move_type(move.get("id"))
            for move in attacker.get("moveSlots") or []
            if isinstance(move, dict) and not move.get("disabled")
        }
        for defender_side, defender in active:
            if defender_side == attacker_side:
                continue
            defender_types = {to_id_str(str(value)) for value in defender.get("types") or []}
            if any(
                attack_types & immune_attack_types
                for defender_type, immune_attack_types in _IMMUNITY_ATTACK_TYPES.items()
                if defender_type in defender_types
            ):
                return True
    return False


def _explicit_tags(source: dict[str, Any]) -> set[str]:
    tags: set[str] = set()
    for field in ("coverage_tags", "strata"):
        value = source.get(field)
        if isinstance(value, str):
            tags.add(value)
        elif isinstance(value, (list, tuple, set)):
            tags.update(str(item) for item in value)
    return tags


def endgame_flags(source: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return ``(one_side_endgame, mutual_endgame)`` for a source snapshot.

    Collection historically called a state an ``endgame`` when either side
    had two or fewer usable Pokémon, while some evaluators used the stricter
    both-sides definition.  Keep the two predicates explicit so reports do
    not silently mix those populations.  The serialized Showdown
    ``pokemonLeft`` field is authoritative when present; small fixtures may
    only provide per-Pokémon HP, which is handled as a fallback.
    """

    snapshot = source.get("snapshot") or {}
    if not isinstance(snapshot, Mapping):
        return False, False
    counts: list[int] = []
    sides = snapshot.get("sides")
    if not isinstance(sides, list):
        return False, False
    for side in sides[:2]:
        if not isinstance(side, Mapping):
            continue
        if side.get("pokemonLeft") is not None:
            try:
                counts.append(max(0, int(side.get("pokemonLeft") or 0)))
                continue
            except (TypeError, ValueError):
                pass
        pokemon = side.get("pokemon") or []
        counts.append(
            sum(
                int(not bool(mon.get("fainted")) and int(mon.get("hp") or 0) > 0)
                for mon in pokemon
                if isinstance(mon, Mapping)
            )
        )
    if len(counts) < 2:
        return False, False
    return any(count <= 2 for count in counts), all(count <= 2 for count in counts)


def snapshot_strata(source: dict[str, Any]) -> set[str]:
    """Classify a source using explicit metadata plus exact simulator state."""

    strata = _explicit_tags(source)
    force = [bool(value) for value in source.get("force_switch") or []]
    request_type = str(source.get("request_type") or "")
    if request_type == "move" and not any(force):
        strata.add("ordinary")
    if any(force):
        strata.add("single_forced_switch" if sum(force) == 1 else "double_forced_switch")
    masks = [source.get("mask_slot0") or [], source.get("mask_slot1") or []]
    if request_type == "move" and any(
        any(bool(mask[index]) for index in range(1, min(7, len(mask))))
        for mask in masks
    ):
        strata.add("voluntary_switch_eligible")

    snapshot = source.get("snapshot") or {}
    if not isinstance(snapshot, dict):
        snapshot = {}
    sides = snapshot.get("sides")
    if isinstance(sides, list):
        one_side_endgame, mutual_endgame = endgame_flags(source)
        if one_side_endgame:
            strata.update({"one_side_endgame", "endgame"})
        if mutual_endgame:
            strata.add("mutual_endgame")

    active = _active_pokemon(snapshot)
    if any(
        float(mon.get("maxhp") or 0) > 0
        and float(mon.get("hp") or 0) / float(mon.get("maxhp")) <= 0.35
        for _side, mon in active
    ):
        strata.add("low_hp")

    field = snapshot.get("field") or {}
    order_effect = bool((field.get("pseudoWeather") or {}).get("trickroom")) or any(
        bool((side.get("sideConditions") or {}).get("tailwind"))
        for side in sides or []
        if isinstance(side, dict)
    )
    speeds = [float(mon.get("speed") or 0) for _side, mon in active if mon.get("speed")]
    close_speeds = any(
        abs(left - right) <= max(10.0, 0.10 * max(left, right))
        for index, left in enumerate(speeds)
        for right in speeds[index + 1 :]
    )
    if order_effect or close_speeds:
        strata.add("speed_order_sensitive")
    if _has_type_immunity(snapshot):
        strata.add("type_immunity_present")
    if any(
        mon.get("maybeLocked")
        or "choicelock" in (mon.get("volatiles") or {})
        or (
            to_id_str(str(mon.get("item") or ""))
            in {"choiceband", "choicescarf", "choicespecs"}
            and bool(mon.get("lastMoveUsed") or mon.get("lastMove"))
        )
        for _side, mon in active
    ):
        strata.add("choice_lock")

    belief = source.get("perception_belief") or {}
    try:
        belief_uncertain = float(belief.get("decision_confidence")) < 0.6
    except (AttributeError, TypeError, ValueError):
        belief_uncertain = False
    try:
        policy_uncertain = float(source.get("policy_margin")) < 0.15
    except (TypeError, ValueError):
        policy_uncertain = False
    if belief_uncertain or policy_uncertain or bool(source.get("uncertain_policy")):
        strata.add("uncertain_observation")

    log_parts: list[str] = []
    for field_name in ("inputLog", "log", "messageLog"):
        value = snapshot.get(field_name)
        if isinstance(value, list):
            log_parts.extend(str(line) for line in value)
        elif value:
            log_parts.append(str(value))
    log = "\n".join(log_parts).casefold()
    if "|move|" in log and any(
        token in log for token in ("u-turn", "volt switch", "flip turn", "parting shot")
    ):
        strata.add("pivot_history")
    return strata
