#!/usr/bin/env python3
"""Build a compact tactical decision audit from a Q-ranking report.

The ranking evaluator reports one row per source state.  This companion report
keeps the complete collected candidate surface for the largest Q gains and
regressions, including the exact canonical action, Showdown choice, Q/V3a
scores, terminal return evidence, and censor counts.  State summaries are
derived from each self-contained source snapshot; no replay mmap or manually
authored state index is needed.

This is an inspection artifact only.  It does not change checkpoints, train a
model, or connect Q to simulator reranking/live play.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from poke_env.data import to_id_str

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.state_fork_collector import load_jsonl  # noqa: E402
from src.core.data.move_utils import canonical_move_list  # noqa: E402
from src.doubles.battle.move_order import (  # noqa: E402
    decode_move_action_index,
    encode_move_action_index,
)
from src.doubles.data.action_space_spec import (  # noqa: E402
    move_default_target_offset,
    target_offset_label,
)
from src.doubles.data.semantic_action import move_mechanics  # noqa: E402


_TURN_RE = re.compile(r"\|turn\|(\d+)")
_CHOICE_MOVE_RE = re.compile(r"^move\s+(\d+)(?:\s+(.*))?$", re.IGNORECASE)
_CHOICE_SWITCH_RE = re.compile(r"^switch\s+(\d+)$", re.IGNORECASE)
_CHOICE_TARGET_RE = re.compile(r"^[+-]\d+$")
_CHOICE_GIMMICKS = frozenset(
    {
        "mega",
        "terastallize",
        "terastal",
        "tera",
        "dynamax",
        "zmove",
        "ultra",
        "gmax",
    }
)


def _source_map(forks_path: Path) -> dict[str, dict[str, Any]]:
    """Load one source object per source-state hash."""

    sources: dict[str, dict[str, Any]] = {}
    for sample in load_jsonl(forks_path):
        if sample.source is not None:
            sources.setdefault(sample.source_state_hash, sample.source.to_dict())
    return sources


def _active_summary(side: Mapping[str, Any]) -> list[dict[str, Any]]:
    active = set(str(value) for value in (side.get("active") or []))
    result: list[dict[str, Any]] = []
    for pokemon in side.get("pokemon") or []:
        if not isinstance(pokemon, Mapping):
            continue
        set_data = pokemon.get("set")
        if not isinstance(set_data, Mapping):
            set_data = {}
        ident = str(pokemon.get("ident") or pokemon.get("details") or "")
        position = pokemon.get("position")
        slot = f"{side.get('id', '')}{chr(ord('a') + int(position))}" if isinstance(position, int) and 0 <= position < 4 else None
        if slot not in active and not bool(pokemon.get("isActive")):
            continue
        result.append(
            {
                "slot": slot,
                "species": str(
                    pokemon.get("baseSpecies")
                    or pokemon.get("species")
                    or ident.split(",", 1)[0]
                ).replace("[Species:", "").replace("]", "").lower(),
                "hp": pokemon.get("hp"),
                "maxhp": pokemon.get("maxhp") or pokemon.get("baseMaxhp"),
                "status": pokemon.get("status") or "",
                "fainted": bool(pokemon.get("fainted")),
                "boosts": dict(pokemon.get("boosts") or {}),
                "item": pokemon.get("item") or set_data.get("item") or "",
                "ability": pokemon.get("ability") or pokemon.get("baseAbility") or set_data.get("ability") or "",
                "types": list(pokemon.get("types") or pokemon.get("baseTypes") or []),
                "last_damage": pokemon.get("lastDamage") or 0,
            }
        )
    return result


def _species_name(pokemon: Mapping[str, Any] | None) -> str:
    if not pokemon:
        return ""
    raw = (
        pokemon.get("baseSpecies")
        or pokemon.get("species")
        or pokemon.get("details")
        or pokemon.get("ident")
        or ""
    )
    text = str(raw).replace("[Species:", "").replace("]", "")
    return text.split(",", 1)[0].strip()


def _pokemon_detail(pokemon: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not pokemon:
        return None
    set_data = pokemon.get("set")
    if not isinstance(set_data, Mapping):
        set_data = {}
    moves = []
    for move in pokemon.get("moveSlots") or pokemon.get("moves") or []:
        if not isinstance(move, Mapping):
            continue
        move_id = str(move.get("id") or move.get("move") or "")
        profile = move_mechanics(move_id)
        moves.append(
            {
                "id": move_id,
                "name": str(move.get("move") or move_id),
                "pp": move.get("pp"),
                "max_pp": move.get("maxpp") or move.get("maxPP"),
                "disabled": bool(move.get("disabled")),
                "target": move.get("target") or profile.get("target"),
                "type": profile.get("type"),
                "category": profile.get("category"),
                "base_power": profile.get("base_power"),
                "priority": profile.get("priority"),
                "accuracy": profile.get("accuracy"),
                "is_spread": profile.get("is_spread"),
                "is_protect": profile.get("is_protect"),
            }
        )
    return {
        "species": _species_name(pokemon),
        "species_id": to_id_str(_species_name(pokemon)),
        "position": pokemon.get("position"),
        "hp": pokemon.get("hp"),
        "max_hp": pokemon.get("maxhp") or pokemon.get("baseMaxhp"),
        "status": pokemon.get("status") or "",
        "fainted": bool(pokemon.get("fainted")),
        "is_active": bool(pokemon.get("isActive")),
        "types": list(pokemon.get("types") or pokemon.get("baseTypes") or []),
        "item": pokemon.get("item") or set_data.get("item") or "",
        "ability": pokemon.get("ability") or pokemon.get("baseAbility") or set_data.get("ability") or "",
        "boosts": dict(pokemon.get("boosts") or {}),
        "speed": pokemon.get("speed"),
        "last_damage": pokemon.get("lastDamage") or 0,
        "moves": moves,
    }


def _side_snapshot(snapshot: Mapping[str, Any], side_id: str) -> Mapping[str, Any] | None:
    return next(
        (side for side in snapshot.get("sides") or [] if isinstance(side, Mapping) and str(side.get("id")) == side_id),
        None,
    )


def _active_pokemon(snapshot: Mapping[str, Any], side_id: str) -> list[Mapping[str, Any] | None]:
    side = _side_snapshot(snapshot, side_id)
    if side is None:
        return [None, None]
    pokemon = list(side.get("pokemon") or [])
    by_position = {
        int(mon.get("position")): mon
        for mon in pokemon
        if isinstance(mon, Mapping) and isinstance(mon.get("position"), int)
    }
    active_refs = list(side.get("active") or [])
    result: list[Mapping[str, Any] | None] = []
    for position in range(2):
        candidate = next(
            (
                mon
                for mon in pokemon
                if isinstance(mon, Mapping)
                and bool(mon.get("isActive"))
                and int(mon.get("position", -1)) == position
            ),
            None,
        )
        if candidate is None and position < len(active_refs):
            ref = str(active_refs[position])
            candidate = next(
                (
                    mon
                    for mon in pokemon
                    if ref
                    and (
                        ref in str(mon.get("m", {}))
                        or ref.endswith(chr(97 + position))
                    )
                ),
                None,
            )
        result.append(candidate or by_position.get(position))
    return result


def _choice_fragments(choice: str, action_pair: tuple[int, int]) -> list[str]:
    """Align a serialized Showdown choice with the two canonical slots.

    Showdown omits an inactive/fainted partner from ordinary move requests.
    In that case the one remaining fragment can only be aligned safely when
    the canonical pair identifies the omitted slot as ``pass``.  Silently
    guessing in any other case would make a tactical audit look plausible
    while attributing a move to the wrong active Pokémon.
    """

    fragments = [part.strip() for part in str(choice or "").split(",") if part.strip()]
    if len(fragments) == 2:
        return fragments
    if len(fragments) == 1:
        if fragments[0].casefold() == "pass" and action_pair == (0, 0):
            return ["pass", "pass"]
        non_pass = [index for index, action in enumerate(action_pair) if int(action) != 0]
        if len(non_pass) == 1:
            aligned = ["pass", "pass"]
            aligned[non_pass[0]] = fragments[0]
            return aligned
    raise ValueError(
        "cannot align exact Showdown choice with canonical pair: "
        f"choice={choice!r}, action_pair={action_pair!r}"
    )


def _parse_choice_fragment(fragment: str) -> dict[str, Any]:
    """Parse one exact Showdown choice fragment.

    The move number is deliberately retained as ``request_move_slot``.  It is
    *not* a canonical move slot: Showdown uses the current request ordering,
    while the model action space uses the alphabetical canonical ordering.
    """

    text = str(fragment or "").strip()
    lowered = text.casefold()
    if lowered == "pass":
        return {"kind": "pass", "fragment": text}
    switch = _CHOICE_SWITCH_RE.fullmatch(text)
    if switch:
        return {
            "kind": "switch",
            "switch_position": int(switch.group(1)),
            "fragment": text,
        }
    move = _CHOICE_MOVE_RE.fullmatch(text)
    if not move:
        raise ValueError(f"unsupported Showdown choice fragment {fragment!r}")
    request_slot = int(move.group(1))
    tail = (move.group(2) or "").split()
    target_offset = 0
    explicit_target = False
    mega = False
    tera = False
    for token in tail:
        if _CHOICE_TARGET_RE.fullmatch(token):
            target_offset = int(token)
            explicit_target = True
            continue
        normalized = token.casefold()
        if normalized in _CHOICE_GIMMICKS:
            if normalized == "mega":
                mega = True
            elif normalized in {"terastallize", "terastal", "tera"}:
                tera = True
            # The remaining Showdown modifiers are preserved in the fragment,
            # but do not have a canonical bit in the current action space.
            continue
        raise ValueError(f"unsupported token {token!r} in Showdown choice {fragment!r}")
    return {
        "kind": "move",
        "request_move_slot": request_slot,
        "target_offset": target_offset,
        "explicit_target": explicit_target,
        "mega": mega,
        "tera": tera,
        "fragment": text,
    }


def _request_move_slots(
    snapshot: Mapping[str, Any], side_id: str, position: int
) -> tuple[Mapping[str, Any], list[str]]:
    """Return the active Pokémon and its *current request* move ordering."""

    active = _active_pokemon(snapshot, side_id)
    mon = active[position] if 0 <= position < len(active) else None
    if mon is None:
        raise ValueError(f"missing active {side_id}{'ab'[position]} in source snapshot")
    raw_slots = list(mon.get("moveSlots") or mon.get("moves") or [])
    if not raw_slots:
        set_data = mon.get("set")
        if isinstance(set_data, Mapping):
            raw_slots = [
                {"id": str(move), "move": str(move)}
                for move in set_data.get("moves") or []
            ]
    move_ids = [
        to_id_str(str(slot.get("id") or slot.get("move") or ""))
        for slot in raw_slots
        if isinstance(slot, Mapping)
    ]
    if not move_ids:
        raise ValueError(
            f"missing current request move slots for {side_id}{'ab'[position]}"
        )
    return mon, move_ids


def _resolve_slot_from_choice(
    snapshot: Mapping[str, Any],
    *,
    side_id: str,
    position: int,
    action_index: int,
    fragment: str,
) -> dict[str, Any]:
    """Resolve an exact Showdown fragment and assert canonical round-trip."""

    parsed = _parse_choice_fragment(fragment)
    if parsed["kind"] == "pass":
        if int(action_index) != 0:
            raise AssertionError(
                f"Showdown pass does not round-trip to canonical action {action_index}"
            )
        return {"kind": "pass", "index": 0, "label": "pass", "choice_fragment": fragment}

    if parsed["kind"] == "switch":
        switch_position = int(parsed["switch_position"])
        if int(action_index) != switch_position:
            raise AssertionError(
                "Showdown switch does not round-trip to canonical action: "
                f"choice={switch_position}, canonical={action_index}"
            )
        side = _side_snapshot(snapshot, side_id) or {}
        roster = list(side.get("pokemon") or [])
        mon = next(
            (
                candidate
                for candidate in roster
                if isinstance(candidate, Mapping)
                and int(candidate.get("position", -1)) == switch_position - 1
            ),
            None,
        )
        detail = _pokemon_detail(mon)
        return {
            "kind": "switch",
            "index": switch_position,
            "bench_position": switch_position,
            "label": f"switch {switch_position} -> {(detail or {}).get('species') or 'unknown'}",
            "pokemon": detail,
            "choice_fragment": fragment,
            "canonical_round_trip": True,
            "resolution_source": "exact_showdown_choice",
        }

    mon, request_moves = _request_move_slots(snapshot, side_id, position)
    request_slot = int(parsed["request_move_slot"])
    if not 1 <= request_slot <= len(request_moves):
        raise AssertionError(
            f"Showdown move slot {request_slot} is absent from current request "
            f"for {side_id}{'ab'[position]} (moves={request_moves!r})"
        )
    move_id = request_moves[request_slot - 1]
    target_offset = int(parsed["target_offset"])
    if not parsed["explicit_target"]:
        default = move_default_target_offset(move_id)
        if default is not None:
            target_offset = int(default)
    canonical_moves = canonical_move_list(request_moves)
    round_trip = encode_move_action_index(
        canonical_moves,
        move_id,
        target_offset,
        mega=bool(parsed["mega"]),
        terastallize=bool(parsed["tera"]),
    )
    if round_trip != int(action_index):
        raise AssertionError(
            "exact Showdown choice does not round-trip to canonical action: "
            f"choice={fragment!r}, request_moves={request_moves!r}, "
            f"derived={round_trip}, canonical={action_index}"
        )
    move_slots = list(mon.get("moveSlots") or mon.get("moves") or [])
    move = move_slots[request_slot - 1] if request_slot <= len(move_slots) else {"id": move_id}
    profile = move_mechanics(move_id)
    opponent_side = "p2" if side_id == "p1" else "p1"
    ally = _active_pokemon(snapshot, side_id)
    foes = _active_pokemon(snapshot, opponent_side)
    targets = foes if target_offset > 0 else [ally[1 - position]] if target_offset < 0 else foes
    move_name = str(move.get("move") or move_id) if isinstance(move, Mapping) else move_id
    return {
        "kind": "move",
        "index": int(action_index),
        "move_slot": canonical_moves.index(move_id) + 1,
        "request_move_slot": request_slot,
        "move_id": move_id,
        "move_name": move_name,
        "target_offset": target_offset,
        "target_label": target_offset_label(target_offset),
        "mega": bool(parsed["mega"]),
        "tera": bool(parsed["tera"]),
        "choice_fragment": fragment,
        "canonical_round_trip": True,
        "resolution_source": "exact_showdown_choice",
        "label": f"{move_name} -> {target_offset_label(target_offset)}",
        "actor": _pokemon_detail(mon),
        "move": {
            "pp": move.get("pp") if isinstance(move, Mapping) else None,
            "max_pp": (move.get("maxpp") or move.get("maxPP")) if isinstance(move, Mapping) else None,
            "disabled": bool(move.get("disabled")) if isinstance(move, Mapping) else False,
            "request_target": move.get("target") if isinstance(move, Mapping) else None,
            "type": profile.get("type"),
            "category": profile.get("category"),
            "base_power": profile.get("base_power"),
            "priority": profile.get("priority"),
            "accuracy": profile.get("accuracy"),
            "is_spread": profile.get("is_spread"),
            "is_protect": profile.get("is_protect"),
        },
        "damage_context": {
            "targets": [_pokemon_detail(target) for target in targets if target is not None],
            "target_hp_fraction": [
                float(target.get("hp") or 0) / float(target.get("maxhp") or target.get("baseMaxhp") or 1)
                for target in targets
                if isinstance(target, Mapping) and float(target.get("maxhp") or target.get("baseMaxhp") or 0) > 0
            ],
            "note": "mechanics profile/base power and current HP/status context; not a simulated damage prediction",
        },
    }


def _resolve_slot_action(
    snapshot: Mapping[str, Any],
    *,
    side_id: str,
    position: int,
    action_index: int,
) -> dict[str, Any]:
    """Resolve a canonical action into names and current mechanics."""

    if action_index == 0:
        return {"kind": "pass", "index": 0, "label": "pass"}
    side = _side_snapshot(snapshot, side_id) or {}
    roster = list(side.get("pokemon") or [])
    if 1 <= action_index <= 6:
        mon = next(
            (candidate for candidate in roster if isinstance(candidate, Mapping) and int(candidate.get("position", -1)) == action_index - 1),
            None,
        )
        detail = _pokemon_detail(mon)
        return {
            "kind": "switch",
            "index": int(action_index),
            "bench_position": int(action_index),
            "label": f"switch {action_index} -> {(detail or {}).get('species') or 'unknown'}",
            "pokemon": detail,
        }
    move_slot, target_offset, mega, tera = decode_move_action_index(int(action_index))
    active = _active_pokemon(snapshot, side_id)
    mon = active[position] if 0 <= position < len(active) else None
    move_slots = list((mon or {}).get("moveSlots") or (mon or {}).get("moves") or [])
    move = move_slots[move_slot - 1] if 0 < move_slot <= len(move_slots) else None
    move_id = str((move or {}).get("id") or (move or {}).get("move") or "")
    profile = move_mechanics(move_id)
    opponent_side = "p2" if side_id == "p1" else "p1"
    ally = _active_pokemon(snapshot, side_id)
    foes = _active_pokemon(snapshot, opponent_side)
    targets = foes if target_offset > 0 else [ally[1 - position]] if target_offset < 0 else foes
    return {
        "kind": "move",
        "index": int(action_index),
        "move_slot": int(move_slot),
        "move_id": move_id,
        "move_name": str((move or {}).get("move") or move_id),
        "target_offset": int(target_offset),
        "target_label": target_offset_label(int(target_offset)),
        "mega": bool(mega),
        "tera": bool(tera),
        "label": f"{str((move or {}).get('move') or move_id or f'move {move_slot}')} -> {target_offset_label(int(target_offset))}",
        "actor": _pokemon_detail(mon),
        "move": {
            "pp": (move or {}).get("pp"),
            "max_pp": (move or {}).get("maxpp") or (move or {}).get("maxPP"),
            "disabled": bool((move or {}).get("disabled")),
            "request_target": (move or {}).get("target"),
            "type": profile.get("type"),
            "category": profile.get("category"),
            "base_power": profile.get("base_power"),
            "priority": profile.get("priority"),
            "accuracy": profile.get("accuracy"),
            "is_spread": profile.get("is_spread"),
            "is_protect": profile.get("is_protect"),
        },
        "damage_context": {
            "targets": [_pokemon_detail(target) for target in targets if target is not None],
            "target_hp_fraction": [
                float(target.get("hp") or 0) / float(target.get("maxhp") or target.get("baseMaxhp") or 1)
                for target in targets
                if isinstance(target, Mapping) and float(target.get("maxhp") or target.get("baseMaxhp") or 0) > 0
            ],
            "note": "mechanics profile/base power and current HP/status context; not a simulated damage prediction",
        },
    }


def _resolve_action_pair(snapshot: Mapping[str, Any], source: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
    side_id = str(source.get("agent_side") or "p1")
    action_pair = (
        int(action.get("slot0", action.get("action_slot0"))),
        int(action.get("slot1", action.get("action_slot1"))),
    )
    choice = action.get("choice", action.get("showdown_choice"))
    # Production counterfactual candidates carry both the canonical pair and
    # the exact command submitted to Showdown.  Resolve from that command so
    # request move slots (which are not alphabetically canonical) cannot be
    # mistaken for model move slots.  Synthetic/legacy callers without a
    # self-contained snapshot retain the old canonical-only fallback.
    if choice and snapshot.get("sides"):
        fragments = _choice_fragments(str(choice), action_pair)
        resolved = {
            "slot0": _resolve_slot_from_choice(
                snapshot,
                side_id=side_id,
                position=0,
                action_index=action_pair[0],
                fragment=fragments[0],
            ),
            "slot1": _resolve_slot_from_choice(
                snapshot,
                side_id=side_id,
                position=1,
                action_index=action_pair[1],
                fragment=fragments[1],
            ),
        }
        resolved["choice"] = str(choice)
        resolved["canonical_round_trip"] = True
        resolved["resolution_source"] = "exact_showdown_choice"
        return resolved
    return {
        "slot0": _resolve_slot_action(snapshot, side_id=side_id, position=0, action_index=action_pair[0]),
        "slot1": _resolve_slot_action(snapshot, side_id=side_id, position=1, action_index=action_pair[1]),
        "canonical_round_trip": False,
        "resolution_source": "canonical_fallback",
    }


def _battle_state(source: Mapping[str, Any]) -> dict[str, Any]:
    """Return a human-sized, first-person state summary for manual review."""

    snapshot = source.get("snapshot") or {}
    log = [str(line) for line in snapshot.get("log") or [] if isinstance(line, str)]
    turn = None
    for line in reversed(log):
        match = _TURN_RE.search(line)
        if match:
            turn = int(match.group(1))
            break
    sides = []
    for side in snapshot.get("sides") or []:
        if not isinstance(side, Mapping):
            continue
        sides.append(
            {
                "id": side.get("id"),
                "name": side.get("name"),
                "pokemon_left": side.get("pokemonLeft"),
                "active": _active_summary(side),
                "roster": [
                    _pokemon_detail(pokemon)
                    for pokemon in side.get("pokemon") or []
                    if isinstance(pokemon, Mapping)
                ],
                "fainted": [
                    str(
                        pokemon.get("baseSpecies")
                        or pokemon.get("species")
                        or ""
                    ).replace("[Species:", "").replace("]", "").lower()
                    for pokemon in side.get("pokemon") or []
                    if pokemon.get("fainted")
                ],
                "side_conditions": sorted(
                    str(key) for key in (side.get("sideConditions") or {}).keys()
                ),
            }
        )
    field = snapshot.get("field") or {}
    return {
        "source_state_hash": source.get("source_state_hash"),
        "battle_id": source.get("battle_id"),
        "source_state_id": source.get("source_state_id"),
        "agent_side": source.get("agent_side"),
        "turn": turn,
        "request_type": source.get("request_type"),
        "force_switch": list(source.get("force_switch") or []),
        "roster_species": list(source.get("roster_species") or []),
        "weather": field.get("weather") or "",
        "terrain": field.get("terrain") or "",
        "pseudo_weather": sorted(
            str(key) for key in (field.get("pseudoWeather") or {}).keys()
        ),
        "turn_number": snapshot.get("turn"),
        "sides": sides,
        # The tail is useful when a decision follows a pivot/faint without
        # embedding a several-hundred-line simulator snapshot in Markdown.
        "recent_log": log[-8:],
    }


def _candidate_key(candidate: Mapping[str, Any]) -> tuple[int, int]:
    return int(candidate.get("slot0", candidate.get("action_slot0"))), int(
        candidate.get("slot1", candidate.get("action_slot1"))
    )


def _prepare_decisions(
    ranking_report: Mapping[str, Any],
    sources: Mapping[str, Mapping[str, Any]],
    *,
    count: int = 25,
) -> dict[str, list[dict[str, Any]]]:
    """Select top empirical gains and regressions from scored source states.

    ``empirical_return_gain`` is the measured terminal return of the Q-selected
    action minus the return of the V3a-selected action.  It is intentionally a
    descriptive forensic quantity, not a promotion metric.
    """

    prepared: list[dict[str, Any]] = []
    for group in ranking_report.get("group_details") or []:
        if not isinstance(group, Mapping) or not group.get("rankable"):
            continue
        details = [item for item in group.get("action_details") or [] if isinstance(item, Mapping)]
        if len(details) < 2:
            continue
        q_selected = max(details, key=lambda item: float(item.get("q_score", float("-inf"))))
        policy_selected = max(details, key=lambda item: float(item.get("policy_score", float("-inf"))))
        q_return = q_selected.get("empirical_return")
        policy_return = policy_selected.get("empirical_return")
        if q_return is None or policy_return is None:
            continue
        source_hash = str(group.get("source_state_hash") or "")
        source = sources.get(source_hash)
        if source is None:
            # The report can still be useful when a caller intentionally
            # omits raw forks, but make the missing state explicit.
            source = {"source_state_hash": source_hash}
        q_key = _candidate_key(q_selected.get("candidate") or {})
        policy_key = _candidate_key(policy_selected.get("candidate") or {})
        empirical_best = max(details, key=lambda item: float(item.get("empirical_return", float("-inf"))))
        prepared.append(
            {
                "source_state_hash": source_hash,
                "source_battle_id": group.get("source_battle_id") or source.get("battle_id"),
                "agent_family_id": group.get("agent_family_id")
                or (source.get("team_provenance") or {}).get("agent_family_id"),
                "orientation": group.get("orientation") or source.get("agent_side"),
                "opponent_policy_id": group.get("opponent_policy_id"),
                "request_type": group.get("request_type") or source.get("request_type"),
                "force_switch": list(group.get("force_switch") or source.get("force_switch") or []),
                "coverage_strata": list(group.get("coverage_strata") or source.get("coverage_strata") or []),
                "empirical_return_gain": float(q_return) - float(policy_return),
                "q_selected_action": q_selected.get("candidate") or q_selected.get("action"),
                "v3a_selected_action": policy_selected.get("candidate") or policy_selected.get("action"),
                "empirical_best_action": empirical_best.get("candidate") or empirical_best.get("action"),
                "q_selected_resolved": _resolve_action_pair(
                    source.get("snapshot") or {},
                    source,
                    q_selected.get("candidate") or q_selected.get("action") or {},
                ),
                "v3a_selected_resolved": _resolve_action_pair(
                    source.get("snapshot") or {},
                    source,
                    policy_selected.get("candidate") or policy_selected.get("action") or {},
                ),
                "empirical_best_resolved": _resolve_action_pair(
                    source.get("snapshot") or {},
                    source,
                    empirical_best.get("candidate") or empirical_best.get("action") or {},
                ),
                "q_selected_return": float(q_return),
                "v3a_selected_return": float(policy_return),
                "q_selected_regret": float(max(float(item.get("empirical_return")) for item in details) - float(q_return)),
                "v3a_selected_regret": float(max(float(item.get("empirical_return")) for item in details) - float(policy_return)),
                "battle_state": _battle_state(source),
                "legal_candidates": [
                    {
                        "candidate": item.get("candidate") or item.get("action"),
                        "choice_variants": list(item.get("choice_variants") or []),
                        "q_score": item.get("q_score"),
                        "v3a_score": item.get("policy_score"),
                        "empirical_return": item.get("empirical_return"),
                        "return_values": list(item.get("return_values") or []),
                        "censor_count": int(item.get("censor_count", 0)),
                        "terminal_count": int(item.get("terminal_count", 0)),
                        "row_count": int(item.get("row_count", 0)),
                        "prng_seeds": list(item.get("prng_seeds") or []),
                        "resolved": _resolve_action_pair(
                            source.get("snapshot") or {},
                            source,
                            item.get("candidate") or item.get("action") or {},
                        ),
                    }
                    for item in details
                ],
            }
        )
        # Retain the key calculation in a local assertion so a malformed
        # report cannot silently select a different action than the displayed
        # candidate table.
        assert _candidate_key(q_selected.get("candidate") or {}) == q_key
        assert _candidate_key(policy_selected.get("candidate") or {}) == policy_key
    prepared.sort(key=lambda item: (float(item["empirical_return_gain"]), str(item["source_state_hash"])))
    regressions = prepared[: max(0, int(count))]
    gains = list(reversed(prepared[-max(0, int(count)) :])) if count else []
    return {"largest_gains": gains, "largest_regressions": regressions}


def _markdown(report: Mapping[str, Any]) -> str:
    lines = [
        "# Counterfactual tactical decision audit",
        "",
        "This is a forensic review artifact. `empirical_return_gain` is the measured terminal return of the Q-selected action minus the V3a-selected action; it is not a promotion decision.",
        "",
    ]
    for section, title in (("largest_gains", "Largest Q gains"), ("largest_regressions", "Largest Q regressions")):
        lines.extend([f"## {title}", ""])
        rows = report.get(section) or []
        if not rows:
            lines.append("No rankable decisions were available.")
            lines.append("")
            continue
        lines.extend([
            "| # | battle/state | orientation | request | Q return | V3a return | gain | Q action | V3a action | censor rows |",
            "|---:|---|---|---|---:|---:|---:|---|---|---:|",
        ])
        for index, item in enumerate(rows, 1):
            state = item.get("battle_state") or {}
            q = item.get("q_selected_action") or {}
            p = item.get("v3a_selected_action") or {}
            censor = sum(int(candidate.get("censor_count", 0)) for candidate in item.get("legal_candidates") or [])
            lines.append(
                "| {index} | `{battle}` / `{state_id}` | {orientation} | {request} | {qret:.3f} | {pret:.3f} | {gain:+.3f} | `{qa}` | `{pa}` | {censor} |".format(
                    index=index,
                    battle=state.get("battle_id") or item.get("source_battle_id") or "?",
                    state_id=state.get("source_state_id") or item.get("source_state_hash"),
                    orientation=item.get("orientation") or "?",
                    request=item.get("request_type") or "?",
                    qret=float(item.get("q_selected_return", 0.0)),
                    pret=float(item.get("v3a_selected_return", 0.0)),
                    gain=float(item.get("empirical_return_gain", 0.0)),
                    qa=f"{q.get('slot0')},{q.get('slot1')}",
                    pa=f"{p.get('slot0')},{p.get('slot1')}",
                    censor=censor,
                )
            )
            q_resolved = item.get("q_selected_resolved") or {}
            p_resolved = item.get("v3a_selected_resolved") or {}
            lines.append(
                "  - Q resolved: "
                + "; ".join(str((q_resolved.get(slot) or {}).get("label") or "unknown") for slot in ("slot0", "slot1"))
                + " | V3a resolved: "
                + "; ".join(str((p_resolved.get(slot) or {}).get("label") or "unknown") for slot in ("slot0", "slot1"))
            )
        lines.extend(["", "Inspect each JSON entry's `battle_state` and `legal_candidates` for the complete state, score, return, seed, and censor evidence.", ""])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ranking-report", type=Path, required=True)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--count", type=int, default=25)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, default=None)
    args = parser.parse_args()
    if args.count < 1:
        raise SystemExit("--count must be positive")
    report_path = args.ranking_report.resolve()
    forks_path = args.forks.resolve()
    if not report_path.is_file() or not forks_path.is_file():
        raise SystemExit("--ranking-report and --forks must point to existing files")
    ranking = json.loads(report_path.read_text(encoding="utf-8"))
    sources = _source_map(forks_path)
    decisions = _prepare_decisions(ranking, sources, count=args.count)
    output = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "ranking_report": str(report_path),
        "forks": str(forks_path),
        "count_per_direction": int(args.count),
        "source_states_available": len(sources),
        "rankable_decisions": sum(len(value) for value in decisions.values()),
        "mechanics_report_version": 2,
        "promotion": "forensic_only_disconnected_from_reranking_and_live_play",
        **decisions,
    }
    out = args.out.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown = args.markdown.resolve() if args.markdown else out.with_suffix(".md")
    markdown.write_text(_markdown(output), encoding="utf-8")
    print(json.dumps({"out": str(out), "markdown": str(markdown), "rankable_decisions": output["rankable_decisions"]}, indent=2))


if __name__ == "__main__":
    main()
