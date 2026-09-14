"""Versioned, action-conditioned simulator decision transitions.

The terminal counterfactual artifacts answer *who eventually won*.  This
module defines the denser supervision unit used by the next model milestone:
commit one exact joint Showdown choice and advance to the next comparable
agent decision boundary.  The source packet remains self-contained in a
separate ``sources.jsonl`` file while each transition records both canonical
action IDs and the exact choice strings used by Showdown.

The helpers are deliberately transport-agnostic.  They operate on the
serialized ``Battle.toJSON`` snapshots returned by the pinned bridge, so unit
tests can exercise target construction without starting Node and collection
code can bind every row to the simulator/feature-contract hashes.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from src.core.data.move_utils import canonical_move_list
from src.doubles.battle.move_order import encode_move_action_index
from src.doubles.rl.state_fork_collector import (
    COUNTERFACTUAL_ARTIFACT_SCHEMA_VERSION,
    CounterfactualCandidate,
    CounterfactualSource,
    _json_safe,
    legality_mask_hash,
    stable_state_hash,
)


DENSE_TRANSITION_SCHEMA_VERSION = 2
DENSE_TARGET_SCHEMA_VERSION = 2
DENSE_ARTIFACT_KIND = "dense_decision_transitions"
DENSE_REQUEST_TYPES = ("move", "switch", "teampreview", "wait", "terminal", "unknown")
DENSE_TARGET_CONTRACT = {
    "schema_version": DENSE_TARGET_SCHEMA_VERSION,
    "entity_identity": "side_plus_roster_position",
    "entity_order": "agent_positions_0_to_5_then_opponent_positions_0_to_5",
    "agent_relative": True,
    "entity_presence": "present and eligible masks are explicit; nonexistent roster slots are masked",
    "boundary": "next comparable agent decision or terminal",
    "hp": "exact integer HP and max HP from Battle.toJSON",
    "damage": "positive HP loss; healing is separate",
    "mechanics": (
        "newly-fainted and already-fainted state,seven-dimensional boosts,status,active,switch,pivot,executed move,target,order,"
        "failure,protect,immunity,field,next request,turn gap,terminal"
    ),
    "hp_residual": "(hp_after - hp_before) / max_hp, clipped to [-1, 1]",
}


def dense_target_contract_hash() -> str:
    payload = json.dumps(DENSE_TARGET_CONTRACT, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    return value if np.isfinite(value) else float(default)


def _species_id(value: Any) -> str:
    text = str(value or "")
    if text.startswith("[Species:") and text.endswith("]"):
        return text[len("[Species:") : -1].strip().casefold()
    return text.strip().casefold()


def _ref_slot(value: Any) -> str:
    match = re.search(r"\[(?:Pokemon:)?(p[12][ab])\]", str(value or ""), re.I)
    if match:
        return match.group(1).lower()
    match = re.search(r"\b(p[12][ab])\b", str(value or ""), re.I)
    return match.group(1).lower() if match else ""


def _side_rows(snapshot: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    return {
        str(side.get("id")): side
        for side in snapshot.get("sides") or []
        if isinstance(side, Mapping) and side.get("id") in {"p1", "p2"}
    }


def _entity_key(side: str, position: int) -> str:
    return f"{side}:position:{int(position)}"


def _active_entities(side: str, row: Mapping[str, Any]) -> dict[str, str]:
    """Map board slots to roster entity keys from a serialized side."""

    pokemon = [item for item in row.get("pokemon") or [] if isinstance(item, Mapping)]
    by_position = {
        _as_int(mon.get("position"), index): mon
        for index, mon in enumerate(pokemon)
    }
    # ``side.active`` is ordered by board slot; serialized Pokémon retain the
    # same order among ``isActive`` entries.  Prefer explicit active flags and
    # fall back to the first two non-fainted entries for small test fixtures.
    active_positions = [
        _as_int(mon.get("position"), index)
        for index, mon in enumerate(pokemon)
        if bool(mon.get("isActive"))
    ]
    if not active_positions:
        active_positions = [
            _as_int(mon.get("position"), index)
            for index, mon in enumerate(pokemon)
            if not bool(mon.get("fainted")) and _as_int(mon.get("hp"), 0) > 0
        ][:2]
    result: dict[str, str] = {}
    refs = list(row.get("active") or [])
    for index, ref in enumerate(refs[:2]):
        slot = _ref_slot(ref) or f"{side}{'a' if index == 0 else 'b'}"
        if index < len(active_positions):
            result[slot] = _entity_key(side, active_positions[index])
    for index, position in enumerate(active_positions[:2]):
        slot = f"{side}{'a' if index == 0 else 'b'}"
        result.setdefault(slot, _entity_key(side, position))
    # Keep a stable board-slot entry for an empty/fainted slot when Showdown
    # omits the active reference during a replacement request.
    result.setdefault(f"{side}a", "")
    result.setdefault(f"{side}b", "")
    return result


def snapshot_entities(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Extract identity-aware HP/status/boost records for all roster entries."""

    rows = _side_rows(snapshot)
    output: list[dict[str, Any]] = []
    active_lookup = {
        **_active_entities("p1", rows.get("p1", {})),
        **_active_entities("p2", rows.get("p2", {})),
    }
    active_by_entity = {
        entity: slot for slot, entity in active_lookup.items() if entity
    }
    for side in ("p1", "p2"):
        row = rows.get(side, {})
        pokemon = [item for item in row.get("pokemon") or [] if isinstance(item, Mapping)]
        for index, mon in enumerate(pokemon):
            position = _as_int(mon.get("position"), index)
            entity = _entity_key(side, position)
            max_hp = max(0, _as_int(mon.get("maxhp"), _as_int(mon.get("baseMaxhp"), 0)))
            hp = max(0, _as_int(mon.get("hp"), 0))
            boosts_raw = mon.get("boosts") or {}
            boosts = {
                str(key): _as_int(value)
                for key, value in boosts_raw.items()
                if isinstance(key, str)
            }
            output.append(
                {
                    "entity_id": entity,
                    "side": side,
                    "position": position,
                    "board_slot": active_by_entity.get(entity),
                    "species": _species_id(mon.get("species") or mon.get("baseSpecies")),
                    "hp": hp,
                    "max_hp": max_hp,
                    "hp_fraction": (hp / max_hp) if max_hp > 0 else 0.0,
                    "present": bool(
                        _species_id(mon.get("species") or mon.get("baseSpecies"))
                        or max_hp > 0
                    ),
                    "eligible": bool(
                        not bool(mon.get("fainted")) and hp > 0 and max_hp > 0
                    ),
                    "status": str(mon.get("status") or "").casefold(),
                    "boosts": boosts,
                    "fainted": bool(mon.get("fainted")) or hp <= 0,
                    "active": entity in active_by_entity,
                }
            )
    return output


def snapshot_active(snapshot: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    entities = {row["entity_id"]: row for row in snapshot_entities(snapshot)}
    result: dict[str, dict[str, Any]] = {}
    for side, side_row in _side_rows(snapshot).items():
        for slot, entity in _active_entities(side, side_row).items():
            result[slot] = copy.deepcopy(entities.get(entity, {"entity_id": entity})) if entity else {
                "entity_id": "",
                "side": side,
                "board_slot": slot,
            }
    return result


def _field_view(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    field = snapshot.get("field") or {}
    if not isinstance(field, Mapping):
        return {}
    return {
        "weather": str(field.get("weather") or ""),
        "weather_state": _json_safe(field.get("weatherState") or {}),
        "terrain": str(field.get("terrain") or ""),
        "terrain_state": _json_safe(field.get("terrainState") or {}),
        "pseudo_weather": _json_safe(field.get("pseudoWeather") or {}),
    }


def decision_boundary(request: Mapping[str, Any] | None, side: str) -> dict[str, Any]:
    """Return the model-visible boundary for one side of a bridge request."""

    if side not in {"p1", "p2"}:
        raise ValueError(f"unknown side {side!r}")
    request = request or {}
    summary = request.get("summary") or {}
    side_payload = next(
        (item for item in request.get("sides") or [] if item and item.get("id") == side),
        {},
    )
    payload = side_payload.get("request") or {}
    if bool(summary.get("ended")):
        kind = "terminal"
        forced: list[bool] = []
    elif payload.get("wait"):
        kind = "wait"
        forced = []
    elif payload.get("teamPreview"):
        kind = "teampreview"
        forced = []
    elif payload.get("forceSwitch") is not None or str(
        side_payload.get("requestState") or summary.get("requestState") or ""
    ).casefold() == "switch":
        kind = "switch"
        forced = [bool(value) for value in payload.get("forceSwitch") or []]
    elif payload.get("active") is not None:
        kind = "move"
        forced = []
    else:
        kind = str(side_payload.get("requestState") or summary.get("requestState") or "unknown")
        forced = []
    if kind not in DENSE_REQUEST_TYPES:
        kind = "unknown"
    return {
        "turn": _as_int(summary.get("turn")),
        "request_type": kind,
        "force_switch": forced,
        "terminal": bool(summary.get("ended")),
    }


def advance_to_decision_boundary(
    bridge: Any,
    *,
    side: str,
    max_auto_steps: int = 8,
) -> dict[str, Any]:
    """Advance a Showdown clone through side-local ``wait`` requests.

    A committed joint action can leave one side waiting while the other side
    submits a forced replacement.  ``Battle.makeChoices()`` advances only
    simulator bookkeeping; it does not invent an agent action.  The bounded
    loop therefore stops at the first move/switch/preview/terminal boundary
    and returns the complete request/snapshot pair for target derivation.
    """

    if max_auto_steps < 0:
        raise ValueError("max_auto_steps must be non-negative")
    auto_steps: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str]] = set()
    while True:
        request = bridge.request()
        boundary = decision_boundary(request, side)
        captured = bridge.snapshot()
        key = (
            _as_int(boundary.get("turn")),
            str(boundary.get("request_type")),
            str(captured.get("state_hash") or stable_state_hash(captured.get("state") or {})),
        )
        if boundary["terminal"] or boundary["request_type"] != "wait":
            return {
                "request": request,
                "snapshot": captured.get("state") or {},
                "state_hash": str(captured.get("state_hash") or stable_state_hash(captured.get("state") or {})),
                "boundary": boundary,
                "auto_steps": auto_steps,
                "synchronized": True,
                "error": None,
            }
        if len(auto_steps) >= max_auto_steps:
            return {
                "request": request,
                "snapshot": captured.get("state") or {},
                "state_hash": str(captured.get("state_hash") or stable_state_hash(captured.get("state") or {})),
                "boundary": boundary,
                "auto_steps": auto_steps,
                "synchronized": False,
                "error": "max_auto_steps_exceeded",
            }
        if key in seen:
            return {
                "request": request,
                "snapshot": captured.get("state") or {},
                "state_hash": str(captured.get("state_hash") or stable_state_hash(captured.get("state") or {})),
                "boundary": boundary,
                "auto_steps": auto_steps,
                "synchronized": False,
                "error": "boundary_did_not_advance",
            }
        seen.add(key)
        before = captured.get("state_hash")
        response = bridge.auto()
        after = bridge.snapshot()
        auto_steps.append(
            {
                "before_state_hash": before,
                "after_state_hash": after.get("state_hash"),
                "summary": _json_safe(response.get("summary") or {}),
            }
        )


def commit_joint_choice(
    bridge: Any,
    *,
    snapshot: Mapping[str, Any],
    agent_side: str,
    agent_choice: str,
    opponent_choice: str,
    prng_seed: Any | None = None,
    max_auto_steps: int = 8,
) -> dict[str, Any]:
    """Restore, reseed externally, commit both exact choices, and sync.

    The returned object is intentionally JSON-friendly and contains both
    accepted-choice evidence and the before/after packets required by the
    dense target contract.  Callers should set the simulator seed immediately
    after restoring the snapshot, before invoking this helper.
    """

    bridge.restore(snapshot)
    if prng_seed is not None:
        bridge.reseed(prng_seed)
    before_capture = bridge.snapshot()
    before_request = bridge.request()
    before_boundary = decision_boundary(before_request, agent_side)
    if before_boundary["request_type"] in {"wait", "terminal", "unknown"}:
        raise ValueError(
            f"source is not an actionable decision boundary: {before_boundary}"
        )
    opponent_side = "p2" if agent_side == "p1" else "p1"
    choices = {agent_side: str(agent_choice), opponent_side: str(opponent_choice)}
    accepted: dict[str, bool] = {}
    errors: dict[str, Any] = {}
    # Submit simultaneous choices in physical side order, independent of the
    # caller's agent perspective.  Showdown preserves the order in which a
    # side's choice is queued as a final tie-break for equal-priority/equal-
    # speed actions.  Using ``agent_side`` first made otherwise mirrored
    # p1/p2 states consume the same PRNG stream along different action paths.
    # A stable physical order keeps collection and mirror audits comparable.
    for side in ("p1", "p2"):
        side_item = next(
            (item for item in before_request.get("sides") or [] if item and item.get("id") == side),
            {},
        )
        payload = side_item.get("request") or {}
        if payload.get("wait") or not side_item.get("requestState"):
            continue
        response = bridge.choose(side, choices[side])
        accepted[side] = bool(response.get("accepted"))
        if not accepted[side]:
            errors[side] = response.get("choice_errors")
            raise ValueError(
                f"Showdown rejected {side} choice {choices[side]!r}: {errors[side]!r}"
            )
    sync = advance_to_decision_boundary(
        bridge,
        side=agent_side,
        max_auto_steps=max_auto_steps,
    )
    after_snapshot = sync["snapshot"]
    after_request = sync["request"]
    return {
        "before_snapshot": before_capture.get("state") or {},
        "before_state_hash": str(before_capture.get("state_hash") or stable_state_hash(before_capture.get("state") or {})),
        "before_request": before_request,
        "before_boundary": before_boundary,
        "choices": choices,
        "accepted": accepted,
        "errors": errors,
        "after_snapshot": after_snapshot,
        "after_state_hash": sync["state_hash"],
        "after_request": after_request,
        "after_boundary": sync["boundary"],
        "synchronized": bool(sync["synchronized"]),
        "sync_error": sync["error"],
        "sync_auto_steps": sync["auto_steps"],
    }


def _line_tail(before: Mapping[str, Any], after: Mapping[str, Any]) -> list[str]:
    # Showdown emits wall-clock ``|t:|...`` markers in every serialized log.
    # They are useful for a live transcript but are not battle semantics and
    # make an otherwise identical replay hash differently on each run.
    def stable_lines(snapshot: Mapping[str, Any]) -> list[str]:
        return [
            str(line)
            for line in snapshot.get("log") or []
            if str(line) and not str(line).startswith("|t:|")
        ]

    before_log = stable_lines(before)
    after_log = stable_lines(after)
    if len(after_log) >= len(before_log) and after_log[: len(before_log)] == before_log:
        return after_log[len(before_log) :]
    # Restored snapshots may normalize log markers or omit an old prefix.  A
    # suffix fallback retains the event evidence without pretending the logs
    # are a strict sequence.
    common = 0
    for left, right in zip(before_log, after_log):
        if left != right:
            break
        common += 1
    return after_log[common:]


def _target_slots(value: str) -> list[str]:
    return sorted(set(match.group(1).lower() for match in re.finditer(r"\b(p[12][ab])\b", value or "", re.I)))


def _event_records(lines: Sequence[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    moves: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for order, raw in enumerate(lines):
        line = str(raw)
        if not line or line.startswith("|t:|"):
            continue
        parts = line.split("|")
        tag = parts[1] if len(parts) > 1 else ""
        if tag == "move" and len(parts) >= 4:
            actor = parts[2].strip()
            actor_slot = _ref_slot(actor) or actor.split(":", 1)[0].strip().casefold()
            side = actor_slot[:2] if actor_slot[:2] in {"p1", "p2"} else ""
            species = actor.split(":", 1)[1].strip() if ":" in actor else actor
            current = {
                "order": len(moves),
                "event_order": order,
                "side": side,
                "actor_slot": actor_slot,
                "actor_species": _species_id(species),
                "move": str(parts[3]).strip(),
                "move_id": re.sub(r"[^a-z0-9]", "", str(parts[3]).casefold()),
                "target": str(parts[4]).strip() if len(parts) > 4 else "",
                "target_slots": _target_slots(str(parts[4]) if len(parts) > 4 else ""),
                "failed": False,
                "protected": False,
                "immune": False,
                "event_lines": [],
            }
            moves.append(current)
            continue
        if tag in {"-fail", "-miss", "-immune", "-damage", "-heal", "-status", "-boost", "-unboost", "-activate", "cant"}:
            record = {
                "order": order,
                "kind": tag,
                "parts": [str(part) for part in parts[2:]],
                "line": line,
                "target_slots": _target_slots(line),
            }
            events.append(record)
            if current is not None:
                current["event_lines"].append(line)
                if tag in {"-fail", "-miss", "cant"}:
                    current["failed"] = True
                if tag == "-immune":
                    current["immune"] = True
                if tag == "-activate" and "protect" in line.casefold():
                    current["protected"] = True
            continue
        if tag in {"faint", "switch", "turn", "upkeep", "win", "tie", "lose"}:
            events.append(
                {
                    "order": order,
                    "kind": tag,
                    "parts": [str(part) for part in parts[2:]],
                    "line": line,
                    "target_slots": _target_slots(line),
                }
            )
            if tag in {"switch", "turn"}:
                current = None
    return moves, events


def _mapping_diff(before: Any, after: Any, path: str = "") -> list[dict[str, Any]]:
    if isinstance(before, Mapping) and isinstance(after, Mapping):
        output: list[dict[str, Any]] = []
        for key in sorted(set(before) | set(after), key=str):
            child = f"{path}/{key}"
            if key not in before:
                output.append({"path": child, "before": None, "after": _json_safe(after[key])})
            elif key not in after:
                output.append({"path": child, "before": _json_safe(before[key]), "after": None})
            else:
                output.extend(_mapping_diff(before[key], after[key], child))
        return output
    if isinstance(before, list) and isinstance(after, list):
        output = []
        for index in range(max(len(before), len(after))):
            child = f"{path}/{index}"
            if index >= len(before):
                output.append({"path": child, "before": None, "after": _json_safe(after[index])})
            elif index >= len(after):
                output.append({"path": child, "before": _json_safe(before[index]), "after": None})
            else:
                output.extend(_mapping_diff(before[index], after[index], child))
        return output
    if before != after:
        return [{"path": path or "/", "before": _json_safe(before), "after": _json_safe(after)}]
    return []


def derive_dense_target(
    before_snapshot: Mapping[str, Any],
    after_snapshot: Mapping[str, Any],
    *,
    before_boundary: Mapping[str, Any],
    after_boundary: Mapping[str, Any],
    return_value: float | None = None,
    terminal_status: str | None = None,
    agent_side: str = "p1",
) -> dict[str, Any]:
    """Build the entity-aware target for one committed joint choice."""

    if agent_side not in {"p1", "p2"}:
        raise ValueError("agent_side must be p1 or p2")
    before_entities = snapshot_entities(before_snapshot)
    after_entities = snapshot_entities(after_snapshot)
    before_by_id = {row["entity_id"]: row for row in before_entities}
    after_by_id = {row["entity_id"]: row for row in after_entities}
    entities: list[dict[str, Any]] = []
    for entity in sorted(set(before_by_id) | set(after_by_id)):
        left = before_by_id.get(entity, {})
        right = after_by_id.get(entity, {})
        hp_before = _as_int(left.get("hp"))
        hp_after = _as_int(right.get("hp"))
        max_hp = max(_as_int(right.get("max_hp")), _as_int(left.get("max_hp")))
        boosts_before = dict(left.get("boosts") or {})
        boosts_after = dict(right.get("boosts") or {})
        boost_keys = sorted(set(boosts_before) | set(boosts_after))
        fainted_before = bool(left.get("fainted"))
        fainted_after = bool(right.get("fainted"))
        entities.append(
            {
                "entity_id": entity,
                "side": str(right.get("side") or left.get("side") or entity[:2]),
                "position": _as_int(right.get("position"), _as_int(left.get("position"))),
                "species_before": str(left.get("species") or ""),
                "species_after": str(right.get("species") or ""),
                "identity_changed": bool(
                    left.get("species") and right.get("species") and left.get("species") != right.get("species")
                ),
                "hp_before": hp_before,
                "hp_after": hp_after,
                "max_hp": max_hp,
                "damage": max(0, hp_before - hp_after),
                "healing": max(0, hp_after - hp_before),
                "hp_delta": hp_after - hp_before,
                "present_before": bool(left.get("present", bool(left))),
                "present_after": bool(right.get("present", bool(right))),
                "eligible_before": bool(left.get("eligible", not fainted_before and hp_before > 0)),
                "eligible_after": bool(right.get("eligible", not fainted_after and hp_after > 0)),
                "fainted_before": fainted_before,
                "fainted_after": fainted_after,
                "fainted_event": fainted_after and not fainted_before,
                # ``fainted`` is retained as the event alias for consumers of
                # the v1 canary; v2 training must use fainted_event.
                "fainted": fainted_after and not fainted_before,
                "status_before": str(left.get("status") or ""),
                "status_after": str(right.get("status") or ""),
                "status_changed": str(left.get("status") or "") != str(right.get("status") or ""),
                "boosts_before": boosts_before,
                "boosts_after": boosts_after,
                "boost_delta": {
                    key: _as_int(boosts_after.get(key)) - _as_int(boosts_before.get(key))
                    for key in boost_keys
                },
            }
        )
    active_before = snapshot_active(before_snapshot)
    active_after = snapshot_active(after_snapshot)
    switch_events: list[dict[str, Any]] = []
    for slot in sorted(set(active_before) | set(active_after)):
        left = active_before.get(slot, {})
        right = active_after.get(slot, {})
        left_id = str(left.get("entity_id") or "")
        right_id = str(right.get("entity_id") or "")
        if left_id != right_id:
            switch_events.append(
                {
                    "slot": slot,
                    "before_entity": left_id,
                    "after_entity": right_id,
                    "before_species": str(left.get("species") or ""),
                    "after_species": str(right.get("species") or ""),
                }
            )
    event_lines = _line_tail(before_snapshot, after_snapshot)
    executed_moves, events = _event_records(event_lines)
    pivot_moves = {
        "uturn", "voltswitch", "flipturn", "partingshot", "teleport", "batonpass",
        "chillyreception", "shedtail", "partingshot",
    }
    for switch in switch_events:
        switch["pivot"] = any(
            str(move.get("move_id")) in pivot_moves
            and str(move.get("side")) == str(switch.get("slot", ""))[:2]
            for move in executed_moves
        )
    field_before = _field_view(before_snapshot)
    field_after = _field_view(after_snapshot)
    turn_gap = max(0, _as_int(after_boundary.get("turn")) - _as_int(before_boundary.get("turn")))
    return {
        "schema_version": DENSE_TARGET_SCHEMA_VERSION,
        "target_contract_sha256": dense_target_contract_hash(),
        "agent_side": agent_side,
        "entity_order": DENSE_TARGET_CONTRACT["entity_order"],
        "before_boundary": _json_safe(dict(before_boundary)),
        "after_boundary": _json_safe(dict(after_boundary)),
        "turn_gap": turn_gap,
        "terminal": bool(after_boundary.get("terminal")),
        "terminal_status": terminal_status,
        "return_value": return_value,
        "entities": entities,
        "active_before": active_before,
        "active_after": active_after,
        "switch_events": switch_events,
        "pivot_events": [event for event in switch_events if event.get("pivot")],
        "executed_moves": executed_moves,
        "events": events,
        "event_lines": event_lines,
        "field_before": field_before,
        "field_after": field_after,
        "field_changes": _mapping_diff(field_before, field_after),
        "field_change_categories": {
            "weather": field_before.get("weather") != field_after.get("weather")
            or field_before.get("weather_state") != field_after.get("weather_state"),
            "terrain": field_before.get("terrain") != field_after.get("terrain")
            or field_before.get("terrain_state") != field_after.get("terrain_state"),
            "pseudo_weather": field_before.get("pseudo_weather") != field_after.get("pseudo_weather"),
        },
        "next_request": _json_safe(dict(after_boundary)),
    }


BOOST_DIMENSIONS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")


def dense_target_vector(target: Mapping[str, Any], *, agent_side: str | None = None) -> dict[str, np.ndarray | int | float]:
    """Pack a target into fixed-width arrays for dynamics-model training."""

    rows = {str(row.get("entity_id")): row for row in target.get("entities") or []}
    perspective = str(agent_side or target.get("agent_side") or "p1")
    if perspective not in {"p1", "p2"}:
        raise ValueError("target agent_side must be p1 or p2")
    opponent = "p2" if perspective == "p1" else "p1"
    ordered = [_entity_key(side, position) for side in (perspective, opponent) for position in range(6)]
    current_hp = []
    hp = []
    hp_residual = []
    damage = []
    faint_event = []
    faint_state = []
    status = []
    boost: list[list[float]] = []
    presence = []
    eligibility = []
    # Four actor slots are ordered agent-A, agent-B, opponent-A, opponent-B.
    physical_actors = [f"{perspective}a", f"{perspective}b", f"{opponent}a", f"{opponent}b"]
    move_by_actor = {actor: [] for actor in physical_actors}
    for move in target.get("executed_moves") or []:
        actor = str(move.get("actor_slot") or "").casefold()
        if actor in move_by_actor:
            move_by_actor[actor].append(move)
    executed_move = []
    move_failed = []
    move_protected = []
    move_immune = []
    move_order = []
    pivot = []
    pivot_sides = {str(row.get("slot") or "")[:2] for row in target.get("pivot_events") or []}
    for actor in physical_actors:
        moves = move_by_actor.get(actor) or []
        move = moves[0] if moves else {}
        executed_move.append(float(bool(move)))
        move_failed.append(float(bool(move.get("failed"))))
        move_protected.append(float(bool(move.get("protected"))))
        move_immune.append(float(bool(move.get("immune"))))
        move_order.append(np.clip((_as_float(move.get("order")) + 1.0) / 8.0, 0.0, 1.0) if move else 0.0)
        pivot.append(float(actor[:2] in pivot_sides and bool(move)))
    field_categories = target.get("field_change_categories") or {}
    for entity in ordered:
        row = rows.get(entity, {})
        max_hp = max(_as_int(row.get("max_hp")), 1)
        current_hp.append(np.clip(_as_float(row.get("hp_before")) / max_hp, 0.0, 1.0))
        hp.append(np.clip(_as_float(row.get("hp_after")) / max_hp, 0.0, 1.0))
        hp_residual.append(np.clip(_as_float(row.get("hp_after")) - _as_float(row.get("hp_before")), -max_hp, max_hp) / max_hp)
        damage.append(np.clip(_as_float(row.get("damage")) / max_hp, 0.0, 1.0))
        faint_event.append(float(bool(row.get("fainted_event", row.get("fainted", False)))))
        faint_state.append(float(bool(row.get("fainted_after"))))
        status.append(float(bool(row.get("status_changed"))))
        boost.append([
            np.clip(_as_float((row.get("boost_delta") or {}).get(key, 0)) / 6.0, -1.0, 1.0)
            for key in BOOST_DIMENSIONS
        ])
        presence.append(float(bool(row.get("present_after", row.get("present", bool(row))))))
        eligibility.append(float(bool(row.get("eligible_after", row.get("eligible", False)))))
    request_type = str((target.get("after_boundary") or {}).get("request_type") or "unknown")
    request_id = DENSE_REQUEST_TYPES.index(request_type) if request_type in DENSE_REQUEST_TYPES else DENSE_REQUEST_TYPES.index("unknown")
    return {
        "current_hp": np.asarray(current_hp, dtype=np.float32),
        "next_hp": np.asarray(hp, dtype=np.float32),
        "hp_residual": np.asarray(hp_residual, dtype=np.float32),
        "damage": np.asarray(damage, dtype=np.float32),
        "faint_event": np.asarray(faint_event, dtype=np.float32),
        "faint_state": np.asarray(faint_state, dtype=np.float32),
        # Compatibility alias; new code should use faint_event explicitly.
        "faint": np.asarray(faint_event, dtype=np.float32),
        "status_changed": np.asarray(status, dtype=np.float32),
        "boost_delta": np.asarray(boost, dtype=np.float32),
        "presence_mask": np.asarray(presence, dtype=np.float32),
        "eligibility_mask": np.asarray(eligibility, dtype=np.float32),
        "executed_move": np.asarray(executed_move, dtype=np.float32),
        "move_failed": np.asarray(move_failed, dtype=np.float32),
        "move_protected": np.asarray(move_protected, dtype=np.float32),
        "move_immune": np.asarray(move_immune, dtype=np.float32),
        "move_order": np.asarray(move_order, dtype=np.float32),
        "pivot": np.asarray(pivot, dtype=np.float32),
        "field_changed": np.asarray([float(bool(field_categories.get(key))) for key in ("weather", "terrain", "pseudo_weather")], dtype=np.float32),
        "next_request_id": int(request_id),
        "turn_gap": float(_as_int(target.get("turn_gap"))),
        "terminal": float(bool(target.get("terminal"))),
    }


_CHOICE_FRAGMENT_RE = re.compile(
    r"^\s*move\s+(\d+)(?:\s+([+-]?\d+))?(?:\s+(mega|tera|terastallize))?\s*$",
    re.I,
)


def candidate_from_showdown_choice(
    request: Mapping[str, Any],
    *,
    side: str,
    choice: str,
    legality_mask_hash_value: str | None = None,
) -> CounterfactualCandidate:
    """Resolve a real Showdown choice into canonical slot IDs.

    The request's move order is converted with the same canonical alphabetical
    mapping used by the BC decoder.  This is intentionally an inverse of the
    runner's choice builder and raises on malformed/unknown fragments instead
    of silently assigning an arbitrary action.
    """

    side_payload = next(
        (item.get("request") or {} for item in request.get("sides") or [] if item and item.get("id") == side),
        {},
    )
    active = list(side_payload.get("active") or [])
    fragments = [fragment.strip() for fragment in str(choice).split(",") if fragment.strip()]
    # ``run_counterfactual_pilot`` intentionally omits a pass fragment for a
    # fainted partner on ordinary move requests (Showdown accepts ``move 4``
    # for the surviving slot).  The request payload still contains a stale
    # ``active`` move entry for that fainted slot, so positional parsing alone
    # would attach the move to slot 0 and invert ``(pass, move)``.  Use the
    # model-visible summary active positions to restore the physical slot
    # before decoding move IDs.  Explicit switch-request passes remain
    # two-fragment choices and therefore retain their normal positional form.
    summary_side = next(
        (
            item
            for item in (request.get("summary") or {}).get("sides") or []
            if item and item.get("id") == side
        ),
        {},
    )
    summary_active = list(summary_side.get("active") or [])
    summary_active_by_position = {
        int(item.get("position")): item
        for item in summary_active
        if isinstance(item, Mapping) and item.get("position") is not None
    }
    # Most Showdown requests retain two entries in physical order.  Accept
    # compact one-entry requests as well, while honoring an explicit position
    # field when one is present.
    active_by_position = {
        int(item.get("position", index)): item
        for index, item in enumerate(active)
        if isinstance(item, Mapping)
    }
    live_positions = [
        pos
        for pos in range(min(2, max(len(active), 2)))
        if not bool((summary_active_by_position.get(pos) or {}).get("fainted"))
        and int((summary_active_by_position.get(pos) or {}).get("hp") or 1) > 0
    ]
    if (
        len(fragments) == 1
        and len(live_positions) == 1
        and not str(fragments[0]).casefold().startswith("switch ")
    ):
        physical_fragments = ["pass", "pass"]
        physical_fragments[live_positions[0]] = fragments[0]
        fragments = physical_fragments
    while len(fragments) < 2:
        fragments.append("pass")
    actions: list[int] = []
    for pos, fragment in enumerate(fragments[:2]):
        lowered = fragment.casefold()
        if lowered in {"pass", "auto"}:
            actions.append(0)
            continue
        switch_match = re.match(r"^switch\s+(\d+)\s*$", lowered)
        if switch_match:
            actions.append(int(switch_match.group(1)))
            continue
        match = _CHOICE_FRAGMENT_RE.match(fragment)
        if not match:
            raise ValueError(f"cannot resolve Showdown choice fragment {fragment!r}")
        move_index = int(match.group(1))
        slot_active = active_by_position.get(pos)
        if slot_active is None and len(active) == 1 and live_positions == [pos]:
            slot_active = active[0]
        if slot_active is None:
            raise ValueError(f"choice has move for missing active slot {pos}: {choice!r}")
        moves = [str(move.get("id", "")) for move in slot_active.get("moves") or [] if move]
        if not 1 <= move_index <= len(moves):
            raise ValueError(f"move index {move_index} is not present in request slot {pos}")
        offset = int(match.group(2) or 0)
        gimmick = str(match.group(3) or "").casefold()
        actions.append(
            encode_move_action_index(
                canonical_move_list(moves),
                moves[move_index - 1],
                offset,
                mega=gimmick == "mega",
                terastallize=gimmick in {"tera", "terastallize"},
            )
        )
    return CounterfactualCandidate(
        actions[0],
        actions[1],
        str(choice).strip(),
        legal=True,
        legality_mask_hash=legality_mask_hash_value,
    )


@dataclass(frozen=True)
class DenseDecisionTransition:
    """One committed joint action and its next-boundary target."""

    source_state_hash: str
    source_state_id: str | None
    agent_side: str
    agent_candidate: CounterfactualCandidate
    opponent_candidate: CounterfactualCandidate
    future_seed: Any
    agent_policy_id: str
    opponent_policy_id: str
    before_boundary: Mapping[str, Any]
    after_boundary: Mapping[str, Any]
    target: Mapping[str, Any]
    before_state_hash: str
    after_state_hash: str
    simulator_commit: str
    simulator_dist_sha256: str | None = None
    feature_contract_sha256: str | None = None
    typed_vocab_sha256: str | None = None
    team_provenance: Mapping[str, Any] | None = None
    comparable: bool = True
    replay_key: str | None = None
    agent_semantic: Mapping[str, Any] | None = None
    opponent_semantic: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.agent_side not in {"p1", "p2"}:
            raise ValueError("agent_side must be p1 or p2")
        if self.agent_candidate is None or self.opponent_candidate is None:
            raise ValueError("dense transition requires both side candidates")
        if not self.source_state_hash or not self.before_state_hash or not self.after_state_hash:
            raise ValueError("dense transition hashes are required")
        if str(self.target.get("target_contract_sha256")) != dense_target_contract_hash():
            raise ValueError("dense transition target contract hash mismatch")
        if int(self.target.get("schema_version", 0)) != DENSE_TARGET_SCHEMA_VERSION:
            raise ValueError("dense transition target schema version mismatch")
        if str(self.target.get("agent_side") or self.agent_side) != self.agent_side:
            raise ValueError("dense transition target agent side mismatch")
        before = dict(self.before_boundary)
        after = dict(self.after_boundary)
        if before.get("request_type") == "wait":
            raise ValueError("dense transition source must be at an agent decision boundary")
        if not isinstance(self.team_provenance, (Mapping, type(None))):
            raise ValueError("team_provenance must be a mapping when supplied")
        for name, payload in (("agent_semantic", self.agent_semantic), ("opponent_semantic", self.opponent_semantic)):
            if payload is not None and not isinstance(payload, Mapping):
                raise ValueError(f"{name} must be a mapping when supplied")

    @property
    def opponent_side(self) -> str:
        return "p2" if self.agent_side == "p1" else "p1"

    @property
    def joint_action_key(self) -> tuple[int, int, str, int, int, str]:
        return (
            self.agent_candidate.slot0,
            self.agent_candidate.slot1,
            self.agent_candidate.choice,
            self.opponent_candidate.slot0,
            self.opponent_candidate.slot1,
            self.opponent_candidate.choice,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": DENSE_TRANSITION_SCHEMA_VERSION,
            "artifact_kind": DENSE_ARTIFACT_KIND,
            "target_contract_sha256": dense_target_contract_hash(),
            "source_state_hash": self.source_state_hash,
            "source_state_id": self.source_state_id,
            "agent_side": self.agent_side,
            "agent_candidate": self.agent_candidate.to_dict(),
            "opponent_candidate": self.opponent_candidate.to_dict(),
            "future_seed": _json_safe(self.future_seed),
            "agent_policy_id": self.agent_policy_id,
            "opponent_policy_id": self.opponent_policy_id,
            "before_boundary": _json_safe(self.before_boundary),
            "after_boundary": _json_safe(self.after_boundary),
            "target": _json_safe(self.target),
            "before_state_hash": self.before_state_hash,
            "after_state_hash": self.after_state_hash,
            "simulator_commit": self.simulator_commit,
            "simulator_dist_sha256": self.simulator_dist_sha256,
            "feature_contract_sha256": self.feature_contract_sha256,
            "typed_vocab_sha256": self.typed_vocab_sha256,
            "team_provenance": _json_safe(self.team_provenance),
            "comparable": bool(self.comparable),
            "replay_key": self.replay_key,
            "agent_semantic": _json_safe(self.agent_semantic),
            "opponent_semantic": _json_safe(self.opponent_semantic),
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "DenseDecisionTransition":
        if int(value.get("schema_version", 0)) != DENSE_TRANSITION_SCHEMA_VERSION:
            raise ValueError("unsupported dense transition schema version")
        if value.get("artifact_kind") not in {None, DENSE_ARTIFACT_KIND}:
            raise ValueError("unexpected dense transition artifact kind")
        target = value.get("target")
        if not isinstance(target, Mapping):
            raise ValueError("dense transition target must be an object")
        return cls(
            source_state_hash=str(value.get("source_state_hash") or ""),
            source_state_id=value.get("source_state_id"),
            agent_side=str(value.get("agent_side") or "p1"),
            agent_candidate=CounterfactualCandidate.from_dict(value["agent_candidate"]),
            opponent_candidate=CounterfactualCandidate.from_dict(value["opponent_candidate"]),
            future_seed=value.get("future_seed"),
            agent_policy_id=str(value.get("agent_policy_id") or ""),
            opponent_policy_id=str(value.get("opponent_policy_id") or ""),
            before_boundary=dict(value.get("before_boundary") or {}),
            after_boundary=dict(value.get("after_boundary") or {}),
            target=dict(target),
            before_state_hash=str(value.get("before_state_hash") or ""),
            after_state_hash=str(value.get("after_state_hash") or ""),
            simulator_commit=str(value.get("simulator_commit") or ""),
            simulator_dist_sha256=value.get("simulator_dist_sha256"),
            feature_contract_sha256=value.get("feature_contract_sha256"),
            typed_vocab_sha256=value.get("typed_vocab_sha256"),
            team_provenance=value.get("team_provenance") if isinstance(value.get("team_provenance"), Mapping) else None,
            comparable=bool(value.get("comparable", True)),
            replay_key=value.get("replay_key"),
            agent_semantic=value.get("agent_semantic") if isinstance(value.get("agent_semantic"), Mapping) else None,
            opponent_semantic=value.get("opponent_semantic") if isinstance(value.get("opponent_semantic"), Mapping) else None,
        )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_dense_artifact(
    out_dir: Path,
    transitions: Iterable[DenseDecisionTransition],
    sources: Iterable[CounterfactualSource],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Write sources, transitions, and a hash-bound manifest."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_map: dict[str, CounterfactualSource] = {}
    for source in sources:
        if source.source_state_hash in source_map and source_map[source.source_state_hash] != source:
            raise ValueError(f"duplicate source hash with different packets: {source.source_state_hash}")
        source_map[source.source_state_hash] = source
    transition_list = list(transitions)
    for transition in transition_list:
        if transition.source_state_hash not in source_map:
            raise ValueError(f"transition references missing source {transition.source_state_hash}")
    sources_path = out_dir / "sources.jsonl"
    transitions_path = out_dir / "transitions.jsonl"
    with sources_path.open("w", encoding="utf-8") as handle:
        for source in sorted(source_map.values(), key=lambda item: item.source_state_hash):
            handle.write(json.dumps(source.to_dict(), ensure_ascii=False) + "\n")
    with transitions_path.open("w", encoding="utf-8") as handle:
        for transition in transition_list:
            handle.write(json.dumps(transition.as_dict(), ensure_ascii=False) + "\n")
    metadata_payload = dict(metadata or {})
    manifest = {
        "schema_version": DENSE_TRANSITION_SCHEMA_VERSION,
        "artifact_kind": DENSE_ARTIFACT_KIND,
        "created_at_utc": metadata_payload.pop("created_at_utc", None),
        "target_contract": DENSE_TARGET_CONTRACT,
        "target_contract_sha256": dense_target_contract_hash(),
        "source_schema_version": COUNTERFACTUAL_ARTIFACT_SCHEMA_VERSION,
        "source_count": len(source_map),
        "transition_count": len(transition_list),
        "sources": sources_path.name,
        "transitions": transitions_path.name,
        "sources_sha256": _sha256_file(sources_path),
        "transitions_sha256": _sha256_file(transitions_path),
        **_json_safe(metadata_payload),
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def load_dense_artifact(path: Path) -> tuple[dict[str, Any], dict[str, CounterfactualSource], list[DenseDecisionTransition]]:
    """Reload and validate a dense artifact without a hand-authored index."""

    path = Path(path)
    manifest_path = path if path.is_file() else path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("artifact_kind") != DENSE_ARTIFACT_KIND:
        raise ValueError("not a dense decision-transition artifact")
    if manifest.get("target_contract_sha256") != dense_target_contract_hash():
        raise ValueError("dense artifact target contract mismatch")
    root = manifest_path.parent
    sources_path = root / str(manifest.get("sources", "sources.jsonl"))
    transitions_path = root / str(manifest.get("transitions", "transitions.jsonl"))
    if manifest.get("sources_sha256") and _sha256_file(sources_path) != manifest["sources_sha256"]:
        raise ValueError("dense sources hash mismatch")
    if manifest.get("transitions_sha256") and _sha256_file(transitions_path) != manifest["transitions_sha256"]:
        raise ValueError("dense transitions hash mismatch")
    sources: dict[str, CounterfactualSource] = {}
    with sources_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                source = CounterfactualSource.from_dict(json.loads(line))
                if source.source_state_hash in sources and sources[source.source_state_hash] != source:
                    raise ValueError("duplicate dense source hash")
                sources[source.source_state_hash] = source
    transitions: list[DenseDecisionTransition] = []
    with transitions_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            transition = DenseDecisionTransition.from_dict(json.loads(line))
            if transition.source_state_hash not in sources:
                raise ValueError(f"dense transition source is missing: {transition.source_state_hash}")
            transitions.append(transition)
    if int(manifest.get("source_count", len(sources))) != len(sources):
        raise ValueError("dense source count mismatch")
    if int(manifest.get("transition_count", len(transitions))) != len(transitions):
        raise ValueError("dense transition count mismatch")
    return manifest, sources, transitions
