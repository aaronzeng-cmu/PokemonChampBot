"""A.6 logs-only policy source: Frida journal -> private clone, OCR stays diagnostic."""
from __future__ import annotations

import copy
import hashlib
import json
import lzma
import re
import time
from pathlib import Path
from typing import Any, Mapping

from poke_env.data import to_id_str

from src.core.data.roster_profile import roster_species_key
from src.core.data.species_forms import (
    public_form_base,
    resolve_public_form,
    resolve_public_form_from_types,
)
from src.cv_bridge.battle_format import format_id_from_world, player_position_slots
from config.regulation import REGULATION
from src.cv_bridge.direct_battle_log import parse_direct_log_event
from src.cv_bridge.direct_field_review import effect_review, remaining_turns_candidate
from src.cv_bridge.direct_observation import (
    DirectObservationAdapter,
    normalize_pokemon_icon_candidate,
)
from src.cv_bridge.direct_opponent_text import (
    OpponentSlot,
    OpponentTextField,
    _TERRAIN_SEEDS,
    public_species,
    species_can_unburden,
)
from src.cv_bridge.direct_preview_identity import PreviewIdentityCache
from src.cv_bridge.direct_text import plain_text
from src.cv_bridge.direct_tracker_ingest import ClockMode, DirectTrackerShadowAdapter

_STAGE_TO_BOOST = {
    "attack": "atk",
    "defense": "def",
    "special_attack": "spa",
    "special_defense": "spd",
    "speed": "spe",
    "accuracy": "accuracy",
    "evasion": "evasion",
    "atk": "atk",
    "def": "def",
    "spa": "spa",
    "spd": "spd",
    "spe": "spe",
}

_INGEST_KINDS = frozenset({
    "battle_ui_graph_candidate",
    "battle_world_graph_candidate",
    "battle_world_graph_partial",
    "battle_world_graph_unavailable",
    "battle_world_graph_root_invalidated",
    "ui_text_candidate",
    "detached",
    "finished",
    "operator_stop",
    "interrupted",
    "error",
    "integrity_failed",
    "sequence_gap",
    "overflow",
    "storage_limit",
    "agent_error",
    "invalid_message",
    "host_error",
    "cleanup_error",
})

_TEXT_GAP_KINDS = frozenset({
    "sequence_gap",
    "overflow",
    "storage_limit",
    "agent_error",
    "invalid_message",
    "host_error",
    "cleanup_error",
    "detached",
})

_POLICY_LOG_KINDS = frozenset({
    "battle_ui_graph_candidate",
    "battle_world_graph_candidate",
    "battle_world_graph_partial",
    "battle_world_graph_unavailable",
    "battle_world_graph_root_invalidated",
})

_DISPLAY_KINDS = frozenset({
    "hud_snapshot_candidate",
    "battle_info_candidate",
    "preview_identity_opened",
    "preview_identity_candidate",
    "preview_identity_closed",
    "preview_identity_unavailable",
})
_POPUP_KIND = "popup_snapshot_candidate"
_FROZEN_VISUAL_KEYS = (
    "format_id",
    "lifecycle_epoch",
    "battle_identity",
    "phase",
    "actives",
    "field",
    "preview",
    "observed_player",
    "world_player_slots",
    "observed_opponent",
    "text_opponent_slots",
    "observed_speed_order",
    "mega_used_sides",
    "world_partial",
    "world_pending",
    "integrity_failed",
    "blockers",
    "fail_closed",
)
_PLACEHOLDER_REVEALED = frozenset({"", "unknown", "ability", "item"})

STALE_ACTIVE_FAINT = "stale_active_faint"
WORLD_GRAPH_UNAVAILABLE = "world_graph_unavailable"
OCR_DIRECT_CONFLICT = "ocr_direct_conflict"
CLONE_INVALIDATED = "clone_invalidated"
RESOLVER_REQUIRES_RESET = "resolver_requires_reset"
INTEGRITY_FAILED = "integrity_failed"
TEXT_EVENT_STREAM_INCOMPLETE = "text_event_stream_incomplete"
_POISON_DECISION_CODES = frozenset({
    CLONE_INVALIDATED,
    RESOLVER_REQUIRES_RESET,
    INTEGRITY_FAILED,
    "sequence_regression",
    "source_time_regression",
    "metadata_fingerprint_mismatch",
    "transport_terminal",
})


def stale_active_faint_blockers(tracker: Any) -> tuple[str, ...]:
    """Native hp==0 on a remembered species that still looks living on-field."""

    memory = getattr(tracker, "_mon_memory", None)
    mons = getattr(getattr(tracker, "state", None), "mons", None)
    if not isinstance(memory, Mapping) or not isinstance(mons, Mapping):
        return ()
    fainted = {
        roster_species_key(mon.species)
        for mon in memory.values()
        if getattr(mon, "species", None)
        and (getattr(mon, "fainted", False) or getattr(mon, "hp", None) == 0)
    }
    blockers: list[str] = []
    for slot in ("p1a", "p1b"):
        mon = mons.get(slot)
        if mon is None or not getattr(mon, "species", None):
            continue
        if roster_species_key(mon.species) not in fainted:
            continue
        if mon.fainted or mon.hp == 0:
            continue
        blockers.append(f"{STALE_ACTIVE_FAINT}:{slot[-1]}")
    return tuple(blockers)


def world_unavailable_blockers(snapshot: Mapping[str, Any] | None) -> tuple[str, ...]:
    """Explicit missing WorldData must not be treated as a clear field."""

    if not isinstance(snapshot, Mapping):
        return ()
    unavailable = snapshot.get("world_unavailable")
    if isinstance(unavailable, Mapping) and unavailable.get("reason"):
        return (WORLD_GRAPH_UNAVAILABLE,)
    world = snapshot.get("world")
    if isinstance(world, Mapping) and world.get("partial"):
        return (WORLD_GRAPH_UNAVAILABLE,)
    return ()


def fail_closed_blockers(*, tracker: Any, snapshot: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    return stale_active_faint_blockers(tracker) + world_unavailable_blockers(snapshot)


def direct_decision_blockers(blockers: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Skip policy when the clone is unsafe or OCR/direct identity disagrees."""

    skipped: list[str] = []
    for code in blockers:
        text = str(code)
        if (
            text.startswith(STALE_ACTIVE_FAINT)
            or text == WORLD_GRAPH_UNAVAILABLE
            or text == OCR_DIRECT_CONFLICT
            or text in _POISON_DECISION_CODES
        ):
            skipped.append(text)
    return tuple(skipped)


def policy_observation_digest(value: Any) -> str | None:
    if value is None:
        return None
    encoded = json.dumps(value, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def mask_true_counts(masks: Any) -> dict[str, int] | None:
    if not isinstance(masks, Mapping):
        return None
    counts: dict[str, int] = {}
    for slot, values in masks.items():
        if isinstance(values, list):
            counts[str(slot)] = sum(1 for item in values if item)
    return counts


def _player_party_from_snapshot(snapshot: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Every player-side name on the native roster. Not a field slot."""

    if not isinstance(snapshot, Mapping):
        return []
    ui = snapshot.get("ui")
    rows = ui.get("native_pokemon") if isinstance(ui, Mapping) else None
    if not isinstance(rows, list):
        return []
    party: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        identity = row.get("identity") if isinstance(row.get("identity"), Mapping) else {}
        if identity.get("side") not in (None, "player"):
            continue
        name = str(identity.get("name") or "").strip()
        key = roster_species_key(name)
        if not key or key in seen:
            continue
        seen.add(key)
        current = row.get("current") if isinstance(row.get("current"), Mapping) else {}
        item: dict[str, Any] = {"species": name}
        if type(current.get("max_hp")) is int:
            item["max_hp"] = current["max_hp"]
        if type(identity.get("team_index")) is int:
            item["team_index"] = identity["team_index"]
        party.append(item)
    party.sort(key=lambda item: item.get("team_index", 99))
    return party


def _observed_player_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    identity = row.get("identity") if isinstance(row.get("identity"), Mapping) else {}
    current = row.get("current") if isinstance(row.get("current"), Mapping) else {}
    hp = current.get("hp")
    max_hp = current.get("max_hp")
    name = identity.get("name") if isinstance(identity.get("name"), str) else ""
    if type(hp) is not int and type(max_hp) is not int and not str(name).strip():
        return None
    return {
        "object": row.get("object"),
        "species": str(name).strip(),
        "hp": hp,
        "max_hp": max_hp,
        "fainted": bool(current.get("fainting")) or hp == 0,
        "types": list(current.get("types") or ()),
        "team_index": identity.get("team_index"),
        "enter_field": current.get("enter_field"),
    }


def _observed_player_from_snapshot(snapshot: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Player Pokémon visible in the UI graph when slot mapping is not applied.

    This is display-only. It does not assign field ``a``/``b``. HUD collection
    order and ``IsEnterField`` may choose which HP rows to show; they are not
    slot labels.
    """

    if not isinstance(snapshot, Mapping):
        return []
    ui = snapshot.get("ui")
    if not isinstance(ui, Mapping):
        return []
    rows = ui.get("native_pokemon")
    if not isinstance(rows, list):
        return []
    by_object: dict[Any, dict[str, Any]] = {}
    observed: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        item = _observed_player_row(row)
        if item is None:
            continue
        observed.append(item)
        object_id = item.get("object")
        if object_id:
            by_object[object_id] = item
    hud = ui.get("hud_player_pokemon_candidates")
    hud_ordered: list[dict[str, Any]] = []
    if isinstance(hud, list):
        for hud_row in hud:
            if not isinstance(hud_row, Mapping):
                continue
            match = by_object.get(hud_row.get("pokemon_object"))
            if match is not None:
                hud_ordered.append(match)
    if 1 <= len(hud_ordered) <= 2:
        return hud_ordered
    entered = [item for item in observed if item.get("enter_field") is True]
    if 1 <= len(entered) <= 2:
        return entered
    if 1 <= len(observed) <= 2:
        return observed
    return []


_OBJECT_RE = re.compile(r"0x[0-9a-fA-F]+")


def _valid_object_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_OBJECT_RE.fullmatch(value))


def _local_world_objects(world: Mapping[str, Any]) -> set[str]:
    objects: set[str] = set()
    for team in world.get("teams") or ():
        if not isinstance(team, Mapping) or team.get("local_player_candidate") is not True:
            continue
        for row in team.get("pokemon") or ():
            if not isinstance(row, Mapping) or row.get("expanded") is not True:
                continue
            object_id = row.get("object")
            if _valid_object_id(object_id):
                objects.add(object_id)
    return objects


def _world_player_slots_from_snapshot(
    snapshot: Mapping[str, Any] | None, *, format_id: str = REGULATION.doubles_format
) -> dict[str, dict[str, Any]]:
    """Display-only player slots from reviewed native world array positions.

    Occupants must be local expanded TeamData objects. Names are not assigned
    here. HUD collection index is not used.
    """

    if not isinstance(snapshot, Mapping):
        return {}
    ui = snapshot.get("ui") if isinstance(snapshot.get("ui"), Mapping) else {}
    world = ui.get("native_world_candidate")
    if not isinstance(world, Mapping):
        world = snapshot.get("world") if isinstance(snapshot.get("world"), Mapping) else None
    if not isinstance(world, Mapping) or world.get("partial") is True:
        return {}
    if world.get("truncated") is True or world.get("state_authority") is True:
        return {}
    local_objects = _local_world_objects(world)
    native_by_object: dict[str, Mapping[str, Any]] = {}
    for row in ui.get("native_pokemon") or ():
        if not isinstance(row, Mapping):
            continue
        object_id = row.get("object")
        if _valid_object_id(object_id):
            native_by_object[object_id] = row
            local_objects.add(object_id)
    if not local_objects:
        return {}
    sides = world.get("sides")
    if not isinstance(sides, list) or len(sides) != 2:
        return {}
    local_sides: list[dict[int, Mapping[str, Any]]] = []
    for side in sides:
        if not isinstance(side, Mapping):
            return {}
        by_index: dict[int, Mapping[str, Any]] = {}
        for row in side.get("positions") or ():
            if not isinstance(row, Mapping):
                continue
            array_index = row.get("array_index")
            if type(array_index) is int:
                by_index[array_index] = row
        occupants = {
            row.get("registered_pokemon_object")
            for row in by_index.values()
            if row.get("registered_pokemon_object") in local_objects
        }
        if occupants:
            local_sides.append(by_index)
    if len(local_sides) != 1:
        return {}
    by_index = local_sides[0]
    if set(by_index) != {0, 1, 2}:
        return {}
    positions = player_position_slots(format_id)
    if not positions:
        return {}
    unused = set(by_index) - set(positions)
    if any(by_index[index].get("registered_pokemon_object") in local_objects for index in unused):
        return {}
    slots: dict[str, dict[str, Any]] = {}
    seen: set[str] = set()
    for array_index, label in positions.items():
        row = by_index.get(array_index)
        if not isinstance(row, Mapping):
            continue
        registered = row.get("registered_pokemon_object")
        last_registered = row.get("last_registered_pokemon_object")
        if last_registered and registered and last_registered != registered:
            continue
        if row.get("validation") != "current" or not _valid_object_id(registered):
            continue
        if registered not in local_objects or registered in seen:
            continue
        native = native_by_object.get(registered) or {}
        current = native.get("current") if isinstance(native.get("current"), Mapping) else {}
        identity = native.get("identity") if isinstance(native.get("identity"), Mapping) else {}
        name = identity.get("name") if isinstance(identity.get("name"), str) else ""
        hp = current.get("hp")
        max_hp = current.get("max_hp")
        if type(hp) is not int or type(max_hp) is not int:
            continue
        payload = {
            "object": registered,
            "species": name.strip(),
            "hp": hp,
            "max_hp": max_hp,
            "fainted": bool(current.get("fainting")) or hp == 0,
            "types": list(current.get("types") or ()),
        }
        boosts = _nonzero_boosts(current.get("stat_stages"))
        if boosts:
            payload["boosts"] = boosts
        ability = current.get("ability_name_candidate")
        if isinstance(ability, str) and ability.strip():
            payload["ability"] = to_id_str(ability)
        status = current.get("status")
        if isinstance(status, str) and status.strip() and status.strip().lower() not in {"none", "0"}:
            payload["status"] = status
        if current.get("mega_mode") is True:
            payload["mega"] = True
        slots[label] = payload
        seen.add(registered)
    return slots


def _slot_labels(format_id: str) -> tuple[str, ...]:
    return tuple(player_position_slots(format_id).values())


def _complete_world_slots(
    slots: Mapping[str, Any] | None, *, format_id: str = REGULATION.doubles_format
) -> bool:
    labels = _slot_labels(format_id)
    if not labels or not isinstance(slots, Mapping) or set(slots) != set(labels):
        return False
    for label in labels:
        row = slots.get(label)
        if not isinstance(row, Mapping):
            return False
        if not _valid_object_id(row.get("object")):
            return False
        if type(row.get("hp")) is not int or type(row.get("max_hp")) is not int:
            return False
    return True


def _named_world_slots(
    slots: Mapping[str, Any] | None, *, format_id: str = REGULATION.doubles_format
) -> bool:
    return _complete_world_slots(slots, format_id=format_id) and all(
        str(slots[label].get("species") or "").strip() for label in _slot_labels(format_id)
    )


def _usable_world_slots(slots: Mapping[str, Any] | None) -> bool:
    """True when at least one named player occupant is still latched."""

    if not isinstance(slots, Mapping):
        return False
    for label in ("A", "B"):
        row = slots.get(label)
        if not isinstance(row, Mapping):
            continue
        if not _valid_object_id(row.get("object")):
            continue
        if type(row.get("hp")) is not int or type(row.get("max_hp")) is not int:
            continue
        if str(row.get("species") or "").strip():
            return True
    return False


def _world_object_ids(slots: Mapping[str, Any] | None) -> frozenset[str]:
    if not isinstance(slots, Mapping):
        return frozenset()
    ids: set[str] = set()
    for label in ("A", "B"):
        row = slots.get(label)
        if isinstance(row, Mapping) and _valid_object_id(row.get("object")):
            ids.add(str(row["object"]))
    return frozenset(ids)


def _world_species_keys(slots: Mapping[str, Any] | None) -> frozenset[str]:
    if not isinstance(slots, Mapping):
        return frozenset()
    keys: set[str] = set()
    for label in ("A", "B"):
        row = slots.get(label)
        if not isinstance(row, Mapping):
            continue
        key = _species_key(row.get("species"))
        if key:
            keys.add(key)
    return frozenset(keys)


def _copy_world_slot_row(row: Mapping[str, Any]) -> dict[str, Any]:
    copied = dict(row)
    if isinstance(copied.get("types"), list):
        copied["types"] = list(copied["types"])
    if isinstance(copied.get("boosts"), Mapping):
        copied["boosts"] = dict(copied["boosts"])
    return copied


def _copy_world_slots(slots: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    copied: dict[str, dict[str, Any]] = {}
    for label in ("A", "B"):
        row = slots.get(label)
        if isinstance(row, Mapping):
            copied[label] = _copy_world_slot_row(row)
    return copied


def _carry_world_slot_fields(row: dict[str, Any], old: Mapping[str, Any] | None) -> dict[str, Any]:
    if not isinstance(old, Mapping):
        return row
    if not str(row.get("species") or "").strip() and old.get("species"):
        row["species"] = old.get("species")
        if not row.get("types"):
            row["types"] = list(old.get("types") or ())
    if not row.get("ability") and old.get("ability"):
        row["ability"] = old["ability"]
    if old.get("item_absent") is True:
        row.pop("item", None)
        row["item_absent"] = True
    elif not row.get("item") and old.get("item"):
        row["item"] = old["item"]
    if not row.get("boosts") and old.get("boosts"):
        row["boosts"] = dict(old["boosts"])
    if old.get("mega") and not row.get("mega"):
        row["mega"] = True
    return row


def _nonzero_boosts(raw: Any) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, int] = {}
    for key, value in raw.items():
        mapped = _STAGE_TO_BOOST.get(str(key))
        if mapped is None or type(value) is not int or value == 0:
            continue
        out[mapped] = max(-6, min(6, value))
    return out


def _field_effect_payload(effect_id: str, *, turns: Any = None, note: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {"id": effect_id}
    if type(turns) is int:
        payload["turns"] = turns
    if note:
        payload["notes"] = (note,)
    return payload


def _merge_inferred_field(
    field: Mapping[str, Any] | None,
    inferred: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Prefer subtitle field when native weather/terrain IDs are empty or disagree."""

    out: dict[str, Any] = dict(field or {})
    if not isinstance(inferred, Mapping):
        return out
    if inferred.get("weather_seen"):
        weather = inferred.get("weather")
        if isinstance(weather, str) and weather:
            out["weather"] = _field_effect_payload(
                weather,
                turns=inferred.get("weather_remaining_turns"),
                note="subtitle",
            )
        else:
            out.pop("weather", None)
    if inferred.get("terrain_seen"):
        terrain = inferred.get("terrain")
        if isinstance(terrain, str) and terrain:
            out["terrain"] = _field_effect_payload(
                terrain,
                turns=inferred.get("terrain_remaining_turns"),
                note="subtitle",
            )
        else:
            out.pop("terrain", None)
    if inferred.get("trick_room_seen"):
        if inferred.get("trick_room") is True:
            out["trick_room"] = _field_effect_payload(
                "trickroom",
                turns=inferred.get("trick_room_remaining_turns"),
                note="subtitle",
            )
        else:
            out.pop("trick_room", None)
    for row in inferred.get("side_conditions") or ():
        if not isinstance(row, Mapping):
            continue
        condition = row.get("condition")
        owner = row.get("owner")
        remaining = row.get("remaining_turns")
        if not isinstance(condition, str) or type(remaining) is not int:
            continue
        bucket_key = "us_side" if owner == "player" else "them_side" if owner == "opponent" else ""
        if not bucket_key:
            continue
        bucket = dict(out.get(bucket_key) or {})
        bucket[condition] = remaining
        out[bucket_key] = bucket
    return out


def _prefer_native_terrain_duration(
    field: Mapping[str, Any],
    world: Mapping[str, Any] | None,
    inferred: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Use a reviewed public world effect's own lifespan clock when present."""

    out = dict(field)
    if not isinstance(world, Mapping) or world.get("partial") or world.get("truncated"):
        return out
    if isinstance(inferred, Mapping) and inferred.get("terrain_seen") and not inferred.get("terrain"):
        return out
    rows = world.get("world_effects")
    if not isinstance(rows, list):
        return out
    terrains: list[tuple[str, int]] = []
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        review = effect_review(row.get("effect_md_id_candidate"))
        if not review or review.get("kind") != "terrain":
            continue
        remaining = remaining_turns_candidate(
            row.get("life_span_turn_candidate"), row.get("elapsed_turn_candidate"),
        )
        if remaining is not None:
            terrains.append((review["name"], remaining))
    if len(terrains) == 1:
        name, remaining = terrains[0]
        inferred_name = inferred.get("terrain") if isinstance(inferred, Mapping) else None
        if not inferred_name or inferred_name == name:
            out["terrain"] = _field_effect_payload(name, turns=remaining, note="native_world_effect")
    return out


def _clone_active_payload(mon: Any) -> dict[str, Any] | None:
    species = getattr(mon, "species", None)
    if not species:
        return None
    payload: dict[str, Any] = {
        "species": species,
        "hp": getattr(mon, "hp", None),
        "max_hp": getattr(mon, "max_hp", None),
        "fainted": bool(getattr(mon, "fainted", False)),
    }
    boosts = _nonzero_boosts(getattr(mon, "boosts", None))
    if boosts:
        payload["boosts"] = boosts
    if getattr(mon, "ability_revealed", False) and getattr(mon, "ability", None):
        payload["ability"] = mon.ability
    if getattr(mon, "item_revealed", False) and getattr(mon, "item", None):
        payload["item"] = mon.item
    status = getattr(mon, "status", None)
    if status:
        payload["status"] = status
    if getattr(mon, "mega", False):
        payload["mega"] = True
    moves = [str(move) for move in (getattr(mon, "moves", None) or []) if move]
    if moves:
        payload["moves"] = moves
    return payload


def _species_key(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        return ""
    resolved = public_species(name)
    return public_form_base(roster_species_key(resolved[0] if resolved else name))


def _usable_revealed_name(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text or to_id_str(text) in _PLACEHOLDER_REVEALED:
        return ""
    return text


def _merge_player_payloads(
    world: Mapping[str, Any],
    clone_by_label: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """World array-index A/B is identity. Clone extras join by species, never by slot."""

    clone_by_species: dict[str, Mapping[str, Any]] = {}
    for payload in clone_by_label.values():
        key = _species_key(payload.get("species") if isinstance(payload, Mapping) else None)
        if key:
            clone_by_species[key] = payload
    out: dict[str, dict[str, Any]] = {}
    for label in ("A", "B"):
        row = world.get(label)
        if not isinstance(row, Mapping):
            continue
        payload: dict[str, Any] = {
            "species": row.get("species"),
            "hp": row.get("hp"),
            "max_hp": row.get("max_hp"),
            "fainted": bool(row.get("fainted")),
        }
        if row.get("types"):
            payload["types"] = list(row["types"])
        if row.get("boosts"):
            payload["boosts"] = dict(row["boosts"])
        if row.get("ability"):
            payload["ability"] = row["ability"]
        if row.get("status"):
            payload["status"] = row["status"]
        if row.get("item"):
            payload["item"] = row["item"]
        if row.get("item_absent") is True:
            payload["item_absent"] = True
        if row.get("volatiles"):
            payload["volatiles"] = list(row["volatiles"])
        if row.get("mega"):
            payload["mega"] = True
        extra = clone_by_species.get(_species_key(row.get("species")))
        if extra:
            for key in ("item", "ability", "status"):
                if key == "item" and payload.get("item_absent") is True:
                    continue
                if not payload.get(key) and extra.get(key):
                    payload[key] = extra[key]
            if extra.get("mega"):
                payload["mega"] = True
            if not payload.get("boosts") and extra.get("boosts"):
                payload["boosts"] = dict(extra["boosts"])
            if extra.get("moves") and not payload.get("moves"):
                payload["moves"] = list(extra["moves"])
        out[label] = payload
    return out


_ORDER_CONFOUNDING_MOVES = frozenset(
    {
        "afteryou",
        "firepledge",
        "grasspledge",
        "instruct",
        "quash",
        "round",
        "shelltrap",
        "waterpledge",
    }
)


def _move_priority(move_id: str) -> int | None:
    """Static priority only when move/ability ordering cannot plausibly alter it."""

    if not move_id:
        return None
    try:
        from poke_env.data import GenData

        entry = GenData.from_gen(9).moves.get(to_id_str(move_id))
    except Exception:
        return None
    if not isinstance(entry, Mapping):
        return None
    # Status moves may be changed by Prankster or Mycelium Might; Flying moves
    # by Gale Wings; healing/draining moves by Triage.  Dynamic move callbacks
    # (for example Grassy Glide) and explicit action-reordering moves are also
    # not safe Speed evidence without a full event context.
    flags = entry.get("flags") if isinstance(entry.get("flags"), Mapping) else {}
    if (
        str(entry.get("category") or "").lower() == "status"
        or str(entry.get("type") or "").lower() == "flying"
        or bool(entry.get("drain"))
        or bool(flags.get("heal"))
        or entry.get("onModifyPriority") is not None
        or move_id in _ORDER_CONFOUNDING_MOVES
    ):
        return None
    value = entry.get("priority")
    return int(value or 0)


class _ObservedSpeedOrder:
    """Equal-priority move order as effective-Speed facts for later boards."""

    def __init__(self) -> None:
        self.facts: list[dict[str, Any]] = []
        self._pending: tuple[str, int, dict[str, Any], int | None] | None = None
        self._moved_this_round: set[str] = set()
        self._turn: int | None = None

    def reset(self) -> None:
        self.facts = []
        self._pending = None
        self._moved_this_round.clear()
        self._turn = None

    def clear_pending(self) -> None:
        self._pending = None
        self._moved_this_round.clear()

    def observe_move(
        self,
        event: Mapping[str, Any],
        *,
        trick_room: bool,
        mods: Mapping[str, Any] | None = None,
        turn: int | None = None,
    ) -> None:
        species = None
        for key in ("user_name", "user"):
            if isinstance(event.get(key), str):
                species = public_species(event.get(key))
                if species is not None:
                    break
        move_id = to_id_str(str(event.get("move") or ""))
        priority = _move_priority(move_id)
        if species is None or priority is None:
            self._pending = None
            return
        if turn is not None and turn != self._turn:
            self._pending = None
            self._moved_this_round.clear()
            self._turn = turn
        key = roster_species_key(species[0])
        if key in self._moved_this_round:
            self._pending = None
            self._moved_this_round.clear()
        context = {
            "boost": int((mods or {}).get("boost") or 0),
            "tailwind": bool((mods or {}).get("tailwind")),
            "paralyzed": bool((mods or {}).get("paralyzed")),
        }
        if self._pending is not None:
            prev_key, prev_pri, prev_mods, prev_turn = self._pending
            if prev_pri == priority and prev_key != key:
                if trick_room:
                    faster, slower = key, prev_key
                    faster_mods, slower_mods = context, prev_mods
                else:
                    faster, slower = prev_key, key
                    faster_mods, slower_mods = prev_mods, context
                fact = {
                    "faster": faster,
                    "slower": slower,
                    "trick_room": bool(trick_room),
                    "faster_boost": int(faster_mods.get("boost") or 0),
                    "slower_boost": int(slower_mods.get("boost") or 0),
                    "faster_tailwind": bool(faster_mods.get("tailwind")),
                    "slower_tailwind": bool(slower_mods.get("tailwind")),
                    "faster_paralyzed": bool(faster_mods.get("paralyzed")),
                    "slower_paralyzed": bool(slower_mods.get("paralyzed")),
                    # Move order alone cannot distinguish a genuine outspeed
                    # from winning an equal-Speed tie.
                    "strict": False,
                    # Subtitle sampling is not a complete event stream.  The
                    # native world clock is the minimum evidence that prevents
                    # two moves from adjacent turns becoming one hard fact.
                    "trusted": turn is not None and prev_turn == turn,
                    "evidence_id": (
                        f"world_turn:{turn}:move_order:{prev_key}>{key}"
                        if turn is not None and prev_turn == turn
                        else f"text_move_order_unanchored:{prev_key}>{key}"
                    ),
                    "confounders": (
                        []
                        if turn is not None and prev_turn == turn
                        else ["turn_boundary_unverified"]
                    ),
                }
                if fact not in self.facts:
                    self.facts.append(fact)
        self._pending = (key, priority, context, turn)
        self._moved_this_round.add(key)


def _subtitle_event_from_row(row: Mapping[str, Any]) -> dict[str, Any] | None:
    payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
    raw = payload.get("text")
    if not isinstance(raw, str) or not raw:
        return None
    text = plain_text(raw)
    if not text:
        return None
    return parse_direct_log_event(text)


def _merge_world_player_slots(
    previous: Mapping[str, Any] | None,
    current: Mapping[str, Any] | None,
    *,
    format_id: str = REGULATION.doubles_format,
) -> dict[str, dict[str, Any]]:
    """Keep the last named occupants when a later snapshot is incomplete.

    Named occupants win. An unnamed pair with the same objects keeps the names
    and takes the new HP. A switching slot is omitted from ``current`` instead
    of wiping the board; the previous occupant stays until the next complete
    join. Incomplete snapshots never clear a latched pair. Species never copy
    onto a different world object — a new first-turn pair must not inherit
    the previous battle.
    """

    prev = previous if isinstance(previous, Mapping) else {}
    cur = current if isinstance(current, Mapping) else {}
    labels = _slot_labels(format_id)
    prev_ok = _usable_world_slots(prev) or _complete_world_slots(prev, format_id=format_id)
    if not cur:
        return _copy_world_slots(prev) if prev_ok else {}
    if _named_world_slots(cur, format_id=format_id):
        copied = _copy_world_slots(cur)
        if _complete_world_slots(prev, format_id=format_id):
            old_by_object = {
                prev[label]["object"]: prev[label]
                for label in labels
                if isinstance(prev.get(label), Mapping)
            }
            for label in labels:
                row = copied.get(label)
                if not isinstance(row, Mapping):
                    continue
                copied[label] = _carry_world_slot_fields(row, old_by_object.get(row.get("object")))
        return copied
    if not prev_ok:
        return _copy_world_slots(cur)
    merged = _copy_world_slots(prev)
    prev_by_object = {
        row["object"]: row
        for row in merged.values()
        if isinstance(row, Mapping) and _valid_object_id(row.get("object"))
    }
    if _complete_world_slots(cur, format_id=format_id):
        prev_objects = {prev[label]["object"] for label in labels if isinstance(prev.get(label), Mapping)}
        cur_objects = {cur[label]["object"] for label in labels}
        if prev_objects == cur_objects:
            by_object = {prev[label]["object"]: prev[label] for label in labels}
            filled: dict[str, dict[str, Any]] = {}
            for label in labels:
                row = _copy_world_slot_row(cur[label])
                old = by_object.get(row["object"], prev[label])
                filled[label] = _carry_world_slot_fields(row, old)
            return filled
        return _copy_world_slots(cur)
    for label, row in cur.items():
        if label not in labels or not isinstance(row, Mapping):
            continue
        copied = _copy_world_slot_row(row)
        old = prev_by_object.get(copied.get("object"))
        merged[label] = _carry_world_slot_fields(copied, old) if old is not None else copied
    return merged


def _copy_helper_visual(packet: Mapping[str, Any]) -> dict[str, Any]:
    visual: dict[str, Any] = {}
    for key in _FROZEN_VISUAL_KEYS:
        if key in packet:
            visual[key] = copy.deepcopy(packet[key])
    return visual


def _observed_opponent_from_snapshot(snapshot: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Enemy HUD names and percents, plus Battle Info text/types when uniquely named.

    Collection index is not A/B. Opponent PokemonData is not read.
    """

    if not isinstance(snapshot, Mapping):
        return []
    hud = snapshot.get("hud") if isinstance(snapshot.get("hud"), Mapping) else {}
    items = hud.get("items") if isinstance(hud.get("items"), list) else []
    observed: list[dict[str, Any]] = []
    for row in items:
        if not isinstance(row, Mapping) or row.get("side") != "enemy":
            continue
        if row.get("status") != "candidate":
            continue
        name = str(row.get("name") or "").strip()
        if not name:
            continue
        observed.append({
            "species": name,
            "label": name,
            "hp_percent": row.get("hp_percent"),
            "fainted": row.get("hp_percent") == 0,
        })
        if len(observed) == 2:
            break
    info_rows = snapshot.get("info")
    panels = info_rows if isinstance(info_rows, list) else []
    by_name: dict[str, list[Mapping[str, Any]]] = {}
    for panel in panels:
        if not isinstance(panel, Mapping) or panel.get("status") != "candidate":
            continue
        name = str(panel.get("name") or "").strip()
        if not name:
            continue
        by_name.setdefault(name, []).append(panel)
    for row in observed:
        matches = by_name.get(row["species"]) or []
        if len(matches) != 1:
            continue
        panel = matches[0]
        if panel.get("types"):
            row["types"] = list(panel["types"])
        if panel.get("ability_text"):
            row["ability"] = panel["ability_text"]
        if panel.get("item_text"):
            row["item"] = panel["item_text"]
    return observed


def _join_text_opponent_slots(
    slots: Mapping[str, Mapping[str, Any]] | None,
    snapshot: Mapping[str, Any] | None,
) -> dict[str, dict[str, Any]]:
    """Attach unique HUD HP% and Battle Info text onto text-imputed A/B."""

    if not isinstance(slots, Mapping) or not slots:
        return {}
    hud_by: dict[str, list[Mapping[str, Any]]] = {}
    for row in _observed_opponent_from_snapshot(snapshot):
        key = _species_key(row.get("species"))
        if not key:
            continue
        hud_by.setdefault(key, []).append(row)
    unique_hud = {key: rows[0] for key, rows in hud_by.items() if len(rows) == 1}
    info_by: dict[str, list[Mapping[str, Any]]] = {}
    panels = snapshot.get("info") if isinstance(snapshot, Mapping) else None
    for panel in panels or ():
        if not isinstance(panel, Mapping) or panel.get("status") != "candidate":
            continue
        key = _species_key(panel.get("name") if isinstance(panel.get("name"), str) else None)
        if not key:
            continue
        info_by.setdefault(key, []).append(panel)
    unique_info = {key: rows[0] for key, rows in info_by.items() if len(rows) == 1}
    joined: dict[str, dict[str, Any]] = {}
    for label in ("A", "B"):
        slot = slots.get(label)
        if not isinstance(slot, Mapping) or not slot.get("species"):
            continue
        row = dict(slot)
        species_id = _species_key(row.get("species"))
        hud = unique_hud.get(species_id) if species_id else None
        info = unique_info.get(species_id) if species_id else None
        ability = _usable_revealed_name(row.get("ability"))
        item = _usable_revealed_name(row.get("item"))
        item_absent = row.get("item_absent") is True
        if hud is not None:
            if type(hud.get("hp_percent")) is int:
                row["hp_percent"] = hud["hp_percent"]
            if hud.get("types"):
                row["types"] = list(hud["types"])
            if hud.get("fainted"):
                row["fainted"] = True
            if not ability:
                ability = _usable_revealed_name(hud.get("ability"))
            if not item and not item_absent:
                item = _usable_revealed_name(hud.get("item"))
        if info is not None:
            if info.get("types") and "types" not in row:
                row["types"] = list(info["types"])
            if not ability:
                ability = _usable_revealed_name(info.get("ability_text"))
            if not item and not item_absent:
                item = _usable_revealed_name(info.get("item_text"))
        if ability:
            row["ability"] = ability
        elif "ability" in row:
            row.pop("ability", None)
        if item_absent:
            row.pop("item", None)
        elif item:
            row["item"] = item
        elif "item" in row:
            row.pop("item", None)
        alternatives = tuple(row.get("species_candidates") or ())
        if len(alternatives) > 1:
            resolved = resolve_public_form(
                row["species"], ability=row.get("ability"), candidate_forms=alternatives
            )
            if resolved not in alternatives and row.get("types"):
                resolved = resolve_public_form_from_types(row["species"], row["types"])
            if resolved in alternatives:
                row["species"] = resolved
                row.pop("species_candidates", None)
        joined[label] = row
    return joined


def ocr_direct_conflicts(ocr_tracker: Any, direct_tracker: Any) -> list[dict[str, str]]:
    """Species disagreements. Never blended; caller must fail closed."""

    conflicts: list[dict[str, str]] = []
    ocr_mons = getattr(getattr(ocr_tracker, "state", None), "mons", {}) or {}
    direct_mons = getattr(getattr(direct_tracker, "state", None), "mons", {}) or {}
    for slot in ("p1a", "p1b"):
        ocr = getattr(ocr_mons.get(slot), "species", None)
        direct = getattr(direct_mons.get(slot), "species", None)
        if ocr and direct and roster_species_key(ocr) != roster_species_key(direct):
            conflicts.append({"slot": slot, "ocr": ocr, "direct": direct})
    return conflicts


class DirectPolicySource:
    """Consume Frida journal rows into the A.3 private clone. Does not tap."""

    def __init__(self, *, clock_mode: ClockMode = "replay", language: str = "en") -> None:
        from src.battle_helper.localization import validate_language
        self.language = validate_language(language)
        if clock_mode not in ("live", "replay"):
            raise ValueError("clock_mode must be 'live' or 'replay'")
        self.clock_mode = clock_mode
        self._adapter = DirectObservationAdapter()
        self._shadow = DirectTrackerShadowAdapter(
            apply_a3_reviewed_fields=True,
            clock_mode=clock_mode,
        )
        self.applied = 0
        self.packets = 0
        self.last_contract = None
        self.last_snapshot: dict[str, Any] | None = None
        self.last_blockers: tuple[str, ...] = ()
        self.last_eval_ns: int | None = None
        self._opponent_field = OpponentTextField()
        self._preview_identity = PreviewIdentityCache()
        self._latched_world_player_slots: dict[str, dict[str, Any]] = {}
        self._world_slots_current = False
        self._latched_observed_player: list[dict[str, Any]] = []
        self._latched_observed_opponent: list[dict[str, Any]] = []
        self._latched_info: list[Mapping[str, Any]] = []
        self._latched_text_slots: dict[str, dict[str, Any]] = {}
        self._latched_field: dict[str, Any] = {}
        self._skip_display_latch = False
        self._display_frozen = False
        self._frozen_display: dict[str, Any] | None = None
        self._clone_actives_stale = False
        self._player_lead_names: list[str] = []
        self._battle_ui_current = False
        self._match_entered = False
        self._speed_order = _ObservedSpeedOrder()
        self._seen_popup_texts: set[str] = set()
        self._fainted_species: dict[str, set[str]] = {"us": set(), "them": set()}
        self._mega_used_sides: set[str] = set()
        self._mega_battle_identity: str | None = None
        self._latched_player_party: list[dict[str, Any]] = []
        self._replacement_occupants: dict[str, str] = {}
        self._pending_pivot_species: str | None = None
        self._metadata_fingerprint: str | None = None
        self._format_id: str | None = None
        self._format_unverified = True

    @property
    def _display_format_id(self) -> str:
        return self._format_id or REGULATION.doubles_format

    def seed_live_follow(self, *, metadata_fingerprint: str | None, first_sequence: int) -> None:
        """Start at a journal battle boundary after its earlier metadata rows."""

        if self._adapter.hud.sequence != 0 or first_sequence < 1:
            return
        self._adapter.hud.sequence = first_sequence - 1
        self._metadata_fingerprint = metadata_fingerprint
        self._preview_identity.fingerprint = metadata_fingerprint or ""
        self._format_unverified = True

    def _observe_world_format(self, snapshot: Mapping[str, Any] | None) -> None:
        world = snapshot.get("world") if isinstance(snapshot, Mapping) else None
        if not isinstance(world, Mapping) or world.get("partial") is True:
            return
        detected = format_id_from_world(world, metadata_fingerprint=self._metadata_fingerprint)
        if detected is None:
            if self._format_id is not None:
                self._begin_new_battle_display()
            self._format_unverified = True
            self._format_id = None
            return
        if self._format_id is not None and detected != self._format_id:
            self._begin_new_battle_display()
        self._format_id = detected
        self._format_unverified = False
        self._opponent_field.set_format_id(detected)

    @property
    def shadow_tracker(self):
        return self._shadow.shadow_tracker

    def consume_row(self, row: Mapping[str, Any]) -> dict[str, Any] | None:
        from src.cv_bridge.game_language import canonical_game_row
        row = canonical_game_row(row, self.language)
        kind = row.get("kind")
        payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
        if kind == "preview_identity_opened" and payload.get("capture_policy") == "preview_ui_identity_v1":
            self._begin_new_battle_display()
        self._preview_identity.consume(row)
        if kind == "metadata":
            fingerprint = payload.get("sha256")
            if isinstance(fingerprint, str) and fingerprint != self._metadata_fingerprint:
                self._metadata_fingerprint = fingerprint
                self._format_id = None
                self._format_unverified = True
                self._begin_new_battle_display()
        text_gap = kind in _TEXT_GAP_KINDS and not (
            kind == "detached" and payload.get("expected") is True
        )
        if text_gap:
            self._replacement_occupants.clear()
            self._pending_pivot_species = None
            if not self._display_frozen:
                self._opponent_field.invalidate(str(kind))
                self._latched_text_slots = {}
                self._speed_order.reset()
            self._world_slots_current = False
        if kind == "integrity_failed":
            self._opponent_field.invalidate(INTEGRITY_FAILED)
            self._reset_helper_display()
            self._skip_display_latch = True
        elif kind == "battle_world_graph_root_invalidated":
            # Keep the last complete board. Post-match leftover graphs used to
            # clear latches and make the HUD flicker through empty states.
            self._world_slots_current = False
            self._skip_display_latch = True
        elif kind == "battle_ui_graph_unavailable":
            self._battle_ui_current = False
            self._replacement_occupants.clear()
        self._adapter.consume(row)
        captured_ns = row.get("host_monotonic_ns")
        if self.clock_mode == "replay" and type(captured_ns) is int:
            now_ns = captured_ns
        else:
            now_ns = time.monotonic_ns()
        if type(captured_ns) is not int:
            row = {**row, "host_monotonic_ns": now_ns}
            captured_ns = now_ns
        # Observation TTL is journal-relative so HUD/UI/world that share a
        # capture window still combine when live follow drains a backlog.
        # Clone ingest below keeps the live clock so delayed applies expire.
        observation_ns = captured_ns if type(captured_ns) is int else now_ns
        if kind not in _INGEST_KINDS:
            if kind == _POPUP_KIND:
                if not self._display_frozen:
                    self._consume_popup_row(row)
                return None
            if kind not in _DISPLAY_KINDS:
                return None
            snapshot = self._adapter.snapshot(observation_ns)
            self.last_eval_ns = now_ns
            self.last_snapshot = snapshot
            return {
                "sequence": row.get("sequence"),
                "journal_kind": kind,
                "shadow_tracker_applied": False,
                "applied_fields": [],
                "blockers": list(self.last_blockers)[:16],
                "decision_blocked": True,
                "command_ready": False,
                "state_authority": False,
                "tracker_apply_authorized": False,
                "taps_enabled": False,
                "world_unavailable": snapshot.get("world_unavailable"),
            }
        self.last_eval_ns = now_ns
        snapshot = self._adapter.snapshot(observation_ns)
        self.last_snapshot = snapshot
        if kind == "battle_world_graph_candidate":
            self._observe_world_format(snapshot)
        if kind == "battle_ui_graph_candidate":
            self._update_replacement_menu(snapshot)
        self._maybe_unfreeze_display(kind, snapshot)
        if kind == "ui_text_candidate":
            event = _subtitle_event_from_row(row)
            raw = ""
            payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
            if isinstance(payload.get("text"), str):
                raw = plain_text(payload["text"])
            if self._display_frozen and not (
                event is not None and event.get("type") == "sent_out"
            ):
                pass
            else:
                if self._display_frozen and event is not None and event.get("type") == "sent_out":
                    self._begin_new_battle_display()
                self._opponent_field.consume_journal_row(
                    row, player_species=self._player_species_ids()
                )
                if event is not None:
                    self._note_text_event(event, raw_text=raw)
                elif self._is_turn_break_text(raw):
                    self._speed_order.clear_pending()
        packet = {
            "sequence": row.get("sequence"),
            "host_monotonic_ns": now_ns if self.clock_mode == "live" else captured_ns,
            "journal_kind": kind,
            **snapshot,
        }
        if kind == "ui_text_candidate":
            event = _subtitle_event_from_row(row)
            if event is not None:
                packet["event"] = event
        if kind == "integrity_failed":
            packet["integrity_failed"] = True
        contract = self._shadow.consume(
            packet,
            now_ns=now_ns,
            clock_mode=self.clock_mode,
        )
        self.packets += 1
        self.last_contract = contract
        self.last_snapshot = snapshot
        extras = fail_closed_blockers(tracker=self.shadow_tracker, snapshot=snapshot)
        contract_blockers = tuple(contract.blockers) if contract is not None else ()
        self.last_blockers = tuple(dict.fromkeys((*contract_blockers, *extras)))
        if contract.shadow_tracker_applied:
            self.applied += 1
        blocked = bool(direct_decision_blockers(self.last_blockers))
        return {
            "sequence": row.get("sequence"),
            "journal_kind": kind,
            "shadow_tracker_applied": contract.shadow_tracker_applied,
            "applied_fields": list(contract.shadow_applied_fields),
            "blockers": list(self.last_blockers)[:16],
            "decision_blocked": blocked,
            "command_ready": False,
            "state_authority": False,
            "tracker_apply_authorized": False,
            "taps_enabled": False,
            "world_unavailable": snapshot.get("world_unavailable"),
        }

    def ingest_journal(self, events_path: Path) -> dict[str, Any]:
        with events_path.open(encoding="utf-8") as source:
            for line in source:
                if line.strip():
                    self.consume_row(json.loads(line))
        return {
            "packets": self.packets,
            "applied": self.applied,
            "blockers": list(self.last_blockers)[:16],
            "taps_enabled": False,
        }

    def policy_sample(self, ingest_result: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """Compact policy log row. Skip tensors when fail-closed. Does not tap."""

        if ingest_result is None:
            return None
        fail_closed = direct_decision_blockers(self.last_blockers)
        applied = bool(ingest_result.get("shadow_tracker_applied"))
        if ingest_result.get("journal_kind") not in _POLICY_LOG_KINDS:
            return None
        if not applied and not fail_closed:
            return None
        record = {
            "schema_version": 1,
            "sequence": ingest_result.get("sequence"),
            "journal_kind": ingest_result.get("journal_kind"),
            "shadow_tracker_applied": applied,
            "applied_fields": list(ingest_result.get("applied_fields") or [])[:16],
            "blockers": list(self.last_blockers)[:16],
            "fail_closed": list(fail_closed),
            "command_ready": False,
            "state_authority": False,
            "tracker_apply_authorized": False,
            "taps_enabled": False,
            "world_unavailable": ingest_result.get("world_unavailable"),
        }
        if fail_closed:
            record["skipped"] = "direct_fail_closed"
            record["policy"] = None
            return record
        comparison = self._shadow.comparison_snapshot()
        policy = comparison.get("policy") if isinstance(comparison.get("policy"), Mapping) else {}
        record["mons"] = (comparison.get("state") or {}).get("mons")
        record["field"] = comparison.get("field")
        record["policy"] = {
            "observation_shape": policy.get("observation_shape"),
            "observation_sha256": policy_observation_digest(policy.get("observation")),
            "mask_true_counts": mask_true_counts(policy.get("masks")),
            "advance": False,
        }
        return record

    def _reset_helper_display(self) -> None:
        self._preview_identity.clear()
        self._display_frozen = False
        self._frozen_display = None
        self._clone_actives_stale = False
        self._player_lead_names = []
        self._battle_ui_current = False
        self._match_entered = False
        self._latched_world_player_slots = {}
        self._world_slots_current = False
        self._latched_observed_player = []
        self._latched_observed_opponent = []
        self._latched_info = []
        self._latched_text_slots = {}
        self._latched_field = {}
        self._speed_order.reset()
        self._seen_popup_texts.clear()
        self._fainted_species = {"us": set(), "them": set()}
        self._mega_used_sides.clear()
        self._mega_battle_identity = None
        self._latched_player_party = []
        self._replacement_occupants.clear()
        self._pending_pivot_species = None

    def _begin_new_battle_display(self) -> None:
        """Drop the previous match so the next send-out is the live board."""

        self._preview_identity.begin_battle()

        self._display_frozen = False
        self._frozen_display = None
        self._clone_actives_stale = True
        self._player_lead_names = []
        self._skip_display_latch = False
        self._match_entered = False
        self._latched_world_player_slots = {}
        self._world_slots_current = False
        self._latched_observed_player = []
        self._latched_observed_opponent = []
        self._latched_info = []
        self._latched_text_slots = {}
        self._latched_field = {}
        self._speed_order.reset()
        self._seen_popup_texts.clear()
        self._fainted_species = {"us": set(), "them": set()}
        self._mega_used_sides.clear()
        self._mega_battle_identity = None
        self._latched_player_party = []
        self._replacement_occupants.clear()
        self._pending_pivot_species = None
        self._opponent_field.reset()

    def _update_replacement_menu(self, snapshot: Mapping[str, Any]) -> None:
        """Join an active native replacement menu to its observed outgoing slot.

        Timing 2 is reviewed forced replacement. Timing 3 is used only with
        a player pivot-move subtitle, corroborated in the October 1 journal.
        PlayerPokePos is not decoded as A/B: it does not match battle slots.
        """
        self._replacement_occupants.clear()
        ui = snapshot.get("ui") or {}
        if not isinstance(ui, Mapping):
            return
        # Context-menu objects can retain timing after their controller closes.
        # Only the decoder's active, settled switch views establish this hint.
        menu = next((ui.get(key) for key in ("team_screen", "switch_selection")
                     if isinstance(ui.get(key), Mapping)), {})
        timing = menu.get("change_timing_code_candidate")
        if type(timing) is not int or timing not in (2, 3):
            return
        faints = set(self._export_fainted_species()["us"])
        for label, row in self._latched_world_player_slots.items():
            species = roster_species_key(str(row.get("species") or ""))
            if not species:
                continue
            if timing == 2 and (species in faints or row.get("fainted") or row.get("hp") == 0):
                self._replacement_occupants[label] = species
            elif timing == 3 and species == self._pending_pivot_species:
                self._replacement_occupants[label] = species

    def _current_replacement_slots(self) -> list[str]:
        """A changed native occupant closes a preview even before its subtitle."""
        return [label for label, outgoing in self._replacement_occupants.items()
                if roster_species_key(str(self._latched_world_player_slots.get(label, {}).get("species") or "")) == outgoing]

    def _remember_player_party(self, rows: list[dict[str, Any]]) -> None:
        """Keep the latest player roster. A different team drops the old board."""

        if self._display_frozen:
            return
        named: list[dict[str, Any]] = []
        keys: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            key = roster_species_key(str(row.get("species") or ""))
            if not key or key in keys:
                continue
            keys.add(key)
            named.append(dict(row))
        if not keys:
            return
        previous = {
            roster_species_key(str(row.get("species") or ""))
            for row in self._latched_player_party
        }
        previous.discard("")
        if previous and keys.isdisjoint(previous):
            self._begin_new_battle_display()
            self._latched_player_party = named
            return
        if len(keys) >= 4 or not previous:
            self._latched_player_party = named
            return
        merged = {
            roster_species_key(str(row.get("species") or "")): dict(row)
            for row in self._latched_player_party
        }
        for row in named:
            merged[roster_species_key(str(row.get("species") or ""))] = row
        self._latched_player_party = [row for row in merged.values() if row]

    def _maybe_unfreeze_display(self, kind: Any, snapshot: Mapping[str, Any] | None) -> None:
        if kind != "battle_ui_graph_candidate":
            return
        self._battle_ui_current = True
        if not self._display_frozen:
            return
        current = _world_player_slots_from_snapshot(snapshot, format_id=self._display_format_id)
        if not _named_world_slots(current, format_id=self._display_format_id):
            return
        if _world_object_ids(current) == _world_object_ids(self._latched_world_player_slots):
            return
        self._begin_new_battle_display()

    def _compute_match_stage(self) -> str:
        if self._preview_identity.active:
            return "preview"
        if self._display_frozen:
            return "ended"
        if _usable_world_slots(self._latched_world_player_slots):
            self._match_entered = True
            return "battle"
        if self._opponent_field.health().get("field_established"):
            self._match_entered = True
            return "battle"
        snapshot = self.last_snapshot if isinstance(self.last_snapshot, Mapping) else {}
        ui = snapshot.get("ui") if isinstance(snapshot.get("ui"), Mapping) else {}
        phase = ui.get("command_phase_candidate")
        if phase in {"top", "move", "switch", "team_screen"}:
            self._match_entered = True
            return "battle"
        if self._match_entered:
            # Missing UI during animations/dialogs is not a completed result.
            return "battle"
        if self._battle_ui_current:
            return "preview"
        return "waiting"

    def _update_display_latches(self) -> None:
        if self._display_frozen or self._skip_display_latch:
            self._skip_display_latch = False
            return
        snapshot = self.last_snapshot if isinstance(self.last_snapshot, Mapping) else {}
        current_world_slots = _world_player_slots_from_snapshot(
            snapshot, format_id=self._display_format_id
        )
        previous_slots = self._latched_world_player_slots
        previous_objects = _world_object_ids(previous_slots)
        previous_species = _world_species_keys(previous_slots)
        self._world_slots_current = _complete_world_slots(
            current_world_slots, format_id=self._display_format_id
        )
        self._latched_world_player_slots = _merge_world_player_slots(
            previous_slots,
            current_world_slots,
            format_id=self._display_format_id,
        )
        occupants_changed = (
            bool(previous_objects)
            and _complete_world_slots(current_world_slots, format_id=self._display_format_id)
            and _world_object_ids(current_world_slots) != previous_objects
        )
        if occupants_changed:
            self._latched_observed_player = []
            self._clone_actives_stale = True
        observed_player = _observed_player_from_snapshot(snapshot)
        named_observed = [
            dict(row)
            for row in observed_player
            if isinstance(row, Mapping) and str(row.get("species") or "").strip()
        ]
        if named_observed:
            new_species = {_species_key(row.get("species")) for row in named_observed} - {""}
            if not occupants_changed or (new_species and new_species != previous_species):
                self._latched_observed_player = named_observed
        if self._player_lead_names and _complete_world_slots(
            self._latched_world_player_slots, format_id=self._display_format_id
        ):
            for label, name in zip(_slot_labels(self._display_format_id), self._player_lead_names):
                row = self._latched_world_player_slots.get(label)
                if isinstance(row, dict) and not str(row.get("species") or "").strip():
                    row["species"] = name
        observed_opponent = _observed_opponent_from_snapshot(snapshot)
        if observed_opponent:
            self._latched_observed_opponent = [dict(row) for row in observed_opponent]
        info = snapshot.get("info")
        if isinstance(info, list) and any(
            isinstance(panel, Mapping) and panel.get("status") == "candidate" for panel in info
        ):
            self._latched_info = [panel for panel in info if isinstance(panel, Mapping)]
        self._consume_history_identity_candidates(snapshot)
        exported = self._opponent_field.export()
        if isinstance(exported, Mapping) and any(
            isinstance(exported.get(label), Mapping) and exported[label].get("species")
            for label in ("A", "B")
        ):
            self._latched_text_slots = {
                label: dict(row)
                for label, row in exported.items()
                if isinstance(row, Mapping)
            }

    def _consume_history_identity_candidates(self, snapshot: Mapping[str, Any]) -> None:
        """Correlate public history identity with one current text slot by dex number."""

        ui = snapshot.get("ui") if isinstance(snapshot, Mapping) else None
        history = ui.get("history") if isinstance(ui, Mapping) else None
        entries = history.get("entries") if isinstance(history, Mapping) else None
        if history is None or history.get("entries_complete_candidate") is not True:
            return
        if not isinstance(entries, list):
            return
        try:
            from src.battle_helper.dex import get_dex

            dex = get_dex()
        except Exception:
            return
        player = self._player_species_ids()
        for row in entries[-256:]:
            subject = row.get("subject_candidate") if isinstance(row, Mapping) else None
            if not isinstance(subject, Mapping) or subject.get("side") != "opponent":
                continue
            species_no = subject.get("species_no")
            form_id = subject.get("form_id")
            gender_code = subject.get("gender_code")
            is_shiny = subject.get("is_shiny")
            if (
                type(species_no) is not int or not 1 <= species_no <= 2048
                or type(form_id) is not int or not 0 <= form_id <= 255
                or type(gender_code) is not int or not 0 <= gender_code <= 15
                or type(is_shiny) is not bool
            ):
                continue
            matches: list[OpponentSlot] = []
            for slot in self._opponent_field.slots.values():
                if slot is None:
                    continue
                species = dex.species(slot.species)
                if isinstance(species, Mapping) and species.get("num") == species_no:
                    matches.append(slot)
            if len(matches) != 1:
                continue
            candidate = {
                "species_no_candidate": species_no,
                "form_id_candidate": form_id,
                "gender_code_candidate": gender_code,
                "is_shiny_candidate": is_shiny,
                "evidence_basis": "persistent_history_content_public_identity",
                "semantic_mapping_reviewed": False,
                "identity_authority": False,
            }
            self._opponent_field.note_native_identity_candidate(
                {"holder_name": matches[0].label},
                candidate,
                player_species=player,
            )

    def _display_snapshot(self) -> dict[str, Any]:
        snapshot = dict(self.last_snapshot) if isinstance(self.last_snapshot, Mapping) else {}
        if not _observed_opponent_from_snapshot(snapshot) and self._latched_observed_opponent:
            snapshot["hud"] = {
                "items": [
                    {
                        "side": "enemy",
                        "status": "candidate",
                        "name": row.get("species") or row.get("label"),
                        "hp_percent": row.get("hp_percent"),
                    }
                    for row in self._latched_observed_opponent
                    if isinstance(row, Mapping)
                ]
            }
        info = snapshot.get("info")
        if not (isinstance(info, list) and info) and self._latched_info:
            snapshot["info"] = list(self._latched_info)
        return snapshot

    def _player_species_ids(self) -> set[str]:
        ids: set[str] = set()
        slot_rows = self._latched_world_player_slots or _world_player_slots_from_snapshot(
            self.last_snapshot, format_id=self._display_format_id
        )
        for row in slot_rows.values():
            resolved = public_species(row.get("species") if isinstance(row, Mapping) else None)
            if resolved:
                ids.add(resolved[0])
        observed_player = self._latched_observed_player or _observed_player_from_snapshot(
            self.last_snapshot
        )
        for row in observed_player:
            resolved = public_species(row.get("species"))
            if resolved:
                ids.add(resolved[0])
        comparison = self._shadow.comparison_snapshot(include_policy=False)
        mons = (comparison.get("state") or {}).get("mons") or {}
        for slot in ("p1a", "p1b"):
            mon = mons.get(slot)
            name = mon.get("species") if isinstance(mon, Mapping) else getattr(mon, "species", None)
            resolved = public_species(name if isinstance(name, str) else None)
            if resolved:
                ids.add(resolved[0])
        return ids

    def _trick_room_active(self) -> bool:
        field = self._latched_field
        if isinstance(field, Mapping) and field.get("trick_room"):
            return True
        inferred = getattr(self._shadow, "last_inferred_field_effects", None)
        if isinstance(inferred, Mapping) and inferred.get("trick_room") is True:
            return True
        return False

    def _world_turn(self) -> int | None:
        snapshot = self.last_snapshot if isinstance(self.last_snapshot, Mapping) else {}
        world = snapshot.get("world") if isinstance(snapshot.get("world"), Mapping) else {}
        value = world.get("game_elapsed_turns_candidate")
        return value if type(value) is int and value >= 0 else None

    @staticmethod
    def _is_turn_break_text(raw_text: str) -> bool:
        low = raw_text.lower()
        return any(
            fragment in low
            for fragment in (
                "restored a little hp",
                "restored hp using its leftovers",
                "restored hp using its black sludge",
            )
        )

    def _speed_mods_for_species(self, species_key: str, *, is_opponent: bool = False) -> dict[str, Any]:
        field = self._latched_field if isinstance(self._latched_field, Mapping) else {}
        us_tw = bool((field.get("us_side") or {}).get("tailwind"))
        them_tw = bool((field.get("them_side") or {}).get("tailwind"))
        if not is_opponent:
            for row in (self._latched_world_player_slots or {}).values():
                if not isinstance(row, Mapping):
                    continue
                if _species_key(row.get("species")) != species_key:
                    continue
                boosts = row.get("boosts") if isinstance(row.get("boosts"), Mapping) else {}
                status = str(row.get("status") or "").lower()
                return {
                    "boost": int(boosts.get("spe") or 0),
                    "tailwind": us_tw,
                    "paralyzed": status.startswith("par"),
                }
        if is_opponent:
            for slot in self._opponent_field.slots.values():
                if slot is None:
                    continue
                keys = {
                    roster_species_key(slot.species),
                    roster_species_key(slot.current_species or ""),
                }
                if species_key not in keys:
                    continue
                return {
                    "boost": int((slot.boosts or {}).get("spe") or 0),
                    "tailwind": them_tw,
                    "paralyzed": False,
                }
        return {"boost": 0, "tailwind": False, "paralyzed": False}

    def _note_faint(self, event: Mapping[str, Any]) -> None:
        """Remember each faint. Last Respects still counts allies that have switched out."""

        rows = event.get("targets")
        if not isinstance(rows, list) or not rows:
            rows = [event]
        for row in rows:
            if not isinstance(row, Mapping):
                continue
            species = None
            for key in ("target_name", "target"):
                if isinstance(row.get(key), str):
                    resolved = public_species(row.get(key))
                    if resolved:
                        species = resolved[0]
                        break
            if not species:
                continue
            side = "them" if row.get("is_opponent") is True else "us"
            token = roster_species_key(species) or species
            self._fainted_species.setdefault(side, set()).add(token)

    def _export_fainted_species(self) -> dict[str, list[str]]:
        us = set(self._fainted_species.get("us") or ())
        them = set(self._fainted_species.get("them") or ())
        for row in (self._latched_world_player_slots or {}).values():
            if not isinstance(row, Mapping):
                continue
            if row.get("fainted") is True or row.get("hp") == 0:
                token = _species_key(row.get("species"))
                if token:
                    us.add(token)
        for slot in self._opponent_field.slots.values():
            if slot is not None and slot.fainted:
                token = roster_species_key(slot.species)
                if token:
                    them.add(token)
        return {"us": sorted(us), "them": sorted(them)}

    def _note_text_event(self, event: Mapping[str, Any], *, raw_text: str = "") -> None:
        if self._is_turn_break_text(raw_text):
            self._speed_order.clear_pending()
            self._pending_pivot_species = None
        kind = event.get("type")
        if kind == "faint":
            self._note_faint(event)
        if kind == "flavor" and event.get("kind") == "battle_end":
            self._replacement_occupants.clear()
            self._pending_pivot_species = None
            self._speed_order.reset()
            self._display_frozen = True
            self._frozen_display = None
            return
        if kind == "flavor" and event.get("kind") == "status_damage":
            self._speed_order.clear_pending()
        elif kind == "ability_item" and to_id_str(str(event.get("name_id") or "")) in {
            "leftovers",
            "blacksludge",
        }:
            self._speed_order.clear_pending()
        elif kind == "move":
            species = None
            for key in ("user_name", "user"):
                if isinstance(event.get(key), str):
                    resolved = public_species(event.get(key))
                    if resolved:
                        species = resolved[0]
                        break
            if event.get("is_opponent") is not True:
                pivot = to_id_str(str(event.get("move") or "")) in {
                    "uturn", "voltswitch", "flipturn", "partingshot", "batonpass",
                    "chillyreception", "teleport", "shedtail",
                }
                self._pending_pivot_species = roster_species_key(species) if species and pivot else None
            mods = (
                self._speed_mods_for_species(
                    roster_species_key(species),
                    is_opponent=event.get("is_opponent") is True,
                )
                if species
                else None
            )
            self._speed_order.observe_move(
                event,
                trick_room=self._trick_room_active(),
                mods=mods,
                turn=self._world_turn(),
            )
        if kind == "sent_out":
            if event.get("is_opponent") is not True:
                self._replacement_occupants.clear()
                self._pending_pivot_species = None
            self._apply_player_lead(event)
        self._apply_player_text_event(event)

    def _apply_player_lead(self, event: Mapping[str, Any]) -> None:
        if event.get("is_opponent") is True:
            return
        names = [
            name.strip()
            for name in (event.get("species_names") or ())
            if isinstance(name, str) and name.strip()
        ]
        if not names:
            return
        labels = _slot_labels(self._display_format_id)
        self._player_lead_names = names[:len(labels)]
        slots = self._latched_world_player_slots
        if _complete_world_slots(slots, format_id=self._display_format_id):
            for label, name in zip(labels, self._player_lead_names):
                row = slots.get(label)
                if isinstance(row, dict) and not str(row.get("species") or "").strip():
                    row["species"] = name
        self._latched_observed_player = [
            {"species": name, "label": name}
            for name in self._player_lead_names
        ]

    def _apply_player_text_event(self, event: Mapping[str, Any]) -> None:
        kind = event.get("type")
        if kind not in {"ability_item", "item_lost"}:
            return
        if event.get("is_opponent") is True:
            return
        species = None
        for key in ("holder_name", "holder", "target_name", "target", "user_name"):
            if isinstance(event.get(key), str):
                resolved = public_species(event.get(key))
                if resolved:
                    species = resolved[0]
                    break
        if not species:
            return
        key = roster_species_key(species)
        matches = [
            label
            for label, row in (self._latched_world_player_slots or {}).items()
            if isinstance(row, Mapping) and _species_key(row.get("species")) == key
        ]
        if len(matches) != 1:
            return
        row = self._latched_world_player_slots[matches[0]]
        name_id = str(
            event.get("name_id")
            or event.get("item")
            or to_id_str(str(event.get("name") or event.get("item_name") or ""))
        )
        consume_item = kind == "item_lost" or (
            kind == "ability_item"
            and event.get("subtype") == "item"
            and name_id in _TERRAIN_SEEDS
        )
        if consume_item:
            row.pop("item", None)
            row["item_absent"] = True
            ability = to_id_str(str(row.get("ability") or ""))
            if ability == "unburden" or (not ability and species_can_unburden(species)):
                if not ability:
                    row["ability"] = "unburden"
                volatiles = [str(item) for item in (row.get("volatiles") or []) if item]
                if "unburden" not in volatiles:
                    volatiles.append("unburden")
                row["volatiles"] = volatiles
            return
        if not name_id:
            return
        if event.get("subtype") == "ability" and (
            not row.get("ability") or event.get("source") == "trace"
        ):
            row["ability"] = name_id
        elif event.get("subtype") == "item":
            row["item"] = name_id
            row.pop("item_absent", None)

    def _consume_popup_row(self, row: Mapping[str, Any]) -> None:
        payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
        items = payload.get("items") if isinstance(payload, Mapping) else None
        if not isinstance(items, list):
            return
        player = self._player_species_ids()
        for item in items:
            if not isinstance(item, Mapping):
                continue
            for key in ("description", "afterDescription"):
                node = item.get(key)
                text = node.get("text") if isinstance(node, Mapping) else None
                if not isinstance(text, str) or not text.strip():
                    continue
                cleaned = plain_text(text)
                if not cleaned or cleaned in self._seen_popup_texts:
                    continue
                event = parse_direct_log_event(cleaned)
                if event is None and not self._is_turn_break_text(cleaned):
                    continue
                # Heartbeat / fade samples of the same banner must not re-apply.
                # End-of-battle Sand Stream loops were mutating the helper and
                # flickering the hover card on every scan.
                self._seen_popup_texts.add(cleaned)
                self._opponent_field.apply(event, raw_text=cleaned, player_species=player)
                native_identity = normalize_pokemon_icon_candidate(
                    item.get("pokemonIconCandidate")
                )
                if (
                    event is not None
                    and native_identity is not None
                    and item.get("collectionIndex") == 2
                    and item.get("animationPlaying") is True
                    and item.get("animationState") == 2
                ):
                    self._opponent_field.note_native_identity_candidate(
                        event,
                        native_identity,
                        player_species=player,
                    )
                if event is not None:
                    self._note_text_event(event, raw_text=cleaned)
                elif self._is_turn_break_text(cleaned):
                    self._speed_order.clear_pending()

    def helper_packet(
        self,
        ingest_result: Mapping[str, Any] | None,
        *,
        update_latches: bool = True,
    ) -> dict[str, Any] | None:
        """Translate the private clone into the helper stream envelope. No taps."""

        if ingest_result is None:
            return None
        source_time_ns = self.last_eval_ns
        if type(source_time_ns) is not int:
            return None
        identity = getattr(
            getattr(self._shadow.resolver, "battle_identity", None), "identity_key", None
        )
        if identity and identity != self._mega_battle_identity:
            # The shadow resolver can identify a new match before UI/result
            # transitions reset the display. Mega usage belongs to one match.
            self._mega_used_sides.clear()
            self._mega_battle_identity = identity
        if update_latches:
            self._update_display_latches()
        fail_closed = list(direct_decision_blockers(self.last_blockers))
        packet_blockers = [str(code) for code in self.last_blockers][:16]
        if self._format_unverified:
            packet_blockers = list(dict.fromkeys((*packet_blockers, "format_unverified")))
            fail_closed = list(dict.fromkeys((*fail_closed, "format_unverified")))
        if _usable_world_slots(self._latched_world_player_slots):
            fail_closed = [code for code in fail_closed if code != WORLD_GRAPH_UNAVAILABLE]
            packet_blockers = [code for code in packet_blockers if code != WORLD_GRAPH_UNAVAILABLE]
        text_capture = self._opponent_field.health()
        if not text_capture["capture_continuous"]:
            packet_blockers = list(dict.fromkeys((*packet_blockers, TEXT_EVENT_STREAM_INCOMPLETE)))
        integrity = any(
            str(code) in _POISON_DECISION_CODES or str(code) == INTEGRITY_FAILED
            for code in self.last_blockers
        )
        comparison = self._shadow.comparison_snapshot(include_policy=False)
        field_raw = comparison.get("field") or {}
        actives = {"us": {}, "them": {}}
        tracker_mons = getattr(getattr(self._shadow.shadow_tracker, "state", None), "mons", {}) or {}
        clone_by_label: dict[str, dict[str, Any]] = {}
        for slot, label in (("p1a", "A"), ("p1b", "B")):
            payload = _clone_active_payload(tracker_mons.get(slot))
            if payload is None:
                continue
            clone_by_label[label] = payload
        world_slots = self._latched_world_player_slots or {}
        if _usable_world_slots(world_slots):
            clone_extras = {} if self._format_id == REGULATION.singles_format else clone_by_label
            actives["us"] = _merge_player_payloads(world_slots, clone_extras)
            self._clone_actives_stale = False
        elif self._clone_actives_stale or self._format_id == REGULATION.singles_format:
            actives["us"] = {}
        else:
            actives["us"] = clone_by_label
        # Opponent A/B come from native subtitle text, not clone memory.
        field: dict[str, Any] = {}
        weather = field_raw.get("weather") if isinstance(field_raw, Mapping) else None
        terrain = field_raw.get("terrain") if isinstance(field_raw, Mapping) else None
        world = self.last_snapshot.get("world") if isinstance(self.last_snapshot, Mapping) else None
        world_partial = (
            isinstance(world, Mapping)
            and world.get("partial") is True
        )
        # A latched named occupant is enough to keep damage/speed on the board.
        # Incomplete current joins (switch animation, one fainted slot) still
        # refresh HP when present, but they no longer blank the helper.
        world_pending = not _usable_world_slots(self._latched_world_player_slots)
        world_live = bool(self._world_slots_current)
        if world_live or not world_pending:
            if weather:
                field["weather"] = {"id": weather}
            if terrain:
                field["terrain"] = {"id": terrain}
            if isinstance(field_raw, Mapping) and field_raw.get("trick_room"):
                field["trick_room"] = {"id": "trickroom"}
        them_side: dict[str, Any] = {}
        us_side: dict[str, Any] = {}
        if not world_pending and not world_partial and isinstance(field_raw, Mapping):
            if field_raw.get("tailwind_p2"):
                them_side["tailwind"] = int(field_raw["tailwind_p2"])
            if field_raw.get("tailwind_p1"):
                us_side["tailwind"] = int(field_raw["tailwind_p1"])
            if field_raw.get("light_screen_p2"):
                them_side["lightscreen"] = int(field_raw["light_screen_p2"])
            if field_raw.get("light_screen_p1"):
                us_side["lightscreen"] = int(field_raw["light_screen_p1"])
            if field_raw.get("reflect_p2"):
                them_side["reflect"] = int(field_raw["reflect_p2"])
            if field_raw.get("reflect_p1"):
                us_side["reflect"] = int(field_raw["reflect_p1"])
            if field_raw.get("aurora_veil_p2"):
                them_side["auroraveil"] = int(field_raw["aurora_veil_p2"])
            if field_raw.get("aurora_veil_p1"):
                us_side["auroraveil"] = int(field_raw["aurora_veil_p1"])
        if them_side:
            field["them_side"] = them_side
        if us_side:
            field["us_side"] = us_side
        if not world_pending:
            field = _merge_inferred_field(field, getattr(self._shadow, "last_inferred_field_effects", None))
            field = _prefer_native_terrain_duration(
                field, world, getattr(self._shadow, "last_inferred_field_effects", None),
            )
            self._latched_field = {
                key: (dict(value) if isinstance(value, dict) else value)
                for key, value in field.items()
            }
        elif self._latched_field:
            field = {
                key: (dict(value) if isinstance(value, dict) else value)
                for key, value in self._latched_field.items()
            }
        display_snapshot = self._display_snapshot()
        self._remember_player_party(_player_party_from_snapshot(self.last_snapshot))
        text_opponent_slots = _join_text_opponent_slots(
            self._latched_text_slots or self._opponent_field.export(), display_snapshot,
        )
        if any(row.get("mega") for row in self._latched_world_player_slots.values()):
            self._mega_used_sides.add("us")
        if any(row.get("mega") for row in text_opponent_slots.values()):
            self._mega_used_sides.add("them")
        packet = {
            "schema_version": 1,
            "format_id": self._format_id,
            "sequence": ingest_result.get("sequence"),
            "lifecycle_epoch": self._shadow.resolver.lifecycle_epoch,
            "source_time_ns": source_time_ns,
            "integrity_failed": integrity,
            "blockers": packet_blockers,
            "fail_closed": fail_closed,
            "state_authority": False,
            "command_ready": False,
            "taps_enabled": False,
            "battle_identity": getattr(
                getattr(self._shadow.resolver, "battle_identity", None),
                "identity_key",
                None,
            ) or "direct",
            "phase": (comparison.get("state") or {}).get("ui_state") or "UNKNOWN",
            "actives": actives,
            "field": field,
            "fainted_species": self._export_fainted_species(),
            "mega_used_sides": sorted(self._mega_used_sides),
            "preview": {"them": []},
            "observed_player": (
                [dict(row) for row in self._latched_observed_player]
                if self._latched_observed_player
                else (
                    []
                    if self._clone_actives_stale
                    else _observed_player_from_snapshot(self.last_snapshot)
                )
            ),
            "player_party": [dict(row) for row in self._latched_player_party],
            "world_player_slots": (
                _copy_world_slots(self._latched_world_player_slots)
                if self._latched_world_player_slots
                else {}
            ),
            "observed_opponent": (
                [dict(row) for row in self._latched_observed_opponent]
                if self._latched_observed_opponent
                else _observed_opponent_from_snapshot(display_snapshot)
            ),
            "text_opponent_slots": text_opponent_slots,
            "text_capture": text_capture,
            "observed_speed_order": [dict(row) for row in self._speed_order.facts],
            "world_partial": world_partial,
            "world_pending": world_pending,
        }
        if self._display_frozen:
            if self._frozen_display is None:
                self._frozen_display = _copy_helper_visual(packet)
            else:
                for key, value in copy.deepcopy(self._frozen_display).items():
                    packet[key] = value
        match_stage = self._compute_match_stage()
        packet["match_stage"] = match_stage
        replacement_slots = self._current_replacement_slots() if match_stage == "battle" else []
        packet["replacement_slots"] = replacement_slots
        if replacement_slots:
            packet["phase"] = "FORCE_SWITCH"
        preview_forms = self._preview_identity.for_stage(match_stage)
        if preview_forms:
            packet["preview_forms"] = preview_forms
            packet["preview_forms_source"] = "native_preview_reviewed"
        if match_stage == "preview":
            packet["phase"] = "TEAM_PREVIEW"
        return packet

    def iter_helper_packets(self, events_path: Path):
        """Replay a journal into helper envelopes. Does not tap."""

        path = Path(events_path)
        opener = lzma.open if path.suffix == ".xz" else Path.open
        with opener(path, "rt", encoding="utf-8") as source:
            for line in source:
                if not line.strip():
                    continue
                result = self.consume_row(json.loads(line))
                packet = self.helper_packet(result)
                if packet is not None:
                    yield packet
