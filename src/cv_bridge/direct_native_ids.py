"""Accumulate unnamed native IDs from compact journals for later offline joins.

Does not apply tracker state or name unknown IDs.
"""
from __future__ import annotations

from collections import Counter, deque
import json
import re
from pathlib import Path
from typing import Any, Mapping, TextIO

from src.cv_bridge.direct_battle_log import parse_direct_log_event
from src.cv_bridge.direct_field_review import effect_review, weather_name_candidate
from src.cv_bridge.direct_mdid import ability_name_candidate, item_empty_reviewed, item_name_candidate
from src.cv_bridge.direct_observation import ui_graph_observation, world_graph_observation
from src.cv_bridge.direct_text import plain_text

_SKIP_TEXT_PHASES = frozenset({"initial"})
_CLOCK_TEXT = re.compile(r"^\d{1,2}:\d{2}$")
_COUNTER_TEXT = re.compile(r"^\d{1,4}$")
_CONTEXT_EVENT_TYPES = frozenset({
    "weather", "terrain", "side_condition", "field_effect",
    "protect", "protect_fail", "volatile", "status",
    "ability_item", "mega_evolve", "move", "faint",
    "switch_out", "sent_out", "item_lost",
})


def _subtitle_is_decode_context(text: str) -> bool:
    """Keep move/effect lines; skip battle-timer and HUD counters."""

    if not text or _CLOCK_TEXT.fullmatch(text) or _COUNTER_TEXT.fullmatch(text):
        return False
    event = parse_direct_log_event(text)
    if event is not None and event.get("type") in _CONTEXT_EVENT_TYPES:
        return True
    return len(text) >= 12


class DirectNativeIdInventory:
    """First-seen native IDs plus counts, kept beside the canonical battle archive."""

    def __init__(
        self,
        jsonl_path: Path | None = None,
        summary_path: Path | None = None,
        unnamed_volatiles_path: Path | None = None,
        *,
        exclusive: bool = True,
    ) -> None:
        self.jsonl_path = jsonl_path
        self.summary_path = summary_path
        self.unnamed_volatiles_path = unnamed_volatiles_path
        self._jsonl: TextIO | None = None
        self._unnamed: TextIO | None = None
        self._seen: set[tuple[str, int, str]] = set()
        self._unnamed_seen: set[tuple[Any, ...]] = set()
        self._unnamed_core: set[tuple[Any, ...]] = set()
        self._counts: dict[tuple[str, int], int] = Counter()
        self._pokemon: dict[tuple[str, int], set[str]] = {}
        self._first: dict[tuple[str, int], dict[str, Any]] = {}
        self._names: dict[str, str] = {}
        self._status_by_name: dict[str, Any] = {}
        self._hp_by_object: dict[str, Any] = {}
        self._last_text = ""
        self._recent_texts: deque[str] = deque(maxlen=8)
        self._world_context: dict[str, Any] = {}
        self.world_graphs = 0
        self.ui_graphs = 0
        self.truncated_world_graphs = 0
        self.event_types: Counter[str] = Counter()
        self.unique_texts: Counter[str] = Counter()
        self.interesting_events: list[dict[str, Any]] = []
        self.substitutes: Counter[str] = Counter()
        self.status_codes: Counter[int] = Counter()
        self.ex_kinds: dict[int, Counter[int]] = {}
        self._sentinels: dict[tuple[str, int], int] = Counter()
        mode = "x" if exclusive else "w"
        if jsonl_path is not None:
            self._jsonl = jsonl_path.open(mode, encoding="utf-8")
        if unnamed_volatiles_path is not None:
            self._unnamed = unnamed_volatiles_path.open(mode, encoding="utf-8")

    def consume_row(self, row: Mapping[str, Any]) -> None:
        kind = row.get("kind")
        payload = row.get("payload") if isinstance(row.get("payload"), Mapping) else {}
        sequence = row.get("sequence")
        if kind == "ui_text_candidate":
            self._consume_text(payload, sequence)
            return
        if kind == "battle_ui_graph_candidate":
            self.ui_graphs += 1
            if payload.get("truncated"):
                return
            try:
                ui = ui_graph_observation(payload)
            except (ValueError, TypeError, KeyError):
                return
            self._consume_ui(ui, sequence)
            return
        if kind == "battle_world_graph_candidate":
            self.world_graphs += 1
            if payload.get("truncated"):
                self.truncated_world_graphs += 1
                return
            try:
                world = world_graph_observation(payload)
            except (ValueError, TypeError, KeyError):
                return
            self._consume_world(world, sequence)
            return
        if kind == "battle_world_graph_partial":
            self.world_graphs += 1
            if payload.get("truncated"):
                self.truncated_world_graphs += 1
                return
            try:
                payload = dict(payload)
                payload["partial"] = True
                world = world_graph_observation(payload)
            except (ValueError, TypeError, KeyError):
                return
            self._consume_world(world, sequence)

    def _consume_text(self, payload: Mapping[str, Any], sequence: Any) -> None:
        if payload.get("phase") in _SKIP_TEXT_PHASES:
            return
        text = plain_text(payload.get("text") or "")
        if not text:
            return
        self._last_text = text
        if not self._recent_texts or self._recent_texts[-1] != text:
            self._recent_texts.append(text)
        event = parse_direct_log_event(text)
        if event is None:
            return
        self.event_types[str(event.get("type"))] += 1
        self.unique_texts[text] += 1
        if event.get("type") in {
            "weather", "terrain", "side_condition", "field_effect",
            "protect", "protect_fail", "volatile", "status",
            "ability_item", "mega_evolve",
        }:
            self.interesting_events.append({
                "sequence": sequence,
                "text": text,
                "event": event,
            })

    def _consume_ui(self, ui: Mapping[str, Any], sequence: Any) -> None:
        for pokemon in ui.get("native_pokemon") or []:
            if not isinstance(pokemon, Mapping):
                continue
            ident = pokemon.get("identity") if isinstance(pokemon.get("identity"), Mapping) else {}
            name = ident.get("name") if isinstance(ident.get("name"), str) else None
            object_id = pokemon.get("object")
            if isinstance(object_id, str) and name:
                self._names[object_id] = name
            current = pokemon.get("current") if isinstance(pokemon.get("current"), Mapping) else {}
            mega = current.get("mega_mode") is True
            self._note("ability", current.get("ability_md_id_candidate"), name, mega, sequence)
            last_ability = current.get("last_ability_md_id_candidate")
            if last_ability != current.get("ability_md_id_candidate"):
                self._note("ability", last_ability, name, mega, sequence)
            self._note("item", current.get("item_md_id_candidate"), name, mega, sequence)
            status = current.get("status_code_candidate")
            if type(status) is int:
                self.status_codes[status] += 1
                if name:
                    self._status_by_name[name] = {
                        "status": current.get("status"),
                        "status_code_candidate": status,
                    }
            if isinstance(object_id, str):
                self._hp_by_object[object_id] = {
                    "hp": current.get("hp"),
                    "max_hp": current.get("max_hp"),
                    "fainting": current.get("fainting"),
                }

    def _consume_world(self, world: Mapping[str, Any], sequence: Any) -> None:
        self._world_context = {
            "weather_id_candidate": world.get("weather_id_candidate"),
            "game_elapsed_turns_candidate": world.get("game_elapsed_turns_candidate"),
            "world_effect_md_ids": [
                row.get("effect_md_id_candidate")
                for row in world.get("world_effects") or []
                if isinstance(row, Mapping)
            ],
            "side_effect_md_ids": [
                row.get("effect_md_id_candidate")
                for side in world.get("sides") or []
                if isinstance(side, Mapping)
                for row in side.get("effects") or []
                if isinstance(row, Mapping)
            ],
        }
        self._note("weather", world.get("weather_id_candidate"), None, False, sequence)
        for effect in world.get("world_effects") or []:
            if isinstance(effect, Mapping):
                self._note_effect("world_effect", effect, None, sequence)
        for side in world.get("sides") or []:
            if not isinstance(side, Mapping):
                continue
            for effect in side.get("effects") or []:
                if isinstance(effect, Mapping):
                    self._note_effect("side_effect", effect, None, sequence)
        for team in world.get("teams") or []:
            if not isinstance(team, Mapping) or team.get("local_player_candidate") is not True:
                continue
            for poke in list(team.get("pokemon") or []) + list(team.get("entry_pokemon") or []):
                if not isinstance(poke, Mapping) or poke.get("expanded") is not True:
                    continue
                name = self._names.get(poke.get("object")) if isinstance(poke.get("object"), str) else None
                mega = poke.get("mega_mode") is True
                self._note("ability", poke.get("ability_md_id_candidate"), name, mega, sequence)
                last_ability = poke.get("last_ability_md_id_candidate")
                if last_ability != poke.get("ability_md_id_candidate"):
                    self._note("ability", last_ability, name, mega, sequence)
                self._note("item", poke.get("item_md_id_candidate"), name, mega, sequence)
                sub = poke.get("substitute_candidate")
                if type(sub) is bool:
                    self.substitutes[str(sub)] += 1
                poke_object = poke.get("object") if isinstance(poke.get("object"), str) else None
                poke_hp = self._hp_by_object.get(poke_object) if poke_object else None
                for effect in poke.get("volatile_effects") or []:
                    if isinstance(effect, Mapping):
                        self._note_effect(
                            "player_volatile",
                            effect,
                            name,
                            sequence,
                            pokemon_object=poke_object,
                            pokemon_hp=poke_hp,
                            substitute_candidate=sub if type(sub) is bool else None,
                        )
                for effect in poke.get("pokemon_field_effects") or []:
                    if isinstance(effect, Mapping):
                        self._note_effect(
                            "player_pokemon_field",
                            effect,
                            name,
                            sequence,
                            pokemon_object=poke_object,
                            pokemon_hp=poke_hp,
                        )

    def _note_effect(
        self,
        kind: str,
        effect: Mapping[str, Any],
        pokemon: str | None,
        sequence: Any,
        **extra_context: Any,
    ) -> None:
        md_id = effect.get("effect_md_id_candidate")
        extras = {
            "ex_kind_id_candidate": effect.get("ex_kind_id_candidate"),
            "life_span_turn_candidate": effect.get("life_span_turn_candidate"),
            "elapsed_turn_candidate": effect.get("elapsed_turn_candidate"),
            "remaining_turns_candidate": effect.get("remaining_turns_candidate"),
            "effect_object": effect.get("object"),
        }
        extras.update({key: value for key, value in extra_context.items() if value is not None})
        self._note(kind, md_id, pokemon, False, sequence, extras=extras)
        ex_kind = effect.get("ex_kind_id_candidate")
        if type(md_id) is int and type(ex_kind) is int:
            self.ex_kinds.setdefault(md_id, Counter())[ex_kind] += 1

    def _note(
        self,
        kind: str,
        md_id: Any,
        pokemon: str | None,
        mega_mode: bool,
        sequence: Any,
        extras: Mapping[str, Any] | None = None,
    ) -> None:
        if type(md_id) is not int:
            return
        if md_id < 0:
            self._sentinels[(kind, md_id)] = self._sentinels.get((kind, md_id), 0) + 1
            return
        name = self._lookup_name(kind, md_id)
        unknown = name is None
        if kind == "weather" and md_id == 0:
            name = ""
            unknown = False
        elif kind == "item" and item_empty_reviewed(md_id):
            unknown = False
        key = (kind, md_id)
        self._counts[key] = self._counts.get(key, 0) + 1
        if pokemon:
            self._pokemon.setdefault(key, set()).add(pokemon)
        sighting = (kind, md_id, pokemon or "")
        if sighting in self._seen:
            self._write_unnamed_volatile(
                kind, md_id, pokemon, mega_mode, sequence, unknown, extras
            )
            return
        self._seen.add(sighting)
        record = {
            "schema_version": 1,
            "kind": kind,
            "md_id": md_id,
            "name": name,
            "unknown": unknown,
            "pokemon": pokemon,
            "mega_mode": mega_mode,
            "journal_sequence": sequence,
            "subtitle": self._last_text or None,
            "recent_subtitles": list(self._recent_texts),
            "world_context": dict(self._world_context),
            "pokemon_status": self._status_by_name.get(pokemon) if pokemon else None,
            "state_authority": False,
        }
        if extras:
            record.update({key: value for key, value in extras.items() if value is not None})
        if key not in self._first:
            self._first[key] = record
        if self._jsonl is not None and not (kind == "weather" and md_id == 0):
            self._jsonl.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._jsonl.flush()
        self._write_unnamed_volatile(
            kind, md_id, pokemon, mega_mode, sequence, unknown, extras
        )

    def _write_unnamed_volatile(
        self,
        kind: str,
        md_id: int,
        pokemon: str | None,
        mega_mode: bool,
        sequence: Any,
        unknown: bool,
        extras: Mapping[str, Any] | None,
    ) -> None:
        if self._unnamed is None or not unknown:
            return
        if kind not in {"player_volatile", "player_pokemon_field", "world_effect", "side_effect"}:
            return
        extras = extras or {}
        ex_kind = extras.get("ex_kind_id_candidate")
        core = (kind, md_id, pokemon or "", ex_kind)
        informative = _subtitle_is_decode_context(self._last_text)
        if core in self._unnamed_core and not informative:
            return
        self._unnamed_core.add(core)
        sighting = (kind, md_id, pokemon or "", ex_kind, self._last_text if informative else "")
        if sighting in self._unnamed_seen:
            return
        self._unnamed_seen.add(sighting)
        record = {
            "schema_version": 1,
            "kind": kind,
            "md_id": md_id,
            "unknown": True,
            "pokemon": pokemon,
            "mega_mode": mega_mode,
            "journal_sequence": sequence,
            "subtitle": self._last_text or None,
            "recent_subtitles": list(self._recent_texts),
            "world_context": dict(self._world_context),
            "pokemon_status": self._status_by_name.get(pokemon) if pokemon else None,
            "state_authority": False,
        }
        record.update({key: value for key, value in extras.items() if value is not None})
        self._unnamed.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._unnamed.flush()

    def _lookup_name(self, kind: str, md_id: int) -> str | None:
        if kind == "weather":
            return weather_name_candidate(md_id)
        if kind == "ability":
            return ability_name_candidate(md_id)
        if kind == "item":
            return item_name_candidate(md_id)
        if kind in {"world_effect", "side_effect"}:
            review = effect_review(md_id)
            return None if review is None else review.get("name")
        return None

    def summary(self) -> dict[str, Any]:
        def named(kind: str) -> list[dict[str, Any]]:
            rows = []
            for (row_kind, md_id), count in sorted(
                self._counts.items(), key=lambda item: (-item[1], item[0][1])
            ):
                if row_kind != kind:
                    continue
                first = self._first.get((kind, md_id), {})
                name = first.get("name")
                if kind == "weather" and md_id == 0:
                    name = ""
                rows.append({
                    "id" if kind == "weather" else "md_id": md_id,
                    "count": count,
                    "name": name,
                    "unknown": first.get("unknown", name is None),
                    "pokemon": sorted(self._pokemon.get((kind, md_id), ())),
                    "first_sequence": first.get("journal_sequence"),
                    "ex_kind_ids": dict(self.ex_kinds.get(md_id) or {}),
                })
            return rows

        return {
            "schema_version": 1,
            "world_graphs": self.world_graphs,
            "truncated_world_graphs": self.truncated_world_graphs,
            "ui_graphs": self.ui_graphs,
            "weather_ids": named("weather"),
            "world_effects": named("world_effect"),
            "side_effects": named("side_effect"),
            "player_volatiles": named("player_volatile"),
            "player_pokemon_field_effects": named("player_pokemon_field"),
            "abilities": named("ability"),
            "items": named("item"),
            "status_codes": {str(key): value for key, value in self.status_codes.items()},
            "substitute_candidates": dict(self.substitutes),
            "parsed_event_types": dict(self.event_types),
            "interesting_events": self.interesting_events[:200],
            "interesting_event_count": len(self.interesting_events),
            "unique_parsed_texts": self.unique_texts.most_common(80),
            "sentinel_ids": [
                {"kind": kind, "md_id": md_id, "count": count}
                for (kind, md_id), count in sorted(self._sentinels.items())
            ],
            "unknown_ids": [
                {
                    "kind": kind,
                    "md_id": md_id,
                    "count": count,
                    "pokemon": sorted(self._pokemon.get((kind, md_id), ())),
                    "first_sequence": self._first.get((kind, md_id), {}).get("journal_sequence"),
                    "first_subtitle": self._first.get((kind, md_id), {}).get("subtitle"),
                    "ex_kind_ids": dict(self.ex_kinds.get(md_id) or {}),
                }
                for (kind, md_id), count in sorted(self._counts.items())
                if self._first.get((kind, md_id), {}).get("unknown") is True
            ],
            "unnamed_volatile_context_count": len(self._unnamed_seen),
            "state_authority": False,
        }

    def close(self) -> None:
        if self._jsonl is not None:
            self._jsonl.close()
            self._jsonl = None
        if self._unnamed is not None:
            self._unnamed.close()
            self._unnamed = None
        if self.summary_path is not None:
            self.summary_path.write_text(
                json.dumps(self.summary(), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
