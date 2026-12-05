"""Infer field effects from subtitle text when native UI rows are absent.

BattleInfomationItem nodes are not on saved Battle Screen graphs. Native
weather remaining lives on ``WorldData`` (not the UI hub). Until that object
is captured, this tracker ticks from a high-water turn clock.

History ``_selectTurn`` is a history-page selector. Tick-down uses the highest
turn seen so far, so opening history and scrolling backward/forward does not
spend extra turns.

A one-time +3 extension fires if a duration reaches 0 and another turn
advances without stop text (Damp Rock / Light Clay / Terrain Extender).
"""
from __future__ import annotations

from typing import Any, Mapping

INFERRED_FIELD_POLICY_VERSION = "a3-subtitle-field-inference-v2"
ITEM_EXTENSION_TURNS = 3

# Champions / VGC default lifespans when the setting text is not native.
DEFAULT_FIELD_SPANS = {
    "snowscape": 5,
    "raindance": 5,
    "sunnyday": 5,
    "sandstorm": 5,
    "hail": 5,
    "electricterrain": 5,
    "grassyterrain": 5,
    "mistyterrain": 5,
    "psychicterrain": 5,
    "trick_room": 5,
    "tailwind": 4,
    "auroraveil": 5,
    "lightscreen": 5,
    "reflect": 5,
}
_WEATHER_ALIASES = {
    "rain": "raindance",
    "sun": "sunnyday",
    "snow": "snowscape",
}
_SIDE_ATTRS = {
    ("tailwind", "player"): "tailwind_p1",
    ("tailwind", "opponent"): "tailwind_p2",
    ("auroraveil", "player"): "aurora_veil_p1",
    ("auroraveil", "opponent"): "aurora_veil_p2",
    ("lightscreen", "player"): "light_screen_p1",
    ("lightscreen", "opponent"): "light_screen_p2",
    ("reflect", "player"): "reflect_p1",
    ("reflect", "opponent"): "reflect_p2",
}


def _candidate(event: Any) -> Mapping[str, Any] | None:
    if not isinstance(event, Mapping):
        return None
    inner = event.get("candidate")
    if isinstance(inner, Mapping):
        return inner
    if event.get("type"):
        return event
    return None


def _canonical_weather(value: Any) -> str | None:
    if value == "" or value is None:
        return ""
    if not isinstance(value, str):
        return None
    weather = _WEATHER_ALIASES.get(value, value)
    return weather if weather in DEFAULT_FIELD_SPANS else None


def _valid_turn(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


class InferredFieldEffectTracker:
    """Carry weather/terrain/side effects from start/stop subtitles."""

    def __init__(self, *, advance_on_turn_clock: bool = True) -> None:
        self.advance_on_turn_clock = bool(advance_on_turn_clock)
        self.reset()

    def reset(self) -> None:
        self._identity_key: str | None = None
        self._weather: str = ""
        self._weather_remaining: int | None = None
        self._weather_extended: bool = False
        self._terrain: str = ""
        self._terrain_remaining: int | None = None
        self._terrain_extended: bool = False
        self._trick_room: bool = False
        self._trick_remaining: int | None = None
        self._trick_extended: bool = False
        self._sides: dict[str, int | None] = {}
        self._side_extended: set[str] = set()
        self._max_turn: int | None = None
        self._last_turn: int | None = None
        self._turn_clock_basis: str | None = None
        self._exhausted_without_stop: tuple[str, ...] = ()
        self._weather_seen: bool = False
        self._terrain_seen: bool = False
        self._trick_seen: bool = False

    def consume(
        self,
        *,
        event: Any = None,
        history: Any = None,
        identity_key: str | None = None,
        game_elapsed_turns: Any = None,
    ) -> dict[str, Any]:
        if (
            identity_key is not None
            and self._identity_key is not None
            and identity_key != self._identity_key
        ):
            self.reset()
        if identity_key is not None:
            self._identity_key = identity_key
        candidate = _candidate(event)
        if candidate is not None:
            self._apply_candidate(candidate)
        self._advance_turn(history, game_elapsed_turns)
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        sides = []
        for key, remaining in sorted(self._sides.items()):
            condition, owner = key.split(":", 1)
            sides.append({
                "condition": condition,
                "owner": owner,
                "remaining_turns": remaining,
                "item_extension_applied": key in self._side_extended,
            })
        return {
            "schema_version": 1,
            "policy_version": INFERRED_FIELD_POLICY_VERSION,
            "state_authority": False,
            "native_duration_rows": False,
            "weather": self._weather or None,
            "weather_remaining_turns": self._weather_remaining if self._weather else None,
            "weather_item_extension_applied": self._weather_extended if self._weather else False,
            "terrain": self._terrain or None,
            "terrain_remaining_turns": self._terrain_remaining if self._terrain else None,
            "terrain_item_extension_applied": self._terrain_extended if self._terrain else False,
            "trick_room": self._trick_room,
            "trick_room_remaining_turns": self._trick_remaining if self._trick_room else None,
            "trick_room_item_extension_applied": (
                self._trick_extended if self._trick_room else False
            ),
            "side_conditions": sides,
            "turn_clock": self._last_turn,
            "turn_clock_high_water": self._max_turn,
            "turn_clock_basis": self._turn_clock_basis,
            "history_turn_decrement": self.advance_on_turn_clock,
            "exhausted_without_stop": list(self._exhausted_without_stop),
            "weather_seen": self._weather_seen,
            "terrain_seen": self._terrain_seen,
            "trick_room_seen": self._trick_seen,
            "duration_semantics": (
                "inferred_from_subtitle_high_water_turn_and_default_span"
                if self.advance_on_turn_clock
                else "inferred_presence_from_subtitle_default_span_not_decremented"
            ),
        }

    def _apply_candidate(self, candidate: Mapping[str, Any]) -> None:
        kind = candidate.get("type")
        if kind == "weather":
            weather = _canonical_weather(candidate.get("weather"))
            if weather == "":
                self._weather = ""
                self._weather_remaining = None
                self._weather_extended = False
                self._weather_seen = True
            elif weather is not None:
                self._weather = weather
                self._weather_remaining = DEFAULT_FIELD_SPANS[weather]
                self._weather_extended = False
                self._weather_seen = True
        elif kind == "terrain":
            terrain = candidate.get("terrain")
            if terrain == "" or terrain is None:
                self._terrain = ""
                self._terrain_remaining = None
                self._terrain_extended = False
                self._terrain_seen = True
            elif isinstance(terrain, str) and terrain in DEFAULT_FIELD_SPANS:
                self._terrain = terrain
                self._terrain_remaining = DEFAULT_FIELD_SPANS[terrain]
                self._terrain_extended = False
                self._terrain_seen = True
        elif kind == "field_effect" and candidate.get("effect") == "trick_room":
            active = candidate.get("active") is True
            self._trick_room = active
            self._trick_remaining = DEFAULT_FIELD_SPANS["trick_room"] if active else None
            self._trick_extended = False
            self._trick_seen = True
        elif kind == "side_condition":
            condition = candidate.get("condition")
            if condition not in DEFAULT_FIELD_SPANS:
                return
            owner = "opponent" if candidate.get("is_opponent") is True else "player"
            key = f"{condition}:{owner}"
            if candidate.get("active") is False:
                self._sides.pop(key, None)
                self._side_extended.discard(key)
            elif candidate.get("active") is True:
                self._sides[key] = DEFAULT_FIELD_SPANS[condition]
                self._side_extended.discard(key)

    def _advance_turn(self, history: Any, game_elapsed_turns: Any) -> None:
        clock = _valid_turn(game_elapsed_turns)
        basis = "world_game_elapsed_turns" if clock is not None else None
        if clock is None and isinstance(history, Mapping):
            clock = _valid_turn(history.get("selected_turn_candidate"))
            if clock is not None:
                basis = "history_selected_turn_high_water"
        if clock is None or basis is None:
            return
        if self._max_turn is None:
            self._max_turn = clock
            self._last_turn = clock
            self._turn_clock_basis = f"{basis}_initialized"
            return
        if clock > self._max_turn and self.advance_on_turn_clock:
            delta = clock - self._max_turn
            self._weather_remaining = self._tick(
                self._weather_remaining, delta, "weather", "_weather_extended")
            self._terrain_remaining = self._tick(
                self._terrain_remaining, delta, "terrain", "_terrain_extended")
            self._trick_remaining = self._tick(
                self._trick_remaining, delta, "trick_room", "_trick_extended")
            for key, remaining in list(self._sides.items()):
                self._sides[key] = self._tick_side(key, remaining, delta)
            self._max_turn = clock
            self._turn_clock_basis = basis
        elif clock > self._max_turn:
            self._max_turn = clock
            self._turn_clock_basis = f"{basis}_not_applied"
        else:
            self._turn_clock_basis = f"{basis}_browse_ignored"
        self._last_turn = clock

    def _tick(
        self,
        remaining: int | None,
        delta: int,
        label: str,
        extended_attr: str,
    ) -> int | None:
        if type(remaining) is not int:
            return remaining
        if remaining == 0:
            if not getattr(self, extended_attr):
                setattr(self, extended_attr, True)
                remaining = ITEM_EXTENSION_TURNS
            else:
                self._remember_exhausted(label)
                return 0
        return max(0, remaining - delta)

    def _tick_side(self, key: str, remaining: int | None, delta: int) -> int | None:
        if type(remaining) is not int:
            return remaining
        if remaining == 0:
            if key not in self._side_extended:
                self._side_extended.add(key)
                remaining = ITEM_EXTENSION_TURNS
            else:
                self._remember_exhausted(key)
                return 0
        return max(0, remaining - delta)

    def _remember_exhausted(self, label: str) -> None:
        if label not in self._exhausted_without_stop:
            self._exhausted_without_stop = (*self._exhausted_without_stop, label)


def apply_inferred_field_to_tracker(tracker: Any, snapshot: Mapping[str, Any]) -> tuple[str, ...]:
    """Copy inferred presence onto a private tracker. Remaining turns stay evidence."""

    if not snapshot or snapshot.get("state_authority"):
        return ()
    field = getattr(getattr(tracker, "state", None), "field", None)
    if field is None:
        return ()
    applied: list[str] = []
    weather = snapshot.get("weather") or ""
    if isinstance(weather, str) and field.weather != weather:
        field.weather = weather
        applied.append("field.weather")
    terrain = snapshot.get("terrain") or ""
    if isinstance(terrain, str) and getattr(field, "terrain", "") != terrain:
        field.terrain = terrain
        applied.append("field.terrain")
    trick = snapshot.get("trick_room") is True
    if getattr(field, "trick_room", False) != trick:
        field.trick_room = trick
        applied.append("field.trick_room")
    seen: set[str] = set()
    for row in snapshot.get("side_conditions") or ():
        if not isinstance(row, Mapping):
            continue
        attr = _SIDE_ATTRS.get((row.get("condition"), row.get("owner")))
        remaining = row.get("remaining_turns")
        if attr is None or type(remaining) is not int:
            continue
        seen.add(attr)
        if getattr(field, attr, None) != remaining:
            setattr(field, attr, remaining)
            applied.append(f"field.{attr}")
    for attr in _SIDE_ATTRS.values():
        if attr in seen:
            continue
        if getattr(field, attr, 0):
            setattr(field, attr, 0)
            applied.append(f"field.{attr}")
    return tuple(applied)
