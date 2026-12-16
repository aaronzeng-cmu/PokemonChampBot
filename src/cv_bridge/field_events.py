"""Typed, deduplicated field events for the Switch advisor.

Weather, terrain, Trick Room and side conditions (screens, Tailwind, Stealth Rock)
reach the advisor from three readers: battle-log lines, ability/item popups, and the top-left
field ticker (``Snow 4/5``). ``normalize_log`` / ``normalize_popup`` / ``normalize_banner`` turn
each reading into a ``FieldEvent`` (start / end / continue, with side, source, turn and raw text).
``FieldTracker`` applies each effect once per turn and expires it by turn count, anchored to the
ticker's remaining-turn count whenever the ticker shows it.

What the footage shows (Switch 1.3.0, Dec 5-6 recordings):
- The ticker lists only field-wide effects (weather, terrain, Trick Room), one at a time, rotating
  about every 3.5 s. Side conditions never appear there, so they rely on log lines and turn counting.
  Absence from the ticker is never treated as an end.
- The count is the number of turns left including the current one: an effect set during turn N
  shows ``4/5`` at turn N+1; one set before turn 1 or by an end-of-turn replacement shows ``5/5``.
- OCR shuffles word order and appends ``l`` for ``!`` ("The battlefield weirdl got"), so log rules
  match unordered token sets with a little suffix slack.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

FieldKind = Literal["weather", "terrain", "pseudo_weather", "side_condition"]
FieldAction = Literal["start", "end", "continue"]
FieldSide = Literal["field", "own", "opp"]
FieldSource = Literal["log", "popup", "banner", "turn_count"]

DEFAULT_TURNS = 5
TAILWIND_TURNS = 4
LIGHT_CLAY_TURNS = 8
SCREENS = frozenset({"Aurora Veil", "Reflect", "Light Screen"})


def field_slot(kind: str, name: str, side: str) -> str:
    """Tracker slot: one weather and one terrain at a time; Trick Room and side conditions by name."""
    if kind in ("weather", "terrain"):
        return kind
    if kind == "pseudo_weather":
        return f"pseudo_weather:{name}"
    return f"{side}:{name}"


@dataclass(frozen=True)
class FieldEvent:
    kind: FieldKind
    name: str
    action: FieldAction
    side: FieldSide
    source: FieldSource
    t_s: float = 0.0
    turn: int = 0
    turns_left: int | None = None
    turns_total: int | None = None
    raw: str = ""

    @property
    def slot(self) -> str:
        return field_slot(self.kind, self.name, self.side)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "action": self.action,
            "side": self.side,
            "source": self.source,
            "t_s": round(float(self.t_s), 2),
            "turn": self.turn,
            "turns_left": self.turns_left,
            "turns_total": self.turns_total,
            "raw": self.raw,
        }


# --------------------------------------------------------------------------------------------
# Normalizers
# --------------------------------------------------------------------------------------------

# (required tokens, kind, name, action, sided). Ends come first: their wording overlaps the starts
# ("The twisted dimensions returned to normal", "The harsh sunlight faded").
_LOG_RULES: tuple[tuple[tuple[str, ...], FieldKind, str, FieldAction, bool], ...] = (
    (("snow", "stopped"), "weather", "Snow", "end", False),
    (("sunlight", "faded"), "weather", "SunnyDay", "end", False),
    (("rain", "stopped"), "weather", "RainDance", "end", False),
    (("sandstorm", "subsided"), "weather", "Sandstorm", "end", False),
    (("grass", "disappeared"), "terrain", "Grassy Terrain", "end", False),
    (("electricity", "disappeared"), "terrain", "Electric Terrain", "end", False),
    (("weirdness", "disappeared"), "terrain", "Psychic Terrain", "end", False),
    (("mist", "disappeared"), "terrain", "Misty Terrain", "end", False),
    (("dimensions", "returned"), "pseudo_weather", "Trick Room", "end", False),
    (("dimensions", "normal"), "pseudo_weather", "Trick Room", "end", False),
    (("veil", "wore"), "side_condition", "Aurora Veil", "end", True),
    (("reflect", "wore"), "side_condition", "Reflect", "end", True),
    (("screen", "wore"), "side_condition", "Light Screen", "end", True),
    (("petered",), "side_condition", "Tailwind", "end", True),
    (("started", "snow"), "weather", "Snow", "start", False),
    (("sunlight", "harsh"), "weather", "SunnyDay", "start", False),
    (("started", "rain"), "weather", "RainDance", "start", False),
    (("sandstorm", "kicked"), "weather", "Sandstorm", "start", False),
    (("grass", "grew"), "terrain", "Grassy Terrain", "start", False),
    (("electric", "current"), "terrain", "Electric Terrain", "start", False),
    (("battlefield", "weird"), "terrain", "Psychic Terrain", "start", False),
    (("mist", "swirled"), "terrain", "Misty Terrain", "start", False),
    (("twisted", "dimensions"), "pseudo_weather", "Trick Room", "start", False),
    (("veil", "made"), "side_condition", "Aurora Veil", "start", True),
    (("reflect", "made"), "side_condition", "Reflect", "start", True),
    (("screen", "made"), "side_condition", "Light Screen", "start", True),
    (("tailwind", "blew"), "side_condition", "Tailwind", "start", True),
    (("started", "blowing"), "side_condition", "Tailwind", "start", True),
    (("tailwind", "blowing"), "side_condition", "Tailwind", "start", True),
    (("snowing",), "weather", "Snow", "continue", False),
    (("snow", "continues"), "weather", "Snow", "continue", False),
    (("rain", "continues"), "weather", "RainDance", "continue", False),
    (("sunlight", "strong"), "weather", "SunnyDay", "continue", False),
    (("sandstorm", "raging"), "weather", "Sandstorm", "continue", False),
    (("by", "sandstorm"), "weather", "Sandstorm", "continue", False),
)

# Ability popups start weather/terrain; Terrain Seeds only fire while their terrain is up.
_POPUP_RULES: tuple[tuple[tuple[str, ...], FieldKind, str, FieldAction], ...] = (
    (("snow", "warning"), "weather", "Snow", "start"),
    (("drought",), "weather", "SunnyDay", "start"),
    (("drizzle",), "weather", "RainDance", "start"),
    (("sand", "stream"), "weather", "Sandstorm", "start"),
    (("grassy", "surge"), "terrain", "Grassy Terrain", "start"),
    (("psychic", "surge"), "terrain", "Psychic Terrain", "start"),
    (("electric", "surge"), "terrain", "Electric Terrain", "start"),
    (("misty", "surge"), "terrain", "Misty Terrain", "start"),
    (("grassy", "seed"), "terrain", "Grassy Terrain", "continue"),
    (("psychic", "seed"), "terrain", "Psychic Terrain", "continue"),
    (("electric", "seed"), "terrain", "Electric Terrain", "continue"),
    (("misty", "seed"), "terrain", "Misty Terrain", "continue"),
)

_FIELD_WIDE_BANNER_KINDS = frozenset({"weather", "terrain", "pseudo_weather"})


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z]+", text.lower())


def _has_token(tokens: list[str], word: str) -> bool:
    # Up to two trailing characters of OCR slack ("snowl", "weirdl") but not a different word
    # ("electricity" is not "electric", "weirdness" is not "weird").
    return any(t == word or (t.startswith(word) and len(t) - len(word) <= 2) for t in tokens)


def _match(tokens: list[str], required: tuple[str, ...]) -> bool:
    return all(_has_token(tokens, w) for w in required)


def normalize_log(text: str | None, *, t_s: float = 0.0, turn: int = 0) -> FieldEvent | None:
    """Map one battle-log line to a field event (or ``None`` when it is not about the field)."""
    if not text:
        return None
    toks = _tokens(text)
    if not toks:
        return None
    if _match(toks, ("pointed", "stones")):
        # Setup and removal identify the affected side. A truncated "opposing"
        # must not put rocks on our side. A move announcement alone can fail.
        own = "your" in toks
        opp = _has_token(toks, "opposing")
        if own == opp:
            return None
        if any(_has_token(toks, word) for word in ("disappeared", "removed", "cleared", "blew", "blown")):
            action: FieldAction = "end"
        elif _has_token(toks, "float"):
            action = "start"
        elif _has_token(toks, "dug"):
            action = "continue"
        else:
            return None
        return FieldEvent("side_condition", "Stealth Rock", action, "opp" if opp else "own",
                          "log", float(t_s), int(turn), raw=text.strip())
    for required, kind, name, action, sided in _LOG_RULES:
        if _match(toks, required):
            side: FieldSide = "field"
            if sided:
                side = "opp" if _has_token(toks, "opposing") else "own"
            return FieldEvent(kind, name, action, side, "log", float(t_s), int(turn), raw=text.strip())
    return None


def normalize_popup(
    text: str | None, *, is_opponent: bool = False, t_s: float = 0.0, turn: int = 0
) -> FieldEvent | None:
    """Map one ability/item popup ("Froslass's Snow Warning") to a field event."""
    if not text:
        return None
    low = text.lower()
    if sum(ch.isalpha() for ch in text) < 4 or "battle info" in low or "battle into" in low or "move info" in low:
        return None
    toks = _tokens(text)
    for required, kind, name, action in _POPUP_RULES:
        if _match(toks, required):
            return FieldEvent(kind, name, action, "field", "popup", float(t_s), int(turn), raw=text.strip())
    return None


def normalize_banner(banner: dict[str, Any] | None, *, t_s: float = 0.0, turn: int = 0) -> FieldEvent | None:
    """Map a ``read_switch_field_banner`` reading to a ``continue`` event carrying the ticker count.

    Side-condition readings are dropped: the ticker never shows side conditions and has no side.
    """
    if not banner:
        return None
    kind = banner.get("kind")
    name = banner.get("name")
    if kind not in _FIELD_WIDE_BANNER_KINDS or not name:
        return None
    left = banner.get("turns_left")
    total = banner.get("turns_total")
    if not (isinstance(left, int) and isinstance(total, int) and 1 <= left <= total <= LIGHT_CLAY_TURNS):
        left, total = None, None
    return FieldEvent(
        kind,  # type: ignore[arg-type]
        str(name),
        "continue",
        "field",
        "banner",
        float(t_s),
        int(turn),
        turns_left=left,
        turns_total=total,
        raw=str(banner.get("raw") or ""),
    )


# --------------------------------------------------------------------------------------------
# Tracker
# --------------------------------------------------------------------------------------------


@dataclass
class ActiveFieldEffect:
    kind: FieldKind
    name: str
    side: FieldSide
    started_turn: int
    start_source: FieldSource
    total: int | None
    # Turns left (current turn included) at the command menu of ``anchor_turn``; None = unknown.
    anchor_turn: int | None = None
    anchor_left: int | None = None
    count_source: str = "estimate"
    sources: list[str] = field(default_factory=list)

    def turns_left_at(self, turn: int) -> int | None:
        if self.anchor_turn is None or self.anchor_left is None:
            return None
        return self.anchor_left - (turn - self.anchor_turn)

    def to_dict(self, turn: int) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "side": self.side,
            "started_turn": self.started_turn,
            "turns_left": self.turns_left_at(turn),
            "turns_total": self.total,
            "count_source": self.count_source,
            "sources": list(self.sources[-6:]),
        }


@dataclass(frozen=True)
class FieldChange:
    """One change to the projected field state: ``after`` is None when the slot was cleared."""

    slot: str
    kind: FieldKind
    side: FieldSide
    before: str | None
    after: str | None
    event: FieldEvent


class FieldTracker:
    """Owns the field state: applies typed events once, expires effects by turn count."""

    def __init__(self, *, own_screen_turns: int = DEFAULT_TURNS, opp_screen_turns: int = LIGHT_CLAY_TURNS):
        # Own screens: exact from the own team's items. Opponent screens: the longest legal duration
        # (Light Clay), so turn counting never drops a live screen early; the wear-off line ends it sooner.
        self.own_screen_turns = int(own_screen_turns)
        self.opp_screen_turns = int(opp_screen_turns)
        self.reset()

    def reset(self) -> None:
        self.effects: dict[str, ActiveFieldEffect] = {}
        self.history: list[FieldEvent] = []
        self.observation_counts: dict[tuple[Any, ...], int] = {}
        self.count_conflicts: list[dict[str, Any]] = []

    # ---- projections ----------------------------------------------------------------------
    @property
    def weather(self) -> str | None:
        eff = self.effects.get("weather")
        return eff.name if eff else None

    @property
    def terrain(self) -> str | None:
        eff = self.effects.get("terrain")
        return eff.name if eff else None

    @property
    def trick_room(self) -> bool:
        return "pseudo_weather:Trick Room" in self.effects

    def side_conditions(self, side: str) -> set[str]:
        return {e.name for e in self.effects.values() if e.kind == "side_condition" and e.side == side}

    def snapshot(self, turn: int) -> list[dict[str, Any]]:
        return [self.effects[k].to_dict(turn) for k in sorted(self.effects)]

    # ---- updates --------------------------------------------------------------------------
    def _total_for(self, ev: FieldEvent) -> int | None:
        if ev.name == "Stealth Rock":
            return None
        if ev.turns_total:
            return int(ev.turns_total)
        if ev.kind == "side_condition":
            if ev.name == "Tailwind":
                return TAILWIND_TURNS
            if ev.name in SCREENS:
                return self.own_screen_turns if ev.side == "own" else self.opp_screen_turns
        return DEFAULT_TURNS

    def apply(self, ev: FieldEvent, *, after_residual: bool = False) -> FieldChange | None:
        """Apply one event; returns the change to the projected state, or None (duplicate / no-op).

        ``after_residual``: the effect started after the turn's end-of-turn countdown (an end-of-turn
        replacement), so it shows its full count at the next command menu.
        """
        obs_key = (ev.slot, ev.name, ev.action, ev.source, ev.turn, ev.turns_left)
        self.observation_counts[obs_key] = self.observation_counts.get(obs_key, 0) + 1
        cur = self.effects.get(ev.slot)
        tag = f"{ev.source}:{ev.action}@T{ev.turn}"

        if ev.action == "end":
            if cur is None or cur.name != ev.name:
                return None
            del self.effects[ev.slot]
            self.history.append(ev)
            return FieldChange(ev.slot, ev.kind, ev.side, cur.name, None, ev)

        # Persistent hazards use the same unanchored state for setup and
        # later damage evidence. Repeated observations never reset the start.
        total = self._total_for(ev)
        if ev.action == "start" and total is not None:
            if cur is not None and cur.name == ev.name and (cur.started_turn == ev.turn or ev.source == "popup"):
                # Same start read again (log + popup, OCR variants), or an ability re-trigger on an
                # effect that is already up (the game does not reset its count).
                if tag not in cur.sources:
                    cur.sources.append(tag)
                return None
            full = ev.turn <= 0 or after_residual
            eff = ActiveFieldEffect(
                kind=ev.kind,
                name=ev.name,
                side=ev.side,
                started_turn=ev.turn,
                start_source=ev.source,
                total=total,
                anchor_turn=max(1, ev.turn + 1),
                anchor_left=total if full else total - 1,
                count_source="estimate",
                sources=[tag],
            )
            self.effects[ev.slot] = eff
            self.history.append(ev)
            return FieldChange(ev.slot, ev.kind, ev.side, cur.name if cur else None, ev.name, ev)

        # continue: positive evidence the effect is up now (ticker count, residual message, Seed).
        if cur is not None and cur.name == ev.name:
            if ev.turns_left is not None:
                expected = cur.turns_left_at(ev.turn)
                if expected is not None and expected != ev.turns_left:
                    # estimate: start-turn guess was off; ticker: our turn counter drifted since the last reading.
                    self.count_conflicts.append({
                        "name": ev.name,
                        "turn": ev.turn,
                        "expected_left": expected,
                        "ticker_left": ev.turns_left,
                        "previous_count_source": cur.count_source,
                        "t_s": round(float(ev.t_s), 2),
                    })
                cur.anchor_turn = ev.turn
                cur.anchor_left = int(ev.turns_left)
                cur.total = int(ev.turns_total or cur.total)
                cur.count_source = "ticker"
            if tag not in cur.sources:
                cur.sources.append(tag)
            return None
        eff = ActiveFieldEffect(
            kind=ev.kind,
            name=ev.name,
            side=ev.side,
            started_turn=ev.turn,
            start_source=ev.source,
            total=total,
            anchor_turn=ev.turn if ev.turns_left is not None else None,
            anchor_left=int(ev.turns_left) if ev.turns_left is not None else None,
            count_source="persistent" if total is None else ("ticker" if ev.turns_left is not None else "unknown"),
            sources=[tag],
        )
        self.effects[ev.slot] = eff
        self.history.append(ev)
        return FieldChange(ev.slot, ev.kind, ev.side, cur.name if cur else None, ev.name, ev)

    def advance_turn(self, turn: int, t_s: float = 0.0) -> list[FieldChange]:
        """Expire every effect whose count reaches zero at the command menu of ``turn``."""
        changes: list[FieldChange] = []
        for slot, eff in list(self.effects.items()):
            left = eff.turns_left_at(turn)
            if left is None or left > 0:
                continue
            del self.effects[slot]
            ev = FieldEvent(
                eff.kind,
                eff.name,
                "end",
                eff.side,
                "turn_count",
                float(t_s),
                int(turn),
                turns_left=0,
                turns_total=eff.total,
                raw=f"{eff.name}: {eff.total} turns elapsed ({eff.count_source} count)",
            )
            self.history.append(ev)
            changes.append(FieldChange(slot, eff.kind, eff.side, eff.name, None, ev))
        return changes
