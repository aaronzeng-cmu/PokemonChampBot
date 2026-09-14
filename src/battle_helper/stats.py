"""Champions stat mathematics with explicit stat-system provenance.

Pokémon Champions replaces the cartridge stat formula. The authority is
``data/mods/champions/scripts.ts`` in the pinned Showdown checkout, whose
``statModify`` reduces, for a format without ``Level Clause Mod`` (which
includes Regulation M-C), to::

    hp    = base + points + 75
    other = base + points + 20        then nature: trunc(stat * 110 or 90 / 100)

There is no level term and no IV term. A "spread" of 0-32 points per stat and
66 points total is pasted into Showdown under an ``EVs:`` label, which is why
imported text must always carry its stat system rather than being guessed from
the numbers.

The classic-EV bridge is exact rather than approximate: substituting
``evs = 8 * points - 4`` (and 0 for 0 points) into the cartridge level-50
formula reproduces the Champions value for every base stat, which is what makes
a conventional gen-9 engine usable for cross-checking. The reverse direction is
lossy, so it is reported as such instead of being applied silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Iterable, Literal, Mapping, Sequence

StatId = Literal["hp", "atk", "def", "spa", "spd", "spe"]

STAT_IDS: tuple[StatId, ...] = ("hp", "atk", "def", "spa", "spd", "spe")
BATTLE_STAT_IDS: tuple[StatId, ...] = ("atk", "def", "spa", "spd", "spe")
STAT_LABELS: Mapping[StatId, str] = {
    "hp": "HP",
    "atk": "Atk",
    "def": "Def",
    "spa": "SpA",
    "spd": "SpD",
    "spe": "Spe",
}
SHOWDOWN_STAT_ORDER: tuple[str, ...] = ("HP", "Atk", "Def", "SpA", "SpD", "Spe")
_SHOWDOWN_TO_ID: Mapping[str, StatId] = {
    "HP": "hp",
    "Atk": "atk",
    "Def": "def",
    "SpA": "spa",
    "SpD": "spd",
    "Spe": "spe",
}

CHAMPIONS_LEVEL = 50
CHAMPIONS_HP_OFFSET = 75
CHAMPIONS_OTHER_OFFSET = 20
CHAMPIONS_MAX_PER_STAT = 32
CHAMPIONS_MAX_TOTAL = 66
NATURE_PLUS_NUMERATOR = 110
NATURE_MINUS_NUMERATOR = 90
CLASSIC_MAX_PER_STAT = 252
CLASSIC_MAX_TOTAL = 508
CLASSIC_DEFAULT_IV = 31

# Gen 3+ nature table (id -> boosted, lowered). Validated against the pinned
# Showdown dex bundle by tests/test_battle_helper_stats.py.
NATURES: Mapping[str, tuple[StatId | None, StatId | None]] = {
    "hardy": (None, None),
    "lonely": ("atk", "def"),
    "brave": ("atk", "spe"),
    "adamant": ("atk", "spa"),
    "naughty": ("atk", "spd"),
    "bold": ("def", "atk"),
    "docile": (None, None),
    "relaxed": ("def", "spe"),
    "impish": ("def", "spa"),
    "lax": ("def", "spd"),
    "timid": ("spe", "atk"),
    "hasty": ("spe", "def"),
    "serious": (None, None),
    "jolly": ("spe", "spa"),
    "naive": ("spe", "spd"),
    "modest": ("spa", "atk"),
    "mild": ("spa", "def"),
    "quiet": ("spa", "spe"),
    "bashful": (None, None),
    "rash": ("spa", "spd"),
    "calm": ("spd", "atk"),
    "gentle": ("spd", "def"),
    "sassy": ("spd", "spe"),
    "careful": ("spd", "spa"),
    "quirky": (None, None),
}

# Boost stage multipliers for ordinary stats (gen 3+).
BOOST_MULTIPLIERS: Mapping[int, tuple[int, int]] = {
    -6: (2, 8), -5: (2, 7), -4: (2, 6), -3: (2, 5), -2: (2, 4), -1: (2, 3),
    0: (1, 1),
    1: (3, 2), 2: (4, 2), 3: (5, 2), 4: (6, 2), 5: (7, 2), 6: (8, 2),
}

HpRounding = Literal["unverified", "floor", "round", "ceil"]


class StatSystem(Enum):
    """How to read the six numbers attached to an imported or observed spread."""

    CHAMPIONS_POINTS = "champions_points"
    CLASSIC_EV = "classic_ev"
    FINAL_STATS = "final_stats"
    UNKNOWN = "unknown"


class SpreadError(ValueError):
    """An imported spread cannot be interpreted in the declared stat system."""


def normalize_nature(nature: object) -> str:
    text = str(nature or "").strip().lower()
    return text if text in NATURES else ""


def nature_effect(nature: object, stat: StatId) -> Literal[-1, 0, 1]:
    """+1 when the nature raises this stat, -1 when it lowers it, else 0."""
    plus, minus = NATURES.get(normalize_nature(nature), (None, None))
    if stat == plus and stat != minus:
        return 1
    if stat == minus and stat != plus:
        return -1
    return 0


def apply_nature(value: int, effect: int) -> int:
    """Champions nature rounding: trunc(stat * 110 / 100) / trunc(stat * 90 / 100).

    The simulator truncates to 16 bits first; that only matters far above any
    reachable Champions stat, so plain integer division is exact here and the
    differential stat test covers the whole reachable range.
    """
    if effect > 0:
        return value * NATURE_PLUS_NUMERATOR // 100
    if effect < 0:
        return value * NATURE_MINUS_NUMERATOR // 100
    return value


def champions_stat(
    base: int,
    points: int,
    *,
    stat: StatId,
    nature: object = "",
    level: int = CHAMPIONS_LEVEL,
    level_scaled: bool = False,
) -> int:
    """One final stat from a base stat and Champions stat points.

    ``level_scaled`` selects the ``Level Clause Mod`` variant, which no ranked
    Champions regulation currently uses. It exists so a future format that does
    enable the rule cannot silently fall back to the flat formula.
    """
    if level_scaled:
        shared = (2 * base + CLASSIC_DEFAULT_IV + max(2 * points - 1, 0)) * level // 100
        if stat == "hp":
            return shared + level + 10
        return apply_nature(shared + 5, nature_effect(nature, stat))
    if stat == "hp":
        return base + points + CHAMPIONS_HP_OFFSET
    return apply_nature(base + points + CHAMPIONS_OTHER_OFFSET, nature_effect(nature, stat))


def classic_stat(
    base: int,
    evs: int,
    *,
    stat: StatId,
    nature: object = "",
    ivs: int = CLASSIC_DEFAULT_IV,
    level: int = CHAMPIONS_LEVEL,
) -> int:
    """Cartridge gen-3+ stat formula, used only to cross-check the bridge."""
    if stat == "hp":
        return (2 * base + ivs + evs // 4 + 100) * level // 100 + 10
    value = (2 * base + ivs + evs // 4) * level // 100 + 5
    return apply_nature(value, nature_effect(nature, stat))


def points_to_classic_evs(points: int) -> int:
    """Exact classic-EV equivalent of a Champions stat point count.

    ``statModify`` substitutes ``max(2 * points - 1, 0)`` where the cartridge
    formula uses ``evs // 4``, so ``8 * points - 4`` EVs reproduce the Champions
    stat exactly at level 50.
    """
    if points <= 0:
        return 0
    return 8 * points - 4


def classic_evs_to_points(evs: int) -> tuple[int, bool]:
    """Champions points for a classic EV count, plus whether it is exact."""
    if evs <= 0:
        return 0, True
    points = (evs + 4) / 8
    rounded = max(1, min(CHAMPIONS_MAX_PER_STAT, round(points)))
    return rounded, points_to_classic_evs(rounded) == evs


def boosted_stat(value: int, stage: int) -> int:
    """Apply a stat stage to a raw stat (numerator/denominator, truncated)."""
    numerator, denominator = BOOST_MULTIPLIERS[max(-6, min(6, int(stage)))]
    return value * numerator // denominator


@dataclass(frozen=True)
class StatSpread:
    """Six numbers plus the system needed to interpret them.

    ``raw_text`` keeps the imported source line so a later reader can re-decide
    what an ambiguous record meant.
    """

    system: StatSystem
    values: Mapping[StatId, int]
    nature: str = ""
    level: int = CHAMPIONS_LEVEL
    raw_text: str = ""
    ivs: Mapping[StatId, int] | None = None
    issues: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        return sum(int(self.values.get(stat, 0)) for stat in STAT_IDS)

    @property
    def is_complete(self) -> bool:
        """True when the spread can produce final stats without borrowing."""
        return self.system in (StatSystem.CHAMPIONS_POINTS, StatSystem.CLASSIC_EV, StatSystem.FINAL_STATS)

    def as_points(self) -> Mapping[StatId, int]:
        if self.system is not StatSystem.CHAMPIONS_POINTS:
            raise SpreadError(f"Spread is {self.system.value}, not Champions stat points")
        return dict(self.values)

    def describe(self) -> str:
        parts = [
            f"{int(self.values.get(stat, 0))} {STAT_LABELS[stat]}"
            for stat in STAT_IDS
            if int(self.values.get(stat, 0))
        ]
        body = " / ".join(parts) if parts else "no investment"
        nature = f" {self.nature.title()}" if self.nature else ""
        return f"{body}{nature} [{self.system.value}]"

    def with_issue(self, issue: str) -> "StatSpread":
        if issue in self.issues:
            return self
        return replace(self, issues=self.issues + (issue,))


@dataclass(frozen=True)
class SpreadValidation:
    """Legality of a spread inside its own declared system."""

    legal: bool
    problems: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


def parse_stat_values(text: str) -> dict[StatId, int]:
    """Parse a Showdown ``EVs:``/``IVs:`` body such as ``20 HP / 32 Atk``."""
    out: dict[StatId, int] = {}
    for chunk in str(text).split("/"):
        parts = chunk.strip().split()
        if len(parts) < 2:
            continue
        amount, label = parts[0], parts[1]
        stat = _SHOWDOWN_TO_ID.get(label.strip().rstrip(","))
        if stat is None:
            continue
        try:
            out[stat] = int(amount)
        except ValueError:
            continue
    return out


def format_stat_values(values: Mapping[StatId, int], *, include_zero: bool = False) -> str:
    parts = [
        f"{int(values.get(_SHOWDOWN_TO_ID[label], 0))} {label}"
        for label in SHOWDOWN_STAT_ORDER
        if include_zero or int(values.get(_SHOWDOWN_TO_ID[label], 0))
    ]
    return " / ".join(parts)


def classify_spread_system(values: Mapping[StatId, int]) -> tuple[StatSystem, tuple[str, ...]]:
    """Guess a stat system from numbers alone, and say how weak the guess is.

    Champions and classic spreads overlap below 33 per stat, so a small spread
    is genuinely ambiguous. Callers must keep the declared system when one
    exists; this only exists for imports that carry no label at all.
    """
    total = sum(int(v) for v in values.values())
    per_stat = max([int(v) for v in values.values()], default=0)
    if per_stat > CLASSIC_MAX_PER_STAT or total > CLASSIC_MAX_TOTAL:
        return StatSystem.UNKNOWN, ("exceeds_both_systems",)
    if per_stat > CHAMPIONS_MAX_PER_STAT or total > CHAMPIONS_MAX_TOTAL:
        return StatSystem.CLASSIC_EV, ("only_classic_compatible",)
    if per_stat == 0 and total == 0:
        return StatSystem.UNKNOWN, ("empty_spread",)
    return StatSystem.UNKNOWN, ("ambiguous_champions_or_classic",)


def validate_spread(spread: StatSpread) -> SpreadValidation:
    """Check a spread against its own system's limits without repairing it."""
    problems: list[str] = []
    warnings: list[str] = []
    values = {stat: int(spread.values.get(stat, 0)) for stat in STAT_IDS}
    total = sum(values.values())

    if spread.nature and not normalize_nature(spread.nature):
        problems.append(f"unknown_nature:{spread.nature}")

    if spread.system is StatSystem.CHAMPIONS_POINTS:
        if any(value < 0 for value in values.values()):
            problems.append("negative_points")
        over = [stat for stat, value in values.items() if value > CHAMPIONS_MAX_PER_STAT]
        if over:
            problems.append("points_over_per_stat_cap:" + ",".join(sorted(over)))
        if total > CHAMPIONS_MAX_TOTAL:
            problems.append(f"points_over_total_cap:{total}")
    elif spread.system is StatSystem.CLASSIC_EV:
        if any(value < 0 for value in values.values()):
            problems.append("negative_evs")
        if any(value > CLASSIC_MAX_PER_STAT for value in values.values()):
            problems.append("evs_over_per_stat_cap")
        if total > CLASSIC_MAX_TOTAL:
            problems.append(f"evs_over_total_cap:{total}")
        warnings.append("classic_ev_import_needs_conversion")
    elif spread.system is StatSystem.FINAL_STATS:
        if any(value <= 0 for stat, value in values.items() if stat == "hp"):
            problems.append("non_positive_hp")
    else:
        warnings.append("unknown_stat_system")

    if spread.level != CHAMPIONS_LEVEL:
        warnings.append(f"non_standard_level:{spread.level}")

    return SpreadValidation(legal=not problems, problems=tuple(problems), warnings=tuple(warnings))


def convert_classic_to_points(spread: StatSpread) -> tuple[StatSpread, tuple[str, ...]]:
    """Convert a classic-EV spread to Champions points, reporting every loss.

    Callers must surface the returned notes: a converted spread is a modelling
    assumption about what the opponent might run, never an exact published one.
    """
    if spread.system is not StatSystem.CLASSIC_EV:
        raise SpreadError(f"Cannot convert a {spread.system.value} spread from classic EVs")
    notes: list[str] = []
    points: dict[StatId, int] = {}
    for stat in STAT_IDS:
        evs = int(spread.values.get(stat, 0))
        value, exact = classic_evs_to_points(evs)
        points[stat] = value
        if not exact:
            notes.append(f"inexact:{stat}:{evs}ev->{value}sp")
    total = sum(points.values())
    if total > CHAMPIONS_MAX_TOTAL:
        notes.append(f"over_total_after_conversion:{total}")
    converted = StatSpread(
        system=StatSystem.CHAMPIONS_POINTS,
        values=points,
        nature=spread.nature,
        level=spread.level,
        raw_text=spread.raw_text,
        issues=spread.issues + ("converted_from_classic_ev",) + tuple(notes),
    )
    return converted, tuple(notes)


def final_stats(
    base_stats: Mapping[str, int],
    spread: StatSpread,
    *,
    max_hp_override: int | None = None,
    level_scaled: bool = False,
) -> dict[StatId, int]:
    """Final stats for a spread, or the spread's own numbers when it is final."""
    if spread.system is StatSystem.FINAL_STATS:
        return {stat: int(spread.values.get(stat, 0)) for stat in STAT_IDS}
    if spread.system is StatSystem.CLASSIC_EV:
        out = {
            stat: classic_stat(
                int(base_stats[stat]),
                int(spread.values.get(stat, 0)),
                stat=stat,
                nature=spread.nature,
                ivs=int((spread.ivs or {}).get(stat, CLASSIC_DEFAULT_IV)),
                level=spread.level,
            )
            for stat in STAT_IDS
        }
    elif spread.system is StatSystem.CHAMPIONS_POINTS:
        out = {
            stat: champions_stat(
                int(base_stats[stat]),
                int(spread.values.get(stat, 0)),
                stat=stat,
                nature=spread.nature,
                level=spread.level,
                level_scaled=level_scaled,
            )
            for stat in STAT_IDS
        }
    else:
        raise SpreadError("Cannot derive final stats from an unknown stat system")
    if max_hp_override:
        out["hp"] = int(max_hp_override)
    return out


def champions_points_spread(
    values: Mapping[str, int] | Sequence[int],
    *,
    nature: str = "",
    raw_text: str = "",
) -> StatSpread:
    """Build a Champions-points spread from a mapping or HP-first sequence."""
    if isinstance(values, Mapping):
        data = {stat: int(values.get(stat, 0)) for stat in STAT_IDS}
    else:
        sequence = list(values)
        if len(sequence) != len(STAT_IDS):
            raise SpreadError(f"Expected {len(STAT_IDS)} stat values, got {len(sequence)}")
        data = {stat: int(sequence[index]) for index, stat in enumerate(STAT_IDS)}
    return StatSpread(
        system=StatSystem.CHAMPIONS_POINTS,
        values=data,
        nature=normalize_nature(nature),
        raw_text=raw_text,
    )


def final_stats_spread(values: Mapping[str, int], *, raw_text: str = "") -> StatSpread:
    """Build a spread from stats read off the in-game summary screen."""
    return StatSpread(
        system=StatSystem.FINAL_STATS,
        values={stat: int(values[stat]) for stat in STAT_IDS if stat in values},
        raw_text=raw_text,
    )


# --- Displayed HP percentage -------------------------------------------------
#
# An opposing HP bar shows a percentage, not a value. Turning it back into HP
# requires the display's rounding rule *and* a candidate maximum HP, so the
# result is an interval per candidate. The in-game rule is not yet verified, so
# the default widens across floor/round/ceil instead of pretending to know it.


def displayed_percent(hp: int, max_hp: int, *, rounding: HpRounding = "floor") -> int:
    if max_hp <= 0:
        raise ValueError("max_hp must be positive")
    if hp <= 0:
        return 0
    exact = 100 * hp / max_hp
    if rounding == "ceil":
        value = -((-100 * hp) // max_hp)
    elif rounding == "round":
        value = int(exact + 0.5)
    else:
        value = (100 * hp) // max_hp
    return int(max(0, min(100, value)))


def compatible_hp_values(
    percent: int,
    max_hp: int,
    *,
    rounding: HpRounding = "unverified",
) -> tuple[int, ...]:
    """Every current-HP value compatible with a displayed percentage."""
    if max_hp <= 0:
        raise ValueError("max_hp must be positive")
    percent = int(max(0, min(100, percent)))
    rules: tuple[HpRounding, ...] = (
        ("floor", "round", "ceil") if rounding == "unverified" else (rounding,)
    )
    matches = [
        hp
        for hp in range(1, max_hp + 1)
        if any(displayed_percent(hp, max_hp, rounding=rule) == percent for rule in rules)
    ]
    # A bar can round down to 0% while its owner is still standing, so a displayed
    # zero means "alive on very little HP" whenever such a value exists; only when
    # no living value displays 0% does it have to mean fainted.
    if percent == 0 and not matches:
        return (0,)
    return tuple(matches)


@dataclass(frozen=True)
class HpInterval:
    """An inclusive current-HP interval implied by a displayed percentage."""

    low: int
    high: int
    max_hp: int
    displayed_percent: int | None = None
    rounding: HpRounding = "unverified"
    exact: bool = False
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def width(self) -> int:
        return self.high - self.low + 1

    def clamp(self, hp: int) -> int:
        return max(self.low, min(self.high, hp))

    def describe(self) -> str:
        if self.exact or self.low == self.high:
            return f"{self.low}/{self.max_hp}"
        return f"{self.low}-{self.high}/{self.max_hp}"


def hp_interval_from_percent(
    percent: int,
    max_hp: int,
    *,
    rounding: HpRounding = "unverified",
) -> HpInterval:
    values = compatible_hp_values(percent, max_hp, rounding=rounding)
    if not values:
        return HpInterval(
            low=0,
            high=0,
            max_hp=max_hp,
            displayed_percent=percent,
            rounding=rounding,
            notes=("no_compatible_hp_for_percent",),
        )
    notes: tuple[str, ...] = ()
    if rounding == "unverified":
        notes = ("display_rounding_unverified",)
    return HpInterval(
        low=values[0],
        high=values[-1],
        max_hp=max_hp,
        displayed_percent=percent,
        rounding=rounding,
        exact=len(values) == 1,
        notes=notes,
    )


def hp_interval_exact(hp: int, max_hp: int) -> HpInterval:
    return HpInterval(low=int(hp), high=int(hp), max_hp=int(max_hp), exact=True)


@dataclass(frozen=True)
class HpObservation:
    """What we actually saw of a Pokémon's HP.

    Our own Pokémon show numbers, so ``current``/``maximum`` are set. An opposing
    Pokémon shows a bar percentage and nothing else: ``percent`` is set and the
    maximum stays unknown until a candidate set supplies one. Resolving the two
    cases is therefore a per-candidate operation, not a snapshot-time one.
    """

    current: int | None = None
    maximum: int | None = None
    percent: int | None = None
    rounding: HpRounding = "unverified"
    fainted: bool = False

    @property
    def is_exact(self) -> bool:
        return self.current is not None and self.maximum is not None

    @property
    def has_value(self) -> bool:
        return self.is_exact or self.percent is not None or self.fainted

    def resolve(self, max_hp: int | None) -> HpInterval | None:
        """The current-HP interval implied by this observation for a maximum HP."""
        if self.fainted:
            target = int(max_hp or self.maximum or 1)
            return HpInterval(low=0, high=0, max_hp=target, exact=True)
        if self.is_exact:
            assert self.current is not None and self.maximum is not None
            if max_hp and max_hp != self.maximum:
                # A candidate maximum that disagrees with an exact reading means
                # the reading and the candidate describe different Pokémon.
                return HpInterval(
                    low=min(self.current, max_hp),
                    high=min(self.current, max_hp),
                    max_hp=max_hp,
                    exact=True,
                    notes=("max_hp_disagrees_with_observation",),
                )
            return hp_interval_exact(self.current, self.maximum)
        if self.percent is not None:
            target = max_hp or self.maximum
            if not target:
                return None
            return hp_interval_from_percent(self.percent, target, rounding=self.rounding)
        return None

    def describe(self) -> str:
        if self.fainted:
            return "fainted"
        if self.is_exact:
            return f"{self.current}/{self.maximum}"
        if self.percent is not None:
            return f"{self.percent}% (max HP unknown)"
        return "unknown"


def hp_observed_exact(current: int, maximum: int) -> HpObservation:
    return HpObservation(current=int(current), maximum=int(maximum))


def hp_observed_percent(percent: int, *, rounding: HpRounding = "unverified") -> HpObservation:
    return HpObservation(percent=int(percent), rounding=rounding)


def stat_points_from_final(
    base_stats: Mapping[str, int],
    final: Mapping[str, int],
    *,
    nature: str = "",
) -> dict[StatId, list[int]]:
    """Champions point counts consistent with observed final stats.

    Used when the user types exact numbers off the summary screen: the point
    count is recoverable, but nature rounding can leave two candidates, so every
    stat returns a list rather than a single value.
    """
    out: dict[StatId, list[int]] = {}
    for stat in STAT_IDS:
        if stat not in final:
            continue
        target = int(final[stat])
        base = int(base_stats[stat])
        matches = [
            points
            for points in range(0, CHAMPIONS_MAX_PER_STAT + 1)
            if champions_stat(base, points, stat=stat, nature=nature) == target
        ]
        out[stat] = matches
    return out


def summarize_spreads(spreads: Iterable[StatSpread]) -> dict[str, object]:
    """Coverage summary for a candidate list, for the assumptions panel."""
    items = list(spreads)
    systems: dict[str, int] = {}
    for spread in items:
        systems[spread.system.value] = systems.get(spread.system.value, 0) + 1
    return {
        "count": len(items),
        "systems": systems,
        "complete": sum(1 for spread in items if spread.is_complete),
        "with_issues": sum(1 for spread in items if spread.issues),
    }
