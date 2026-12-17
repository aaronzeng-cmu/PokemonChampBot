"""Numeric Effective Speed geometry: domain, ticks, collision lanes.

Qt-free so layout can be tested without PySide6. Widgets consume
:class:`SpeedLineLayout`. Trick Room mirrors plotted x so slower Pokémon
sit on the right, where faster Pokémon sit otherwise. Priority does not
move a mark.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, floor, log10
from typing import Sequence

from .presentation import SpeedValueView, HIGHER_SPEED_CAPTION, TRICK_ROOM_CAPTION

ICON_TARGET_PX = 40
ICON_PX = 32
COMPACT_ICON_TARGET_PX = 34
COMPACT_ICON_PX = 28
LABEL_GAP_PX = 4
DOMAIN_PAD_FRAC = 0.08
MIN_DOMAIN_PAD = 8.0
MIN_DOMAIN_SPAN = 20.0
LANE_PITCH_PX = 44
COMPACT_LANE_PITCH_PX = 40
RESERVED_LANES = 1
AXIS_THICKNESS = 1
UNKNOWN_GROUP_LABEL = "Unknown"

@dataclass(frozen=True)
class SpeedAxisDomain:
    """Padded numeric window, stable for one battle/epoch until an outlier."""

    low: float
    high: float
    battle_key: tuple[str, str, int] = ("", "", 0)

    @property
    def span(self) -> float:
        return max(self.high - self.low, 1e-6)

    def contains(self, low: float, high: float) -> bool:
        return low >= self.low and high <= self.high

    def map_frac(self, value: float) -> float:
        return (value - self.low) / self.span


@dataclass(frozen=True)
class SpeedTick:
    value: float
    frac: float
    label: str


@dataclass(frozen=True)
class SpeedMarkLayout:
    """One Pokémon on the numeric line. ``frac`` is the icon/label x, 0–1."""

    entity_id: str
    side: str
    slot: str | None
    form_label: str
    value_text: str
    accessible_name: str
    frac: float
    frac_low: float | None
    frac_high: float | None
    lane: int
    is_exact: bool
    is_interval: bool
    is_unknown: bool
    assumed: bool
    icon_key: str
    icon_missing: bool
    provenance_label: str
    label_width: float
    low: int | None = None
    high: int | None = None
    species: str = ""
    modifiers: tuple[str, ...] = ()
    potential_mega: bool = False

    @property
    def prefer_below(self) -> bool:
        return self.is_interval


@dataclass(frozen=True)
class SpeedLineLayout:
    domain: SpeedAxisDomain | None
    plot_left: float
    plot_width: float
    axis_y: float
    height: float
    ticks: tuple[SpeedTick, ...]
    marks: tuple[SpeedMarkLayout, ...]
    unknowns: tuple[SpeedMarkLayout, ...]
    caption: str
    legend_own: str = ""
    legend_opp: str = ""
    icon_target: int = ICON_TARGET_PX
    icon_size: int = ICON_PX
    compact: bool = False
    trick_room: bool = False
    lane_pitch: float = LANE_PITCH_PX

    def mark_for(self, entity_id: str) -> SpeedMarkLayout | None:
        for mark in (*self.marks, *self.unknowns):
            if mark.entity_id == entity_id:
                return mark
        return None


def speed_caption(*, trick_room: bool) -> str:
    return TRICK_ROOM_CAPTION if trick_room else HIGHER_SPEED_CAPTION


def display_frac(frac: float, *, trick_room: bool) -> float:
    """Map a left-to-right speed fraction. Trick Room puts slower on the right."""

    if trick_room:
        return 1.0 - frac
    return frac


def reserved_speed_line_height(*, compact: bool = False, dpi_scale: float = 1.0) -> float:
    """Minimum height for one mark on each side; collisions expand it."""

    scale = max(dpi_scale, 0.5)
    icon_target = int(round((COMPACT_ICON_TARGET_PX if compact else ICON_TARGET_PX) * scale))
    pitch = (COMPACT_LANE_PITCH_PX if compact else LANE_PITCH_PX) * scale
    top_pad = 12 * scale
    label_room = 18 * scale
    axis_y = top_pad + (RESERVED_LANES * pitch) + icon_target / 2.0 + 10 * scale
    height = axis_y + (RESERVED_LANES * pitch) + icon_target / 2.0 + label_room + 8 * scale
    return max(height, 120 * scale)


def battle_domain_key(session_id: str, battle_id: str, epoch: int) -> tuple[str, str, int]:
    return (session_id, battle_id, epoch)


def padded_domain(bounds: Sequence[tuple[float, float]]) -> tuple[float, float]:
    """Inclusive window around visible Speeds. All-equal still has a span."""
    if not bounds:
        return (0.0, MIN_DOMAIN_SPAN)
    low = min(pair[0] for pair in bounds)
    high = max(pair[1] for pair in bounds)
    span = high - low
    if span <= 0:
        pad = max(MIN_DOMAIN_PAD, MIN_DOMAIN_SPAN / 2.0)
        return (low - pad, high + pad)
    pad = max(span * DOMAIN_PAD_FRAC, MIN_DOMAIN_PAD)
    return (low - pad, high + pad)


def stabilize_domain(
    bounds: Sequence[tuple[float, float]],
    *,
    battle_key: tuple[str, str, int],
    previous: SpeedAxisDomain | None,
) -> SpeedAxisDomain:
    low, high = padded_domain(bounds)
    if previous is None or previous.battle_key != battle_key:
        return SpeedAxisDomain(low=low, high=high, battle_key=battle_key)
    if previous.contains(low, high):
        return previous
    return SpeedAxisDomain(
        low=min(previous.low, low),
        high=max(previous.high, high),
        battle_key=battle_key,
    )


def nice_ticks(low: float, high: float, *, count: int = 6) -> tuple[float, ...]:
    span = max(high - low, 1e-6)
    raw = span / max(count - 1, 1)
    if raw <= 0:
        return (low, high)
    exponent = floor(log10(raw))
    fraction = raw / (10 ** exponent)
    if fraction < 1.5:
        nice = 1.0
    elif fraction < 3.0:
        nice = 2.0
    elif fraction < 7.0:
        nice = 5.0
    else:
        nice = 10.0
    step = nice * (10 ** exponent)
    start = ceil(low / step) * step
    values: list[float] = []
    value = start
    while value <= high + step * 1e-9:
        if low - 1e-9 <= value <= high + 1e-9:
            values.append(value)
        value += step
    if not values:
        values = [low, high]
    return tuple(values)


def _label_width(text: str, *, char_px: float, min_width: float) -> float:
    return max(min_width, len(text) * char_px)


def _half_width(mark: SpeedMarkLayout, icon_target: float) -> float:
    return max(icon_target / 2.0, mark.label_width / 2.0)


def assign_lanes(
    marks: Sequence[SpeedMarkLayout],
    *,
    plot_width: float,
    icon_target: float,
    pad: float = LABEL_GAP_PX,
) -> tuple[SpeedMarkLayout, ...]:
    """Stack overlapping icons vertically; keep numeric x. Sides never cross the axis."""
    if plot_width <= 0:
        return tuple(marks)
    ordered = sorted(marks, key=lambda item: (item.frac, item.entity_id))
    placed: list[SpeedMarkLayout] = []
    for mark in ordered:
        preferred = [1, 2, 3, 4, 5] if mark.side == "them" else [-1, -2, -3, -4, -5]
        lane = preferred[-1]
        for candidate in preferred:
            conflict = False
            for other in placed:
                if other.lane != candidate:
                    continue
                min_dx = (
                    _half_width(mark, icon_target) + _half_width(other, icon_target) + pad
                ) / plot_width
                if abs(mark.frac - other.frac) < min_dx:
                    conflict = True
                    break
            if not conflict:
                lane = candidate
                break
        placed.append(replace(mark, lane=lane))
    return tuple(placed)


def layout_speed_line(
    values: Sequence[SpeedValueView],
    *,
    width: float,
    compact: bool = False,
    dpi_scale: float = 1.0,
    trick_room: bool = False,
    previous_domain: SpeedAxisDomain | None = None,
    battle_key: tuple[str, str, int] = ("", "", 0),
    char_px: float | None = None,
    left_gutter: float = 36.0,
    right_gutter: float = 44.0,
) -> SpeedLineLayout:
    """Place Pokémon on one Effective Speed axis.

    Outside Trick Room, higher Speed is to the right. Under Trick Room the
    axis is mirrored so the slower Pokémon, which act first at equal
    priority, stay on the right.
    """
    scale = max(dpi_scale, 0.5)
    icon_target = int(round((COMPACT_ICON_TARGET_PX if compact else ICON_TARGET_PX) * scale))
    icon_size = int(round((COMPACT_ICON_PX if compact else ICON_PX) * scale))
    pitch = (COMPACT_LANE_PITCH_PX if compact else LANE_PITCH_PX) * scale
    plot_left = left_gutter * scale
    plot_width = max(40.0, width - (left_gutter + right_gutter) * scale)
    glyph = char_px if char_px is not None else (6.4 if compact else 7.0) * scale

    numeric: list[SpeedValueView] = []
    unknown_values: list[SpeedValueView] = []
    for value in values:
        if value.unknown or value.low is None or value.high is None:
            unknown_values.append(value)
        else:
            numeric.append(value)

    domain: SpeedAxisDomain | None = None
    ticks: tuple[SpeedTick, ...] = ()
    if numeric:
        bounds = [(float(item.low), float(item.high)) for item in numeric]  # type: ignore[arg-type]
        domain = stabilize_domain(bounds, battle_key=battle_key, previous=previous_domain)
        ticks = tuple(
            SpeedTick(
                value=tick,
                frac=display_frac(domain.map_frac(tick), trick_room=trick_room),
                label=_tick_label(tick),
            )
            for tick in nice_ticks(domain.low, domain.high)
        )

    raw_marks: list[SpeedMarkLayout] = []
    for value in numeric:
        assert value.low is not None and value.high is not None
        low = float(value.low)
        high = float(value.high)
        is_exact = bool(value.is_exact and low == high)
        anchor = low if is_exact else (low + high) / 2.0
        frac = display_frac(domain.map_frac(anchor), trick_room=trick_room) if domain else 0.5
        if domain and not is_exact:
            mapped_low = display_frac(domain.map_frac(low), trick_room=trick_room)
            mapped_high = display_frac(domain.map_frac(high), trick_room=trick_room)
            frac_low = min(mapped_low, mapped_high)
            frac_high = max(mapped_low, mapped_high)
        else:
            frac_low = None
            frac_high = None
        label = value.value_text + (" *" if value.assumed else "")
        raw_marks.append(
            SpeedMarkLayout(
                entity_id=value.entity_id,
                side=value.side,
                slot=value.slot,
                form_label=value.form_label,
                value_text=label,
                accessible_name=value.accessible_name,
                frac=frac,
                frac_low=frac_low,
                frac_high=frac_high,
                lane=0,
                is_exact=is_exact,
                is_interval=not is_exact,
                is_unknown=False,
                assumed=value.assumed,
                icon_key=value.icon_key,
                icon_missing=value.icon_missing,
                provenance_label=value.provenance_label,
                label_width=_label_width(label, char_px=glyph, min_width=float(icon_target)),
                low=value.low,
                high=value.high,
                species=value.species,
                modifiers=value.modifiers,
                potential_mega=value.potential_mega,
            )
        )

    marks = assign_lanes(raw_marks, plot_width=plot_width, icon_target=float(icon_target))
    top_pad = 12 * scale
    label_room = 18 * scale
    upper_lanes = max((RESERVED_LANES, *(max(0, -mark.lane) for mark in marks)))
    lower_lanes = max((RESERVED_LANES, *(max(0, mark.lane) for mark in marks)))
    axis_y = top_pad + (upper_lanes * pitch) + icon_target / 2.0 + 10 * scale
    height = axis_y + (lower_lanes * pitch) + icon_target / 2.0 + label_room + 8 * scale
    if unknown_values:
        height += icon_target + 20 * scale

    unknowns = tuple(
        SpeedMarkLayout(
            entity_id=value.entity_id,
            side=value.side,
            slot=value.slot,
            form_label=value.form_label,
            value_text=UNKNOWN_GROUP_LABEL,
            accessible_name=value.accessible_name,
            frac=0.0,
            frac_low=None,
            frac_high=None,
            lane=0,
            is_exact=False,
            is_interval=False,
            is_unknown=True,
            assumed=value.assumed,
            icon_key=value.icon_key,
            icon_missing=value.icon_missing,
            provenance_label=value.provenance_label,
            label_width=_label_width(UNKNOWN_GROUP_LABEL, char_px=glyph, min_width=float(icon_target)),
            species=value.species,
            modifiers=value.modifiers,
            potential_mega=value.potential_mega,
        )
        for value in unknown_values
    )

    caption = ""
    if any(mark.assumed for mark in marks):
        caption = "* Assumed. Interval center is a label anchor, not a prediction."
    elif any(mark.is_interval for mark in marks):
        caption = "Interval center is a label anchor, not a prediction."

    return SpeedLineLayout(
        domain=domain,
        plot_left=plot_left,
        plot_width=plot_width,
        axis_y=axis_y,
        height=max(height, 120 * scale),
        ticks=ticks,
        marks=marks,
        unknowns=unknowns,
        caption=caption,
        icon_target=icon_target,
        icon_size=icon_size,
        compact=compact,
        trick_room=trick_room,
        lane_pitch=pitch,
    )


def _tick_label(value: float) -> str:
    if abs(value - round(value)) < 1e-6:
        return str(int(round(value)))
    return f"{value:.0f}"
