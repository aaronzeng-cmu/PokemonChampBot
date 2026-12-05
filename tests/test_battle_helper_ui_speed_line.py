"""Numeric speed-line geometry: ties, overlaps, unknowns, Trick Room, DPI."""

from __future__ import annotations

import pytest

from src.battle_helper.ui.presentation import (
    HIGHER_SPEED_CAPTION,
    TRICK_ROOM_CAPTION,
    SpeedValueView,
    synthetic_recorded_layout,
    synthetic_trick_room,
    synthetic_unknown_speed,
)
from src.battle_helper.ui.speed_line import (
    SpeedMarkLayout,
    assign_lanes,
    layout_speed_line,
    padded_domain,
    reserved_speed_line_height,
    speed_caption,
    stabilize_domain,
)


def _mark(entity_id, side, slot, species, low, high, *, assumed=False, form=""):
    exact = low == high
    return SpeedValueView(
        entity_id=entity_id,
        side=side,
        slot=slot,
        value_text=str(low) if exact else f"{low}–{high}",
        provenance_label="Meta assumption" if assumed else "Your team",
        assumed=assumed,
        is_exact=exact,
        accessible_name=f"{side} {slot} {species} Speed",
        low=low,
        high=high,
        unknown=False,
        form_label=form or species,
        species=species,
        icon_key=species.lower().replace("-", ""),
        icon_missing=False,
    )


def _snow_values():
    return (
        _mark("us:1", "us", "B", "Incineroar", 96, 96),
        _mark("us:0", "us", "A", "Milotic", 103, 103),
        _mark("them:0", "them", "A", "Milotic", 101, 115, assumed=True),
        _mark("them:1", "them", "B", "Ninetales-Alola", 177, 177, assumed=True, form="Ninetales (Alola)"),
    )


def test_reference_board_overlap_keeps_numeric_x_and_stacks_lanes():
    layout = layout_speed_line(_snow_values(), width=432, compact=False)
    by_id = {mark.entity_id: mark for mark in layout.marks}
    assert set(by_id) == {"us:0", "us:1", "them:0", "them:1"}
    incin = by_id["us:1"]
    our_milo = by_id["us:0"]
    opp_milo = by_id["them:0"]
    ninetales = by_id["them:1"]
    assert incin.frac < our_milo.frac < ninetales.frac
    assert opp_milo.is_interval
    assert not opp_milo.is_exact
    assert our_milo.frac_low is None
    assert opp_milo.frac_low is not None
    assert opp_milo.frac_low < our_milo.frac < opp_milo.frac_high
    assert our_milo.lane != opp_milo.lane
    assert incin.lane != our_milo.lane
    assert ninetales.frac > 0.7


def test_layout_height_fits_stacked_icons_and_labels():
    for compact in (False, True):
        layout = layout_speed_line(_snow_values(), width=384, compact=compact)
        bottoms = [
            layout.axis_y + mark.lane * layout.lane_pitch + layout.icon_target / 2.0 + 16
            for mark in layout.marks
        ]
        assert layout.height >= max(bottoms)
        ninetales = next(mark for mark in layout.marks if mark.entity_id == "them:1")
        x = layout.plot_left + ninetales.frac * layout.plot_width
        assert x - layout.icon_target / 2.0 >= 0
        assert x + layout.icon_target / 2.0 <= layout.plot_left + layout.plot_width + 44


def test_exact_ties_share_x_and_use_separate_lanes():
    values = (
        _mark("us:0", "us", "A", "Milotic", 100, 100),
        _mark("them:0", "them", "A", "Milotic", 100, 100, assumed=True),
    )
    layout = layout_speed_line(values, width=400)
    left, right = layout.marks
    assert abs(left.frac - right.frac) < 1e-9
    assert left.lane != right.lane


def test_all_equal_values_still_have_nonzero_domain():
    values = (
        _mark("us:0", "us", "A", "Milotic", 90, 90),
        _mark("us:1", "us", "B", "Incineroar", 90, 90),
        _mark("them:0", "them", "A", "Milotic", 90, 90, assumed=True),
        _mark("them:1", "them", "B", "Ninetales", 90, 90, assumed=True),
    )
    layout = layout_speed_line(values, width=420)
    assert layout.domain is not None
    assert layout.domain.span >= 20
    fracs = {mark.frac for mark in layout.marks}
    assert len(fracs) == 1
    lanes = {mark.lane for mark in layout.marks}
    assert len(lanes) == 4


def test_unknown_speed_is_outside_the_numeric_axis():
    values = (
        _mark("us:0", "us", "A", "Milotic", 103, 103),
        SpeedValueView(
            entity_id="them:1",
            side="them",
            slot="B",
            value_text="Unavailable",
            provenance_label="Unavailable",
            unknown=True,
            form_label="Ninetales (Alola)",
            species="Ninetales-Alola",
            icon_key="ninetalesalola",
            icon_missing=False,
            accessible_name="Opp. B Ninetales Speed Unavailable",
        ),
    )
    layout = layout_speed_line(values, width=400)
    assert layout.marks[0].entity_id == "us:0"
    assert layout.unknowns[0].entity_id == "them:1"
    assert layout.unknowns[0].is_unknown
    assert layout.domain is not None
    assert layout.domain.low < 103 < layout.domain.high


def test_wide_range_and_narrow_width_add_lanes_instead_of_clipping():
    values = (
        _mark("us:0", "us", "A", "Slowpoke", 20, 20),
        _mark("them:0", "them", "A", "Regieleki", 20, 250, assumed=True),
        _mark("us:1", "us", "B", "Incineroar", 96, 96),
        _mark("them:1", "them", "B", "Ninetales", 177, 177, assumed=True),
    )
    layout = layout_speed_line(values, width=420, dpi_scale=1.5)
    by_id = {mark.entity_id: mark for mark in layout.marks}
    assert by_id["them:0"].is_interval
    assert by_id["them:0"].frac_low is not None
    assert by_id["them:0"].frac_high is not None
    assert by_id["them:0"].frac_high - by_id["them:0"].frac_low > 0.5
    assert len({mark.lane for mark in layout.marks}) >= 2
    assert layout.height >= 160


def test_trick_room_flips_the_axis_so_slower_stays_on_the_right():
    values = _snow_values()
    normal = layout_speed_line(values, width=432, trick_room=False)
    reversed_order = layout_speed_line(values, width=432, trick_room=True)
    assert speed_caption(trick_room=False) == HIGHER_SPEED_CAPTION
    assert speed_caption(trick_room=True) == TRICK_ROOM_CAPTION
    assert reversed_order.trick_room
    ninetales_n = next(mark.frac for mark in normal.marks if mark.entity_id == "them:1")
    ninetales_t = next(mark.frac for mark in reversed_order.marks if mark.entity_id == "them:1")
    incin_n = next(mark.frac for mark in normal.marks if mark.entity_id == "us:1")
    incin_t = next(mark.frac for mark in reversed_order.marks if mark.entity_id == "us:1")
    assert incin_n < ninetales_n
    assert ninetales_t == pytest.approx(1.0 - ninetales_n)
    assert incin_t == pytest.approx(1.0 - incin_n)
    assert ninetales_t < incin_t
    interval_n = next(mark for mark in normal.marks if mark.entity_id == "them:0")
    interval_t = next(mark for mark in reversed_order.marks if mark.entity_id == "them:0")
    assert interval_n.frac_low < interval_n.frac_high
    assert interval_t.frac_low < interval_t.frac_high
    assert interval_t.frac_low == pytest.approx(1.0 - interval_n.frac_high)
    high_tick_n = max(normal.ticks, key=lambda tick: tick.value)
    high_tick_t = max(reversed_order.ticks, key=lambda tick: tick.value)
    assert high_tick_t.frac == pytest.approx(1.0 - high_tick_n.frac)
    assert high_tick_t.frac < high_tick_n.frac


def test_domain_stays_stable_then_expands_and_resets_on_battle_change():
    first = stabilize_domain([(96, 96), (177, 177)], battle_key=("s", "b", 1), previous=None)
    same = stabilize_domain([(96, 96), (170, 170)], battle_key=("s", "b", 1), previous=first)
    assert same.low == first.low and same.high == first.high
    wider = stabilize_domain([(96, 96), (220, 220)], battle_key=("s", "b", 1), previous=first)
    assert wider.high > first.high
    reset = stabilize_domain([(50, 50), (60, 60)], battle_key=("s", "b2", 1), previous=wider)
    assert reset.battle_key == ("s", "b2", 1)
    assert reset.high < wider.high


def test_synthetic_layout_carries_the_reference_board_speeds():
    presentation = synthetic_recorded_layout()
    by_id = {item.entity_id: item for item in presentation.speed_values}
    assert by_id["us:1"].low == 96 and by_id["us:1"].is_exact
    assert by_id["us:0"].low == 103
    assert by_id["them:0"].low == 101 and by_id["them:0"].high == 115
    assert not by_id["them:0"].is_exact
    assert by_id["them:1"].low == 177 and by_id["them:1"].assumed
    assert presentation.priority_caption == HIGHER_SPEED_CAPTION
    tr = synthetic_trick_room()
    assert tr.trick_room
    assert tr.priority_caption == TRICK_ROOM_CAPTION
    unknown = synthetic_unknown_speed()
    ninetales = next(item for item in unknown.speed_values if item.entity_id == "them:1")
    assert ninetales.unknown


def test_padded_domain_all_equal_is_nonzero():
    low, high = padded_domain([(100, 100), (100, 100)])
    assert high - low >= 20
    assert low < 100 < high


def test_assign_lanes_keeps_frac_unchanged():
    marks = (
        SpeedMarkLayout(
            entity_id="a",
            side="us",
            slot="A",
            form_label="A",
            value_text="100",
            accessible_name="a",
            frac=0.4,
            frac_low=None,
            frac_high=None,
            lane=0,
            is_exact=True,
            is_interval=False,
            is_unknown=False,
            assumed=False,
            icon_key="a",
            icon_missing=True,
            provenance_label="",
            label_width=40,
        ),
        SpeedMarkLayout(
            entity_id="b",
            side="them",
            slot="A",
            form_label="B",
            value_text="100",
            accessible_name="b",
            frac=0.4,
            frac_low=None,
            frac_high=None,
            lane=0,
            is_exact=True,
            is_interval=False,
            is_unknown=False,
            assumed=False,
            icon_key="b",
            icon_missing=True,
            provenance_label="",
            label_width=40,
        ),
    )
    placed = assign_lanes(marks, plot_width=400, icon_target=40)
    assert placed[0].frac == 0.4 and placed[1].frac == 0.4
    assert placed[0].lane != placed[1].lane
    by_id = {mark.entity_id: mark.lane for mark in placed}
    assert by_id["a"] < 0
    assert by_id["b"] > 0
    reversed_order = assign_lanes(tuple(reversed(marks)), plot_width=400, icon_target=40)
    by_id_again = {mark.entity_id: mark.lane for mark in reversed_order}
    assert by_id_again == by_id


def test_speed_line_expands_only_when_collisions_need_extra_lanes():
    spread = layout_speed_line(_snow_values(), width=432)
    stacked = layout_speed_line(
        (
            _mark("us:0", "us", "A", "Milotic", 100, 100),
            _mark("us:1", "us", "B", "Incineroar", 100, 100),
            _mark("them:0", "them", "A", "Milotic", 100, 100, assumed=True),
            _mark("them:1", "them", "B", "Ninetales", 100, 100, assumed=True),
        ),
        width=432,
    )
    reserved = reserved_speed_line_height(compact=False)
    assert reserved <= spread.height < stacked.height
    assert spread.axis_y <= stacked.axis_y
