"""Switch tap planning: teampreview roster bench rows + relative popup offsets."""

from __future__ import annotations

from src.cv_bridge.action_executor import (
    ActionExecutor,
    _confirms_on_self,
    _party_row_needs_open_popup_tap,
    switch_popup_tap,
)
from src.doubles.battle.move_order import encode_move_action_index
from src.doubles.data.action_space_spec import TARGET_OPP_SLOT_A


def _executor() -> ActionExecutor:
    return ActionExecutor(battle_format="doubles")


def test_confirms_on_self_classifies_self_target_moves():
    # Target.SELF (Protect / Rage Powder / Follow Me / Ally Switch) and the locked
    # RANDOM_NORMAL moves (Outrage) confirm on our own mon.
    for mv in ("ragepowder", "followme", "protect", "spikyshield", "allyswitch", "outrage"):
        assert _confirms_on_self(mv) is True, mv
    # Foe / spread / ally-buff moves do not.
    for mv in ("earthquake", "icywind", "fakeout", "helpinghand"):
        assert _confirms_on_self(mv) is False, mv


def test_rage_powder_taps_self_even_with_foe_offset():
    ex = _executor()
    moves = ["ragepowder", "earthquake", "rockslide", "protect"]
    # Model (wrongly) encodes Rage Powder against an opponent slot.
    ca = encode_move_action_index(moves, "ragepowder", TARGET_OPP_SLOT_A)

    for slot, self_key in ((0, "ally_slot_a"), (1, "ally_slot_b")):
        seq = ex._plan_doubles_slot(ca, slot=slot, move_names=moves)
        assert seq.taps[-1].label == f"target.{self_key}"


def test_doubles_switch_uses_teampreview_roster_and_relative_popup():
    ex = _executor()
    seq = ex._plan_switch("switch_bench_3")

    # One row tap only — a second tap opens Moves & More, not Switch in / Cancel.
    assert [t.label for t in seq.taps] == [
        "switch.open",
        "switch.switch_bench_3.select",
        "switch.switch_in",
    ]

    bench = seq.taps[1]
    confirm = seq.taps[2]
    assert (bench.x, bench.y) == (258, 463)

    offset = ex.coords["shared"]["battle"]["force_switch"]["popup_offset"]
    expected_x, expected_y = switch_popup_tap(bench.x, bench.y, offset, "switch_in", row=3)
    assert (confirm.x, confirm.y) == (expected_x, expected_y)
    # Row 3 uses the below-band offset (+140, +91) from the roster row tap.
    assert (confirm.x, confirm.y) == (bench.x + 140, bench.y + 91)


def test_switch_popup_offset_varies_with_bench_row():
    offset = {"switch_in": [148, 200], "cancel": [154, 273]}

    row1 = switch_popup_tap(258, 211, offset, "switch_in")
    row6 = switch_popup_tap(258, 826, offset, "switch_in")

    assert row1 == (406, 411)
    assert row6 == (406, 1026)
    assert row1 != row6


def test_force_popup_tap_is_row_relative_with_upward_flip_on_low_rows():
    # Rows 1-3: popup below the row (+91y). Rows 4-6: popup flips above (-83y) because
    # there is no room below — a downward offset would miss the popup; a second row tap
    # would hit Cancel (calibrated from switch_pos4 capture).
    ex = _executor()
    force = ex.coords["shared"]["battle"]["force_switch"]
    below = force["popup_offset"]["below"]["switch_in"]
    above = force["popup_offset"]["above"]["switch_in"]

    for row in (1, 2, 3):
        tap = ex.switch_row_confirm_taps(row)[-1]
        sx, sy = force[f"slot_{row}"]
        assert (tap.x, tap.y) == (sx + below[0], sy + below[1]), row

    row3 = ex.switch_row_confirm_taps(3)[-1]
    row4 = ex.switch_row_confirm_taps(4)[-1]
    sx4, sy4 = force["slot_4"]
    assert (row4.x, row4.y) == (sx4 + above[0], sy4 + above[1])
    # Calibrated from 20260629_234436_switch_pos4.png (cyan Switch in highlight).
    assert (row4.x, row4.y) == (378, 604)  # slot_4 (258,688) + (120,-84)
    assert row4.y < row3.y  # flipped upward vs row 3 downward popup


def test_all_party_rows_use_single_select_then_switch_in():
    """Second row tap opens Moves & More summary — never do it."""
    ex = _executor()
    popup = ex.coords["shared"]["battle"]["force_switch"]["popup_offset"]
    assert _party_row_needs_open_popup_tap(3, popup) is False
    assert _party_row_needs_open_popup_tap(4, popup) is False

    for row in (1, 2, 3, 4, 5, 6):
        taps = ex.switch_row_confirm_taps(row)
        assert len(taps) == 2, row
        assert taps[0].label.endswith(".select")
        assert taps[1].label == "switch.switch_in"


def test_row4_cancel_is_below_switch_in_on_flipped_popup():
    """Row-4 popup flips above the row: Switch in at -83y, Cancel at +25y."""
    ex = _executor()
    sx, sy = ex.coords["shared"]["battle"]["force_switch"]["slot_4"]
    switch_in = ex.switch_row_confirm_taps(4)[-1]
    cancel = ex.party_cancel_tap(4)
    assert (switch_in.x, switch_in.y) == (sx + 120, sy - 84)
    assert (cancel.x, cancel.y) == (sx + 120, sy + 25)
    assert cancel.y > switch_in.y
    # Cancel must not land on the row tap (that was the old bug: second row tap
    # hit Cancel). Switch in must sit above the row.
    assert switch_in.y < sy
    assert cancel.y != sy or cancel.x != sx


def test_singles_switch_still_uses_mode_bench_coords():
    ex = ActionExecutor(battle_format="singles")
    seq = ex._plan_switch("switch_bench_1")

    bench = seq.taps[1]
    assert (bench.x, bench.y) == (258, 463)


def test_dual_force_switch_first_pick_uses_position_left():
    ex = _executor()
    force = ex.coords["shared"]["battle"]["force_switch"]
    seq = ex.plan_force_switch(3, position="left")
    assert len(seq.taps) == 2
    assert seq.taps[0].label == "force_switch.slot_3.select"
    assert seq.taps[1].label == "force_switch.position_left"
    sx, sy = force["slot_3"]
    pos = force["popup_offset"]["below"]["position_left"]
    assert (seq.taps[1].x, seq.taps[1].y) == (sx + pos[0], sy + pos[1])
    switch = ex.plan_force_switch(4)
    assert switch.taps[-1].label == "force_switch.switch_in"
