"""Speed relationships, ties and action order.

Pure arithmetic over :class:`SpeedProfile` values, so no engine is needed. The
engine-backed side (effective Speed itself) is covered by
``tests/test_battle_helper_engine.py``.
"""

from __future__ import annotations

from src.battle_helper.contracts import Provenance
from src.battle_helper.results import SpeedProfile
from src.battle_helper.speed import (
    build_relationships,
    compare_speeds,
    predict_action_order,
    speed_order,
)


def profile(entity_id, label, side, value=None, interval=None, slot="A", stage=0):
    return SpeedProfile(
        entity_id=entity_id,
        label=label,
        side=side,
        slot=slot,
        raw_speed=value,
        effective_speed=value,
        effective_speed_interval=interval,
        provenance=Provenance.OBSERVED,
        boost_stage=stage,
    )


def test_exact_speeds_give_a_definite_verdict():
    fast = profile("us:0", "Whimsicott", "us", 368)
    slow = profile("them:0", "Rillaboom", "them", 115)
    relationship = compare_speeds(fast, slow)
    assert relationship.verdict == "faster"
    assert relationship.margin == 253
    assert not relationship.tie_possible
    assert relationship.basis == "exact_speeds"


def test_equal_exact_speeds_are_a_tie_not_a_win():
    left = profile("us:0", "Kingambit", "us", 140)
    right = profile("them:0", "Sneasler", "them", 140)
    relationship = compare_speeds(left, right)
    assert relationship.verdict == "tie"
    assert relationship.tie_possible
    assert relationship.margin == 0


def test_overlapping_candidate_ranges_stay_uncertain_and_keep_the_tie():
    left = profile("us:0", "Garchomp", "us", 330)
    right = profile("them:0", "Salamence", "them", None, interval=(200, 340))
    relationship = compare_speeds(left, right)
    assert relationship.verdict == "uncertain"
    assert relationship.tie_possible
    assert relationship.margin is None
    assert relationship.margin_interval == (-10, 130)
    assert relationship.basis == "candidate_interval"


def test_non_overlapping_ranges_resolve_without_claiming_exactness():
    left = profile("us:0", "Whimsicott", "us", 368)
    right = profile("them:0", "Rillaboom", "them", None, interval=(105, 200))
    relationship = compare_speeds(left, right)
    assert relationship.verdict == "faster"
    assert not relationship.tie_possible
    assert relationship.margin is None


def test_trick_room_reverses_the_comparison_but_keeps_the_ranges():
    fast = profile("us:0", "Whimsicott", "us", 368)
    slow = profile("them:0", "Rillaboom", "them", 115)
    normal = compare_speeds(fast, slow)
    reversed_room = compare_speeds(fast, slow, trick_room=True)
    assert normal.verdict == "faster"
    assert reversed_room.verdict == "slower"
    assert reversed_room.trick_room
    assert "trick_room_reverses_equal_priority" in reversed_room.notes


def test_missing_speed_is_unavailable_not_zero():
    known = profile("us:0", "Kingambit", "us", 140)
    unknown = profile("them:0", "Rillaboom", "them", None)
    relationship = compare_speeds(known, unknown)
    assert relationship.verdict == "unavailable"
    assert relationship.basis == "missing_speed"


def test_relationships_put_cross_side_pairs_first():
    profiles = [
        profile("us:0", "Kingambit", "us", 140, slot="A"),
        profile("us:1", "Whimsicott", "us", 368, slot="B"),
        profile("them:0", "Rillaboom", "them", 115, slot="A"),
        profile("them:1", "Sneasler", "them", 182, slot="B"),
    ]
    relationships = build_relationships(profiles)
    assert len(relationships) == 6
    cross = [item for item in relationships[:4]]
    assert all(item.left_id.startswith("us") and item.right_id.startswith("them") for item in cross)


def test_priority_beats_speed_and_survives_trick_room():
    slow = profile("us:0", "Incineroar", "us", 80)
    fast = profile("them:0", "Sneasler", "them", 182)

    order = predict_action_order(slow, fast, left_move="Fake Out", right_move="Close Combat", left_priority=3)
    assert order.decided_by == "priority"
    assert order.first_id == "us:0"

    under_room = predict_action_order(
        slow, fast, left_move="Fake Out", right_move="Close Combat", left_priority=3, trick_room=True
    )
    assert under_room.decided_by == "priority"
    assert under_room.first_id == "us:0", "Trick Room does not reorder priority brackets"


def test_action_order_within_a_bracket_uses_speed_and_reverses_under_trick_room():
    slow = profile("us:0", "Incineroar", "us", 80)
    fast = profile("them:0", "Sneasler", "them", 182)
    normal = predict_action_order(slow, fast)
    assert normal.decided_by == "speed" and normal.first_id == "them:0"
    room = predict_action_order(slow, fast, trick_room=True)
    assert room.decided_by == "speed" and room.first_id == "us:0"


def test_action_order_reports_uncertainty_rather_than_guessing():
    left = profile("us:0", "Garchomp", "us", 330)
    right = profile("them:0", "Salamence", "them", None, interval=(200, 340))
    order = predict_action_order(left, right)
    assert order.decided_by == "uncertain"
    assert order.first_id is None
    assert "candidate_speeds_overlap" in order.notes


def test_speed_tie_is_reported_as_random_order():
    left = profile("us:0", "Kingambit", "us", 140)
    right = profile("them:0", "Sneasler", "them", 140)
    order = predict_action_order(left, right)
    assert order.decided_by == "tie"
    assert order.tie_possible
    assert "random" in order.describe()


def test_speed_order_flips_under_trick_room():
    profiles = [
        profile("us:0", "Kingambit", "us", 140),
        profile("us:1", "Whimsicott", "us", 368),
        profile("them:0", "Rillaboom", "them", 115),
    ]
    assert speed_order(profiles) == ("us:1", "us:0", "them:0")
    assert speed_order(profiles, trick_room=True) == ("them:0", "us:0", "us:1")


def test_profile_describe_shows_an_interval_when_candidates_disagree():
    ranged = profile("them:0", "Rillaboom", "them", None, interval=(105, 200))
    assert ranged.describe() == "Rillaboom: 105-200"
    assert not ranged.is_exact
    exact = profile("them:0", "Rillaboom", "them", 115)
    assert exact.describe() == "Rillaboom: 115"
    assert exact.is_exact
