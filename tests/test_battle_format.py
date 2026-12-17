"""Reviewed native format evidence from paired Singles and Doubles captures."""

from config.regulation import REGULATION
from src.cv_bridge.battle_format import format_id_from_world, player_position_slots


_BUILD_FINGERPRINT = "c2fc7164b5009431940fca93e6bcccca00dbb909de00f7eeb055b75a1608ab57"


def _world(rule: int) -> dict:
    return {
        "battle_type_code_candidate": 2,
        "user_battle_rule_code_candidate": rule,
        "world_battle_rule_code_candidate": rule,
        "partial": False,
        "truncated": False,
    }


def test_paired_native_rules_select_formats_and_positions():
    assert format_id_from_world(_world(2), metadata_fingerprint=_BUILD_FINGERPRINT) == REGULATION.singles_format
    assert format_id_from_world(_world(5), metadata_fingerprint=_BUILD_FINGERPRINT) == REGULATION.doubles_format
    assert player_position_slots(REGULATION.singles_format) == {0: "A"}
    assert player_position_slots(REGULATION.doubles_format) == {1: "A", 2: "B"}


def test_native_format_detection_fails_closed_on_other_build_or_conflict():
    assert format_id_from_world(_world(2), metadata_fingerprint="other") is None
    world = _world(2)
    world["world_battle_rule_code_candidate"] = 5
    assert format_id_from_world(world, metadata_fingerprint=_BUILD_FINGERPRINT) is None
    world = _world(2)
    world["partial"] = True
    assert format_id_from_world(world, metadata_fingerprint=_BUILD_FINGERPRINT) is None
    world = _world(2)
    world["battle_type_code_candidate"] = True
    assert format_id_from_world(world, metadata_fingerprint=_BUILD_FINGERPRINT) is None
