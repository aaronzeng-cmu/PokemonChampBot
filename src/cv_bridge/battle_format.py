"""Passive battle-format evidence from reviewed native rule fields."""

from __future__ import annotations

from typing import Literal, Mapping

from config.regulation import REGULATION

BattleFormat = Literal["singles", "doubles"]

# Paired ranked battles on Champions 1.2.1 build 3796, recorder 0.14.0:
# Singles 20260923_024718_d2374c2b: 470/470 (BattleType, user rule, world rule)=(2,2,2).
# Doubles 20260923_030521_07ddec74: 1457/1457 (2,5,5).
# The metadata fingerprint gates this mapping to the observed game build.
_REVIEWED_METADATA_FINGERPRINT = "c2fc7164b5009431940fca93e6bcccca00dbb909de00f7eeb055b75a1608ab57"
_REVIEWED_BATTLE_TYPE = 2
_RULE_FORMAT = {
    2: REGULATION.singles_format,
    5: REGULATION.doubles_format,
}


def format_id_from_world(
    world: Mapping[str, object] | None,
    *,
    metadata_fingerprint: str | None,
) -> str | None:
    """Return a validated format only when both native rule owners agree."""

    if metadata_fingerprint != _REVIEWED_METADATA_FINGERPRINT or not isinstance(world, Mapping):
        return None
    if world.get("partial") is True or world.get("truncated") is True:
        return None
    battle_type = world.get("battle_type_code_candidate")
    user_rule = world.get("user_battle_rule_code_candidate")
    world_rule = world.get("world_battle_rule_code_candidate")
    if type(battle_type) is not int or battle_type != _REVIEWED_BATTLE_TYPE:
        return None
    if type(user_rule) is not int or type(world_rule) is not int or user_rule != world_rule:
        return None
    return _RULE_FORMAT.get(user_rule)


def player_position_slots(format_id: str) -> Mapping[int, str]:
    """Reviewed local WorldData array positions for one active or two."""

    if format_id == REGULATION.singles_format:
        return {0: "A"}
    if format_id == REGULATION.doubles_format:
        return {1: "A", 2: "B"}
    return {}
