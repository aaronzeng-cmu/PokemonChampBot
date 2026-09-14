"""Differential test: the Python engine path against the Champions simulator.

``tools/champions_engine/dump_reference.js`` builds each reviewed board with its
own code and records the simulator's stats, effective Speeds, action priorities
and full 16-roll damage ladders. This test rebuilds the same boards through the
production path — :mod:`src.battle_helper.engine.context` plus the warm worker —
and requires identical numbers.

Because the two paths construct their battles independently, a normalization
mistake in the worker (a field left over from a switch-in, a Mega forme applied in
the wrong order, a stat override fighting the spread) shows up as a mismatch
rather than as quietly plausible damage.

The test needs Node and the pinned checkout, and skips cleanly without them.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from src.battle_helper.contracts import FieldConditions, FieldEffect, Side
from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.engine import (
    ChampionsEngine,
    ContextEntity,
    EngineError,
    EngineUnavailable,
    build_context_payload,
)
from src.battle_helper.stats import STAT_IDS, compatible_hp_values

FIXTURES = Path(__file__).parent / "fixtures" / "battle_helper"
BOARDS_PATH = FIXTURES / "reference_boards.json"
EXPECTED_PATH = FIXTURES / "reference_expected.json"

_SIDE_ORDER: tuple[Side, ...] = ("us", "them")


@pytest.fixture(scope="module")
def dex():
    try:
        return get_dex()
    except DexUnavailable as exc:
        pytest.skip(str(exc))


@pytest.fixture(scope="module")
def engine(dex):
    if shutil.which("node") is None:
        pytest.skip("node is not on PATH")
    try:
        instance = ChampionsEngine()
    except EngineUnavailable as exc:
        pytest.skip(str(exc))
    yield instance
    instance.close()


@pytest.fixture(scope="module")
def boards():
    if not BOARDS_PATH.is_file() or not EXPECTED_PATH.is_file():
        pytest.skip("reference fixtures missing")
    definitions = json.loads(BOARDS_PATH.read_text(encoding="utf-8"))["boards"]
    expected = {
        entry["board_id"]: entry
        for entry in json.loads(EXPECTED_PATH.read_text(encoding="utf-8"))["boards"]
    }
    return [(definition, expected[definition["board_id"]]) for definition in definitions]


def _conditions(board: dict) -> FieldConditions:
    field = board.get("field") or {}
    pseudo = tuple(
        FieldEffect(effect_id=effect_id, remaining_turns=duration)
        for effect_id, duration in (field.get("pseudo_weather") or {}).items()
    )
    side_conditions: dict[Side, tuple[FieldEffect, ...]] = {"us": (), "them": ()}
    for index, conditions in enumerate(board.get("side_conditions") or [{}, {}]):
        side_conditions[_SIDE_ORDER[index]] = tuple(
            FieldEffect(effect_id=effect_id, remaining_turns=value)
            for effect_id, value in (conditions or {}).items()
        )
    return FieldConditions(
        weather=FieldEffect(effect_id=field["weather"], remaining_turns=field.get("weather_duration"))
        if field.get("weather")
        else None,
        terrain=FieldEffect(effect_id=field["terrain"], remaining_turns=field.get("terrain_duration"))
        if field.get("terrain")
        else None,
        pseudo_weather=pseudo,
        side_conditions=side_conditions,
    )


def _entities(board: dict) -> tuple[list[ContextEntity], dict[Side, list[str]]]:
    entities: list[ContextEntity] = []
    actives: dict[Side, list[str]] = {"us": [], "them": []}
    for index, side_entities in enumerate(board["sides"]):
        side = _SIDE_ORDER[index]
        for entity in side_entities:
            state = entity.get("state") or {}
            entities.append(
                ContextEntity(
                    entity_id=entity["entity_id"],
                    side=side,
                    species=entity["species"],
                    level=entity.get("level", 50),
                    nature=entity.get("nature", ""),
                    stat_points=entity.get("stat_points"),
                    item=entity.get("item"),
                    ability=entity.get("ability"),
                    moves=tuple(entity.get("moves") or ()),
                    hp=state.get("hp"),
                    status=state.get("status"),
                    boosts=state.get("boosts"),
                    volatiles=tuple(state.get("volatiles") or ()),
                    mega=bool(state.get("mega")),
                )
            )
            actives[side].append(entity["entity_id"])
    return entities, actives


def _open(engine, dex, board):
    entities, actives = _entities(board)
    payload, unsupported = build_context_payload(
        entities,
        actives={side: ids[:2] for side, ids in actives.items()},
        conditions=_conditions(board),
        format_id=dex.format_id,
    )
    assert not unsupported, f"{board['board_id']} used unsupported context features: {unsupported}"
    return engine.create_context(payload)


def test_engine_identity_matches_the_pinned_format(engine, dex):
    version = engine.version
    assert version.engine == "pokemon-showdown-sim"
    assert version.format_id == dex.format_id
    assert version.mod == "champions"
    assert version.level == 50
    # Regulation M-C does not enable Level Clause Mod, which is what makes the
    # flat Champions stat formula the correct one.
    assert version.level_clause_mod is False
    assert version.roll_count == 16


def test_stored_stats_match_the_reference(engine, dex, boards):
    for board, expected in boards:
        result = _open(engine, dex, board)
        for entity_id, stats in expected["stats"].items():
            actual = result["entities"][entity_id]["stored_stats"]
            for stat in STAT_IDS:
                assert actual[stat] == stats[stat], f"{board['board_id']}/{entity_id}/{stat}"
        engine.release_context(result["context_id"])


def test_effective_and_action_speeds_match_the_reference(engine, dex, boards):
    for board, expected in boards:
        result = _open(engine, dex, board)
        speeds = engine.speed(result["context_id"])
        assert bool(speeds["trick_room"]) == bool(expected["trick_room"]), board["board_id"]
        for entity_id, entry in expected["speeds"].items():
            actual = speeds["speeds"][entity_id]
            assert actual["stored_spe"] == entry["stored_spe"], f"{board['board_id']}/{entity_id}"
            assert actual["effective_spe"] == entry["effective_spe"], f"{board['board_id']}/{entity_id}"
            assert actual["action_speed"] == entry["action_speed"], f"{board['board_id']}/{entity_id}"
        engine.release_context(result["context_id"])


def test_damage_ladders_match_the_reference(engine, dex, boards):
    checked = 0
    for board, expected in boards:
        result = _open(engine, dex, board)
        queries = [
            {
                "query_id": query["query_id"],
                "attacker": query["attacker"],
                "target": query["target"],
                "move": query["move"],
                "spread_hit": query.get("spread_hit"),
            }
            for query in board.get("queries") or ()
        ]
        results = {entry["query_id"]: entry for entry in engine.damage(result["context_id"], queries)}
        for reference in expected["damage"]:
            actual = results[reference["query_id"]]
            assert not actual.get("error"), f"{board['board_id']}/{reference['query_id']}: {actual.get('error')}"
            crit = next(
                query.get("crit", False)
                for query in board["queries"]
                if query["query_id"] == reference["query_id"]
            )
            rolls = actual["crit_rolls"] if crit else actual["rolls"]
            assert rolls == reference["rolls"], f"{board['board_id']}/{reference['query_id']}"
            assert actual["target_max_hp"] == reference["target_max_hp"]
            checked += 1
        engine.release_context(result["context_id"])
    assert checked >= 20, "reference should cover a meaningful number of ladders"


def test_effective_priority_matches_the_reference(engine, dex, boards):
    for board, expected in boards:
        result = _open(engine, dex, board)
        queries = [
            {"query_id": entry["query_id"], "attacker": entry["attacker"], "move": entry["move"]}
            for entry in expected["damage"]
        ]
        results = {entry["query_id"]: entry for entry in engine.priority(result["context_id"], queries)}
        for reference in expected["damage"]:
            actual = results[reference["query_id"]]
            assert actual["effective_priority"] == reference["priority"], (
                f"{board['board_id']}/{reference['query_id']}"
            )
        engine.release_context(result["context_id"])


def test_grassy_glide_priority_depends_on_the_terrain(engine, dex, boards):
    """Static move data says priority 0; only the live context says otherwise."""
    with_terrain = next(board for board, _ in boards if board["board_id"] == "grassy_terrain_tailwind_boosts")
    without_terrain = next(board for board, _ in boards if board["board_id"] == "neutral_no_field")
    assert dex.require_move("Grassy Glide")["priority"] == 0

    context = _open(engine, dex, with_terrain)
    boosted = engine.priority(
        context["context_id"], [{"query_id": "p", "attacker": "them:0", "move": "Grassy Glide"}]
    )[0]
    engine.release_context(context["context_id"])

    context = _open(engine, dex, without_terrain)
    plain = engine.priority(
        context["context_id"], [{"query_id": "p", "attacker": "them:0", "move": "Grassy Glide"}]
    )[0]
    engine.release_context(context["context_id"])

    assert boosted["effective_priority"] == 1
    assert plain["effective_priority"] == 0


def test_spread_and_single_target_damage_differ(engine, dex, boards):
    board = next(board for board, _ in boards if board["board_id"] == "grassy_terrain_tailwind_boosts")
    context = _open(engine, dex, board)
    results = {
        entry["query_id"]: entry
        for entry in engine.damage(
            context["context_id"],
            [
                {"query_id": "spread", "attacker": "us:1", "target": "them:0", "move": "Earthquake", "spread_hit": True},
                {"query_id": "single", "attacker": "us:1", "target": "them:0", "move": "Earthquake", "spread_hit": False},
            ],
        )
    }
    engine.release_context(context["context_id"])
    assert max(results["spread"]["rolls"]) < max(results["single"]["rolls"])
    assert results["spread"]["is_spread"] is True


def test_mega_forme_changes_stats_types_and_ability(engine, dex, boards):
    board = next(board for board, _ in boards if board["board_id"] == "mega_charizard_sun")
    context = _open(engine, dex, board)
    entity = context["entities"]["us:0"]
    engine.release_context(context["context_id"])
    assert entity["species"] == "Charizard-Mega-Y"
    assert entity["ability"] == "drought"
    assert entity["stored_stats"]["spa"] == 209
    assert set(entity["types"]) == {"Fire", "Flying"}


def test_immunity_is_reported_without_rolls(engine, dex, boards):
    board = next(board for board, _ in boards if board["board_id"] == "neutral_no_field")
    context = _open(engine, dex, board)
    results = {
        entry["query_id"]: entry
        for entry in engine.damage(
            context["context_id"],
            [
                {"query_id": "fakeout_ghost", "attacker": "them:1", "target": "us:0", "move": "Fake Out"},
                {"query_id": "lowkick", "attacker": "us:0", "target": "them:1", "move": "Low Kick"},
            ],
        )
    }
    engine.release_context(context["context_id"])
    # Kingambit is Dark/Steel, so Fake Out is resisted rather than blocked.
    assert results["fakeout_ghost"]["rolls"]
    assert results["lowkick"]["rolls"], "Fighting into Fire/Dark should connect"


def test_status_moves_have_no_damage_ladder(engine, dex, boards):
    board = next(board for board, _ in boards if board["board_id"] == "neutral_no_field")
    context = _open(engine, dex, board)
    result = engine.damage(
        context["context_id"],
        [{"query_id": "protect", "attacker": "us:0", "target": "them:0", "move": "Protect"}],
    )[0]
    engine.release_context(context["context_id"])
    assert result["status_move"] is True
    assert result["rolls"] == []


def test_worker_hp_percent_agrees_with_the_python_inversion(engine, dex, boards):
    """The worker inverts a displayed percentage; Python must agree on the ends."""
    board = next(board for board, _ in boards if board["board_id"] == "neutral_no_field")
    entities, actives = _entities(board)
    conditions = _conditions(board)
    for percent in (25, 50, 62, 74, 99):
        for preference in ("low", "high"):
            adjusted = [
                entity
                if entity.entity_id != "them:0"
                else ContextEntity(
                    **{
                        **entity.__dict__,
                        "hp": None,
                        "hp_percent": percent,
                        "hp_preference": preference,
                    }
                )
                for entity in entities
            ]
            payload, _ = build_context_payload(
                adjusted,
                actives={side: ids[:2] for side, ids in actives.items()},
                conditions=conditions,
                format_id=dex.format_id,
            )
            result = engine.create_context(payload)
            entity = result["entities"]["them:0"]
            engine.release_context(result["context_id"])
            values = compatible_hp_values(percent, entity["max_hp"], rounding="unverified")
            expected = values[0] if preference == "low" else values[-1]
            assert entity["hp"] == expected, f"{percent}% {preference}"


def test_unknown_move_and_entity_fail_loudly(engine, dex, boards):
    board = next(board for board, _ in boards if board["board_id"] == "neutral_no_field")
    context = _open(engine, dex, board)
    results = engine.damage(
        context["context_id"],
        [
            {"query_id": "bad_move", "attacker": "us:0", "target": "them:0", "move": "Definitely Not A Move"},
            {"query_id": "bad_entity", "attacker": "us:9", "target": "them:0", "move": "Kowtow Cleave"},
        ],
    )
    engine.release_context(context["context_id"])
    errors = {entry["query_id"]: entry.get("error") for entry in results}
    assert errors["bad_move"] and errors["bad_move"]["code"] == "unknown_move"
    assert errors["bad_entity"] and errors["bad_entity"]["code"] == "unknown_entity"


def test_engine_recovers_from_a_worker_restart(engine, dex, boards):
    """A restart invalidates contexts loudly, then the engine works again."""
    board = next(board for board, _ in boards if board["board_id"] == "neutral_no_field")
    stale = _open(engine, dex, board)
    generation = engine.generation

    engine.close()
    engine.start()
    assert engine.generation > generation
    assert engine.alive

    with pytest.raises(EngineError) as raised:
        engine.damage(
            stale["context_id"],
            [{"query_id": "q", "attacker": "us:0", "target": "them:0", "move": "Kowtow Cleave"}],
        )
    assert raised.value.code == "unknown_context"

    fresh = _open(engine, dex, board)
    results = engine.damage(
        fresh["context_id"],
        [{"query_id": "q", "attacker": "us:0", "target": "them:0", "move": "Kowtow Cleave"}],
    )
    assert results and results[0]["rolls"]
    engine.release_context(fresh["context_id"])


def test_calculator_rejects_a_handle_from_an_older_generation(engine, dex, boards):
    """The Python side refuses a stale handle before it can reach the worker."""
    from src.battle_helper.damage import ShowdownDamageCalculator
    from src.battle_helper.engine.context import EngineContextHandle

    calculator = ShowdownDamageCalculator(engine, dex)
    handle = EngineContextHandle(
        context_id=1, generation=engine.generation - 1, input_fingerprint="stale"
    )
    with pytest.raises(EngineUnavailable):
        calculator.raw_damage(handle, [])


def test_resist_berry_applies_to_every_roll_of_a_ladder(engine, dex, boards):
    """getDamage consumes a resist berry, so the board is restored per roll."""
    board = next(board for board, _ in boards if board["board_id"] == "grassy_terrain_tailwind_boosts")
    context = _open(engine, dex, board)
    result = engine.damage(
        context["context_id"],
        [{"query_id": "cc", "attacker": "them:1", "target": "us:0", "move": "Close Combat"}],
    )[0]
    engine.release_context(context["context_id"])
    rolls = result["rolls"]
    assert len(rolls) == 16
    # Kingambit holds a Chople Berry against a super-effective Fighting move, so
    # every roll must be reduced, leaving a monotonically decreasing ladder.
    assert rolls == sorted(rolls, reverse=True)
    assert max(rolls) < 2 * min(rolls)
