from __future__ import annotations

from scripts.build_counterfactual_decision_audit import (
    _active_pokemon,
    _prepare_decisions,
    _resolve_action_pair,
)
from src.doubles.battle.move_order import encode_move_action_index
from src.core.data.move_utils import canonical_move_list
from src.doubles.data.action_space_spec import TARGET_DEFAULT, TARGET_OPP_SLOT_B


def _candidate(slot0: int, slot1: int) -> dict:
    return {"slot0": slot0, "slot1": slot1, "choice": f"move {slot0}, move {slot1}"}


def _detail(slot0: int, q: float, policy: float, ret: float, censor: int = 0) -> dict:
    return {
        "candidate": _candidate(slot0, 8),
        "choice_variants": [f"move {slot0}, move 1"],
        "q_score": q,
        "policy_score": policy,
        "empirical_return": ret,
        "return_values": [ret],
        "censor_count": censor,
        "terminal_count": 1,
        "row_count": 1 + censor,
        "prng_seeds": [[1, slot0]],
    }


def test_prepare_decisions_reports_gain_and_regression_with_state() -> None:
    ranking = {
        "group_details": [
            {
                "rankable": True,
                "source_state_hash": "state-a",
                "source_battle_id": "battle-a",
                "orientation": "p1",
                "request_type": "move",
                "action_details": [
                    _detail(7, q=0.0, policy=3.0, ret=1.0, censor=2),
                    _detail(9, q=2.0, policy=0.0, ret=-1.0),
                ],
            },
            {
                "rankable": True,
                "source_state_hash": "state-b",
                "source_battle_id": "battle-b",
                "orientation": "p2",
                "request_type": "switch",
                "action_details": [
                    _detail(7, q=0.0, policy=2.0, ret=-1.0),
                    _detail(9, q=3.0, policy=1.0, ret=1.0),
                ],
            },
        ]
    }
    sources = {
        "state-a": {"source_state_hash": "state-a", "battle_id": "battle-a", "source_state_id": "battle-a:state_000", "agent_side": "p1", "roster_species": ["a", "b"]},
        "state-b": {"source_state_hash": "state-b", "battle_id": "battle-b", "source_state_id": "battle-b:state_001", "agent_side": "p2", "roster_species": ["c", "d"]},
    }
    decisions = _prepare_decisions(ranking, sources, count=1)
    assert decisions["largest_gains"][0]["source_state_hash"] == "state-b"
    assert decisions["largest_gains"][0]["empirical_return_gain"] == 2.0
    assert decisions["largest_regressions"][0]["source_state_hash"] == "state-a"
    assert decisions["largest_regressions"][0]["empirical_return_gain"] == -2.0
    assert decisions["largest_regressions"][0]["battle_state"]["source_state_id"] == "battle-a:state_000"
    assert decisions["largest_regressions"][0]["legal_candidates"][0]["censor_count"] == 2


def test_resolved_audit_includes_move_mechanics_and_roster_context() -> None:
    snapshot = {
        "turn": 7,
        "sides": [
            {
                "id": "p1",
                "active": ["p1a", "p1b"],
                "pokemon": [
                    {
                        "ident": "p1: Arcanine",
                        "position": 0,
                        "isActive": True,
                        "species": "Arcanine",
                        "hp": 120,
                        "maxhp": 150,
                        "types": ["Fire"],
                        "item": "Safety Goggles",
                        "ability": "Intimidate",
                        "moveSlots": [
                            {"id": "protect", "move": "Protect", "pp": 8, "maxpp": 8, "disabled": False},
                        ],
                    },
                    {"ident": "p1: Gholdengo", "position": 1, "isActive": True, "hp": 100, "maxhp": 100, "moveSlots": []},
                    {"ident": "p1: Amoonguss", "position": 2, "isActive": False, "hp": 80, "maxhp": 100},
                ],
            },
            {
                "id": "p2",
                "active": ["p2a", "p2b"],
                "pokemon": [
                    {"ident": "p2: Incineroar", "position": 0, "isActive": True, "hp": 90, "maxhp": 150, "types": ["Fire", "Dark"]},
                    {"ident": "p2: Rillaboom", "position": 1, "isActive": True, "hp": 100, "maxhp": 100, "types": ["Grass"]},
                ],
            },
        ],
        "field": {"weather": "", "terrain": ""},
        "log": ["|turn|7"],
    }
    active = _active_pokemon(snapshot, "p1")
    assert [mon["ident"] for mon in active if mon] == ["p1: Arcanine", "p1: Gholdengo"]
    resolved = _resolve_action_pair(
        snapshot,
        {"agent_side": "p1"},
        {"slot0": 7, "slot1": 1},
    )
    assert resolved["slot0"]["kind"] == "move"
    assert resolved["slot0"]["move_name"].lower() == "protect"
    assert resolved["slot0"]["move"]["pp"] == 8
    assert "priority" in resolved["slot0"]["move"]
    assert resolved["slot1"]["kind"] == "switch"
    assert resolved["slot1"]["pokemon"] is not None


def test_exact_showdown_choice_uses_request_slots_and_round_trips_canonical_ids() -> None:
    """Request move numbers must not be interpreted as canonical move slots."""

    snapshot = {
        "sides": [
            {
                "id": "p1",
                "active": ["[Pokemon:p1a]", "[Pokemon:p1b]"],
                "pokemon": [
                    {
                        "position": 0,
                        "isActive": True,
                        "species": "Swampert",
                        "moveSlots": [
                            {"id": "highhorsepower", "move": "High Horsepower", "pp": 10},
                            {"id": "earthquake", "move": "Earthquake", "pp": 10},
                            {"id": "icepunch", "move": "Ice Punch", "pp": 15},
                            {"id": "protect", "move": "Protect", "pp": 8},
                        ],
                        "hp": 150,
                        "maxhp": 150,
                    },
                    {
                        "position": 1,
                        "isActive": True,
                        "species": "Venusaur",
                        "moveSlots": [
                            {"id": "gigadrain", "move": "Giga Drain", "pp": 10},
                            {"id": "sludgebomb", "move": "Sludge Bomb", "pp": 10},
                            {"id": "earthpower", "move": "Earth Power", "pp": 10},
                            {"id": "protect", "move": "Protect", "pp": 8},
                        ],
                        "hp": 150,
                        "maxhp": 150,
                    },
                ],
            },
            {
                "id": "p2",
                "active": ["[Pokemon:p2a]", "[Pokemon:p2b]"],
                "pokemon": [
                    {"position": 0, "isActive": True, "species": "Gholdengo", "hp": 100, "maxhp": 100},
                    {"position": 1, "isActive": True, "species": "Incineroar", "hp": 100, "maxhp": 100},
                ],
            },
        ]
    }
    swampert_canonical = encode_move_action_index(
        canonical_move_list(["highhorsepower", "earthquake", "icepunch", "protect"]),
        "protect",
        TARGET_DEFAULT,
    )
    venusaur_canonical = encode_move_action_index(
        canonical_move_list(["gigadrain", "sludgebomb", "earthpower", "protect"]),
        "sludgebomb",
        TARGET_OPP_SLOT_B,
    )
    assert (swampert_canonical, venusaur_canonical) == (24, 26)
    resolved = _resolve_action_pair(
        snapshot,
        {"agent_side": "p1"},
        {
            "slot0": swampert_canonical,
            "slot1": venusaur_canonical,
            "choice": "move 4, move 2 +2",
        },
    )
    assert resolved["canonical_round_trip"] is True
    assert resolved["slot0"]["move_name"].casefold() == "protect"
    assert resolved["slot0"]["request_move_slot"] == 4
    assert resolved["slot1"]["move_name"].casefold() == "sludge bomb"
    assert resolved["slot1"]["request_move_slot"] == 2
    assert resolved["slot1"]["target_offset"] == TARGET_OPP_SLOT_B
