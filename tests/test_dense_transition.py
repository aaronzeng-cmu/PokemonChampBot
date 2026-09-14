from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.doubles.rl.dense_transition import (
    DENSE_TRANSITION_SCHEMA_VERSION,
    DenseDecisionTransition,
    candidate_from_showdown_choice,
    decision_boundary,
    derive_dense_target,
    dense_target_contract_hash,
    dense_target_vector,
    _line_tail,
    load_dense_artifact,
    write_dense_artifact,
)
from src.doubles.rl.state_fork_collector import CounterfactualCandidate, CounterfactualSource


def _side(side: str, species: list[str], *, active=(0, 1), hp=(100, 80)) -> dict:
    pokemon = []
    for index, name in enumerate(species):
        is_active = index in active
        pokemon.append(
            {
                "position": index,
                "species": f"[Species:{name}]",
                "maxhp": 100,
                "hp": hp[index] if index < len(hp) else (100 if not is_active else 80),
                "status": "" if index != 2 else "brn",
                "boosts": {"atk": 1 if index == 0 else 0},
                "fainted": False,
                "isActive": is_active,
            }
        )
    return {
        "id": side,
        "active": [f"[Pokemon:{side}a]", f"[Pokemon:{side}b]"],
        "pokemon": pokemon,
    }


def _snapshot(hp_a: int = 100, hp_b: int = 80) -> dict:
    return {
        "turn": 3,
        "ended": False,
        "sides": [
            _side("p1", ["Pikachu", "Eevee", "Snorlax"], hp=(hp_a, hp_b, 50)),
            _side("p2", ["Mew", "Gengar", "Onix"], hp=(100, 90, 70)),
        ],
        "field": {"weather": "raindance", "terrain": "", "pseudoWeather": {}},
        "log": [],
    }


def test_choice_inverse_uses_request_move_order_and_canonical_slots() -> None:
    request = {
        "sides": [
            {
                "id": "p1",
                "requestState": "move",
                "request": {
                    "active": [
                        {"moves": [{"id": "protect"}, {"id": "sludgebomb"}]},
                        {"moves": [{"id": "earthquake"}, {"id": "icebeam"}]},
                    ]
                },
            }
        ]
    }
    candidate = candidate_from_showdown_choice(
        request,
        side="p1",
        choice="move 2 +1, move 1",
    )
    assert candidate.choice == "move 2 +1, move 1"
    # canonical move order is alphabetical: sludgebomb is slot 2 and
    # earthquake is slot 1, with +1 as the foe-A target offset.
    assert candidate.slot0 == 15
    assert candidate.slot1 == 9


def test_choice_inverse_restores_omitted_pass_for_fainted_partner() -> None:
    """A lone move fragment belongs to the surviving physical slot."""

    request = {
        "summary": {
            "sides": [
                {
                    "id": "p1",
                    "active": [
                        {"position": 0, "fainted": True, "hp": 0},
                        {"position": 1, "fainted": False, "hp": 80},
                    ],
                }
            ]
        },
        "sides": [
            {
                "id": "p1",
                "request": {
                    "active": [
                        {"moves": [{"id": "protect"}, {"id": "sludgebomb"}]},
                        {"moves": [{"id": "earthquake"}, {"id": "icebeam"}]},
                    ]
                },
            }
        ],
    }
    candidate = candidate_from_showdown_choice(request, side="p1", choice="move 2")
    # ``icebeam`` is the second canonical move and therefore maps to 14 in
    # the typed 107-action vocabulary for this request.
    assert candidate.action_pair == (0, 14)


def test_dense_target_is_entity_aware_and_records_events() -> None:
    before = _snapshot()
    after = _snapshot(hp_a=40, hp_b=80)
    after["turn"] = 4
    after["log"] = [
        "|move|p1a: Pikachu|Thunderbolt|p2a: Mew",
        "|-damage|p2a: Mew|40/100",
        "|-status|p2a: Mew|par",
        "|turn|4",
    ]
    left = decision_boundary(
        {"summary": {"turn": 3, "ended": False}, "sides": [{"id": "p1", "request": {"active": []}, "requestState": "move"}]},
        "p1",
    )
    right = decision_boundary(
        {"summary": {"turn": 4, "ended": False}, "sides": [{"id": "p1", "request": {"active": []}, "requestState": "move"}]},
        "p1",
    )
    target = derive_dense_target(before, after, before_boundary=left, after_boundary=right)
    entity = next(row for row in target["entities"] if row["entity_id"] == "p1:position:0")
    assert entity["hp_before"] == 100 and entity["hp_after"] == 40
    assert entity["damage"] == 60
    assert target["executed_moves"][0]["move_id"] == "thunderbolt"
    assert target["executed_moves"][0]["target_slots"] == ["p2a"]
    assert target["turn_gap"] == 1
    packed = dense_target_vector(target)
    assert packed["next_hp"].shape == (12,)
    assert packed["damage"].shape == (12,)
    assert packed["boost_delta"].shape == (12, 7)
    assert packed["presence_mask"].tolist() == [1.0, 1.0, 1.0, 0.0, 0.0, 0.0] * 2
    assert packed["executed_move"].tolist() == [1.0, 0.0, 0.0, 0.0]


def test_dense_target_vector_is_agent_relative() -> None:
    before = _snapshot()
    after = _snapshot(hp_a=40, hp_b=80)
    boundary = {"turn": 3, "request_type": "move", "force_switch": [], "terminal": False}
    target = derive_dense_target(
        before,
        after,
        before_boundary=boundary,
        after_boundary=boundary,
        agent_side="p2",
    )
    packed = dense_target_vector(target)
    # p2 is first in the agent-relative vector, followed by p1.
    assert packed["current_hp"][0] == 1.0  # p2 position 0
    assert packed["current_hp"][6] == 1.0  # p1 position 0
    assert packed["presence_mask"][3] == 0.0  # nonexistent p2 position 3
    assert packed["presence_mask"][9] == 0.0  # nonexistent p1 position 3


def test_dense_event_tail_ignores_wall_clock_markers() -> None:
    before = {"log": ["|turn|3", "|t:|100"]}
    after = {"log": ["|turn|3", "|t:|200", "|move|p1a: Pikachu|Thunderbolt|p2a: Mew"]}
    assert _line_tail(before, after) == ["|move|p1a: Pikachu|Thunderbolt|p2a: Mew"]


def test_dense_transition_artifact_round_trip(tmp_path: Path) -> None:
    source_snapshot = _snapshot()
    source = CounterfactualSource(
        source_state_hash="source-hash",
        battle_id="battle-1",
        tokens=np.zeros((39, 25), dtype=np.int64).tolist(),
        mask_slot0=[True] * 107,
        mask_slot1=[True] * 107,
        snapshot=source_snapshot,
    )
    boundary = {"turn": 3, "request_type": "move", "force_switch": [], "terminal": False}
    target = derive_dense_target(source_snapshot, source_snapshot, before_boundary=boundary, after_boundary=boundary)
    transition = DenseDecisionTransition(
        source_state_hash=source.source_state_hash,
        source_state_id="state-1",
        agent_side="p1",
        agent_candidate=CounterfactualCandidate(7, 8, "move 1, move 1"),
        opponent_candidate=CounterfactualCandidate(7, 8, "move 1, move 1"),
        future_seed=[1, 2, 3, 4],
        agent_policy_id="target",
        opponent_policy_id="opponent",
        before_boundary=boundary,
        after_boundary=boundary,
        target=target,
        before_state_hash="before",
        after_state_hash="after",
        simulator_commit="sim",
    )
    manifest = write_dense_artifact(tmp_path, [transition], [source], metadata={"created_at_utc": "now"})
    assert manifest["schema_version"] == DENSE_TRANSITION_SCHEMA_VERSION
    loaded_manifest, loaded_sources, loaded = load_dense_artifact(tmp_path)
    assert loaded_manifest["target_contract_sha256"] == dense_target_contract_hash()
    assert set(loaded_sources) == {"source-hash"}
    assert loaded[0].joint_action_key == transition.joint_action_key
