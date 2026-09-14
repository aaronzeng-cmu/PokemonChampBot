from __future__ import annotations

import pytest

from src.cv_bridge.perception_belief import PerceptionBeliefState, SlotBelief


def test_slot_belief_normalizes_alternative_species() -> None:
    belief = SlotBelief.from_observation(
        "p2a",
        {
            "species_id": "Pikachu",
            "species_confidence": 0.7,
            "hp_confidence": 0.55,
            "hp_source": "enemy_bar_geometry",
            "species_candidates": [
                {"species_id": "pikachu", "confidence": 0.7},
                {"species_id": "raichu", "confidence": 0.3},
            ],
        },
    ).as_dict()

    assert belief["species_id"] == "pikachu"
    assert sum(row["probability"] for row in belief["candidates"]) == pytest.approx(1.0)
    assert belief["candidates"][0]["species_id"] == "pikachu"
    assert 0.0 < belief["species_entropy"] < 1.0


def test_decision_confidence_includes_state_and_slot_quality() -> None:
    beliefs = PerceptionBeliefState()
    beliefs.set_state_confidence(0.8)
    beliefs.update(
        "p2a",
        {
            "species_id": "pikachu",
            "species_confidence": 0.7,
            "hp_confidence": 0.55,
            "hp_source": "enemy_bar_geometry",
        },
    )

    summary = beliefs.summary(active_slots={"p2a"})

    assert summary["state_confidence"] == 0.8
    assert summary["decision_confidence"] == 0.55
    assert summary["uncertain_slots"] == []


def test_clear_removes_stale_visual_beliefs() -> None:
    beliefs = PerceptionBeliefState()
    beliefs.set_state_confidence(0.9)
    beliefs.update("p1a", {"species_id": "eevee", "species_confidence": 1.0})

    beliefs.clear()

    assert beliefs.summary()["slot_count"] == 0
    assert beliefs.summary()["state_confidence"] is None
