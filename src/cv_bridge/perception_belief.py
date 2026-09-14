"""Compact uncertainty side channel for live visual observations.

The deployed BC/PPO checkpoints still consume the frozen ``(39, 25)`` token
contract.  This module retains alternative visual hypotheses beside that tensor
so control and bounded search can reason about uncertainty without changing old
checkpoint shapes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from poke_env.data import to_id_str


def _clamp_probability(value: object) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def _normalized_candidates(slot_data: dict[str, Any]) -> list[dict[str, Any]]:
    combined: dict[str, float] = {}
    for row in slot_data.get("species_candidates") or []:
        if not isinstance(row, dict):
            continue
        species = to_id_str(str(row.get("species_id") or ""))
        if not species or species == "unknown":
            continue
        weight = _clamp_probability(
            row.get("confidence")
            if row.get("confidence") is not None
            else row.get("confidence_proxy")
        )
        combined[species] = max(combined.get(species, 0.0), weight)
    chosen = to_id_str(str(slot_data.get("species_id") or ""))
    chosen_confidence = _clamp_probability(slot_data.get("species_confidence"))
    if chosen and chosen != "unknown":
        combined[chosen] = max(combined.get(chosen, 0.0), chosen_confidence, 1e-6)
    total = sum(combined.values())
    if total <= 0.0:
        return []
    return [
        {"species_id": species, "probability": weight / total}
        for species, weight in sorted(
            combined.items(), key=lambda item: (-item[1], item[0])
        )
    ]


def _normalized_entropy(candidates: list[dict[str, Any]]) -> float:
    if len(candidates) <= 1:
        return 0.0
    entropy = -sum(
        float(row["probability"]) * math.log(max(float(row["probability"]), 1e-12))
        for row in candidates
    )
    return entropy / math.log(len(candidates))


@dataclass
class SlotBelief:
    slot: str
    species_id: str = ""
    species_confidence: float = 0.0
    hp_confidence: float = 0.0
    hp_source: str = "unavailable"
    candidates: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_observation(cls, slot: str, slot_data: dict[str, Any]) -> SlotBelief:
        candidates = _normalized_candidates(slot_data)
        return cls(
            slot=slot,
            species_id=to_id_str(str(slot_data.get("species_id") or "")),
            species_confidence=_clamp_probability(
                slot_data.get("species_confidence")
            ),
            hp_confidence=_clamp_probability(slot_data.get("hp_confidence")),
            hp_source=str(slot_data.get("hp_source") or "unavailable"),
            candidates=candidates,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "slot": self.slot,
            "species_id": self.species_id,
            "species_confidence": self.species_confidence,
            "hp_confidence": self.hp_confidence,
            "hp_source": self.hp_source,
            "species_entropy": _normalized_entropy(self.candidates),
            "candidates": list(self.candidates),
        }


class PerceptionBeliefState:
    """Latest visual belief for each active logical battle slot."""

    def __init__(self) -> None:
        self._slots: dict[str, SlotBelief] = {}
        self.state_confidence: float | None = None

    def clear(self) -> None:
        self._slots.clear()
        self.state_confidence = None

    def set_state_confidence(self, value: object) -> None:
        self.state_confidence = _clamp_probability(value)

    def update(self, slot: str, slot_data: dict[str, Any]) -> None:
        self._slots[str(slot)] = SlotBelief.from_observation(str(slot), slot_data)

    def summary(self, *, active_slots: set[str] | None = None) -> dict[str, Any]:
        selected = [
            belief
            for slot, belief in sorted(self._slots.items())
            if active_slots is None or slot in active_slots
        ]
        species_confidences = [row.species_confidence for row in selected]
        hp_confidences = [row.hp_confidence for row in selected]
        entropies = [_normalized_entropy(row.candidates) for row in selected]
        quality_terms = [
            min(row.species_confidence, row.hp_confidence)
            for row in selected
            if row.species_id and row.species_id != "unknown"
        ]
        if self.state_confidence is not None:
            quality_terms.append(self.state_confidence)
        return {
            "schema_version": 1,
            "slots": {row.slot: row.as_dict() for row in selected},
            "slot_count": len(selected),
            "state_confidence": self.state_confidence,
            "minimum_species_confidence": min(species_confidences, default=None),
            "minimum_hp_confidence": min(hp_confidences, default=None),
            "maximum_species_entropy": max(entropies, default=None),
            "decision_confidence": min(quality_terms, default=0.0),
            "uncertain_slots": [
                row.slot
                for row in selected
                if row.species_confidence < 0.6
                or row.hp_confidence < 0.5
                or _normalized_entropy(row.candidates) > 0.65
            ],
        }
