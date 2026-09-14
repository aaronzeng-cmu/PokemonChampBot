from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.train_marginal_reranker import build_examples
from src.core.data.state_tokenizer import N_FIELDS
from src.core.model.transformer_bot import VGCBehaviorCloner, VGCBehaviorClonerConfig
from src.doubles.data.semantic_action import SEMANTIC_FEATURE_DIM
from src.doubles.rl.dense_transition import DENSE_TARGET_SCHEMA_VERSION, dense_target_contract_hash
from src.doubles.rl.marginal_dynamics import MarginalUtilityModel


def _target(value: float) -> dict:
    entities = []
    for side in ("p1", "p2"):
        for position in range(6):
            entities.append(
                {
                    "entity_id": f"{side}:position:{position}",
                    "max_hp": 100,
                    "hp_before": 100,
                    "hp_after": 100,
                    "damage": value if side == "p2" and position == 0 else 0,
                    "present": True,
                    "eligible": True,
                    "fainted_event": False,
                    "fainted_after": False,
                    "status_changed": False,
                    "boost_delta": {},
                }
            )
    return {
        "schema_version": DENSE_TARGET_SCHEMA_VERSION,
        "target_contract_sha256": dense_target_contract_hash(),
        "agent_side": "p1",
        "entities": entities,
        "executed_moves": [],
        "pivot_events": [],
        "field_change_categories": {},
        "after_boundary": {"request_type": "move"},
        "turn_gap": 1,
        "terminal": False,
    }


def _row(source_hash: str, policy: str, label: float, action: tuple[int, int]) -> SimpleNamespace:
    features = np.zeros(SEMANTIC_FEATURE_DIM, dtype=np.float32)
    features[2] = 1.0
    features_b = features.copy()
    features_b[3] = 0.0
    features_b[4] = 1.0
    semantic = {
        "slot0": {"features": features.tolist(), "species_vocab_id": 2, "move_vocab_id": 3},
        "slot1": {"features": features_b.tolist(), "species_vocab_id": 4, "move_vocab_id": 5},
    }
    return SimpleNamespace(
        source_state_hash=source_hash,
        opponent_policy_id=policy,
        agent_candidate=SimpleNamespace(slot0=action[0], slot1=action[1], choice=f"move {action[0]}, move {action[1]}"),
        agent_semantic=semantic,
        target=_target(label),
        future_seed=[1, 2, 3, 4],
    )


def _source(source_hash: str) -> SimpleNamespace:
    return SimpleNamespace(
        source_state_hash=source_hash,
        agent_side="p1",
        tokens=np.zeros((13, N_FIELDS), dtype=np.int64).tolist(),
        team_provenance={"agent_family_id": "family-a"},
        battle_id="battle-a",
    )


def test_marginal_examples_average_policy_labels() -> None:
    source = _source("s")
    rows = [
        _row("s", "bc_v3a_typed_recovered", 1.0, (1, 2)),
        _row("s", "opponent:max-damage-v1", 3.0, (1, 2)),
    ]
    examples, info = build_examples(rows, {"s": source})
    assert len(examples) == 1
    assert examples[0].label == pytest.approx(0.02)
    assert info["groups_missing_policy"] == 0


def test_marginal_model_outputs_one_score_per_candidate(tmp_path) -> None:
    config = VGCBehaviorClonerConfig(
        n_tokens=13,
        n_fields=N_FIELDS,
        vocab_size=32,
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        action_space="doubles",
    )
    v3a = VGCBehaviorCloner(config)
    checkpoint = tmp_path / "v3a.pt"
    torch.save({"config": asdict(config), "state_dict": v3a.state_dict()}, checkpoint)
    model = MarginalUtilityModel(
        v3a_checkpoint=checkpoint,
        action_dim=8,
        action_hidden_dim=16,
        hidden_dim=32,
        species_vocab_size=32,
        move_vocab_size=32,
    )
    model.eval()
    tokens = torch.zeros(2, 13, N_FIELDS, dtype=torch.long)
    features = torch.zeros(2, SEMANTIC_FEATURE_DIM)
    features[:, 2] = 1.0
    with torch.no_grad():
        scores = model(
            tokens,
            features,
            features,
            species_ids0=torch.ones(2, dtype=torch.long),
            move_ids0=torch.ones(2, dtype=torch.long),
            species_ids1=torch.ones(2, dtype=torch.long),
            move_ids1=torch.ones(2, dtype=torch.long),
        )
    assert scores.shape == (2,)
