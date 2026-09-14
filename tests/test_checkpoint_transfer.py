from __future__ import annotations

import json

import torch

from src.core.data.perspective import hash_token
from src.core.model.checkpoint_transfer import recover_typed_flat_checkpoint
from src.core.model.transformer_bot import (
    VGCBehaviorCloner,
    VGCBehaviorClonerConfig,
    load_model,
)
from src.core.training.data_contract import build_feature_contract


def _small_flat() -> VGCBehaviorCloner:
    return VGCBehaviorCloner(
        VGCBehaviorClonerConfig(
            vocab_size=32,
            d_model=32,
            nhead=2,
            num_layers=1,
            dim_feedforward=48,
            dropout=0.0,
            slot1_conditioned=True,
        )
    ).eval()


def test_recover_maps_typed_identity_rows_and_preserves_flat_weights(tmp_path) -> None:
    source_model = _small_flat()
    with torch.no_grad():
        source_model.field_embeddings[1].weight[hash_token("garchomp", mod=32)].fill_(3.25)
        source_model.field_embeddings[13].weight[hash_token("protect", mod=32)].fill_(4.5)
        source_model.head1.weight.fill_(0.125)
    source = tmp_path / "legacy.pt"
    torch.save(
        {
            "config": source_model.config.__dict__,
            "state_dict": source_model.state_dict(),
            "extra": {"checkpoint_role": "legacy_flat"},
        },
        source,
    )
    vocab = tmp_path / "typed.json"
    vocab.write_text(
        json.dumps(
            {
                "fields": {
                    "species": {"garchomp": 1},
                    "move": {"protect": 2},
                    "ability": {"intimidate": 1},
                    "item": {"leftovers": 1},
                }
            }
        ),
        encoding="utf-8",
    )
    destination = tmp_path / "typed.pt"
    report = recover_typed_flat_checkpoint(
        source,
        destination,
        typed_vocab=vocab,
        mechanics_encoding=True,
    )
    assert report["checkpoint_role"] == "typed_flat_recovered"
    expected_contract = build_feature_contract(
        typed_vocab_path=vocab,
        mechanics_encoding=True,
    )
    restored = load_model(destination, expected_contract=expected_contract)
    with torch.no_grad():
        source_state = source_model.state_dict()
        restored_state = restored.state_dict()
    assert torch.equal(restored_state["head1.weight"], source_state["head1.weight"])
    assert torch.equal(
        restored_state["field_embeddings.1.weight"][1],
        source_state["field_embeddings.1.weight"][hash_token("garchomp", mod=32)],
    )
    assert torch.equal(
        restored_state["field_embeddings.1.weight"][0],
        source_state["field_embeddings.1.weight"][0],
    )
    assert restored.feature_contract == expected_contract
