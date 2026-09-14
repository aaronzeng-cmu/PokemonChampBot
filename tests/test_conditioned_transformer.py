from __future__ import annotations

import torch

from src.core.model.transformer_bot import (
    VGCBehaviorCloner,
    VGCBehaviorClonerConfig,
    load_model,
    save_model,
    upgrade_to_semantic_residual,
    upgrade_to_slot1_conditioned,
)
from src.doubles.data.semantic_action import semantic_candidate_feature_tensors


def _small_model() -> VGCBehaviorCloner:
    return VGCBehaviorCloner(
        VGCBehaviorClonerConfig(
            vocab_size=32,
            d_model=32,
            nhead=2,
            num_layers=1,
            dim_feedforward=48,
            dropout=0.0,
        )
    ).eval()


def _tokens(batch: int = 2) -> torch.Tensor:
    return torch.zeros((batch, 39, 25), dtype=torch.long)


def test_upgrade_starts_with_exact_v1_logits() -> None:
    base = _small_model()
    with torch.no_grad():
        old0, old1 = base(_tokens())

    conditioned = upgrade_to_slot1_conditioned(base).eval()
    actions = torch.tensor([1, 27])
    with torch.no_grad():
        new0, new1 = conditioned(_tokens(), slot0_actions=actions)

    assert conditioned.config.slot1_conditioned
    assert torch.equal(old0, new0)
    assert torch.equal(old1, new1)


def test_all_conditioned_logits_match_individual_queries() -> None:
    model = upgrade_to_slot1_conditioned(_small_model()).eval()
    assert model.slot1_conditioner is not None
    final = model.slot1_conditioner[-1]
    assert isinstance(final, torch.nn.Linear)
    torch.nn.init.normal_(final.weight, std=0.02)

    with torch.no_grad():
        pooled = model.encode_state(_tokens(batch=1))
        all_logits = model.all_conditioned_slot1_logits(pooled)
        action = torch.tensor([5])
        one = model.slot1_logits_from_pooled(pooled, action)

    assert all_logits.shape == (1, 107, 107)
    assert torch.allclose(all_logits[:, 5], one, atol=1e-6)
    assert not torch.equal(all_logits[:, 5], all_logits[:, 6])


def test_all_conditioned_semantic_logits_match_individual_queries() -> None:
    model = VGCBehaviorCloner(
        VGCBehaviorClonerConfig(
            vocab_size=32,
            d_model=32,
            nhead=2,
            num_layers=1,
            dim_feedforward=48,
            dropout=0.0,
            semantic_actions=True,
            semantic_action_dim=8,
            semantic_hidden_dim=16,
            semantic_species_vocab_size=32,
            semantic_move_vocab_size=32,
        )
    ).eval()
    tokens = _tokens(batch=1)
    features, species_ids, move_ids = semantic_candidate_feature_tensors(
        tokens[0], actor_slot=1
    )
    features = torch.from_numpy(features).unsqueeze(0)
    species_ids = torch.from_numpy(species_ids).unsqueeze(0)
    move_ids = torch.from_numpy(move_ids).unsqueeze(0)
    with torch.no_grad():
        pooled = model.encode_state(tokens)
        all_logits = model.all_conditioned_semantic_slot1_logits(
            pooled,
            features,
            species_ids1=species_ids,
            move_ids1=move_ids,
        )
        for action in (0, 5, 106):
            one = model.semantic_policy.slot1(
                pooled,
                features,
                condition_action=torch.tensor([action]),
                species_ids=species_ids,
                move_ids=move_ids,
            )
            assert torch.allclose(all_logits[:, action], one, atol=1e-6)


def test_semantic_residual_is_exact_flat_policy_at_zero_alpha() -> None:
    base = upgrade_to_slot1_conditioned(_small_model()).eval()
    residual = upgrade_to_semantic_residual(
        base,
        species_vocab_size=32,
        move_vocab_size=32,
    ).eval()
    tokens = _tokens(batch=2)
    features = [
        semantic_candidate_feature_tensors(tokens[0], actor_slot=slot)
        for slot in (0, 1)
    ]
    kwargs = {
        "semantic_features0": torch.from_numpy(features[0][0]).unsqueeze(0).repeat(2, 1, 1),
        "semantic_features1": torch.from_numpy(features[1][0]).unsqueeze(0).repeat(2, 1, 1),
        "semantic_species_ids0": torch.from_numpy(features[0][1]).unsqueeze(0).repeat(2, 1),
        "semantic_move_ids0": torch.from_numpy(features[0][2]).unsqueeze(0).repeat(2, 1),
        "semantic_species_ids1": torch.from_numpy(features[1][1]).unsqueeze(0).repeat(2, 1),
        "semantic_move_ids1": torch.from_numpy(features[1][2]).unsqueeze(0).repeat(2, 1),
    }
    actions = torch.tensor([2, 5])
    with torch.no_grad():
        expected = base(tokens, slot0_actions=actions)
        actual = residual(tokens, slot0_actions=actions, **kwargs)
        pooled = residual.encode_state(tokens)
        flat_all = base.all_conditioned_slot1_logits(pooled)
        residual_all = residual.all_conditioned_policy_slot1_logits(
            pooled,
            kwargs["semantic_features1"],
            species_ids1=kwargs["semantic_species_ids1"],
            move_ids1=kwargs["semantic_move_ids1"],
        )
    assert residual.semantic_residual_alpha is not None
    assert float(residual.semantic_residual_alpha.item()) == 0.0
    assert torch.equal(expected[0], actual[0])
    assert torch.equal(expected[1], actual[1])
    assert torch.equal(flat_all, residual_all)

    with torch.no_grad():
        residual.semantic_residual_alpha.fill_(0.5)
        changed = residual(tokens, slot0_actions=actions, **kwargs)
    assert not torch.equal(actual[0], changed[0])


def test_conditioned_checkpoint_round_trip(tmp_path) -> None:
    model = upgrade_to_slot1_conditioned(_small_model()).eval()
    path = tmp_path / "conditioned.pt"
    save_model(model, path)
    restored = load_model(path)

    assert restored.config.slot1_conditioned
    with torch.no_grad():
        expected = model(_tokens(), slot0_actions=torch.tensor([2, 3]))
        actual = restored(_tokens(), slot0_actions=torch.tensor([2, 3]))
    assert torch.equal(expected[0], actual[0])
    assert torch.equal(expected[1], actual[1])


def test_legacy_checkpoint_loads_with_exact_v3_zero_position_logits(tmp_path) -> None:
    model = upgrade_to_slot1_conditioned(_small_model()).eval()
    tokens = _tokens(batch=2)
    actions = torch.tensor([2, 3])
    with torch.no_grad():
        expected = model(tokens, slot0_actions=actions)

    payload = {
        "config": {
            **model.config.__dict__,
        },
        "state_dict": {
            key: value
            for key, value in model.state_dict().items()
            if "position_embedding" not in key and "frame_age_embedding" not in key
        },
    }
    path = tmp_path / "legacy_v2b.pt"
    torch.save(payload, path)
    restored = load_model(path)
    with torch.no_grad():
        actual = restored(tokens, slot0_actions=actions)

    assert torch.equal(expected[0], actual[0])
    assert torch.equal(expected[1], actual[1])
    assert torch.count_nonzero(restored.within_frame_position_embedding.weight) == 0
    assert torch.count_nonzero(restored.frame_age_embedding.weight) == 0
