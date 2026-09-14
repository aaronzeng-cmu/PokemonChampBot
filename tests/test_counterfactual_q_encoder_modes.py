from __future__ import annotations

import pytest

from scripts.train_counterfactual_q import configure_encoder_trainability
from src.core.model.transformer_bot import VGCBehaviorCloner, VGCBehaviorClonerConfig


def _small_model() -> VGCBehaviorCloner:
    return VGCBehaviorCloner(
        VGCBehaviorClonerConfig(
            vocab_size=32,
            d_model=32,
            nhead=2,
            num_layers=2,
            dim_feedforward=48,
            dropout=0.1,
            slot1_conditioned=True,
        )
    )


def test_frozen_encoder_mode_exposes_no_state_parameters() -> None:
    model = _small_model()
    names = configure_encoder_trainability(model, "frozen")
    assert names == []
    assert not any(parameter.requires_grad for parameter in model.parameters())
    assert not model.training


def test_partial_encoder_mode_exposes_only_final_block() -> None:
    model = _small_model()
    names = configure_encoder_trainability(model, "partial")
    assert names
    assert all(name.startswith("encoder.layers.1.") for name in names)
    assert all(
        parameter.requires_grad == name.startswith("encoder.layers.1.")
        for name, parameter in model.named_parameters()
    )
    assert not model.training
    assert model.encoder.layers[-1].training
    assert not model.encoder.layers[0].training


def test_joint_encoder_mode_exposes_all_state_parameters() -> None:
    model = _small_model()
    names = configure_encoder_trainability(model, "joint")
    assert names
    assert len(names) == sum(1 for _ in model.named_parameters())
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert model.training


def test_unknown_encoder_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="encoder mode"):
        configure_encoder_trainability(_small_model(), "bad")
