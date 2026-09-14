"""Learner-action-only marginal utility model for deployment scoring.

The dense transition model is intentionally joint-action conditioned: it is
useful for research, but a live agent does not know the opponent's exact
simultaneous choice.  This module provides the small deployable alternative:
state plus the learner's legal joint action predicts the expected immediate
utility after marginalising over the fixed continuation mixture used during
training.
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
from torch import nn

from src.core.model.transformer_bot import VGCBehaviorCloner, VGCBehaviorClonerConfig
from src.doubles.data.semantic_action import SEMANTIC_FEATURE_DIM, SemanticActionEncoder


class MarginalUtilityModel(nn.Module):
    """Predict expected one-step utility from state and learner action only."""

    def __init__(
        self,
        *,
        v3a_checkpoint: str | Path,
        action_dim: int = 64,
        action_hidden_dim: int = 128,
        hidden_dim: int = 256,
        species_vocab_size: int = 4096,
        move_vocab_size: int = 4096,
    ) -> None:
        super().__init__()
        self.v3a_checkpoint = str(Path(v3a_checkpoint).resolve())
        payload = torch.load(self.v3a_checkpoint, map_location="cpu")
        if not isinstance(payload, Mapping):
            raise ValueError(f"invalid V3a checkpoint payload: {v3a_checkpoint}")
        config_payload = payload.get("config") or payload.get("model_config")
        state_dict = payload.get("state_dict") or payload.get("model_state_dict")
        if not isinstance(config_payload, Mapping) or not isinstance(state_dict, Mapping):
            raise ValueError("V3a checkpoint is missing config/state_dict")
        allowed = set(VGCBehaviorClonerConfig.__dataclass_fields__)
        config = VGCBehaviorClonerConfig(
            **{key: value for key, value in dict(config_payload).items() if key in allowed}
        )
        if config.action_space != "doubles":
            raise ValueError("marginal utility model requires a doubles V3a checkpoint")
        self.v3a_encoder = VGCBehaviorCloner(config)
        incompatible = self.v3a_encoder.load_state_dict(state_dict, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError(
                "V3a checkpoint state mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        for parameter in self.v3a_encoder.parameters():
            parameter.requires_grad_(False)
        self.v3a_encoder.eval()
        self.state_dim = int(config.d_model)
        self.action_dim = int(action_dim)
        self.action_encoder = SemanticActionEncoder(
            output_dim=self.action_dim,
            hidden_dim=action_hidden_dim,
            species_vocab_size=species_vocab_size,
            move_vocab_size=move_vocab_size,
        )
        self.trunk = nn.Sequential(
            nn.Linear(self.state_dim + 2 * self.action_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.utility = nn.Linear(hidden_dim, 1)

    def train(self, mode: bool = True) -> "MarginalUtilityModel":
        super().train(mode)
        # The V3a representation is a frozen feature extractor.  Keep its
        # dropout and layer-normalisation behavior deterministic even when the
        # action head is being optimized.
        self.v3a_encoder.eval()
        return self

    def forward(
        self,
        tokens: torch.Tensor,
        action_features0: torch.Tensor,
        action_features1: torch.Tensor,
        *,
        species_ids0: torch.Tensor | None = None,
        move_ids0: torch.Tensor | None = None,
        species_ids1: torch.Tensor | None = None,
        move_ids1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if tokens.ndim != 3:
            raise ValueError(f"tokens must be [batch,tokens,fields], got {tuple(tokens.shape)}")
        if action_features0.ndim != 2 or action_features1.ndim != 2:
            raise ValueError("action features must be [batch, feature_dim]")
        if action_features0.shape != action_features1.shape:
            raise ValueError("slot-A and slot-B action features must have the same shape")
        if action_features0.shape[-1] != SEMANTIC_FEATURE_DIM:
            raise ValueError(
                f"expected semantic feature width {SEMANTIC_FEATURE_DIM}, "
                f"got {action_features0.shape[-1]}"
            )
        state = self.v3a_encoder.encode_state(tokens)
        shape = action_features0.shape[:-1]
        if species_ids0 is None:
            species_ids0 = torch.zeros(shape, dtype=torch.long, device=tokens.device)
        if move_ids0 is None:
            move_ids0 = torch.zeros(shape, dtype=torch.long, device=tokens.device)
        if species_ids1 is None:
            species_ids1 = torch.zeros(shape, dtype=torch.long, device=tokens.device)
        if move_ids1 is None:
            move_ids1 = torch.zeros(shape, dtype=torch.long, device=tokens.device)
        for name, value in (
            ("species_ids0", species_ids0),
            ("move_ids0", move_ids0),
            ("species_ids1", species_ids1),
            ("move_ids1", move_ids1),
        ):
            if value.shape != shape:
                raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(value.shape)}")
        action0 = self.action_encoder(
            action_features0,
            species_ids=species_ids0,
            move_ids=move_ids0,
        )
        action1 = self.action_encoder(
            action_features1,
            species_ids=species_ids1,
            move_ids=move_ids1,
        )
        return self.utility(self.trunk(torch.cat([state, action0, action1], dim=-1))).squeeze(-1)


__all__ = ["MarginalUtilityModel"]
