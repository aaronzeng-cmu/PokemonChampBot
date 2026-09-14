"""Small action-conditioned dynamics model for dense battle transitions.

This is intentionally independent of the terminal-Q head.  It predicts
entity-aware one-step mechanics from the source packet and *both* sides'
semantic actions.  ``encoder_mode`` provides the requested frozen, partial,
and joint representation ablation without touching the live policy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from src.core.data.state_tokenizer import N_FIELDS
from src.doubles.data.semantic_action import SEMANTIC_FEATURE_DIM, SemanticActionEncoder
from src.doubles.rl.dense_transition import DENSE_REQUEST_TYPES, dense_target_vector


class DenseDynamicsModel(nn.Module):
    """Predict next-boundary mechanics conditioned on a joint action."""

    @staticmethod
    def _load_v3a_encoder(path: Path) -> nn.Module:
        """Load the recovered typed V3a transformer without changing it.

        The loader accepts the repository's normal ``save_model`` payload and
        validates that the checkpoint is a doubles behavior-cloning model.
        Keeping this adapter here makes the dense experiment reproducible and
        prevents silently substituting a freshly initialized compact encoder.
        """

        from src.core.model.transformer_bot import VGCBehaviorCloner, VGCBehaviorClonerConfig

        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, Mapping):
            raise ValueError(f"invalid V3a checkpoint payload: {path}")
        config_payload = payload.get("config") or payload.get("model_config")
        state_dict = payload.get("state_dict") or payload.get("model_state_dict")
        if not isinstance(config_payload, Mapping) or not isinstance(state_dict, Mapping):
            raise ValueError(f"V3a checkpoint is missing config/state_dict: {path}")
        allowed = set(VGCBehaviorClonerConfig.__dataclass_fields__)
        config = VGCBehaviorClonerConfig(**{
            key: value for key, value in dict(config_payload).items() if key in allowed
        })
        if config.action_space != "doubles":
            raise ValueError("dense V3a adapter requires a doubles checkpoint")
        encoder = VGCBehaviorCloner(config)
        incompatible = encoder.load_state_dict(state_dict, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise ValueError(
                "V3a checkpoint state mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
        return encoder

    def __init__(
        self,
        *,
        vocab_size: int = 4096,
        state_dim: int = 128,
        action_dim: int = 64,
        action_hidden_dim: int = 128,
        hidden_dim: int = 256,
        species_vocab_size: int = 4096,
        move_vocab_size: int = 4096,
        encoder_mode: str = "frozen",
        encoder_kind: str = "compact",
        v3a_checkpoint: str | Path | None = None,
        encoder_lr: float | None = None,
    ) -> None:
        super().__init__()
        mode = str(encoder_mode).casefold()
        if mode not in {"frozen", "partial", "joint"}:
            raise ValueError("encoder_mode must be frozen, partial, or joint")
        self.encoder_mode = mode
        kind = str(encoder_kind).casefold()
        if kind not in {"compact", "v3a"}:
            raise ValueError("encoder_kind must be compact or v3a")
        self.encoder_kind = kind
        self.encoder_lr = encoder_lr
        self.v3a_encoder: nn.Module | None = None
        if kind == "v3a":
            if v3a_checkpoint is None:
                raise ValueError("v3a_checkpoint is required for encoder_kind='v3a'")
            self.v3a_encoder = self._load_v3a_encoder(Path(v3a_checkpoint))
            state_dim = int(self.v3a_encoder.config.d_model)
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        # A compact field-wise tokenizer preserves categorical identity while
        # keeping the canary inexpensive.  It is not the production BC
        # encoder; it is a controlled action-conditioning diagnostic.
        if self.encoder_kind == "compact":
            field_dim = max(8, state_dim // 4)
            self.field_embeddings = nn.ModuleList(
                [nn.Embedding(max(2, int(vocab_size)), field_dim) for _ in range(N_FIELDS)]
            )
            self.state_projection = nn.Sequential(
                nn.Linear(field_dim * N_FIELDS, state_dim),
                nn.LayerNorm(state_dim),
                nn.GELU(),
            )
            self.state_block = nn.Sequential(
                nn.Linear(state_dim, state_dim),
                nn.LayerNorm(state_dim),
                nn.GELU(),
            )
        else:
            # Keep these attributes for a stable checkpoint/introspection API;
            # the recovered transformer owns the actual state representation.
            self.field_embeddings = nn.ModuleList()
            self.state_projection = nn.Identity()
            self.state_block = nn.Identity()
        self.action_encoder = SemanticActionEncoder(
            output_dim=action_dim,
            hidden_dim=action_hidden_dim,
            species_vocab_size=species_vocab_size,
            move_vocab_size=move_vocab_size,
        )
        # Keep the two active slots distinct.  Collapsing slot-A/slot-B
        # actions into one summed vector makes different joint choices
        # indistinguishable (and loses target/actor identity), which defeats
        # the purpose of action-conditioned supervision.
        joint_dim = state_dim + 4 * action_dim
        self.trunk = nn.Sequential(
            nn.Linear(joint_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.next_hp = nn.Linear(hidden_dim, 12)
        self.hp_residual = nn.Linear(hidden_dim, 12)
        self.damage = nn.Linear(hidden_dim, 12)
        self.faint_event = nn.Linear(hidden_dim, 12)
        self.faint_state = nn.Linear(hidden_dim, 12)
        self.status_changed = nn.Linear(hidden_dim, 12)
        self.boost_delta = nn.Linear(hidden_dim, 12 * 7)
        self.presence = nn.Linear(hidden_dim, 12)
        self.eligibility = nn.Linear(hidden_dim, 12)
        self.executed_move = nn.Linear(hidden_dim, 4)
        self.move_failed = nn.Linear(hidden_dim, 4)
        self.move_protected = nn.Linear(hidden_dim, 4)
        self.move_immune = nn.Linear(hidden_dim, 4)
        self.move_order = nn.Linear(hidden_dim, 4)
        self.pivot = nn.Linear(hidden_dim, 4)
        self.field_changed = nn.Linear(hidden_dim, 3)
        self.next_request = nn.Linear(hidden_dim, len(DENSE_REQUEST_TYPES))
        self.turn_gap = nn.Linear(hidden_dim, 1)
        self.terminal = nn.Linear(hidden_dim, 1)
        self._apply_encoder_mode()

    def _apply_encoder_mode(self) -> None:
        if self.encoder_kind == "v3a":
            assert self.v3a_encoder is not None
            for parameter in self.v3a_encoder.parameters():
                parameter.requires_grad_(self.encoder_mode == "joint")
            if self.encoder_mode == "partial":
                # The final transformer block is the only trainable state
                # representation in the partial arm.  Action/trunk heads
                # remain trainable in every arm.
                for parameter in self.v3a_encoder.encoder.layers[-1].parameters():
                    parameter.requires_grad_(True)
            return
        for parameter in self.field_embeddings.parameters():
            parameter.requires_grad_(self.encoder_mode == "joint")
        for parameter in self.state_projection.parameters():
            parameter.requires_grad_(self.encoder_mode == "joint")
        for parameter in self.state_block.parameters():
            parameter.requires_grad_(self.encoder_mode != "frozen")

    def encode_state(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim != 3 or tokens.shape[-1] != N_FIELDS:
            raise ValueError(f"tokens must be [batch,tokens,{N_FIELDS}], got {tuple(tokens.shape)}")
        if self.encoder_kind == "v3a":
            assert self.v3a_encoder is not None
            return self.v3a_encoder.encode_state(tokens)
        values = []
        for field, embedding in enumerate(self.field_embeddings):
            values.append(embedding(tokens[..., field].long().clamp(0, embedding.num_embeddings - 1)))
        encoded = torch.cat(values, dim=-1).mean(dim=1)
        projected = self.state_projection(encoded)
        return self.state_block(projected)

    def forward(
        self,
        tokens: torch.Tensor,
        action_features0: torch.Tensor,
        action_features1: torch.Tensor,
        *,
        action_features0b: torch.Tensor | None = None,
        action_features1b: torch.Tensor | None = None,
        species_ids0: torch.Tensor | None = None,
        move_ids0: torch.Tensor | None = None,
        species_ids1: torch.Tensor | None = None,
        move_ids1: torch.Tensor | None = None,
        species_ids0b: torch.Tensor | None = None,
        move_ids0b: torch.Tensor | None = None,
        species_ids1b: torch.Tensor | None = None,
        move_ids1b: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        state = self.encode_state(tokens)

        def normalize_features(
            value: torch.Tensor | None,
            reference: torch.Tensor,
            name: str,
        ) -> torch.Tensor:
            base = reference.float()
            if base.ndim == 1:
                base = base.unsqueeze(0)
            if value is None:
                return torch.zeros_like(base)
            result = value.float()
            if result.ndim == 1:
                result = result.unsqueeze(0)
            if result.shape != base.shape:
                raise ValueError(f"{name} must match reference shape {tuple(base.shape)}, got {tuple(result.shape)}")
            if result.shape[-1] != SEMANTIC_FEATURE_DIM:
                raise ValueError(
                    f"{name} must have feature width {SEMANTIC_FEATURE_DIM}, got {result.shape[-1]}"
                )
            return result

        def normalize_ids(
            value: torch.Tensor | None,
            reference: torch.Tensor,
            name: str,
        ) -> torch.Tensor:
            base = reference.float()
            if base.ndim == 1:
                base = base.unsqueeze(0)
            shape = base.shape[:-1]
            if value is None:
                return torch.zeros(shape, dtype=torch.long, device=base.device)
            result = value
            if result.ndim == 0:
                result = result.unsqueeze(0)
            if result.shape != shape:
                raise ValueError(f"{name} must have shape {tuple(shape)}, got {tuple(result.shape)}")
            return result.to(device=base.device, dtype=torch.long)

        action_features0 = normalize_features(action_features0, action_features0, "action_features0")
        action_features1 = normalize_features(action_features1, action_features1, "action_features1")
        action_features0b = normalize_features(action_features0b, action_features0, "action_features0b")
        action_features1b = normalize_features(action_features1b, action_features1, "action_features1b")
        species_ids0 = normalize_ids(species_ids0, action_features0, "species_ids0")
        move_ids0 = normalize_ids(move_ids0, action_features0, "move_ids0")
        species_ids1 = normalize_ids(species_ids1, action_features1, "species_ids1")
        move_ids1 = normalize_ids(move_ids1, action_features1, "move_ids1")
        species_ids0b = normalize_ids(species_ids0b, action_features0b, "species_ids0b")
        move_ids0b = normalize_ids(move_ids0b, action_features0b, "move_ids0b")
        species_ids1b = normalize_ids(species_ids1b, action_features1b, "species_ids1b")
        move_ids1b = normalize_ids(move_ids1b, action_features1b, "move_ids1b")
        action0 = self.action_encoder(action_features0, species_ids=species_ids0, move_ids=move_ids0)
        action0b = self.action_encoder(action_features0b, species_ids=species_ids0b, move_ids=move_ids0b)
        action1 = self.action_encoder(action_features1, species_ids=species_ids1, move_ids=move_ids1)
        action1b = self.action_encoder(action_features1b, species_ids=species_ids1b, move_ids=move_ids1b)
        hidden = self.trunk(torch.cat([state, action0, action0b, action1, action1b], dim=-1))
        return {
            "next_hp": torch.sigmoid(self.next_hp(hidden)),
            "hp_residual": torch.tanh(self.hp_residual(hidden)),
            "damage": torch.sigmoid(self.damage(hidden)),
            "faint_event": torch.sigmoid(self.faint_event(hidden)),
            "faint_state": torch.sigmoid(self.faint_state(hidden)),
            # Compatibility alias for v1 callers.  It deliberately points to
            # the event head, never to the already-fainted state target.
            "faint": torch.sigmoid(self.faint_event(hidden)),
            "status_changed": torch.sigmoid(self.status_changed(hidden)),
            "boost_delta": torch.tanh(self.boost_delta(hidden)).reshape(-1, 12, 7),
            "presence": torch.sigmoid(self.presence(hidden)),
            "eligibility": torch.sigmoid(self.eligibility(hidden)),
            "executed_move": torch.sigmoid(self.executed_move(hidden)),
            "move_failed": torch.sigmoid(self.move_failed(hidden)),
            "move_protected": torch.sigmoid(self.move_protected(hidden)),
            "move_immune": torch.sigmoid(self.move_immune(hidden)),
            "move_order": torch.sigmoid(self.move_order(hidden)),
            "pivot": torch.sigmoid(self.pivot(hidden)),
            "field_changed": torch.sigmoid(self.field_changed(hidden)),
            "next_request": self.next_request(hidden),
            "turn_gap": torch.relu(self.turn_gap(hidden)).squeeze(-1),
            "terminal": torch.sigmoid(self.terminal(hidden)).squeeze(-1),
        }

    def loss(
        self,
        outputs: Mapping[str, torch.Tensor],
        targets: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        presence = targets.get("presence_mask", torch.ones_like(targets["next_hp"]))
        eligibility = targets.get("eligibility_mask", presence)

        def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            while mask.ndim < pred.ndim:
                mask = mask.unsqueeze(-1)
            mask = mask.expand_as(pred)
            return ((pred - target).square() * mask).sum() / mask.sum().clamp_min(1.0)

        def masked_bce(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            while mask.ndim < pred.ndim:
                mask = mask.unsqueeze(-1)
            mask = mask.expand_as(pred)
            return (nn.functional.binary_cross_entropy(pred, target, reduction="none") * mask).sum() / mask.sum().clamp_min(1.0)

        terms = {
            "next_hp": masked_mse(outputs["next_hp"], targets["next_hp"], presence),
            "hp_residual": masked_mse(outputs["hp_residual"], targets["hp_residual"], presence),
            "damage": masked_mse(outputs["damage"], targets["damage"], presence),
            "faint_event": masked_bce(outputs["faint_event"], targets["faint_event"], presence),
            "faint_state": masked_bce(outputs["faint_state"], targets["faint_state"], presence),
            "status_changed": masked_bce(outputs["status_changed"], targets["status_changed"], presence),
            "boost_delta": masked_mse(outputs["boost_delta"], targets["boost_delta"], presence),
            "presence": nn.functional.binary_cross_entropy(outputs["presence"], presence),
            "eligibility": nn.functional.binary_cross_entropy(outputs["eligibility"], eligibility),
            "executed_move": nn.functional.binary_cross_entropy(outputs["executed_move"], targets["executed_move"]),
            "move_failed": nn.functional.binary_cross_entropy(outputs["move_failed"], targets["move_failed"]),
            "move_protected": nn.functional.binary_cross_entropy(outputs["move_protected"], targets["move_protected"]),
            "move_immune": nn.functional.binary_cross_entropy(outputs["move_immune"], targets["move_immune"]),
            "move_order": nn.functional.mse_loss(outputs["move_order"], targets["move_order"]),
            "pivot": nn.functional.binary_cross_entropy(outputs["pivot"], targets["pivot"]),
            "field_changed": nn.functional.binary_cross_entropy(outputs["field_changed"], targets["field_changed"]),
            "next_request": nn.functional.cross_entropy(outputs["next_request"], targets["next_request"].long()),
            "turn_gap": nn.functional.smooth_l1_loss(outputs["turn_gap"], targets["turn_gap"]),
            "terminal": nn.functional.binary_cross_entropy(outputs["terminal"], targets["terminal"]),
        }
        total = torch.stack(list(terms.values())).mean()
        return total, {f"{key}_loss": float(value.detach().item()) for key, value in terms.items()} | {"loss": float(total.detach().item())}


def vectorize_dense_target(target: Mapping[str, Any], *, device: str | torch.device = "cpu") -> dict[str, torch.Tensor]:
    packed = dense_target_vector(target)
    return {
        "current_hp": torch.from_numpy(packed["current_hp"]).float().to(device),
        "next_hp": torch.from_numpy(packed["next_hp"]).float().to(device),
        "hp_residual": torch.from_numpy(packed["hp_residual"]).float().to(device),
        "damage": torch.from_numpy(packed["damage"]).float().to(device),
        "faint_event": torch.from_numpy(packed["faint_event"]).float().to(device),
        "faint_state": torch.from_numpy(packed["faint_state"]).float().to(device),
        "faint": torch.from_numpy(packed["faint_event"]).float().to(device),
        "status_changed": torch.from_numpy(packed["status_changed"]).float().to(device),
        "boost_delta": torch.from_numpy(packed["boost_delta"]).float().to(device),
        "presence_mask": torch.from_numpy(packed["presence_mask"]).float().to(device),
        "eligibility_mask": torch.from_numpy(packed["eligibility_mask"]).float().to(device),
        "executed_move": torch.from_numpy(packed["executed_move"]).float().to(device),
        "move_failed": torch.from_numpy(packed["move_failed"]).float().to(device),
        "move_protected": torch.from_numpy(packed["move_protected"]).float().to(device),
        "move_immune": torch.from_numpy(packed["move_immune"]).float().to(device),
        "move_order": torch.from_numpy(packed["move_order"]).float().to(device),
        "pivot": torch.from_numpy(packed["pivot"]).float().to(device),
        "field_changed": torch.from_numpy(packed["field_changed"]).float().to(device),
        "next_request": torch.tensor(int(packed["next_request_id"]), dtype=torch.long, device=device),
        "turn_gap": torch.tensor(float(packed["turn_gap"]), dtype=torch.float32, device=device),
        "terminal": torch.tensor(float(packed["terminal"]), dtype=torch.float32, device=device),
    }
