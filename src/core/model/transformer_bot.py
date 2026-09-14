"""Transformer behavior cloning model (doubles + singles heads)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn

from src.doubles.data.action_space_spec import ACTION_SIZE
from src.core.data.state_tokenizer import N_FIELDS, N_TOKENS, STACKED_N_TOKENS
from src.core.training.data_contract import (
    build_feature_contract,
    contract_fingerprint,
    contract_mismatches,
)

ActionSpaceKind = Literal["doubles", "singles"]
# 0-1 bench switch | 2-5 move | 6-9 mega | 10-13 z | 14-17 dynamax/tera
SINGLES_ACTION_SIZE = 18


@dataclass
class VGCBehaviorClonerConfig:
    n_tokens: int = STACKED_N_TOKENS
    n_fields: int = N_FIELDS
    vocab_size: int = 4096
    d_model: int = 256
    nhead: int = 8
    num_layers: int = 6
    dim_feedforward: int = 512
    dropout: float = 0.1
    action_space: ActionSpaceKind = "doubles"
    action_size: int = ACTION_SIZE
    slot1_conditioned: bool = False
    condition_action_dim: int = 64
    # Opt-in candidate-centric semantic action head.  The flat heads remain
    # available for legacy checkpoints; semantic training supplies candidate
    # features explicitly to ``forward``.
    semantic_actions: bool = False
    # Keep the flat autoregressive heads as the deployed prior and add the
    # candidate-centric logits as a learnable residual.  ``alpha`` is stored in
    # the state dict and starts at zero so a freshly upgraded checkpoint is
    # exactly the flat policy at initialization.
    semantic_residual: bool = False
    semantic_residual_alpha_init: float = 0.0
    semantic_action_dim: int = 64
    semantic_hidden_dim: int = 128
    semantic_species_vocab_size: int = 4096
    semantic_move_vocab_size: int = 4096
    semantic_identity_embedding_dim: int = 16


class VGCBehaviorCloner(nn.Module):
    def __init__(self, config: VGCBehaviorClonerConfig | None = None):
        super().__init__()
        self.config = config or VGCBehaviorClonerConfig()
        c = self.config
        if c.n_tokens <= 0 or c.n_tokens % N_TOKENS:
            raise ValueError(
                f"n_tokens must be a positive multiple of {N_TOKENS}, got {c.n_tokens}"
            )
        self.frame_depth = c.n_tokens // N_TOKENS
        field_dim = 32
        self.field_embeddings = nn.ModuleList(
            [nn.Embedding(c.vocab_size, field_dim) for _ in range(c.n_fields)]
        )
        self.token_proj = nn.Linear(field_dim * c.n_fields, c.d_model)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, c.d_model))
        # These start at zero so loading a pre-V3 checkpoint reproduces its
        # logits exactly. Fine-tuning can then learn that the flattened tokens
        # have a stable within-frame role and an ordered frame age.
        self.within_frame_position_embedding = nn.Embedding(N_TOKENS, c.d_model)
        self.frame_age_embedding = nn.Embedding(self.frame_depth, c.d_model)
        nn.init.zeros_(self.within_frame_position_embedding.weight)
        nn.init.zeros_(self.frame_age_embedding.weight)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=c.d_model,
            nhead=c.nhead,
            dim_feedforward=c.dim_feedforward,
            dropout=c.dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=c.num_layers)

        if c.action_space == "singles":
            self.head_singles = nn.Linear(c.d_model, SINGLES_ACTION_SIZE)
            self.head1 = None
            self.head2 = None
        else:
            self.head1 = nn.Linear(c.d_model, c.action_size)
            self.head2 = nn.Linear(c.d_model, c.action_size)
            self.head_singles = None

        self.semantic_policy = None
        self.semantic_residual_alpha: nn.Parameter | None = None
        if c.action_space == "doubles" and c.semantic_actions:
            from src.core.model.semantic_policy import SemanticAutoregressivePolicy
            from src.doubles.data.semantic_action import SemanticActionEncoder

            semantic_encoder = SemanticActionEncoder(
                output_dim=c.semantic_action_dim,
                hidden_dim=c.semantic_hidden_dim,
                species_vocab_size=c.semantic_species_vocab_size,
                move_vocab_size=c.semantic_move_vocab_size,
                identity_embedding_dim=c.semantic_identity_embedding_dim,
            )
            self.semantic_policy = SemanticAutoregressivePolicy(
                c.d_model,
                action_dim=c.semantic_action_dim,
                hidden_dim=c.semantic_hidden_dim,
                action_size=c.action_size,
                condition_dim=c.condition_action_dim,
            )
            # The policy creates its own shared encoder by default; replace it
            # with the configured tables so checkpoint metadata and the Q head
            # use one categorical identity representation.
            self.semantic_policy.slot0.action_encoder = semantic_encoder
            self.semantic_policy.slot1.action_encoder = semantic_encoder
            self.semantic_policy.action_encoder = semantic_encoder
            if c.semantic_residual:
                if not torch.isfinite(
                    torch.tensor(float(c.semantic_residual_alpha_init))
                ):
                    raise ValueError("semantic_residual_alpha_init must be finite")
                self.semantic_residual_alpha = nn.Parameter(
                    torch.tensor(float(c.semantic_residual_alpha_init))
                )
        elif c.semantic_residual:
            raise ValueError("semantic_residual requires semantic_actions")

        self.slot0_action_embedding: nn.Embedding | None = None
        self.slot1_conditioner: nn.Sequential | None = None
        if c.action_space == "doubles" and c.slot1_conditioned:
            self.slot0_action_embedding = nn.Embedding(
                c.action_size,
                c.condition_action_dim,
            )
            self.slot1_conditioner = nn.Sequential(
                nn.Linear(c.d_model + c.condition_action_dim, c.d_model),
                nn.GELU(),
                nn.Linear(c.d_model, c.d_model),
            )
            # A converted V1 checkpoint starts with exactly its old slot-B
            # logits. Fine-tuning then learns a residual interaction.
            final = self.slot1_conditioner[-1]
            assert isinstance(final, nn.Linear)
            nn.init.zeros_(final.weight)
            nn.init.zeros_(final.bias)

    @property
    def action_space(self) -> ActionSpaceKind:
        return self.config.action_space

    def _embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        parts = []
        for i in range(self.config.n_fields):
            parts.append(self.field_embeddings[i](token_ids[:, :, i]))
        return self.token_proj(torch.cat(parts, dim=-1))

    def _encode(self, token_ids: torch.Tensor) -> torch.Tensor:
        if token_ids.ndim != 3 or token_ids.shape[1] != self.config.n_tokens:
            raise ValueError(
                "Expected token IDs shaped "
                f"[batch, {self.config.n_tokens}, fields], got {tuple(token_ids.shape)}"
            )
        x = self._embed_tokens(token_ids)
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)
        within_frame = positions.remainder(N_TOKENS)
        frame_index = torch.div(positions, N_TOKENS, rounding_mode="floor")
        # Age zero is the current frame; larger values are older history.
        frame_age = self.frame_depth - 1 - frame_index
        x = x + self.within_frame_position_embedding(within_frame)
        x = x + self.frame_age_embedding(frame_age)
        b = x.size(0)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.encoder(x)
        return x[:, 0]

    def encode_state(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Return the shared state representation used by the action heads."""
        return self._encode(token_ids)

    def slot0_logits_from_pooled(self, pooled: torch.Tensor) -> torch.Tensor:
        if self.action_space != "doubles" or self.head1 is None:
            raise ValueError("slot0 logits are only available for doubles models")
        return self.head1(pooled)

    def slot1_logits_from_pooled(
        self,
        pooled: torch.Tensor,
        slot0_actions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.action_space != "doubles" or self.head2 is None:
            raise ValueError("slot1 logits are only available for doubles models")
        if not self.config.slot1_conditioned or slot0_actions is None:
            return self.head2(pooled)
        if self.slot0_action_embedding is None or self.slot1_conditioner is None:
            raise RuntimeError("Conditioned slot-B modules are unavailable")
        actions = slot0_actions.to(device=pooled.device, dtype=torch.long)
        if actions.ndim != 1 or actions.shape[0] != pooled.shape[0]:
            raise ValueError(
                f"Expected [{pooled.shape[0]}] slot-A actions, got {tuple(actions.shape)}"
            )
        action_features = self.slot0_action_embedding(actions)
        residual = self.slot1_conditioner(torch.cat([pooled, action_features], dim=1))
        return self.head2(pooled + residual)

    def all_conditioned_slot1_logits(self, pooled: torch.Tensor) -> torch.Tensor:
        """Return ``[batch, action0, action1]`` conditional slot-B logits."""
        if self.config.semantic_actions:
            raise ValueError(
                "Semantic checkpoints need candidate features; use "
                "all_conditioned_semantic_slot1_logits"
            )
        return self._all_conditioned_flat_slot1_logits(pooled)

    def _all_conditioned_flat_slot1_logits(self, pooled: torch.Tensor) -> torch.Tensor:
        """Return conditional logits from the flat autoregressive head only."""
        if not self.config.slot1_conditioned:
            base = self.slot1_logits_from_pooled(pooled)
            return base[:, None, :].expand(-1, self.config.action_size, -1)
        batch = pooled.shape[0]
        action_size = self.config.action_size
        repeated = pooled[:, None, :].expand(-1, action_size, -1)
        actions = torch.arange(action_size, device=pooled.device)[None, :].expand(
            batch, -1
        )
        logits = self.slot1_logits_from_pooled(
            repeated.reshape(batch * action_size, -1),
            actions.reshape(-1),
        )
        return logits.reshape(batch, action_size, action_size)

    def all_conditioned_semantic_slot1_logits(
        self,
        pooled: torch.Tensor,
        candidate_features1: torch.Tensor,
        *,
        species_ids1: torch.Tensor | None = None,
        move_ids1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return semantic slot-B logits for every possible slot-A action."""
        if not self.config.semantic_actions or self.semantic_policy is None:
            raise ValueError("Semantic action policy is not enabled")
        # Encode the slot-B candidate matrix once.  Repeating it for every
        # possible slot-A action multiplies the intermediate candidate tensor
        # by 107 and can consume several GB at the default evaluation batch.
        # ``all_conditioned_logits`` keeps the candidate encoding at
        # [batch, candidates, width] and only expands the small query matrix.
        return self.semantic_policy.slot1.all_conditioned_logits(
            pooled,
            candidate_features1,
            species_ids=species_ids1,
            move_ids=move_ids1,
        )

    def all_conditioned_policy_slot1_logits(
        self,
        pooled: torch.Tensor,
        candidate_features1: torch.Tensor | None = None,
        *,
        species_ids1: torch.Tensor | None = None,
        move_ids1: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return deployed slot-B logits for every slot-A action.

        Flat models use the existing conditioned head.  Semantic replacement
        models use the candidate head.  Residual models add the semantic score
        to the flat score, preserving the flat policy when ``alpha == 0``.
        """

        if not self.config.semantic_actions:
            return self._all_conditioned_flat_slot1_logits(pooled)
        if candidate_features1 is None:
            raise ValueError(
                "Semantic policy logits require candidate_features1"
            )
        semantic = self.all_conditioned_semantic_slot1_logits(
            pooled,
            candidate_features1,
            species_ids1=species_ids1,
            move_ids1=move_ids1,
        )
        if not self.config.semantic_residual:
            return semantic
        if self.semantic_residual_alpha is None:
            raise RuntimeError("Semantic residual alpha was not initialized")
        return self._all_conditioned_flat_slot1_logits(pooled) + (
            self.semantic_residual_alpha * semantic
        )

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        slot0_actions: torch.Tensor | None = None,
        semantic_features0: torch.Tensor | None = None,
        semantic_features1: torch.Tensor | None = None,
        semantic_species_ids0: torch.Tensor | None = None,
        semantic_move_ids0: torch.Tensor | None = None,
        semantic_species_ids1: torch.Tensor | None = None,
        semantic_move_ids1: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        pooled = self.encode_state(token_ids)
        if self.config.action_space == "singles":
            assert self.head_singles is not None
            return self.head_singles(pooled)
        assert self.head1 is not None and self.head2 is not None
        if self.config.semantic_actions:
            if self.semantic_policy is None:
                raise RuntimeError("Semantic action policy was not initialized")
            if semantic_features0 is None or semantic_features1 is None:
                raise ValueError(
                    "Semantic checkpoints require semantic_features0 and semantic_features1"
                )
            semantic_logits0, semantic_logits1 = self.semantic_policy(
                pooled,
                semantic_features0,
                semantic_features1,
                slot0_actions=slot0_actions,
                species_ids0=semantic_species_ids0,
                move_ids0=semantic_move_ids0,
                species_ids1=semantic_species_ids1,
                move_ids1=semantic_move_ids1,
            )
            if not self.config.semantic_residual:
                return semantic_logits0, semantic_logits1
            if self.semantic_residual_alpha is None:
                raise RuntimeError("Semantic residual alpha was not initialized")
            flat_logits0 = self.head1(pooled)
            flat_logits1 = self.slot1_logits_from_pooled(pooled, slot0_actions)
            alpha = self.semantic_residual_alpha
            return flat_logits0 + alpha * semantic_logits0, flat_logits1 + alpha * semantic_logits1
        return self.head1(pooled), self.slot1_logits_from_pooled(
            pooled,
            slot0_actions,
        )


def upgrade_to_slot1_conditioned(
    model: VGCBehaviorCloner,
) -> VGCBehaviorCloner:
    """Copy a doubles checkpoint into the residual autoregressive architecture."""
    if model.action_space != "doubles":
        raise ValueError("Only doubles models can use slot-B conditioning")
    if model.config.slot1_conditioned:
        return model
    device = next(model.parameters()).device
    upgraded = VGCBehaviorCloner(
        replace(model.config, slot1_conditioned=True)
    ).to(device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    allowed_missing = ("slot0_action_embedding.", "slot1_conditioner.")
    unexpected_missing = [
        key for key in incompatible.missing_keys if not key.startswith(allowed_missing)
    ]
    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Unexpected V1 -> V2b state mismatch: "
            f"missing={unexpected_missing}, unexpected={incompatible.unexpected_keys}"
        )
    upgraded.train(model.training)
    return upgraded


def upgrade_to_semantic_residual(
    model: VGCBehaviorCloner,
    *,
    species_vocab_size: int,
    move_vocab_size: int,
) -> VGCBehaviorCloner:
    """Add a zero-initialized semantic residual to a flat doubles model.

    All existing flat/encoder weights are copied exactly.  The candidate
    encoder and semantic query projections are new modules, but their output
    is multiplied by a scalar ``alpha=0`` until training earns a deviation.
    """

    if model.action_space != "doubles":
        raise ValueError("Only doubles models can use a semantic residual")
    if model.config.semantic_actions:
        if model.config.semantic_residual:
            return model
        raise ValueError("Cannot add a residual to a semantic replacement model")
    device = next(model.parameters()).device
    upgraded = VGCBehaviorCloner(
        replace(
            model.config,
            semantic_actions=True,
            semantic_residual=True,
            semantic_residual_alpha_init=0.0,
            semantic_species_vocab_size=int(species_vocab_size),
            semantic_move_vocab_size=int(move_vocab_size),
        )
    ).to(device)
    incompatible = upgraded.load_state_dict(model.state_dict(), strict=False)
    allowed_missing = (
        "semantic_policy.",
        "semantic_residual_alpha",
    )
    unexpected_missing = [
        key
        for key in incompatible.missing_keys
        if not any(key.startswith(prefix) for prefix in allowed_missing)
    ]
    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Flat -> semantic residual state mismatch: "
            f"missing={unexpected_missing}, unexpected={incompatible.unexpected_keys}"
        )
    if upgraded.semantic_residual_alpha is None:
        raise RuntimeError("Semantic residual alpha was not initialized")
    with torch.no_grad():
        upgraded.semantic_residual_alpha.zero_()
    upgraded.train(model.training)
    return upgraded


def save_model(
    model: VGCBehaviorCloner,
    path: Path,
    *,
    extra: dict | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_extra = dict(extra or {})
    feature_contract = checkpoint_extra.setdefault(
        "feature_contract",
        build_feature_contract(
            action_size=model.config.action_size,
            n_tokens=model.config.n_tokens,
            n_fields=model.config.n_fields,
        ),
    )
    computed_contract_hash = contract_fingerprint(feature_contract)
    recorded_contract_hash = checkpoint_extra.get("feature_contract_sha256")
    if recorded_contract_hash is not None and recorded_contract_hash != computed_contract_hash:
        raise ValueError(
            "Checkpoint feature-contract hash does not match its contract: "
            f"{recorded_contract_hash} != {computed_contract_hash}"
        )
    checkpoint_extra.setdefault("feature_contract_sha256", computed_contract_hash)
    payload = {
        "config": asdict(model.config),
        "state_dict": model.state_dict(),
        "extra": checkpoint_extra,
    }
    torch.save(payload, path)


def load_model(
    path: Path,
    device: str = "cpu",
    *,
    expected_contract: dict | None = None,
    expected_semantic_contract: dict | None = None,
) -> VGCBehaviorCloner:
    payload = torch.load(path, map_location=device, weights_only=False)
    extra = payload.get("extra") or {}
    actual_contract = extra.get("feature_contract")
    recorded_contract_hash = extra.get("feature_contract_sha256")
    if actual_contract and recorded_contract_hash:
        computed_contract_hash = contract_fingerprint(actual_contract)
        if recorded_contract_hash != computed_contract_hash:
            raise ValueError(
                "Checkpoint feature-contract hash mismatch: "
                f"{recorded_contract_hash} != {computed_contract_hash}"
            )
    if expected_contract:
        if not actual_contract:
            raise ValueError(
                "Checkpoint has no feature contract; refusing to load it when "
                "an expected representation contract was supplied"
            )
        mismatches = contract_mismatches(expected_contract, actual_contract)
        if mismatches:
            details = ", ".join(
                f"{key}: expected={pair[0]!r}, actual={pair[1]!r}"
                for key, pair in mismatches.items()
            )
            raise ValueError(f"Checkpoint feature contract mismatch: {details}")
    actual_semantic_contract = extra.get("semantic_contract")
    if expected_semantic_contract is not None:
        if actual_semantic_contract is None:
            raise ValueError(
                "Checkpoint has no semantic contract; refusing to load it when "
                "an expected semantic representation was supplied"
            )
        mismatches = {
            key: (expected_semantic_contract.get(key), actual_semantic_contract.get(key))
            for key in expected_semantic_contract
            if expected_semantic_contract.get(key) != actual_semantic_contract.get(key)
        }
        if mismatches:
            details = ", ".join(
                f"{key}: expected={pair[0]!r}, actual={pair[1]!r}"
                for key, pair in mismatches.items()
            )
            raise ValueError(f"Checkpoint semantic contract mismatch: {details}")
    config = VGCBehaviorClonerConfig(**payload["config"])
    if config.semantic_actions:
        if actual_semantic_contract is None:
            raise ValueError(
                "Semantic checkpoint is missing semantic_contract metadata"
            )
        semantic_vocab = actual_semantic_contract.get("typed_vocab")
        expected_vocab_hash = actual_semantic_contract.get("typed_vocab_sha256")
        if expected_vocab_hash and semantic_vocab:
            vocab_path = Path(semantic_vocab).resolve()
            if not vocab_path.is_file():
                raise FileNotFoundError(
                    f"Semantic checkpoint vocabulary artifact is missing: {vocab_path}"
                )
            from src.core.data.typed_vocab import vocab_fingerprint

            actual_vocab_hash = vocab_fingerprint(vocab_path)
            if actual_vocab_hash != expected_vocab_hash:
                raise ValueError(
                    "Semantic checkpoint typed vocabulary hash mismatch: "
                    f"{expected_vocab_hash} != {actual_vocab_hash}"
                )
    model = VGCBehaviorCloner(config).to(device)
    incompatible = model.load_state_dict(payload["state_dict"], strict=False)
    allowed_missing = {
        "within_frame_position_embedding.weight",
        "frame_age_embedding.weight",
    }
    unexpected_missing = [
        key for key in incompatible.missing_keys if key not in allowed_missing
    ]
    if unexpected_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            "Unexpected checkpoint/model mismatch: "
            f"missing={unexpected_missing}, unexpected={incompatible.unexpected_keys}"
        )
    # Keep provenance available to wrappers (live capture, PPO adapters, and
    # audits) without making every caller load the checkpoint a second time.
    model.feature_contract = actual_contract  # type: ignore[attr-defined]
    model.feature_contract_sha256 = (  # type: ignore[attr-defined]
        contract_fingerprint(actual_contract) if actual_contract else None
    )
    model.semantic_contract = actual_semantic_contract  # type: ignore[attr-defined]
    if actual_semantic_contract:
        semantic_vocab = actual_semantic_contract.get("typed_vocab")
        model.semantic_vocab_path = (  # type: ignore[attr-defined]
            Path(semantic_vocab).resolve() if semantic_vocab else None
        )
    model.eval()
    return model


def assert_runtime_feature_contract(
    model: VGCBehaviorCloner,
    *,
    context: str = "live checkpoint",
) -> bool:
    """Assert that current tokenizer settings match a loaded checkpoint.

    Older checkpoints intentionally have no contract and remain loadable for
    backwards-compatible smoke runs. New checkpoints carry a representation
    contract; live callers should fail before inference when the active typed
    vocabulary or mechanics flags would encode a different observation.
    """
    actual = getattr(model, "feature_contract", None)
    if not actual:
        return False
    expected = build_feature_contract(
        action_size=model.config.action_size,
        n_tokens=model.config.n_tokens,
        n_fields=model.config.n_fields,
    )
    mismatches = contract_mismatches(expected, actual)
    if mismatches:
        details = ", ".join(
            f"{key}: runtime={pair[0]!r}, checkpoint={pair[1]!r}"
            for key, pair in mismatches.items()
        )
        raise ValueError(f"{context} feature contract mismatch ({details})")
    return True


def save_config_json(config: VGCBehaviorClonerConfig, path: Path) -> None:
    path.write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
