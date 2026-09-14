"""Candidate-centric policy head built on the shared mechanics action encoder.

The production BC checkpoint still defaults to the legacy 107-logit heads.
This module provides the opt-in semantic head used by experiments and live
checkpoints: the policy scores a
state against a matrix of legal semantic candidates instead of assigning an
independent parameter to every flat action index.  The same
``SemanticActionEncoder`` is used by ``train_transition_value.py`` for Q(s,a),
so policy and value experiments cannot silently drift to different action
representations.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from src.doubles.data.semantic_action import SemanticActionEncoder


class SemanticCandidatePolicy(nn.Module):
    """Score candidate actions conditioned on a pooled state representation."""

    def __init__(
        self,
        state_dim: int,
        *,
        action_dim: int = 64,
        hidden_dim: int = 128,
        action_size: int = 107,
        condition_dim: int = 64,
        encoder: SemanticActionEncoder | None = None,
    ) -> None:
        super().__init__()
        self.action_encoder = encoder or SemanticActionEncoder(
            output_dim=action_dim,
            hidden_dim=hidden_dim,
        )
        if self.action_encoder.output_dim != action_dim:
            raise ValueError(
                "Shared semantic encoder width does not match policy head: "
                f"{self.action_encoder.output_dim} != {action_dim}"
            )
        self.state_projection = nn.Sequential(
            nn.Linear(state_dim, action_dim),
            nn.LayerNorm(action_dim),
        )
        self.condition_embedding = nn.Embedding(action_size, condition_dim)
        self.condition_projection = nn.Linear(condition_dim, action_dim)
        # A candidate matrix may contain only the currently legal actions and
        # need not preserve the legacy 0..106 positions.  Keep only a shared
        # scalar bias; a per-position bias would quietly reintroduce a flat
        # action-index prior and defeat the candidate-centric representation.
        self.bias = nn.Parameter(torch.zeros(1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(math.sqrt(action_dim))))

    def forward(
        self,
        pooled_state: torch.Tensor,
        candidate_features: torch.Tensor,
        *,
        condition_action: torch.Tensor | None = None,
        species_ids: torch.Tensor | None = None,
        move_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one logit per candidate.

        ``candidate_features`` is ``[batch, candidates, feature_dim]``.  A
        one-dimensional candidate matrix is accepted for convenience when a
        single state is being inspected.  The optional condition is the
        selected slot-A flat action for an autoregressive slot-B head.
        ``species_ids`` and ``move_ids`` are optional categorical IDs aligned
        with the candidate dimensions; the shared encoder embeds them without
        imposing ordinal relationships.
        """
        pooled_state, candidates = self._prepare_inputs(
            pooled_state,
            candidate_features,
            species_ids=species_ids,
            move_ids=move_ids,
        )
        query = self.state_projection(pooled_state).unsqueeze(1)
        if condition_action is not None:
            condition = condition_action.to(
                device=pooled_state.device, dtype=torch.long
            )
            if condition.ndim != 1 or condition.shape[0] != pooled_state.shape[0]:
                raise ValueError("condition_action must have one value per state")
            query = query + self.condition_projection(
                self.condition_embedding(condition)
            ).unsqueeze(1)
        logits = self._dot_logits(candidates, query)
        return logits

    def _prepare_inputs(
        self,
        pooled_state: torch.Tensor,
        candidate_features: torch.Tensor,
        *,
        species_ids: torch.Tensor | None = None,
        move_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalize a state/candidate batch and encode candidates once."""
        if candidate_features.ndim == 2:
            candidate_features = candidate_features.unsqueeze(0)
            if species_ids is not None and species_ids.ndim == 1:
                species_ids = species_ids.unsqueeze(0)
            if move_ids is not None and move_ids.ndim == 1:
                move_ids = move_ids.unsqueeze(0)
        if pooled_state.ndim == 1:
            pooled_state = pooled_state.unsqueeze(0)
        if candidate_features.ndim != 3:
            raise ValueError(
                "candidate_features must be [batch, candidates, feature_dim], "
                f"got {tuple(candidate_features.shape)}"
            )
        if pooled_state.ndim != 2 or candidate_features.shape[0] != pooled_state.shape[0]:
            raise ValueError("State and candidate batch dimensions must match")
        candidates = self.action_encoder(
            candidate_features, species_ids=species_ids, move_ids=move_ids
        )
        return pooled_state, candidates

    def _dot_logits(
        self,
        candidates: torch.Tensor,
        query: torch.Tensor,
    ) -> torch.Tensor:
        logits = (candidates * query).sum(dim=-1) / self.logit_scale.exp().clamp_min(1e-3)
        logits = logits + self.bias
        return logits

    def all_conditioned_logits(
        self,
        pooled_state: torch.Tensor,
        candidate_features: torch.Tensor,
        *,
        species_ids: torch.Tensor | None = None,
        move_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return slot-B logits for every possible slot-A condition.

        Candidate mechanics are encoded once.  The condition-dependent query
        vectors are then formed as a small ``[batch, action, width]`` tensor
        and scored with a batched dot product, avoiding a repeated candidate
        matrix for every slot-A action.
        """
        pooled_state, candidates = self._prepare_inputs(
            pooled_state,
            candidate_features,
            species_ids=species_ids,
            move_ids=move_ids,
        )
        base_query = self.state_projection(pooled_state)
        conditions = torch.arange(
            self.condition_embedding.num_embeddings,
            device=pooled_state.device,
            dtype=torch.long,
        )
        condition_query = self.condition_projection(
            self.condition_embedding(conditions)
        )
        query = base_query[:, None, :] + condition_query[None, :, :]
        logits = torch.einsum("bad,bcd->bac", query, candidates)
        logits = logits / self.logit_scale.exp().clamp_min(1e-3)
        return logits + self.bias


class SemanticAutoregressivePolicy(nn.Module):
    """Two-slot policy with one shared candidate encoder.

    Slot B is conditioned on the selected slot-A action, matching the
    production decoder's causal structure while replacing the independent
    107-way action embeddings with semantic candidates.  ``slot0`` and
    ``slot1`` deliberately share ``action_encoder`` so policy and Q training
    use one action language.
    """

    def __init__(
        self,
        state_dim: int,
        *,
        action_dim: int = 64,
        hidden_dim: int = 128,
        action_size: int = 107,
        condition_dim: int = 64,
    ) -> None:
        super().__init__()
        encoder = SemanticActionEncoder(output_dim=action_dim, hidden_dim=hidden_dim)
        self.slot0 = SemanticCandidatePolicy(
            state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            action_size=action_size,
            condition_dim=condition_dim,
            encoder=encoder,
        )
        self.slot1 = SemanticCandidatePolicy(
            state_dim,
            action_dim=action_dim,
            hidden_dim=hidden_dim,
            action_size=action_size,
            condition_dim=condition_dim,
            encoder=encoder,
        )
        self.action_encoder = encoder

    def forward(
        self,
        pooled_state: torch.Tensor,
        candidate_features0: torch.Tensor,
        candidate_features1: torch.Tensor,
        *,
        slot0_actions: torch.Tensor | None = None,
        species_ids0: torch.Tensor | None = None,
        move_ids0: torch.Tensor | None = None,
        species_ids1: torch.Tensor | None = None,
        move_ids1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return slot-A logits and slot-B logits for every candidate."""
        logits0 = self.slot0(
            pooled_state,
            candidate_features0,
            species_ids=species_ids0,
            move_ids=move_ids0,
        )
        logits1 = self.slot1(
            pooled_state,
            candidate_features1,
            condition_action=slot0_actions,
            species_ids=species_ids1,
            move_ids=move_ids1,
        ) if slot0_actions is not None else self.slot1(
            pooled_state,
            candidate_features1,
            species_ids=species_ids1,
            move_ids=move_ids1,
        )
        return logits0, logits1


def advantage_weighted_nll(
    logits: torch.Tensor,
    targets: torch.Tensor,
    advantages: torch.Tensor,
    *,
    legal_mask: torch.Tensor | None = None,
    temperature: float = 1.0,
    max_weight: float = 20.0,
) -> torch.Tensor:
    """AWAC/IQL policy loss for recorded actions.

    The weighting is applied per state using ``exp(advantage / temperature)``
    with a finite cap.  A legal mask is optional and, when supplied, makes the
    denominator of the action likelihood contain only legal candidates.
    """
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if max_weight <= 0.0:
        raise ValueError("max_weight must be positive")
    if logits.ndim != 2 or targets.ndim != 1 or advantages.ndim != 1:
        raise ValueError("logits must be [batch, candidates]; targets/advantages [batch]")
    if logits.shape[0] != targets.shape[0] or targets.shape != advantages.shape:
        raise ValueError("Batch dimensions do not match")
    if legal_mask is not None:
        if legal_mask.shape != logits.shape:
            raise ValueError("legal_mask must match logits shape")
        logits = logits.masked_fill(~legal_mask.bool(), -1e9)
    weights = torch.exp((advantages.detach() / float(temperature)).clamp(max=20.0))
    weights = weights.clamp(max=float(max_weight))
    nll = torch.nn.functional.cross_entropy(logits, targets.long(), reduction="none")
    return (weights * nll).sum() / weights.sum().clamp_min(1e-6)
