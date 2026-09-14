"""Tests for semantic action vocabulary and inference bridge."""

from __future__ import annotations

import random

from src.doubles.data.meta_move_imputation import impute_moves_to_four
from src.doubles.data.semantic_action import (
    ActionVocabulary,
    SEMANTIC_FEATURE_DIM,
    SemanticActionEncoder,
    _target_pattern,
    flat_action_to_semantic,
    log_offset_to_semantic_target,
    semantic_candidate_from_flat,
    semantic_candidate_feature_matrix,
    semantic_candidate_from_tokens,
)
from src.core.model.semantic_policy import (
    SemanticAutoregressivePolicy,
    SemanticCandidatePolicy,
    advantage_weighted_nll,
)
from src.doubles.planning.meta_database import MetaDatabase


def test_meta_imputation_fills_to_four():
    meta = MetaDatabase(live_fetch=False)
    moves = impute_moves_to_four("Garchomp", ["earthquake"], meta, random.Random(42))
    assert len(moves) == 4
    assert "earthquake" in moves


def test_semantic_target_mapping():
    assert log_offset_to_semantic_target(0) == 0
    assert log_offset_to_semantic_target(1) == 1
    assert log_offset_to_semantic_target(-1) == 3


def test_target_pattern_normalizes_spread_and_side_targets():
    assert _target_pattern({"target": "allAdjacent"}) == "all"
    assert _target_pattern({"target": "allAdjacentFoes"}) == "all"
    assert _target_pattern({"target": "foeSide"}) == "side"


def test_flat_to_semantic_move():
    vocab = ActionVocabulary.create()
    # move slot 1, default target, no gimmick -> flat 7
    aid, tid, mid = flat_action_to_semantic(
        7,
        vocab=vocab,
        move_name="earthquake",
        target_offset=0,
    )
    assert vocab.token_for_id(aid) == "earthquake"
    assert tid == 0
    assert mid == 0


def test_mechanics_candidate_contains_move_and_species_properties():
    candidate = semantic_candidate_from_flat(
        7,
        move_ids=["hydropump"],
        species_id="garchomp",
        actor_slot=1,
    )
    assert candidate.kind == "move"
    assert candidate.move_id == "hydropump"
    assert candidate.features is not None
    assert candidate.features.shape == (SEMANTIC_FEATURE_DIM,)
    # The feature vector includes nonzero mechanics, identity, and slot data.
    assert float(candidate.features.sum()) > 3.0


def test_switch_candidate_uses_full_roster_position_not_compact_bench():
    import numpy as np

    tokens = np.zeros((39, 25), dtype=np.int64)
    roster = ["a", "b", "c", "d", "e", "f"]
    for position, species in enumerate(roster, start=1):
        candidate = semantic_candidate_from_tokens(
            tokens,
            position,
            actor_slot=0,
            roster_species=roster,
        )
        assert candidate.kind == "switch"
        assert candidate.species_id == species


def test_semantic_encoder_has_categorical_identity_tables():
    encoder = SemanticActionEncoder(
        output_dim=8,
        species_vocab_size=17,
        move_vocab_size=19,
    )
    assert encoder.species_embedding.num_embeddings == 17
    assert encoder.move_embedding.num_embeddings == 19


def test_shared_semantic_action_encoder_accepts_candidate_batch():
    import torch

    candidate = semantic_candidate_from_flat(7, move_ids=["protect"], species_id="pikachu")
    encoder = SemanticActionEncoder(output_dim=16)
    output = encoder(torch.from_numpy(candidate.features)[None, :])
    assert output.shape == (1, 16)


def test_candidate_policy_scores_a_matrix_and_optional_condition():
    import torch

    tokens = torch.zeros((39, 25), dtype=torch.long)
    features = semantic_candidate_feature_matrix(tokens, actor_slot=0)
    policy = SemanticCandidatePolicy(state_dim=8, action_dim=16, action_size=107)
    scores = policy(
        torch.zeros((1, 8)),
        torch.from_numpy(features),
        condition_action=torch.tensor([0]),
    )
    assert scores.shape == (1, 107)


def test_candidate_policy_is_invariant_to_legal_candidate_order():
    import torch

    tokens = torch.zeros((39, 25), dtype=torch.long)
    features = torch.from_numpy(
        semantic_candidate_feature_matrix(tokens, actor_slot=0)
    )
    policy = SemanticCandidatePolicy(state_dim=8, action_dim=16, action_size=107)
    subset = features[[7, 11]]
    reversed_subset = subset.flip(0)
    first = policy(torch.zeros((1, 8)), subset)[0]
    second = policy(torch.zeros((1, 8)), reversed_subset)[0]
    assert torch.allclose(first[0], second[1])
    assert torch.allclose(first[1], second[0])


def test_shared_autoregressive_policy_and_awac_loss():
    import torch

    tokens = torch.zeros((39, 25), dtype=torch.long)
    f0 = torch.from_numpy(semantic_candidate_feature_matrix(tokens, actor_slot=0)).unsqueeze(0)
    f1 = torch.from_numpy(semantic_candidate_feature_matrix(tokens, actor_slot=1)).unsqueeze(0)
    policy = SemanticAutoregressivePolicy(state_dim=8, action_dim=16, action_size=107)
    logits0, logits1 = policy(
        torch.zeros((1, 8)), f0, f1, slot0_actions=torch.tensor([0])
    )
    assert logits0.shape == logits1.shape == (1, 107)
    assert policy.slot0.action_encoder is policy.slot1.action_encoder
    loss = advantage_weighted_nll(
        logits0,
        torch.tensor([0]),
        torch.tensor([0.5]),
        legal_mask=torch.ones_like(logits0, dtype=torch.bool),
    )
    assert torch.isfinite(loss)
