"""BCPolicy action-shape, masking, and safe-fallback behavior (fast, no checkpoints)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.cv_bridge.bc_policy import BCPolicy, PPOPolicy, PolicyDecisionError
from src.core.model.transformer_bot import (
    SINGLES_ACTION_SIZE,
    VGCBehaviorCloner,
    VGCBehaviorClonerConfig,
)
from src.doubles.data.action_space_spec import ACTION_SIZE


def _policy(action_space: str) -> BCPolicy:
    cfg = VGCBehaviorClonerConfig(
        action_space=action_space,
        d_model=32,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
    )
    pol = object.__new__(BCPolicy)
    pol.model = VGCBehaviorCloner(cfg).eval()
    pol.device = "cpu"
    pol.is_singles = action_space == "singles"
    return pol


def _semantic_policy() -> BCPolicy:
    cfg = VGCBehaviorClonerConfig(
        action_space="doubles",
        d_model=32,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        semantic_actions=True,
        semantic_action_dim=8,
        semantic_hidden_dim=16,
        semantic_species_vocab_size=32,
        semantic_move_vocab_size=32,
    )
    pol = object.__new__(BCPolicy)
    pol.model = VGCBehaviorCloner(cfg).eval()
    pol.device = "cpu"
    pol.is_singles = False
    return pol


def _semantic_residual_policy() -> BCPolicy:
    cfg = VGCBehaviorClonerConfig(
        action_space="doubles",
        d_model=32,
        nhead=2,
        num_layers=1,
        dim_feedforward=32,
        slot1_conditioned=True,
        semantic_actions=True,
        semantic_residual=True,
        semantic_action_dim=8,
        semantic_hidden_dim=16,
        semantic_species_vocab_size=32,
        semantic_move_vocab_size=32,
    )
    pol = object.__new__(BCPolicy)
    pol.model = VGCBehaviorCloner(cfg).eval()
    pol.device = "cpu"
    pol.is_singles = False
    return pol


def _obs() -> np.ndarray:
    return np.zeros((39, 25), dtype=np.int64)


def _masks(*, singles: bool = False) -> dict[str, np.ndarray]:
    size = SINGLES_ACTION_SIZE if singles else ACTION_SIZE
    masks = {"slot_a": np.ones(size, dtype=bool)}
    if not singles:
        masks["slot_b"] = np.ones(size, dtype=bool)
    return masks


def test_singles_returns_single_int():
    act = _policy("singles")(_obs(), _masks(singles=True))
    assert isinstance(act, int)
    assert 0 <= act < SINGLES_ACTION_SIZE


def test_doubles_returns_tuple_of_two():
    act = _policy("doubles")(_obs(), _masks())
    assert isinstance(act, tuple) and len(act) == 2
    assert all(0 <= a < ACTION_SIZE for a in act)


def test_semantic_doubles_returns_tuple_of_two():
    act = _semantic_policy()(_obs(), _masks())
    assert isinstance(act, tuple) and len(act) == 2
    assert all(0 <= a < ACTION_SIZE for a in act)


def test_semantic_residual_doubles_returns_tuple_of_two():
    act = _semantic_residual_policy()(_obs(), _masks())
    assert isinstance(act, tuple) and len(act) == 2
    assert all(0 <= a < ACTION_SIZE for a in act)


def test_semantic_policy_receives_ordered_six_slot_roster(monkeypatch):
    import src.doubles.data.semantic_action as semantic_action

    seen = []
    original = semantic_action.semantic_candidate_feature_tensors

    def wrapped(*args, **kwargs):
        seen.append(tuple(kwargs.get("roster_species") or ()))
        return original(*args, **kwargs)

    monkeypatch.setattr(
        semantic_action,
        "semantic_candidate_feature_tensors",
        wrapped,
    )
    roster = ["a", "b", "c", "d", "e", "f"]
    action = _semantic_policy()(_obs(), _masks(), roster_species=roster)
    assert isinstance(action, tuple) and len(action) == 2
    assert seen == [tuple(roster), tuple(roster)]


def test_singles_respects_mask():
    mask = np.zeros(SINGLES_ACTION_SIZE, dtype=bool)
    mask[7] = True
    act = _policy("singles")(_obs(), {"slot_a": mask})
    assert act == 7


def test_doubles_respects_slot_masks():
    mask_a = np.zeros(ACTION_SIZE, dtype=bool)
    mask_a[5] = True
    mask_b = np.zeros(ACTION_SIZE, dtype=bool)
    mask_b[0] = True  # pass is the only legal slot-B action
    ca0, ca1 = _policy("doubles")(_obs(), {"slot_a": mask_a, "slot_b": mask_b})
    assert ca0 == 5
    assert ca1 == 0


def test_doubles_scores_legal_action_pairs_jointly():
    class FixedModel(torch.nn.Module):
        action_space = "doubles"

        class Config:
            slot1_conditioned = False

        config = Config()

        def forward(self, x):
            logits0 = torch.full((x.shape[0], ACTION_SIZE), -20.0)
            logits1 = torch.full((x.shape[0], ACTION_SIZE), -20.0)
            logits0[:, 1], logits0[:, 2] = 10.0, 9.5
            logits1[:, 1], logits1[:, 2] = 10.0, 0.0
            return logits0, logits1

    policy = object.__new__(BCPolicy)
    policy.model = FixedModel()
    policy.device = "cpu"
    policy.is_singles = False
    mask_a = np.zeros(ACTION_SIZE, dtype=bool)
    mask_b = np.zeros(ACTION_SIZE, dtype=bool)
    mask_a[[1, 2]] = True
    mask_b[[1, 2]] = True

    # Greedy slot-A decoding would produce (1, 2). Joint scoring prefers the
    # much stronger legal pair (2, 1).
    assert policy(_obs(), {"slot_a": mask_a, "slot_b": mask_b}) == (2, 1)


def test_conditioned_doubles_uses_autoregressive_joint_scores():
    class Config:
        slot1_conditioned = True

    class ConditionedModel:
        config = Config()

        @staticmethod
        def encode_state(x):
            return torch.zeros((x.shape[0], 4))

        @staticmethod
        def slot0_logits_from_pooled(pooled):
            logits = torch.full((pooled.shape[0], ACTION_SIZE), -20.0)
            logits[:, 7], logits[:, 8] = 0.2, 0.0
            return logits

        @staticmethod
        def all_conditioned_slot1_logits(pooled):
            logits = torch.full(
                (pooled.shape[0], ACTION_SIZE, ACTION_SIZE),
                -20.0,
            )
            logits[:, 7, 7], logits[:, 7, 8] = 0.0, 0.0
            logits[:, 8, 7], logits[:, 8, 8] = 5.0, 0.0
            return logits

    policy = object.__new__(BCPolicy)
    policy.model = ConditionedModel()
    policy.device = "cpu"
    policy.is_singles = False
    mask_a = np.zeros(ACTION_SIZE, dtype=bool)
    mask_b = np.zeros(ACTION_SIZE, dtype=bool)
    mask_a[[7, 8]] = True
    mask_b[[7, 8]] = True

    assert policy(_obs(), {"slot_a": mask_a, "slot_b": mask_b}) == (8, 7)


def test_empty_mask_is_a_fail_closed_fault():
    empty = np.zeros(ACTION_SIZE, dtype=bool)
    with pytest.raises(PolicyDecisionError, match="no legal actions") as exc_info:
        _policy("doubles")(_obs(), {"slot_a": empty, "slot_b": empty})
    assert exc_info.value.code == "empty_mask"


def test_bad_obs_triggers_legal_fallback_doubles():
    mask_a = np.zeros(ACTION_SIZE, dtype=bool)
    mask_b = np.zeros(ACTION_SIZE, dtype=bool)
    mask_a[7] = True
    mask_b[8] = True
    bad = np.zeros((5,), dtype=np.int64)
    policy = _policy("doubles")
    assert policy(bad, {"slot_a": mask_a, "slot_b": mask_b}) == (7, 8)
    assert policy.last_fault["code"] == "model_inference_error"


def test_bad_obs_triggers_legal_fallback_singles():
    mask = np.zeros(SINGLES_ACTION_SIZE, dtype=bool)
    mask[12] = True
    bad = np.zeros((5,), dtype=np.int64)
    policy = _policy("singles")
    assert policy(bad, {"slot_a": mask}) == 12
    assert policy.last_fault["code"] == "model_inference_error"


def test_missing_masks_never_enable_unmasked_inference():
    with pytest.raises(PolicyDecisionError) as doubles:
        _policy("doubles")(_obs(), None)
    with pytest.raises(PolicyDecisionError) as singles:
        _policy("singles")(_obs(), None)
    assert doubles.value.code == "missing_masks"
    assert singles.value.code == "missing_masks"


def test_ppo_model_failure_uses_jointly_legal_fallback():
    class BrokenModel:
        @staticmethod
        def predict(*args, **kwargs):
            raise RuntimeError("broken PPO")

    policy = object.__new__(PPOPolicy)
    policy.model = BrokenModel()
    policy.is_singles = False
    mask_a = np.zeros(ACTION_SIZE, dtype=bool)
    mask_b = np.zeros(ACTION_SIZE, dtype=bool)
    mask_a[9] = True
    mask_b[10] = True
    assert policy(_obs(), {"slot_a": mask_a, "slot_b": mask_b}) == (9, 10)
    assert policy.last_fault["code"] == "model_inference_error"
