from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.spaces import Box, MultiDiscrete
from sb3_contrib.common.wrappers import ActionMasker

from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.core.model.transformer_bot import VGCBehaviorCloner, VGCBehaviorClonerConfig, save_model
from src.core.training.data_contract import build_feature_contract
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.doubles.rl.custom_policy import VGCBehaviorMaskablePolicy, VGCFeaturesExtractor
from src.doubles.rl.ppo_compat import StabilizedMaskablePPO


class _Env(gym.Env):
    observation_space = Box(
        low=0, high=1, shape=(STACKED_N_TOKENS, N_FIELDS), dtype=np.float32
    )
    action_space = MultiDiscrete([ACTION_SIZE, ACTION_SIZE])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        del action
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, True, False, {}


def test_stabilized_ppo_partitions_actor_and_critic_optimizer(tmp_path: Path) -> None:
    config = VGCBehaviorClonerConfig(
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        slot1_conditioned=True,
        condition_action_dim=8,
    )
    checkpoint = tmp_path / "bc.pt"
    save_model(VGCBehaviorCloner(config), checkpoint)
    env = ActionMasker(_Env(), lambda _: np.ones(ACTION_SIZE * 2, dtype=bool))
    model = StabilizedMaskablePPO(
        VGCBehaviorMaskablePolicy,
        env,
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        learning_rate=1e-4,
        actor_lr_scale=0.5,
        critic_warmup_updates=1,
        anchor_model_path=checkpoint,
        anchor_kl_coef=0.05,
        policy_kwargs={"bc_model_path": str(checkpoint)},
        device="cpu",
    )
    roles = {group.get("role") for group in model.policy.optimizer.param_groups}
    assert roles == {"actor", "critic"}
    assert model.actor_lr_scale == 0.5
    model.learn(total_timesteps=2)
    assert model._rollout_updates_completed == 1
    checkpoint_path = tmp_path / "stabilized"
    model.save(checkpoint_path)
    restored = StabilizedMaskablePPO.load(checkpoint_path.with_suffix(".zip"), device="cpu")
    assert restored.anchor_model_path == str(checkpoint.resolve())
    assert restored._anchor_model is None


def test_stabilized_ppo_supports_critic_schedule_and_anchor_budget(tmp_path: Path) -> None:
    config = VGCBehaviorClonerConfig(
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        slot1_conditioned=True,
        condition_action_dim=8,
    )
    checkpoint = tmp_path / "bc_critic.pt"
    save_model(VGCBehaviorCloner(config), checkpoint)
    env = ActionMasker(_Env(), lambda _: np.ones(ACTION_SIZE * 2, dtype=bool))
    model = StabilizedMaskablePPO(
        VGCBehaviorMaskablePolicy,
        env,
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        learning_rate=1e-4,
        actor_lr_scale=0.25,
        critic_lr_scale=4.0,
        critic_extra_epochs=1,
        critic_warmup_updates=1,
        anchor_model_path=checkpoint,
        anchor_kl_coef=0.05,
        anchor_kl_budget=0.08,
        anchor_kl_adapt_rate=0.5,
        policy_kwargs={"bc_model_path": str(checkpoint)},
        device="cpu",
    )
    roles = {group.get("role") for group in model.policy.optimizer.param_groups}
    assert roles == {"actor", "critic"}
    groups = {group["role"]: group for group in model.policy.optimizer.param_groups}
    assert groups["critic"]["lr"] == pytest.approx(groups["actor"]["lr"] * 16.0)
    model.learn(total_timesteps=2)
    assert model._last_anchor_kl >= 0.0
    assert model._anchor_kl_coef_current >= model.anchor_kl_coef


def test_critic_only_freezes_encoder_and_actor(tmp_path: Path) -> None:
    config = VGCBehaviorClonerConfig(
        d_model=16,
        nhead=4,
        num_layers=1,
        dim_feedforward=32,
        slot1_conditioned=True,
        condition_action_dim=8,
    )
    checkpoint = tmp_path / "bc_critic_only.pt"
    save_model(VGCBehaviorCloner(config), checkpoint)
    env = ActionMasker(_Env(), lambda _: np.ones(ACTION_SIZE * 2, dtype=bool))
    model = StabilizedMaskablePPO(
        VGCBehaviorMaskablePolicy,
        env,
        n_steps=2,
        batch_size=2,
        n_epochs=1,
        learning_rate=1e-4,
        critic_only=True,
        policy_kwargs={"bc_model_path": str(checkpoint)},
        device="cpu",
    )
    model.set_critic_only(True)
    for name, parameter in model.policy.named_parameters():
        if "value_net" not in name:
            assert not parameter.requires_grad, name
    model.learn(total_timesteps=2)
    assert model.critic_only is True
    assert all(
        not parameter.requires_grad
        for name, parameter in model.policy.named_parameters()
        if "value_net" not in name
    )


def test_ppo_seed_rejects_mismatched_runtime_feature_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vocab = tmp_path / "typed_vocab.json"
    vocab.write_text(
        '{"fields":{"species":{"pikachu":1},"move":{},"ability":{},"item":{}}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("POKEMON_TYPED_VOCAB", str(vocab))
    monkeypatch.setenv("POKEMON_MECHANICS_ENCODING", "1")
    checkpoint = tmp_path / "typed_bc.pt"
    save_model(
        VGCBehaviorCloner(
            VGCBehaviorClonerConfig(
                d_model=16,
                nhead=4,
                num_layers=1,
                dim_feedforward=32,
                slot1_conditioned=True,
                condition_action_dim=8,
            )
        ),
        checkpoint,
        extra={
            "feature_contract": build_feature_contract(
                typed_vocab_path=vocab,
                mechanics_encoding=True,
            )
        },
    )
    monkeypatch.delenv("POKEMON_TYPED_VOCAB")
    monkeypatch.delenv("POKEMON_MECHANICS_ENCODING")

    with pytest.raises(ValueError, match="PPO seed checkpoint.*feature contract mismatch"):
        VGCFeaturesExtractor(_Env.observation_space, bc_model_path=checkpoint)
