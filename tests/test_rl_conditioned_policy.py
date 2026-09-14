import asyncio
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import gymnasium as gym
from gymnasium.spaces import Box, MultiDiscrete
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from poke_env.player.battle_order import DefaultBattleOrder, ForfeitBattleOrder

from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.core.model.transformer_bot import (
    VGCBehaviorCloner,
    VGCBehaviorClonerConfig,
    load_model,
    save_model,
)
from src.cv_bridge.bc_policy import BCPolicy, PPOPolicy
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.doubles.rl.custom_policy import (
    VGCFeaturesExtractor,
    VGCBehaviorMaskablePolicy,
    VGCSequentialMaskableDistribution,
)
from src.doubles.players.rl_replay_player import RLReplayPlayer


def test_sequential_distribution_uses_slot_a_conditioned_logits() -> None:
    logits0 = torch.full((1, ACTION_SIZE), -20.0)
    logits0[0, 5] = 20.0
    base1 = torch.full((1, ACTION_SIZE), -20.0)
    base1[0, 9] = 20.0
    conditional = torch.full((1, ACTION_SIZE, ACTION_SIZE), -20.0)
    conditional[:, :, 9] = 10.0
    conditional[0, 5, 17] = 30.0

    dist = VGCSequentialMaskableDistribution().proba_distribution(
        torch.cat([logits0, base1], dim=1),
        conditioned_slot1_logits=conditional,
    )
    assert dist.mode().tolist() == [[5, 17]]


def test_vectorized_conditioned_distribution_matches_joint_reference() -> None:
    torch.manual_seed(11)
    batch = 3
    logits0 = torch.randn(batch, ACTION_SIZE)
    base1 = torch.randn(batch, ACTION_SIZE)
    conditional = torch.randn(batch, ACTION_SIZE, ACTION_SIZE)
    masks = np.ones((batch, ACTION_SIZE * 2), dtype=bool)
    dist = VGCSequentialMaskableDistribution().proba_distribution(
        torch.cat([logits0, base1], dim=1),
        conditioned_slot1_logits=conditional,
    )
    dist.apply_masking(masks)

    dist0 = dist._dist0()
    expected_h1 = torch.zeros(batch)
    for row in range(batch):
        for a0 in range(ACTION_SIZE):
            expected_h1[row] += (
                dist0.probs[row, a0]
                * dist._dist1_row(row, a0).entropy().squeeze()
            )
    expected_entropy = dist0.entropy() + expected_h1
    assert torch.allclose(dist.entropy(), expected_entropy, atol=1e-5)

    expected_pairs = []
    for row in range(batch):
        best_pair = None
        best_probability = -1.0
        for raw_a0 in range(ACTION_SIZE):
            dist1 = dist._dist1_row(row, raw_a0)
            raw_a1 = int(torch.argmax(dist1.probs).item())
            probability = float(
                dist0.probs[row, raw_a0] * dist1.probs[0, raw_a1]
            )
            if probability > best_probability:
                best_probability = probability
                best_pair = (raw_a0, raw_a1)
        assert best_pair is not None
        expected_pairs.append(best_pair)
    expected = torch.as_tensor(expected_pairs, dtype=torch.long)
    actions = dist.mode()
    assert torch.equal(actions, expected)

    expected_log_prob = dist0.log_prob(actions[:, 0])
    for row in range(batch):
        expected_log_prob[row] += dist._dist1_row(
            row, int(actions[row, 0])
        ).log_prob(actions[row, 1]).squeeze()
    assert torch.allclose(dist.log_prob(actions), expected_log_prob, atol=1e-5)


def test_deterministic_mode_can_reject_greedy_slot_a() -> None:
    logits0 = torch.full((1, ACTION_SIZE), -20.0)
    logits0[0, 1], logits0[0, 2] = 0.2, 0.0
    base1 = torch.zeros((1, ACTION_SIZE))
    conditional = torch.full((1, ACTION_SIZE, ACTION_SIZE), -20.0)
    conditional[0, 1, 7], conditional[0, 1, 8] = 0.0, 0.0
    conditional[0, 2, 7], conditional[0, 2, 8] = 5.0, 0.0
    masks = np.zeros((1, ACTION_SIZE * 2), dtype=bool)
    masks[0, [1, 2]] = True
    masks[0, ACTION_SIZE + np.asarray([7, 8])] = True

    dist = VGCSequentialMaskableDistribution().proba_distribution(
        torch.cat([logits0, base1], dim=1),
        conditioned_slot1_logits=conditional,
    )
    dist.apply_masking(masks)

    assert dist.mode().tolist() == [[2, 7]]


def test_features_extractor_preserves_conditioned_checkpoint_config(
    tmp_path: Path,
) -> None:
    config = VGCBehaviorClonerConfig(
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        slot1_conditioned=True,
        condition_action_dim=8,
    )
    checkpoint = tmp_path / "tiny_v2b.pt"
    save_model(VGCBehaviorCloner(config), checkpoint)
    observation_space = Box(
        low=-np.inf,
        high=np.inf,
        shape=(STACKED_N_TOKENS, N_FIELDS),
        dtype=np.float32,
    )

    extractor = VGCFeaturesExtractor(
        observation_space,
        bc_model_path=checkpoint,
    )
    assert extractor.features_dim == 32
    assert extractor.cloner.config.slot1_conditioned
    assert extractor.cloner.slot1_conditioner is not None

    policy = VGCBehaviorMaskablePolicy(
        observation_space,
        MultiDiscrete([ACTION_SIZE, ACTION_SIZE]),
        lr_schedule=lambda _: 5e-6,
        bc_model_path=checkpoint,
    )
    observations = torch.zeros(
        (2, STACKED_N_TOKENS, N_FIELDS), dtype=torch.float32
    )
    features = policy.extract_features(observations)
    latent_pi, _ = policy.mlp_extractor(features)
    distribution = policy._get_action_dist_from_latent(latent_pi)
    distribution.apply_masking(np.ones((2, ACTION_SIZE * 2), dtype=bool))
    actions = distribution.mode()
    assert actions.shape == (2, 2)
    assert torch.isfinite(distribution.log_prob(actions)).all()


def test_features_extractor_uses_the_cloner_encoder_path(tmp_path: Path) -> None:
    config = VGCBehaviorClonerConfig(
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        slot1_conditioned=True,
        condition_action_dim=8,
    )
    checkpoint = tmp_path / "tiny_v3a.pt"
    save_model(VGCBehaviorCloner(config), checkpoint)
    observation_space = Box(
        low=-np.inf,
        high=np.inf,
        shape=(STACKED_N_TOKENS, N_FIELDS),
        dtype=np.float32,
    )
    extractor = VGCFeaturesExtractor(observation_space, bc_model_path=checkpoint)
    observations = torch.randint(
        0, config.vocab_size, (2, STACKED_N_TOKENS, N_FIELDS), dtype=torch.float32
    )
    with torch.no_grad():
        actual = extractor(observations)
        expected = extractor.cloner.encode_state(observations.long())
    assert torch.equal(actual, expected)


def test_ppo_seed_deterministic_action_matches_bc_joint_decoder(tmp_path: Path) -> None:
    config = VGCBehaviorClonerConfig(
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        slot1_conditioned=True,
        condition_action_dim=8,
    )
    checkpoint = tmp_path / "tiny_v2b.pt"
    save_model(VGCBehaviorCloner(config), checkpoint)
    observation_space = Box(
        low=-np.inf,
        high=np.inf,
        shape=(STACKED_N_TOKENS, N_FIELDS),
        dtype=np.float32,
    )
    policy = VGCBehaviorMaskablePolicy(
        observation_space,
        MultiDiscrete([ACTION_SIZE, ACTION_SIZE]),
        lr_schedule=lambda _: 5e-6,
        bc_model_path=checkpoint,
    )

    bc = object.__new__(BCPolicy)
    bc.model = load_model(checkpoint)
    bc.device = "cpu"
    bc.is_singles = False
    obs = np.zeros((STACKED_N_TOKENS, N_FIELDS), dtype=np.float32)
    mask0 = np.zeros(ACTION_SIZE, dtype=bool)
    mask1 = np.zeros(ACTION_SIZE, dtype=bool)
    mask0[[1, 2, 7, 8]] = True
    mask1[[1, 2, 7, 8]] = True

    expected = bc._select(obs, {"slot_a": mask0, "slot_b": mask1})
    actual, _ = policy.predict(
        obs,
        deterministic=True,
        action_masks=np.concatenate([mask0, mask1]),
    )

    assert tuple(np.asarray(actual, dtype=np.int64).reshape(2)) == expected


def test_policy_keeps_bc_dropout_disabled_during_ppo_updates(
    tmp_path: Path,
) -> None:
    config = VGCBehaviorClonerConfig(
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.5,
        slot1_conditioned=True,
        condition_action_dim=8,
    )
    checkpoint = tmp_path / "tiny_v2b.pt"
    save_model(VGCBehaviorCloner(config), checkpoint)
    observation_space = Box(
        low=-np.inf,
        high=np.inf,
        shape=(STACKED_N_TOKENS, N_FIELDS),
        dtype=np.float32,
    )
    policy = VGCBehaviorMaskablePolicy(
        observation_space,
        MultiDiscrete([ACTION_SIZE, ACTION_SIZE]),
        lr_schedule=lambda _: 5e-6,
        bc_model_path=checkpoint,
    )
    observations = torch.zeros(
        (2, STACKED_N_TOKENS, N_FIELDS), dtype=torch.float32
    )
    actions = torch.full((2, 2), 9, dtype=torch.long)
    masks = np.ones((2, ACTION_SIZE * 2), dtype=bool)

    policy.set_training_mode(True)
    assert policy.training
    assert not policy.features_extractor.cloner.training

    first_log_prob = policy.evaluate_actions(
        observations, actions, action_masks=masks
    )[1]
    second_log_prob = policy.evaluate_actions(
        observations, actions, action_masks=masks
    )[1]
    assert torch.equal(first_log_prob, second_log_prob)


def test_rl_replay_skips_trace_logits_when_tracing_is_disabled(monkeypatch) -> None:
    class _Model:
        def predict(self, obs, *, deterministic, action_masks):
            del obs, deterministic, action_masks
            return np.array([9, 9]), None

    player = object.__new__(RLReplayPlayer)
    player.trace_inference = False
    player.capture_rl_decisions = False
    player._deterministic = True
    player._rl_model = _Model()
    player._stacked_input = lambda battle: (
        torch.zeros((1, STACKED_N_TOKENS, N_FIELDS)),
        [],
        None,
        "turn",
        np.zeros((STACKED_N_TOKENS, N_FIELDS)),
    )
    player._canonical_mask = lambda battle, pos, **kwargs: torch.ones(
        ACTION_SIZE, dtype=torch.bool
    )
    player._rl_slot_logits = lambda obs: (_ for _ in ()).throw(
        AssertionError("trace logits should not run")
    )
    monkeypatch.setattr(
        "src.doubles.players.rl_replay_player.canonical_indices_to_battle_order",
        lambda *args: DefaultBattleOrder(),
    )

    order = asyncio.run(
        player.choose_move(SimpleNamespace(wait=False, force_switch=[False, False]))
    )

    assert isinstance(order, DefaultBattleOrder)


def test_rl_replay_forfeits_repeated_same_turn_requests() -> None:
    player = object.__new__(RLReplayPlayer)
    player.max_same_turn_decisions = 2
    player._same_turn_decisions = {}
    player._same_turn_limit_hits = set()
    player._turn_limit_reached = lambda battle: False
    player.trace_inference = False
    player._stacked_input = lambda battle: (_ for _ in ()).throw(
        AssertionError("third same-turn request must forfeit before inference")
    )
    battle = SimpleNamespace(
        battle_tag="same-turn-loop",
        turn=7,
        wait=False,
        force_switch=[False, False],
    )
    player._same_turn_decisions[battle.battle_tag] = (battle.turn, 2)

    order = asyncio.run(player.choose_move(battle))

    assert isinstance(order, ForfeitBattleOrder)
    assert player.pop_same_turn_limit_hit(battle.battle_tag)


class _OneStepDoublesEnv(gym.Env):
    def __init__(self) -> None:
        self.observation_space = Box(
            low=0,
            high=1,
            shape=(STACKED_N_TOKENS, N_FIELDS),
            dtype=np.float32,
        )
        self.action_space = MultiDiscrete([ACTION_SIZE, ACTION_SIZE])

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        del action
        return (
            np.zeros(self.observation_space.shape, dtype=np.float32),
            1.0,
            True,
            False,
            {},
        )


def test_conditioned_ppo_snapshot_round_trip(tmp_path: Path) -> None:
    config = VGCBehaviorClonerConfig(
        d_model=32,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        slot1_conditioned=True,
        condition_action_dim=8,
    )
    bc_checkpoint = tmp_path / "tiny_v2b.pt"
    save_model(VGCBehaviorCloner(config), bc_checkpoint)
    model = MaskablePPO(
        VGCBehaviorMaskablePolicy,
        ActionMasker(
            _OneStepDoublesEnv(),
            lambda _env: np.ones(ACTION_SIZE * 2, dtype=bool),
        ),
        n_steps=2,
        batch_size=2,
        policy_kwargs={"bc_model_path": str(bc_checkpoint)},
        device="cpu",
    )
    model.learn(total_timesteps=2)
    snapshot = tmp_path / "snapshot"
    model.save(snapshot)
    restored = MaskablePPO.load(snapshot.with_suffix(".zip"), device="cpu")
    assert restored.policy.features_extractor.cloner.config.slot1_conditioned

    live = PPOPolicy(snapshot.with_suffix(".zip"), device="cpu")
    obs = np.zeros((STACKED_N_TOKENS, N_FIELDS), dtype=np.float32)
    mask0 = np.ones(ACTION_SIZE, dtype=bool)
    mask1 = np.ones(ACTION_SIZE, dtype=bool)
    expected, _ = restored.predict(
        obs,
        deterministic=True,
        action_masks=np.concatenate([mask0, mask1]),
    )
    assert live(obs, {"slot_a": mask0, "slot_b": mask1}) == tuple(
        np.asarray(expected, dtype=np.int64).reshape(2)
    )
    ranked = live.rank_joint_actions(
        obs, {"slot_a": mask0, "slot_b": mask1}, top_k=6
    )
    assert ranked[0].actions == tuple(np.asarray(expected, dtype=np.int64).reshape(2))
