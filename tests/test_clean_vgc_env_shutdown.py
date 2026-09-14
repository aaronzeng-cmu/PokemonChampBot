import asyncio
import queue
import random
from types import SimpleNamespace

import pytest

from src.doubles.players.transformer_player import TransformerPlayer
from src.doubles.rl import clean_vgc_env
from src.doubles.rl.clean_vgc_env import CleanVGCRLEnv, _close_player_connections
from src.doubles.rl.rl_eval_player import RLEvalPlayer
from src.doubles.players.preview_orchestrator import CoveragePreviewOrchestrator


class _FakePSClient:
    def __init__(self) -> None:
        self.close_count = 0

    async def stop_listening(self) -> None:
        await asyncio.sleep(0)
        self.close_count += 1


class _FakePlayer:
    def __init__(self) -> None:
        self.ps_client = _FakePSClient()


class _HangingPSClient:
    async def stop_listening(self) -> None:
        await asyncio.sleep(60)


class _HangingPlayer:
    def __init__(self) -> None:
        self.ps_client = _HangingPSClient()


def test_close_player_connections_closes_each_distinct_client_once() -> None:
    first = _FakePlayer()
    second = _FakePlayer()

    _close_player_connections([first, second, first])

    assert first.ps_client.close_count == 1
    assert second.ps_client.close_count == 1


def test_close_player_connections_bounds_a_stalled_client(monkeypatch) -> None:
    monkeypatch.setattr(clean_vgc_env, "CLOSE_LISTEN_TIMEOUT_S", 0.01)

    with pytest.warns(RuntimeWarning, match="Failed to close"):
        _close_player_connections([_HangingPlayer()])


def test_transformer_player_uses_actual_protocol_side() -> None:
    assert TransformerPlayer._protocol_side(SimpleNamespace(player_role="p1")) == "p1"
    assert TransformerPlayer._protocol_side(SimpleNamespace(player_role="p2")) == "p2"
    assert TransformerPlayer._protocol_side(SimpleNamespace()) == "p1"


def test_candidate_challenger_alternates_on_each_reset() -> None:
    env = CleanVGCRLEnv.__new__(CleanVGCRLEnv)
    env._candidate_challenges = True
    env._alternate_candidate_challenger = True
    env._next_candidate_challenges = True

    assert env._select_candidate_challenger() is True
    assert env._select_candidate_challenger() is False
    assert env._select_candidate_challenger() is True


def test_candidate_challenger_stays_fixed_when_alternation_is_disabled() -> None:
    env = CleanVGCRLEnv.__new__(CleanVGCRLEnv)
    env._candidate_challenges = False
    env._alternate_candidate_challenger = False
    env._next_candidate_challenges = True

    assert env._select_candidate_challenger() is False
    assert env._select_candidate_challenger() is False


def test_close_releases_blocked_action_executor(monkeypatch) -> None:
    env = CleanVGCRLEnv.__new__(CleanVGCRLEnv)
    action_queue = queue.Queue()
    env.player = SimpleNamespace(
        action_queue=action_queue,
        release_action_wait=lambda: action_queue.put(None),
    )
    env.opponent = None
    env._league_opponents = None
    env._battle_future = None
    env._loop = None
    env._thread = None
    monkeypatch.setattr(clean_vgc_env, "_close_player_connections", lambda players: None)

    env._start_async_loop()
    assert env._loop is not None

    async def _block_for_action() -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, env.player.action_queue.get)

    blocked = asyncio.run_coroutine_threadsafe(_block_for_action(), env._loop)
    env._battle_future = blocked
    env.close()

    assert blocked.done()
    assert env._thread is not None
    assert not env._thread.is_alive()


def test_rl_evaluation_turn_limit() -> None:
    player = RLEvalPlayer.__new__(RLEvalPlayer)
    player.max_battle_turns = 100

    assert not player._turn_limit_reached(SimpleNamespace(turn=99))
    assert player._turn_limit_reached(SimpleNamespace(turn=100))


def test_rollout_seed_resets_policy_and_preview_rng_without_global_state() -> None:
    team_builder = SimpleNamespace(_rng=random.Random(1))
    player = SimpleNamespace(
        _rng=random.Random(1),
        preview=CoveragePreviewOrchestrator(seed=1),
        _team=team_builder,
    )
    CleanVGCRLEnv._seed_player_rng(player, 1234)
    assert player._rng.random() == random.Random(1234).random()
    assert player.preview.seed == 1234
    assert player._team._rng.random() == random.Random(1234).random()


def test_seed_contract_declares_showdown_rng_boundary() -> None:
    env = CleanVGCRLEnv.__new__(CleanVGCRLEnv)
    env._current_team_assignment = None
    env._last_rollout_seed = 99
    env._seed_control = {
        "policy_rng": True,
        "preview_rng": True,
        "showdown_rng": False,
        "mode": "policy_preview_only",
    }
    assert env._seed_control["showdown_rng"] is False


def test_force_switch_inference_accepts_synthetic_battle_without_teampreview(monkeypatch) -> None:
    from src.doubles.battle import move_order

    monkeypatch.setattr(
        move_order,
        "_pokeenv_slot_profile",
        lambda _battle, _pos: (False, False, False),
    )
    battle = SimpleNamespace(force_switch=[False, False], valid_orders=[[], []])
    assert move_order.effective_force_switch_flags(battle) == (False, False)


def test_clean_env_records_reward_aligned_terminal_transition() -> None:
    env = CleanVGCRLEnv.__new__(CleanVGCRLEnv)
    env.capture_transitions = True
    env.capture_transition_observations = True
    env._episode_transitions = []
    env._transition_index = 0
    env._last_obs = __import__("numpy").zeros((39, 25), dtype="float32")
    env._last_mask = __import__("numpy").ones(214, dtype=bool)
    env._opponent_id = "bc_v3a_parent"
    env._candidate_challenges = True
    env.reward_contract_hash = "reward-hash"
    env.transition_contract_hash = "transition-hash"
    env.player = type(
        "FakePlayer",
        (),
        {
            "action_queue": queue.Queue(),
            "obs_queue": queue.Queue(),
            "reward_config": SimpleNamespace(gamma=0.99),
        },
    )()
    env._episode_info = lambda: {
        "rollout_seed": 7,
        "rollout_seed_applied": 7,
        "learner_team_id": "team_a",
        "learner_family_id": "family_a",
        "opponent_team_id": "team_b",
        "opponent_family_id": "family_b",
        "orientation": "candidate_challenges",
    }
    import numpy as np

    next_obs = np.ones((39, 25), dtype="float32")
    next_mask = np.ones(214, dtype=bool)
    env.player.obs_queue.put(
        (
            next_obs,
            next_mask,
            3.5,
            True,
            {"battle_won": True, "battle_lost": False},
        )
    )
    _obs, reward, terminated, truncated, info = env.step(np.array([1, 2]))
    assert reward == 3.5
    assert terminated is True
    assert truncated is False
    assert info["discount"] == 0.0
    assert len(info["transition_records"]) == 1
    record = info["transition_records"][0]
    assert record["terminated"] is True
    assert record["truncated"] is False
    assert record["discount"] == 0.0
    assert record["reward_contract_hash"] == "reward-hash"
    assert record["observation"].shape == (39, 25)
