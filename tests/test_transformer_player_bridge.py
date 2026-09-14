"""TransformerPlayer must capture protocol for BC live-log bridge."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from config.settings import BC_MODEL_PATH
from src.doubles.players.transformer_player import TransformerPlayer


def test_capture_battle_log_enabled_by_default():
    if not Path(BC_MODEL_PATH).is_file():
        return
    player = TransformerPlayer(model_path=BC_MODEL_PATH, device="cpu")
    assert player.capture_battle_log is True


def test_record_replays_agent_enables_protocol_capture():
    if not Path(BC_MODEL_PATH).is_file():
        return
    from scripts.record_replays import _make_agent

    out = Path("logs/replays/_test_stub")
    agent = _make_agent(
        "transformer",
        model_path=Path(BC_MODEL_PATH),
        team="",
        device="cpu",
        out_dir=out,
    )
    assert agent.capture_battle_log is True


def test_simulator_reranker_hook_validates_and_preserves_trace() -> None:
    class _Reranker:
        def rerank(self, baseline, policy, obs, masks, state, **kwargs):
            assert baseline == (7, 7)
            assert policy == "policy"
            assert obs.shape == (13, 25)
            assert masks["slot_a"][9]
            assert state.team_roster["p1"] == ["pikachu"]
            assert kwargs["force_switch"] is False
            return (9, 7), {
                "activated": True,
                "changed": True,
                "reason": "selected",
                "candidates": [
                    {"action0": 7, "action1": 7, "score": 0.0},
                    {"action0": 9, "action1": 7, "score": 1.0},
                ],
            }

    player = TransformerPlayer.__new__(TransformerPlayer)
    player.action_reranker = _Reranker()
    player.rerank_policy = "policy"
    battle = SimpleNamespace(
        player_role="p1",
        force_switch=(False, False),
        team={},
        opponent_team={},
        active_pokemon=[None, None],
    )
    mask_a = np.zeros(107, dtype=bool)
    mask_b = np.zeros(107, dtype=bool)
    mask_a[[7, 9]] = True
    mask_b[7] = True
    selected, trace = player._apply_action_reranker(
        battle,
        baseline=(7, 7),
        obs=np.zeros((13, 25), dtype=np.int64),
        mask0=torch.as_tensor(mask_a),
        mask1=torch.as_tensor(mask_b),
        view=SimpleNamespace(team_roster={"p1": ["pikachu"], "p2": []}),
    )
    assert selected == (9, 7)
    assert trace is not None
    assert trace["selected"] == [9, 7]
    assert trace["candidates"][1]["readable"]
