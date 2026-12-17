"""Native Singles trainer: a game that reaches the turn cap is a draw; engine errors and stalling rounds still raise."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts.selfplay_singles_train import _gather

SLOT, ACTIONS, FEATURES = 3, 5, 4


class _FakeEnv:
    """Lanes in ``capped`` hit the turn cap after 3 steps; the others end after 2 steps with p1 winning."""

    def __init__(self, n: int, capped: set[int], errors: tuple[str, ...] = ()):
        self.n, self.capped, self.errors, self.t = n, capped, list(errors), 0

    def _step(self) -> SimpleNamespace:
        n = self.n
        mask = np.zeros((n, 2, ACTIONS), dtype=bool)
        mask[:, :, :SLOT] = True
        terminated = np.zeros(n, dtype=bool)
        truncated = np.zeros(n, dtype=bool)
        reward = np.zeros((n, 2), dtype=np.int8)
        for lane in range(n):
            if lane in self.capped and self.t == 3:
                truncated[lane] = True
            elif lane not in self.capped and self.t == 2:
                terminated[lane] = True
                reward[lane] = (1, -1)
        return SimpleNamespace(episode=np.zeros(n, dtype=np.int64), needs_action=np.ones((n, 2), dtype=bool),
                               obs=np.zeros((n, 2, FEATURES), dtype=np.float32), masks=mask,
                               terminated=terminated, truncated=truncated, reward=reward)

    def reset(self, seed: int) -> SimpleNamespace:
        self.t = 0
        return self._step()

    def step(self, wire: np.ndarray) -> SimpleNamespace:
        self.t += 1
        return self._step()

    def take_errors(self) -> list[str]:
        out, self.errors = self.errors, []
        return out


def _uniform_policy(obs: torch.Tensor, mask: torch.Tensor):
    logits = torch.zeros(mask.shape).masked_fill(~mask, float("-inf"))
    return torch.log_softmax(logits, dim=1), torch.zeros(mask.shape[0])


def _run(env: _FakeEnv, stats: dict | None = None):
    torch.manual_seed(0)
    return _gather(env, _uniform_policy, None, env.n, None, 7, "cpu", slot_size=SLOT, preview_mode="learned",
                   stats=stats)


def test_turn_capped_game_is_a_draw_for_both_sides_and_is_counted():
    stats: dict = {}
    streams, rewards = _run(_FakeEnv(4, capped={2}), stats)
    assert rewards == [1, -1, 1, -1, 0, 0, 1, -1]  # lanes 0..3, both sides each; lane 2 hit the cap
    assert [len(s) for s in streams] == [2, 2, 2, 2, 3, 3, 2, 2]
    assert stats["turn_capped"] == 1


def test_engine_errors_still_raise():
    with pytest.raises(ValueError, match="engine error"):
        _run(_FakeEnv(4, capped=set(), errors=("boom",)))


def test_many_capped_games_in_one_round_raise_as_stalling():
    with pytest.raises(ValueError, match="stalling"):
        _run(_FakeEnv(4, capped={0, 1, 2}))
