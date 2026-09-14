from __future__ import annotations

import numpy as np

from scripts.train_transition_value import _pair_indices


class _Store:
    def __init__(self, rows):
        self.rows = rows

    def get(self, index):
        return {"meta": self.rows[index]}


def test_pair_indices_skips_same_turn_rows_and_marks_terminal() -> None:
    store = _Store(
        [
            {"replay_id": "r", "side": "p1", "turn": 1},
            {"replay_id": "r", "side": "p1", "turn": 1},
            {"replay_id": "r", "side": "p1", "turn": 2},
            {"replay_id": "r", "side": "p2", "turn": 1},
        ]
    )
    current, following, terminal = _pair_indices(store, np.array([0, 1, 2, 3]))
    assert current.tolist() == [0, 1, 2, 3]
    assert following.tolist() == [2, 2, 2, 3]
    assert terminal.tolist() == [False, False, True, True]

