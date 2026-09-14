from __future__ import annotations

import numpy as np
import pytest
import torch

from scripts.evaluate_joint_decoder import _evaluation_masks
from src.doubles.battle.joint_action_scorer import (
    rank_autoregressive_legal_joint_actions,
    score_additive_legal_joint_actions,
    score_autoregressive_legal_joint_actions,
)
from src.doubles.battle.move_order import apply_joint_slot1_mask_numpy


def _mask(*indices: int) -> np.ndarray:
    out = np.zeros(107, dtype=bool)
    out[list(indices)] = True
    return out


def test_joint_scorer_can_reject_greedy_slot0_choice() -> None:
    logits0 = torch.full((107,), -20.0)
    logits1 = torch.full((107,), -20.0)
    logits0[1], logits0[2] = 10.0, 9.5
    logits1[1], logits1[2] = 10.0, 0.0
    mask0 = _mask(1, 2)
    base_mask1 = _mask(1, 2)

    selected = score_additive_legal_joint_actions(
        logits0,
        logits1,
        mask0,
        lambda a0: apply_joint_slot1_mask_numpy(
            base_mask1, a0_canonical=a0, force_switch=False
        ),
    )

    # Greedy decoding picks slot A switch 1, forcing the poor slot B switch 2.
    # Joint scoring sees that (2, 1) has the much stronger combined score.
    assert selected.actions == (2, 1)
    assert selected.score == pytest.approx(19.5)
    assert selected.legal_pair_count == 2


def test_joint_scorer_enforces_one_mega_per_turn() -> None:
    logits0 = torch.zeros(107)
    logits1 = torch.zeros(107)
    logits0[27] = 4.0
    logits1[27] = 5.0
    logits1[7] = 3.0
    base_mask1 = _mask(7, 27)

    selected = score_additive_legal_joint_actions(
        logits0,
        logits1,
        _mask(27),
        lambda a0: apply_joint_slot1_mask_numpy(
            base_mask1, a0_canonical=a0, force_switch=False
        ),
    )

    assert selected.actions == (27, 7)


def test_joint_scorer_has_safe_empty_fallback() -> None:
    selected = score_additive_legal_joint_actions(
        torch.zeros(107),
        torch.zeros(107),
        _mask(),
        lambda _a0: _mask(),
    )
    assert selected.actions == (0, 0)
    assert selected.legal_pair_count == 0
    assert selected.score == float("-inf")


def test_joint_scorer_validates_mask_shape() -> None:
    with pytest.raises(ValueError, match="legality mask"):
        score_additive_legal_joint_actions(
            torch.zeros(107),
            torch.zeros(107),
            np.ones(12, dtype=bool),
            lambda _a0: _mask(0),
        )


def test_autoregressive_scorer_uses_conditional_slot1_distribution() -> None:
    logits0 = torch.full((107,), -20.0)
    logits0[1], logits0[2] = 0.2, 0.0
    conditional = torch.full((107, 107), -20.0)
    conditional[1, 1], conditional[1, 2] = 0.0, 0.0
    conditional[2, 1], conditional[2, 2] = 5.0, 0.0

    selected = score_autoregressive_legal_joint_actions(
        logits0,
        lambda a0: conditional[a0],
        _mask(1, 2),
        lambda _a0: _mask(1, 2),
    )

    # Slot A=1 is slightly likelier alone, but its uncertain slot-B
    # distribution makes pair (2, 1) the likelier joint action.
    assert selected.actions == (2, 1)
    assert selected.legal_pair_count == 4


def test_autoregressive_ranker_returns_global_top_k() -> None:
    logits0 = torch.tensor([2.0, 1.8, -4.0])
    conditional = torch.tensor(
        [[0.0, 0.0, -9.0], [4.0, -4.0, -9.0], [0.0, 0.0, 0.0]]
    )
    legal0 = torch.tensor([True, True, False])

    ranked = rank_autoregressive_legal_joint_actions(
        logits0,
        lambda a0: conditional[a0],
        legal0,
        lambda _a0: torch.tensor([True, True, False]),
        top_k=3,
    )

    assert [row.actions for row in ranked] == [(1, 0), (0, 0), (0, 1)]
    assert all(row.legal_pair_count == 4 for row in ranked)
    assert ranked[0].score >= ranked[1].score >= ranked[2].score


def test_force_switch_evaluation_uses_saved_prechoice_masks() -> None:
    reconstructed0 = _mask(0)
    reconstructed1 = _mask(0)
    selected0, selected1 = _evaluation_masks(
        {
            "mask_slot0": torch.as_tensor(_mask(0)),
            "mask_slot1": torch.as_tensor(_mask(0, 4)),
        },
        sample_kind="force_switch",
        reconstructed0=reconstructed0,
        reconstructed1=reconstructed1,
    )
    assert np.flatnonzero(selected0).tolist() == [0]
    assert np.flatnonzero(selected1).tolist() == [0, 4]


def test_normal_turn_evaluation_keeps_independent_reconstruction() -> None:
    reconstructed0 = np.ones(107, dtype=bool)
    reconstructed1 = np.ones(107, dtype=bool)
    selected0, selected1 = _evaluation_masks(
        {
            "mask_slot0": torch.zeros(107, dtype=torch.bool),
            "mask_slot1": torch.zeros(107, dtype=torch.bool),
        },
        sample_kind="turn",
        reconstructed0=reconstructed0,
        reconstructed1=reconstructed1,
    )
    assert selected0 is reconstructed0
    assert selected1 is reconstructed1
