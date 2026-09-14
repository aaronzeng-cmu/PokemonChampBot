from __future__ import annotations

import numpy as np
import torch

from src.doubles.data.mechanics_targets import (
    AUXILIARY_TARGET_DIM,
    MechanicsAuxiliaryHead,
    auxiliary_loss,
    split_auxiliary_targets,
    transition_auxiliary_targets,
)


def _frame(hp: list[int]) -> np.ndarray:
    tokens = np.zeros((13, 25), dtype=np.int64)
    tokens[1, 4], tokens[2, 4], tokens[3, 4], tokens[4, 4] = hp
    return tokens


def test_transition_targets_are_dense_and_mask_unknown_order() -> None:
    current = _frame([20, 10, 20, 8])
    following = _frame([18, 10, 0, 4])
    targets, masks = transition_auxiliary_targets(current, following)
    assert targets.shape == (AUXILIARY_TARGET_DIM,)
    assert masks.shape == targets.shape
    pieces = split_auxiliary_targets(targets)
    assert np.allclose(pieces["next_hp_fraction"], [0.9, 0.5, 0.0, 0.2])
    assert np.allclose(pieces["damage_fraction"], [0.1, 0.0, 1.0, 0.2])
    assert np.allclose(pieces["faint_probability"], [0.0, 0.0, 1.0, 0.0])
    assert float(masks[-4:].sum()) == 0.0


def test_transition_targets_mask_screen_position_when_identity_changes() -> None:
    current = _frame([20, 20, 20, 20])
    following = _frame([10, 20, 20, 20])
    current[1, 1] = 11
    following[1, 1] = 12
    _targets, masks = transition_auxiliary_targets(current, following)
    assert masks[0] == masks[4] == masks[8] == 0.0
    assert masks[1] == masks[5] == masks[9] == 1.0


def test_terminal_transition_masks_all_mechanics_targets() -> None:
    current = _frame([20, 15, 10, 5])
    targets, masks = transition_auxiliary_targets(
        current,
        current.copy(),
        terminal=True,
    )
    assert targets.shape == masks.shape == (AUXILIARY_TARGET_DIM,)
    assert np.count_nonzero(masks) == 0


def test_auxiliary_head_and_masked_loss() -> None:
    head = MechanicsAuxiliaryHead(state_dim=8, hidden_dim=16)
    output = head(torch.zeros((2, 8)))
    assert set(output) == {
        "next_hp_fraction",
        "damage_fraction",
        "faint_probability",
        "turn_order",
    }
    targets = torch.zeros((2, AUXILIARY_TARGET_DIM))
    masks = torch.ones_like(targets)
    masks[:, -4:] = 0.0
    loss, metrics = auxiliary_loss(output, targets, masks)
    assert torch.isfinite(loss)
    assert metrics["auxiliary_loss"] >= 0.0
