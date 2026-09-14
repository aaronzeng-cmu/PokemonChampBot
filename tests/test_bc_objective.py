from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from src.core.training.bc_objective import legal_aware_cross_entropy


def _example():
    logits = torch.tensor(
        [[2.0, 1.0, 4.0, -1.0], [0.5, 3.0, 2.0, 1.0]],
        requires_grad=True,
    )
    targets = torch.tensor([0, 2])
    mask = torch.tensor(
        [[True, True, False, False], [True, False, True, False]]
    )
    return logits, targets, mask


def test_weight_one_matches_historical_raw_cross_entropy() -> None:
    logits, targets, mask = _example()
    result = legal_aware_cross_entropy(
        logits, targets, mask, ignore_index=-100, illegal_mass_weight=1.0
    )
    expected = F.cross_entropy(logits, targets)
    assert result.total.item() == pytest.approx(expected.item(), abs=1e-6)
    assert (result.legal_choice_nll + result.illegal_mass_nll).item() == pytest.approx(
        expected.item(), abs=1e-6
    )


def test_higher_weight_increases_illegal_logit_penalty() -> None:
    logits1, targets, mask = _example()
    logits4 = logits1.detach().clone().requires_grad_(True)
    loss1 = legal_aware_cross_entropy(
        logits1, targets, mask, ignore_index=-100, illegal_mass_weight=1.0
    ).total
    loss4 = legal_aware_cross_entropy(
        logits4, targets, mask, ignore_index=-100, illegal_mass_weight=4.0
    ).total
    loss1.backward()
    loss4.backward()

    assert loss4.item() > loss1.item()
    # Action 2 in row 0 is illegal and has the largest raw logit.
    assert logits4.grad is not None and logits1.grad is not None
    assert logits4.grad[0, 2].item() > logits1.grad[0, 2].item() > 0


def test_rank_term_targets_highest_illegal_logit() -> None:
    logits0, targets, mask = _example()
    logits_rank = logits0.detach().clone().requires_grad_(True)
    base = legal_aware_cross_entropy(
        logits0, targets, mask, ignore_index=-100
    ).total
    ranked = legal_aware_cross_entropy(
        logits_rank,
        targets,
        mask,
        ignore_index=-100,
        illegal_rank_weight=0.5,
    ).total
    base.backward()
    ranked.backward()

    assert ranked.item() > base.item()
    assert logits0.grad is not None and logits_rank.grad is not None
    # Action 2 in row 0 is the highest illegal action.
    assert logits_rank.grad[0, 2].item() > logits0.grad[0, 2].item()


def test_ignored_rows_do_not_require_a_nonempty_mask() -> None:
    logits = torch.zeros((2, 3), requires_grad=True)
    targets = torch.tensor([1, -100])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    result = legal_aware_cross_entropy(
        logits, targets, mask, ignore_index=-100, illegal_mass_weight=2.0
    )
    assert result.valid_count == 1
    result.total.backward()
    assert logits.grad is not None
    assert torch.equal(logits.grad[1], torch.zeros(3))


def test_rejects_supervised_target_outside_mask() -> None:
    logits = torch.zeros((1, 3))
    targets = torch.tensor([2])
    mask = torch.tensor([[True, True, False]])
    with pytest.raises(ValueError, match="absent from the legal mask"):
        legal_aware_cross_entropy(
            logits, targets, mask, ignore_index=-100, illegal_mass_weight=1.0
        )
