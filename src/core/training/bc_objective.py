"""Legality-aware behavior-cloning objectives.

For a legal ground-truth action, ordinary cross-entropy decomposes exactly as::

    raw_nll = legal_choice_nll + illegal_mass_nll

``legal_choice_nll`` compares the label only with other legal actions, while
``illegal_mass_nll`` is ``-log P(any legal action)`` under the raw logits.  A
weight of 1 therefore preserves the historical BC objective; weights greater
than 1 explicitly prioritize moving probability mass off illegal actions.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class LegalAwareLoss:
    total: torch.Tensor
    legal_choice_nll: torch.Tensor
    illegal_mass_nll: torch.Tensor
    illegal_rank_loss: torch.Tensor
    raw_nll: torch.Tensor
    valid_count: int


def legal_aware_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    legal_mask: torch.Tensor,
    *,
    ignore_index: int,
    illegal_mass_weight: float = 1.0,
    illegal_rank_weight: float = 0.0,
    illegal_rank_margin: float = 0.0,
) -> LegalAwareLoss:
    """Return a decomposed CE objective for one action head.

    ``illegal_mass_weight=1`` is equivalent to raw cross-entropy (up to
    floating-point rounding). ``0`` is teacher-conditioned masked CE. Values
    above ``1`` add pressure against illegal probability mass without changing
    the relative training target among legal actions.

    ``illegal_rank_weight`` adds a soft margin between the highest illegal and
    highest legal logit. Unlike the mass term, it directly targets whether raw
    top-1 is illegal and does not keep penalizing every low-ranked illegal
    action. It is additive to the decomposed CE objective.
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected [batch, actions] logits, got {tuple(logits.shape)}")
    if targets.shape != logits.shape[:1]:
        raise ValueError(
            f"Target shape {tuple(targets.shape)} does not match batch {logits.shape[0]}"
        )
    if legal_mask.shape != logits.shape:
        raise ValueError(
            f"Mask shape {tuple(legal_mask.shape)} does not match logits {tuple(logits.shape)}"
        )
    if illegal_mass_weight < 0:
        raise ValueError("illegal_mass_weight must be non-negative")
    if illegal_rank_weight < 0:
        raise ValueError("illegal_rank_weight must be non-negative")

    valid = targets != ignore_index
    valid_count = int(valid.sum().item())
    if valid_count == 0:
        zero = logits.sum() * 0.0
        return LegalAwareLoss(zero, zero, zero, zero, zero, 0)

    valid_logits = logits[valid]
    valid_targets = targets[valid]
    valid_mask = legal_mask[valid].bool()
    if (~valid_mask.any(dim=1)).any():
        raise ValueError("A supervised action row has no legal actions")
    target_is_legal = valid_mask.gather(1, valid_targets[:, None]).squeeze(1)
    if (~target_is_legal).any():
        count = int((~target_is_legal).sum().item())
        raise ValueError(f"{count} supervised target(s) are absent from the legal mask")

    masked_logits = valid_logits.masked_fill(~valid_mask, -1e9)
    legal_choice_nll = F.cross_entropy(masked_logits, valid_targets)
    raw_nll = F.cross_entropy(valid_logits, valid_targets)
    illegal_mass_nll = (
        torch.logsumexp(valid_logits, dim=1)
        - torch.logsumexp(masked_logits, dim=1)
    ).mean()
    highest_legal = masked_logits.max(dim=1).values
    illegal_logits = valid_logits.masked_fill(valid_mask, -1e9)
    highest_illegal = illegal_logits.max(dim=1).values
    illegal_rank_loss = F.softplus(
        highest_illegal - highest_legal + float(illegal_rank_margin)
    ).mean()
    total = (
        legal_choice_nll
        + float(illegal_mass_weight) * illegal_mass_nll
        + float(illegal_rank_weight) * illegal_rank_loss
    )
    return LegalAwareLoss(
        total=total,
        legal_choice_nll=legal_choice_nll,
        illegal_mass_nll=illegal_mass_nll,
        illegal_rank_loss=illegal_rank_loss,
        raw_nll=raw_nll,
        valid_count=valid_count,
    )
