"""Checkpoint-compatible scoring over legal doubles action pairs."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

MaskLike = np.ndarray | torch.Tensor | list[bool]
Slot1MaskBuilder = Callable[[int], MaskLike]
Slot1LogitsBuilder = Callable[[int], torch.Tensor]


@dataclass(frozen=True)
class JointActionSelection:
    action0: int
    action1: int
    score: float
    legal_pair_count: int

    @property
    def actions(self) -> tuple[int, int]:
        return self.action0, self.action1


def _as_bool_mask(mask: MaskLike, *, size: int, device: torch.device) -> torch.Tensor:
    out = torch.as_tensor(mask, dtype=torch.bool, device=device)
    if out.ndim != 1 or out.numel() != size:
        raise ValueError(f"Expected a [{size}] legality mask, got {tuple(out.shape)}")
    return out


def score_additive_legal_joint_actions(
    logits0: torch.Tensor,
    logits1: torch.Tensor,
    mask0: MaskLike,
    slot1_mask_for_action0: Slot1MaskBuilder,
) -> JointActionSelection:
    """Select the legal pair maximizing ``logits0[a0] + logits1[a1]``.

    ``slot1_mask_for_action0`` makes the joint dependency explicit: it must
    return slot B's final legal mask after a proposed slot-A action. This covers
    same-switch, one-mega-per-turn, double-pass, and live-mask intersection
    rules without coupling this scorer to a particular battle representation.

    Ties are deterministic: the lowest slot-A index wins, then the lowest
    slot-B index. If no legal pair exists, the safe structural fallback is
    ``(pass, pass)`` with a pair count of zero.
    """
    if logits0.ndim != 1 or logits1.ndim != 1:
        raise ValueError(
            "Joint scoring expects one-dimensional per-slot logits, got "
            f"{tuple(logits0.shape)} and {tuple(logits1.shape)}"
        )
    if logits0.numel() != logits1.numel():
        raise ValueError(
            f"Action dimensions differ: {logits0.numel()} and {logits1.numel()}"
        )

    action_size = logits0.numel()
    legal0 = _as_bool_mask(mask0, size=action_size, device=logits0.device)
    legal0_indices = torch.nonzero(legal0, as_tuple=False).flatten().tolist()

    best_a0 = 0
    best_a1 = 0
    best_score: float | None = None
    legal_pair_count = 0

    for a0 in legal0_indices:
        legal1 = _as_bool_mask(
            slot1_mask_for_action0(int(a0)),
            size=action_size,
            device=logits1.device,
        )
        legal1_indices = torch.nonzero(legal1, as_tuple=False).flatten()
        legal_pair_count += int(legal1_indices.numel())
        if not bool(legal1_indices.numel()):
            continue

        local_scores = logits1[legal1_indices]
        local_best_offset = int(torch.argmax(local_scores).item())
        a1 = int(legal1_indices[local_best_offset].item())
        score = float((logits0[a0] + logits1[a1]).item())
        if best_score is None or score > best_score:
            best_a0 = int(a0)
            best_a1 = a1
            best_score = score

    if best_score is None:
        return JointActionSelection(0, 0, float("-inf"), 0)
    return JointActionSelection(best_a0, best_a1, best_score, legal_pair_count)


def score_autoregressive_legal_joint_actions(
    logits0: torch.Tensor,
    slot1_logits_for_action0: Slot1LogitsBuilder,
    mask0: MaskLike,
    slot1_mask_for_action0: Slot1MaskBuilder,
) -> JointActionSelection:
    """Select the legal pair with maximum normalized autoregressive log-probability."""
    if logits0.ndim != 1:
        raise ValueError(f"Expected one-dimensional slot-A logits, got {tuple(logits0.shape)}")
    action_size = logits0.numel()
    legal0 = _as_bool_mask(mask0, size=action_size, device=logits0.device)
    legal0_indices = torch.nonzero(legal0, as_tuple=False).flatten()
    if not bool(legal0_indices.numel()):
        return JointActionSelection(0, 0, float("-inf"), 0)
    slot0_log_probs = torch.log_softmax(logits0[legal0_indices], dim=0)

    best_a0 = 0
    best_a1 = 0
    best_score: float | None = None
    legal_pair_count = 0

    for offset, raw_a0 in enumerate(legal0_indices):
        a0 = int(raw_a0.item())
        logits1 = slot1_logits_for_action0(a0)
        if logits1.ndim != 1 or logits1.numel() != action_size:
            raise ValueError(
                f"Expected [{action_size}] conditional slot-B logits, "
                f"got {tuple(logits1.shape)}"
            )
        legal1 = _as_bool_mask(
            slot1_mask_for_action0(a0),
            size=action_size,
            device=logits1.device,
        )
        legal1_indices = torch.nonzero(legal1, as_tuple=False).flatten()
        legal_pair_count += int(legal1_indices.numel())
        if not bool(legal1_indices.numel()):
            continue
        slot1_log_probs = torch.log_softmax(logits1[legal1_indices], dim=0)
        local_offset = int(torch.argmax(slot1_log_probs).item())
        a1 = int(legal1_indices[local_offset].item())
        score = float((slot0_log_probs[offset] + slot1_log_probs[local_offset]).item())
        if best_score is None or score > best_score:
            best_a0 = a0
            best_a1 = a1
            best_score = score

    if best_score is None:
        return JointActionSelection(0, 0, float("-inf"), 0)
    return JointActionSelection(best_a0, best_a1, best_score, legal_pair_count)


def rank_autoregressive_legal_joint_actions(
    logits0: torch.Tensor,
    slot1_logits_for_action0: Slot1LogitsBuilder,
    mask0: MaskLike,
    slot1_mask_for_action0: Slot1MaskBuilder,
    *,
    top_k: int,
) -> list[JointActionSelection]:
    """Return the top-K legal pairs under normalized autoregressive probability."""
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if logits0.ndim != 1:
        raise ValueError(f"Expected one-dimensional slot-A logits, got {tuple(logits0.shape)}")
    action_size = logits0.numel()
    legal0 = _as_bool_mask(mask0, size=action_size, device=logits0.device)
    legal0_indices = torch.nonzero(legal0, as_tuple=False).flatten()
    if not bool(legal0_indices.numel()):
        return []
    slot0_log_probs = torch.log_softmax(logits0[legal0_indices], dim=0)
    rows: list[JointActionSelection] = []
    legal_pair_count = 0
    for offset, raw_a0 in enumerate(legal0_indices):
        a0 = int(raw_a0.item())
        logits1 = slot1_logits_for_action0(a0)
        if logits1.ndim != 1 or logits1.numel() != action_size:
            raise ValueError(
                f"Expected [{action_size}] conditional slot-B logits, got {tuple(logits1.shape)}"
            )
        legal1 = _as_bool_mask(
            slot1_mask_for_action0(a0), size=action_size, device=logits1.device
        )
        legal1_indices = torch.nonzero(legal1, as_tuple=False).flatten()
        legal_pair_count += int(legal1_indices.numel())
        if not bool(legal1_indices.numel()):
            continue
        slot1_log_probs = torch.log_softmax(logits1[legal1_indices], dim=0)
        for local_offset, raw_a1 in enumerate(legal1_indices):
            rows.append(
                JointActionSelection(
                    a0,
                    int(raw_a1.item()),
                    float((slot0_log_probs[offset] + slot1_log_probs[local_offset]).item()),
                    0,
                )
            )
    rows.sort(key=lambda row: (-row.score, row.action0, row.action1))
    return [
        JointActionSelection(
            row.action0, row.action1, row.score, legal_pair_count
        )
        for row in rows[:top_k]
    ]
