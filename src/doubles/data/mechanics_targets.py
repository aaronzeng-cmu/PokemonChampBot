"""Dense mechanics targets shared by offline value and policy experiments.

The replay corpus does not contain a reliable simulator state for every
counterfactual action, but adjacent encoded states do expose useful dense
proxies.  This module turns those proxies into a fixed contract that an
auxiliary head can consume without changing the BC action labels:

* next active HP fraction (four slots),
* observed HP loss/damage fraction (four slots),
* next-state faint indicators (four slots), and
* optional execution-order positions (four slots).

The first three are available for every valid transition.  Execution order is
masked unless a parser/simulator supplies an order target, rather than
silently treating an unknown order as a real label.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np
import torch
from torch import nn

from src.core.data.state_tokenizer import (
    FIELD_HP,
    FIELD_SPECIES,
    N_FIELDS,
    N_TOKENS,
    TOKEN_OUR_ACTIVE,
    TOKEN_OPP_ACTIVE,
)

# Version 2 adds identity-continuity masking for HP/damage/faint labels.
MECHANICS_TARGET_SCHEMA_VERSION = 2
AUXILIARY_TARGET_NAMES = (
    "next_hp_fraction",
    "damage_fraction",
    "faint_probability",
    "turn_order",
)
AUXILIARY_TARGET_WIDTHS = {
    "next_hp_fraction": 4,
    "damage_fraction": 4,
    "faint_probability": 4,
    "turn_order": 4,
}
AUXILIARY_TARGET_DIM = sum(AUXILIARY_TARGET_WIDTHS.values())


def _last_frame(tokens: np.ndarray | torch.Tensor) -> np.ndarray:
    array = tokens.detach().cpu().numpy() if isinstance(tokens, torch.Tensor) else np.asarray(tokens)
    if array.ndim == 3:
        array = array[-1]
    elif array.ndim == 2 and array.shape[0] > N_TOKENS and array.shape[0] % N_TOKENS == 0:
        # The BC corpus stores a three-frame trajectory as [39, 25].
        array = array[-N_TOKENS:]
    if array.shape != (N_TOKENS, N_FIELDS):
        raise ValueError(
            "Expected one encoded frame shaped "
            f"[{N_TOKENS}, {N_FIELDS}], got {tuple(array.shape)}"
        )
    return array


def active_hp_fractions(tokens: np.ndarray | torch.Tensor) -> np.ndarray:
    """Return current active HP fractions in [our A, our B, opp A, opp B]."""
    frame = _last_frame(tokens)
    rows = [
        frame[TOKEN_OUR_ACTIVE, FIELD_HP],
        frame[TOKEN_OUR_ACTIVE + 1, FIELD_HP],
        frame[TOKEN_OPP_ACTIVE, FIELD_HP],
        frame[TOKEN_OPP_ACTIVE + 1, FIELD_HP],
    ]
    return np.clip(np.asarray(rows, dtype=np.float32) / 20.0, 0.0, 1.0)


def active_species_ids(tokens: np.ndarray | torch.Tensor) -> np.ndarray:
    """Return tokenizer species IDs for [our A, our B, opp A, opp B].

    IDs are compared only to detect identity continuity; they are not treated
    as ordered numeric features.  Zero is the unknown/empty token and is
    considered stable only when both frames are unknown.
    """
    frame = _last_frame(tokens)
    rows = [
        frame[TOKEN_OUR_ACTIVE, FIELD_SPECIES],
        frame[TOKEN_OUR_ACTIVE + 1, FIELD_SPECIES],
        frame[TOKEN_OPP_ACTIVE, FIELD_SPECIES],
        frame[TOKEN_OPP_ACTIVE + 1, FIELD_SPECIES],
    ]
    return np.asarray(rows, dtype=np.int64)


def transition_auxiliary_targets(
    current_tokens: np.ndarray | torch.Tensor,
    next_tokens: np.ndarray | torch.Tensor,
    *,
    turn_order: Sequence[int | float] | None = None,
    identity_change_mask: Sequence[bool | int] | None = None,
    terminal: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build packed targets and a same-shaped availability mask for one pair.

    HP and faint labels are exact at the tokenizer's 5%-resolution.  Damage is
    an observed positive HP drop (healing is not mislabelled as damage), hence
    it is intentionally documented as a proxy rather than simulator damage.
    ``turn_order`` accepts one rank per active slot (0 = first); omitted ranks
    remain masked.  Terminal rows may be self-paired by the rectangular
    transition dataset, but their mechanics labels are unavailable and are
    therefore fully masked rather than teaching an artificial no-op target.
    """
    current = active_hp_fractions(current_tokens)
    following = active_hp_fractions(next_tokens)
    current_species = active_species_ids(current_tokens)
    following_species = active_species_ids(next_tokens)
    # Screen positions are not persistent entities across a switch.  Do not
    # train HP/damage/faint targets on a slot whose occupant changed.  Callers
    # may supply an explicit mask when identities come from a richer parser;
    # otherwise the typed/legacy tokenizer IDs provide a conservative check.
    # A known species mismatch is a screen-position switch.  The zero sentinel
    # means unknown/empty; when both frames are zero there is no evidence of a
    # change, so retain the historical conservative behavior and let callers
    # with richer identity data pass ``identity_change_mask`` explicitly.
    stable_identity = current_species == following_species
    if identity_change_mask is not None:
        supplied = np.asarray(list(identity_change_mask), dtype=bool).reshape(-1)
        if supplied.size != 4:
            raise ValueError("identity_change_mask must contain four values")
        stable_identity &= ~supplied
    damage = np.maximum(current - following, 0.0)
    faint = (following <= 0.0).astype(np.float32)
    order = np.zeros(4, dtype=np.float32)
    order_mask = np.zeros(4, dtype=np.float32)
    if turn_order is not None:
        values = np.asarray(list(turn_order), dtype=np.float32).reshape(-1)
        if values.size != 4 or not np.isfinite(values).all():
            raise ValueError("turn_order must contain four finite ranks")
        max_rank = max(float(values.max()), 1.0)
        order = np.clip(values / max_rank, 0.0, 1.0)
        order_mask[:] = 1.0
    targets = np.concatenate((following, damage, faint, order)).astype(np.float32)
    mechanics_mask = stable_identity.astype(np.float32)
    if terminal:
        mechanics_mask[:] = 0.0
        order_mask[:] = 0.0
    masks = np.concatenate(
        (mechanics_mask, mechanics_mask, mechanics_mask, order_mask)
    )
    return targets, masks


def split_auxiliary_targets(
    packed: torch.Tensor | np.ndarray,
) -> dict[str, torch.Tensor | np.ndarray]:
    """Split packed targets into named contiguous views."""
    pieces = {}
    offset = 0
    for name in AUXILIARY_TARGET_NAMES:
        width = AUXILIARY_TARGET_WIDTHS[name]
        pieces[name] = packed[..., offset : offset + width]
        offset += width
    return pieces


class MechanicsAuxiliaryHead(nn.Module):
    """Predict dense mechanics proxies from a pooled state representation."""

    schema_version = MECHANICS_TARGET_SCHEMA_VERSION

    def __init__(self, state_dim: int, hidden_dim: int = 256) -> None:
        super().__init__()
        self.state_dim = int(state_dim)
        self.backbone = nn.Sequential(
            nn.Linear(self.state_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.next_hp = nn.Linear(hidden_dim, 4)
        self.damage_fraction = nn.Linear(hidden_dim, 4)
        self.faint_logit = nn.Linear(hidden_dim, 4)
        self.turn_order = nn.Linear(hidden_dim, 4)

    def forward(self, pooled_state: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.backbone(pooled_state)
        return {
            "next_hp_fraction": torch.sigmoid(self.next_hp(hidden)),
            "damage_fraction": torch.sigmoid(self.damage_fraction(hidden)),
            "faint_probability": torch.sigmoid(self.faint_logit(hidden)),
            "turn_order": torch.sigmoid(self.turn_order(hidden)),
        }


def auxiliary_loss(
    outputs: Mapping[str, torch.Tensor],
    packed_targets: torch.Tensor,
    packed_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute a masked multi-task loss and scalar diagnostics."""
    targets = split_auxiliary_targets(packed_targets)
    masks = split_auxiliary_targets(packed_mask)
    terms: list[torch.Tensor] = []
    metrics: dict[str, float] = {}
    for name in AUXILIARY_TARGET_NAMES:
        prediction = outputs[name]
        target = targets[name].float()
        mask = masks[name].float()
        if name == "faint_probability":
            element = nn.functional.binary_cross_entropy(
                prediction.clamp(1e-5, 1.0 - 1e-5), target, reduction="none"
            )
        else:
            element = (prediction - target).square()
        denom = mask.sum().clamp_min(1.0)
        value = (element * mask).sum() / denom
        terms.append(value)
        metrics[f"{name}_loss"] = float(value.detach().item())
    total = torch.stack(terms).mean() if terms else packed_targets.sum() * 0.0
    metrics["auxiliary_loss"] = float(total.detach().item())
    return total, metrics
