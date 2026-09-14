"""MaskablePPO policy bootstrapped from VGCBehaviorCloner BC weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch as th
import torch.nn as nn
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.type_aliases import Schedule

from config.settings import BC_MODEL_PATH
from sb3_contrib.common.maskable.distributions import (
    MaskableCategorical,
    MaskableDistribution,
    MaskableMultiCategoricalDistribution,
)
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy

from src.doubles.battle.move_order import apply_joint_slot1_mask_torch
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.core.model.transformer_bot import (
    VGCBehaviorCloner,
    assert_runtime_feature_contract,
    load_model,
)

SLOT0_SIZE = ACTION_SIZE
SLOT1_SIZE = ACTION_SIZE


def _infer_force_switch_batch(mask0: th.Tensor, mask1_base: th.Tensor) -> th.Tensor:
    """True when at least one slot has no legal move actions (force-switch context)."""
    no_moves0 = ~mask0[:, 7:].any(dim=1)
    no_moves1 = ~mask1_base[:, 7:].any(dim=1)
    return no_moves0 | no_moves1


class VGCSequentialMaskableDistribution(MaskableDistribution):
    """
    Autoregressive MultiDiscrete(107, 107) with joint slot-1 masking.

    Mirrors TransformerPlayer: sample slot A, apply joint constraints, sample slot B.
    """

    def __init__(self) -> None:
        super().__init__()
        self.action_dims = [SLOT0_SIZE, SLOT1_SIZE]
        self._logits0: th.Tensor | None = None
        self._logits1: th.Tensor | None = None
        self._conditioned_logits1: th.Tensor | None = None
        self._mask0: th.Tensor | None = None
        self._mask1_base: th.Tensor | None = None

    def proba_distribution_net(self, latent_dim: int) -> nn.Module:
        return nn.Linear(latent_dim, sum(self.action_dims))

    def proba_distribution(
        self,
        action_logits: th.Tensor,
        conditioned_slot1_logits: th.Tensor | None = None,
    ) -> VGCSequentialMaskableDistribution:
        self._logits0 = action_logits[:, :SLOT0_SIZE]
        self._logits1 = action_logits[:, SLOT0_SIZE:]
        if conditioned_slot1_logits is not None:
            expected = (action_logits.shape[0], SLOT0_SIZE, SLOT1_SIZE)
            if tuple(conditioned_slot1_logits.shape) != expected:
                raise ValueError(
                    "Expected conditioned slot-B logits with shape "
                    f"{expected}, got {tuple(conditioned_slot1_logits.shape)}"
                )
        self._conditioned_logits1 = conditioned_slot1_logits
        return self

    def apply_masking(self, masks: np.ndarray | th.Tensor | None) -> None:
        if masks is None or self._logits0 is None:
            self._mask0 = None
            self._mask1_base = None
            return
        device = self._logits0.device
        masks_t = th.as_tensor(masks, dtype=th.bool, device=device)
        if masks_t.dim() == 1:
            masks_t = masks_t.unsqueeze(0)
        masks_t = masks_t.view(-1, SLOT0_SIZE + SLOT1_SIZE)
        self._mask0 = masks_t[:, :SLOT0_SIZE]
        self._mask1_base = masks_t[:, SLOT0_SIZE:]

    def _dist0(self) -> MaskableCategorical:
        assert self._logits0 is not None
        dist = MaskableCategorical(logits=self._logits0)
        dist.apply_masking(self._mask0)
        return dist

    def _joint_mask1_row(self, row: int, a0: int) -> th.Tensor:
        if self._mask1_base is None or self._mask0 is None:
            assert self._logits1 is not None
            return th.ones(SLOT1_SIZE, dtype=th.bool, device=self._logits1.device)
        force = bool(
            _infer_force_switch_batch(self._mask0, self._mask1_base)[row].item()
        )
        return apply_joint_slot1_mask_torch(
            self._mask1_base[row],
            a0_canonical=a0,
            force_switch=force,
        )

    def _force_switch_rows(self) -> th.Tensor:
        assert self._logits0 is not None
        if self._mask0 is None or self._mask1_base is None:
            return th.zeros(
                self._logits0.shape[0],
                dtype=th.bool,
                device=self._logits0.device,
            )
        return _infer_force_switch_batch(self._mask0, self._mask1_base)

    def _joint_mask1_selected(self, a0: th.Tensor) -> th.Tensor:
        """Vectorized slot-B masks for one selected slot-A action per row."""
        assert self._logits1 is not None
        batch = a0.shape[0]
        if self._mask1_base is None:
            masks = th.ones(
                (batch, SLOT1_SIZE),
                dtype=th.bool,
                device=self._logits1.device,
            )
        else:
            masks = self._mask1_base.clone()
        rows = th.arange(batch, device=a0.device)
        switches = (a0 >= 1) & (a0 <= 6)
        masks[rows[switches], a0[switches]] = False
        mega = (a0 >= 27) & (a0 < 47)
        masks[mega, 27:47] = False
        forbid_double_pass = (a0 == 0) & ~self._force_switch_rows()
        masks[forbid_double_pass, 0] = False
        empty = ~masks.any(dim=1)
        masks[empty, 0] = True
        return masks

    def _all_joint_masks1(self) -> th.Tensor:
        """Vectorized ``[batch, action0, action1]`` joint legality masks."""
        assert self._logits1 is not None
        batch = self._logits1.shape[0]
        if self._mask1_base is None:
            masks = th.ones(
                (batch, SLOT0_SIZE, SLOT1_SIZE),
                dtype=th.bool,
                device=self._logits1.device,
            )
        else:
            masks = self._mask1_base[:, None, :].expand(
                -1, SLOT0_SIZE, -1
            ).clone()
        switches = th.arange(1, 7, device=masks.device)
        masks[:, switches, switches] = False
        masks[:, 27:47, 27:47] = False
        normal_rows = ~self._force_switch_rows()
        masks[normal_rows, 0, 0] = False
        empty = ~masks.any(dim=2)
        masks[:, :, 0] |= empty
        return masks

    def _dist1_selected(self, a0: th.Tensor) -> MaskableCategorical:
        assert self._logits1 is not None
        if self._conditioned_logits1 is None:
            logits = self._logits1
        else:
            rows = th.arange(a0.shape[0], device=a0.device)
            logits = self._conditioned_logits1[rows, a0]
        dist = MaskableCategorical(logits=logits)
        dist.apply_masking(self._joint_mask1_selected(a0))
        return dist

    def _dist1_row(self, row: int, a0: int) -> MaskableCategorical:
        assert self._logits1 is not None
        if self._conditioned_logits1 is None:
            logits = self._logits1[row : row + 1]
        else:
            logits = self._conditioned_logits1[row, a0].unsqueeze(0)
        dist = MaskableCategorical(logits=logits)
        dist.apply_masking(self._joint_mask1_row(row, a0).unsqueeze(0))
        return dist

    def actions_from_params(
        self, action_logits: th.Tensor, deterministic: bool = False
    ) -> th.Tensor:
        self.proba_distribution(action_logits)
        return self.get_actions(deterministic=deterministic)

    def log_prob_from_params(
        self, action_logits: th.Tensor
    ) -> tuple[th.Tensor, th.Tensor]:
        actions = self.actions_from_params(action_logits)
        return actions, self.log_prob(actions)

    def get_actions(self, deterministic: bool = False) -> th.Tensor:
        return self.mode() if deterministic else self.sample()

    def sample(self) -> th.Tensor:
        assert self._logits0 is not None and self._logits1 is not None
        dist0 = self._dist0()
        a0 = dist0.sample()
        a1 = self._dist1_selected(a0).sample()
        return th.stack([a0, a1], dim=1)

    def mode(self) -> th.Tensor:
        """Return the true mode of the masked joint distribution.

        Greedy slot-A then greedy slot-B is not necessarily the most probable
        pair. Deterministic evaluation therefore maximizes
        ``P(a0) * P(a1 | a0)`` over every legal pair, matching the V2b decoder.
        """
        assert self._logits0 is not None and self._logits1 is not None
        dist0 = self._dist0()
        if self._conditioned_logits1 is None:
            logits1 = self._logits1[:, None, :].expand(-1, SLOT0_SIZE, -1)
        else:
            logits1 = self._conditioned_logits1
        masks1 = self._all_joint_masks1()
        huge_neg = th.tensor(-1e8, dtype=logits1.dtype, device=logits1.device)
        masked_logits1 = th.where(masks1, logits1, huge_neg)
        log_probs1 = th.log_softmax(masked_logits1, dim=2)
        tiny = th.finfo(dist0.probs.dtype).tiny
        log_probs0 = th.log(dist0.probs.clamp_min(tiny))
        joint_log_probs = log_probs0[:, :, None] + log_probs1
        flat = th.argmax(
            joint_log_probs.reshape(joint_log_probs.shape[0], -1), dim=1
        )
        a0 = th.div(flat, SLOT1_SIZE, rounding_mode="floor")
        a1 = flat.remainder(SLOT1_SIZE)
        return th.stack([a0, a1], dim=1)

    def log_prob(self, actions: th.Tensor) -> th.Tensor:
        assert self._logits0 is not None and self._logits1 is not None
        actions = actions.view(-1, 2)
        a0 = actions[:, 0]
        a1 = actions[:, 1]
        dist0 = self._dist0()
        lp0 = dist0.log_prob(a0)
        lp1 = self._dist1_selected(a0).log_prob(a1)
        return lp0 + lp1

    def joint_log_probs(self) -> th.Tensor:
        """Return normalized log-probabilities for every legal action pair.

        The tensor has shape ``[batch, slot0, slot1]`` and uses ``-inf`` for
        illegal pairs.  Keeping this operation on the distribution makes it
        possible to compare a PPO actor with a frozen BC anchor without
        expanding each slot-B candidate into a separate batch row.
        """
        assert self._logits0 is not None and self._logits1 is not None
        dist0 = self._dist0()
        if self._conditioned_logits1 is None:
            logits1 = self._logits1[:, None, :].expand(-1, SLOT0_SIZE, -1)
        else:
            logits1 = self._conditioned_logits1
        masks1 = self._all_joint_masks1()
        huge_neg = th.tensor(-1e8, dtype=logits1.dtype, device=logits1.device)
        masked_logits1 = th.where(masks1, logits1, huge_neg)
        log_probs1 = th.log_softmax(masked_logits1, dim=2)
        tiny = th.finfo(dist0.probs.dtype).tiny
        log_probs0 = th.log(dist0.probs.clamp_min(tiny))
        joint = log_probs0[:, :, None] + log_probs1
        legal = masks1
        if self._mask0 is not None:
            legal = legal & self._mask0[:, :, None]
        return th.where(legal, joint, th.full_like(joint, -th.inf))

    def entropy(self) -> th.Tensor:
        assert self._logits0 is not None and self._logits1 is not None
        dist0 = self._dist0()
        h0 = dist0.entropy()
        if self._conditioned_logits1 is None:
            logits1 = self._logits1[:, None, :].expand(-1, SLOT0_SIZE, -1)
        else:
            logits1 = self._conditioned_logits1
        masks1 = self._all_joint_masks1()
        huge_neg = th.tensor(-1e8, dtype=logits1.dtype, device=logits1.device)
        masked_logits = th.where(masks1, logits1, huge_neg)
        log_probs1 = th.log_softmax(masked_logits, dim=2)
        probs1 = th.softmax(masked_logits, dim=2)
        terms = th.where(masks1, probs1 * log_probs1, th.zeros_like(probs1))
        conditional_h1 = -terms.sum(dim=2)
        h1 = (dist0.probs * conditional_h1).sum(dim=1)
        return h0 + h1


class VGCFeaturesExtractor(BaseFeaturesExtractor):
    """BC Transformer trunk (pooled CLS embedding)."""

    def __init__(
        self,
        observation_space: spaces.Space,
        features_dim: int = 256,
        bc_model_path: str | Path | None = None,
    ):
        path = Path(bc_model_path or BC_MODEL_PATH)
        if path.is_file():
            cloner = load_model(path, device="cpu")
            # PPO consumes observations produced by the same process-global
            # tokenizer as BC/live inference.  Typed/mechanics checkpoints
            # must therefore fail closed when a trainer or evaluator forgot
            # to activate their recorded representation contract.
            assert_runtime_feature_contract(
                cloner,
                context=f"PPO seed checkpoint {path.resolve()}",
            )
        else:
            cloner = VGCBehaviorCloner()
        if cloner.action_space != "doubles":
            raise ValueError(
                f"Doubles PPO requires a doubles BC checkpoint, got {cloner.action_space!r}"
            )
        super().__init__(observation_space, cloner.config.d_model)
        self.cloner = cloner
        self._obs_shape = (STACKED_N_TOKENS, N_FIELDS)

    def _obs_to_tokens(self, obs: th.Tensor) -> th.Tensor:
        if obs.dim() == 2:
            obs = obs.unsqueeze(0)
        if obs.shape[-1] == STACKED_N_TOKENS * N_FIELDS:
            obs = obs.view(obs.shape[0], STACKED_N_TOKENS, N_FIELDS)
        return obs.round().long().clamp(min=0)

    def forward(self, observations: th.Tensor) -> th.Tensor:
        token_ids = self._obs_to_tokens(observations)
        # Keep BC and PPO on the exact same encoder path. This is important
        # for positional/temporal embeddings and future representation changes.
        return self.cloner.encode_state(token_ids)


class VGCBehaviorMaskablePolicy(MaskableActorCriticPolicy):
    """BC dual-head actor with sequential joint-legal action sampling."""

    def __init__(
        self,
        *args: Any,
        bc_model_path: str | Path | None = None,
        **kwargs: Any,
    ):
        self._bc_model_path = bc_model_path or BC_MODEL_PATH
        if "features_extractor_kwargs" not in kwargs:
            kwargs["features_extractor_kwargs"] = {}
        kwargs["features_extractor_kwargs"].setdefault(
            "bc_model_path", str(self._bc_model_path)
        )
        if "net_arch" not in kwargs:
            kwargs["net_arch"] = dict(pi=[], vf=[64, 64])
        # SB3's default orthogonal initialization recursively rewrites the
        # pretrained feature extractor after it loads the BC checkpoint.
        kwargs.setdefault("ortho_init", False)
        if "features_extractor_class" not in kwargs:
            kwargs["features_extractor_class"] = VGCFeaturesExtractor
        super().__init__(*args, **kwargs)
        self.action_dist = VGCSequentialMaskableDistribution()

    def set_training_mode(self, mode: bool) -> None:
        """Keep the pretrained Transformer deterministic during PPO updates.

        PPO compares rollout log probabilities with probabilities recomputed
        during optimization.  Rollouts run in evaluation mode, so enabling the
        BC Transformer's dropout for optimization creates an artificial KL
        divergence before any parameters have changed.  Evaluation mode only
        disables stochastic layers; gradients still flow through the cloner.
        """
        super().set_training_mode(mode)
        self.features_extractor.cloner.eval()

    def _get_action_dist_from_latent(self, latent_pi: th.Tensor) -> VGCSequentialMaskableDistribution:
        cloner = self.features_extractor.cloner
        logits0 = cloner.slot0_logits_from_pooled(latent_pi)
        logits1 = cloner.slot1_logits_from_pooled(latent_pi)
        action_logits = th.cat([logits0, logits1], dim=1)
        conditioned = (
            cloner.all_conditioned_slot1_logits(latent_pi)
            if cloner.config.slot1_conditioned
            else None
        )
        return self.action_dist.proba_distribution(
            action_logits=action_logits,
            conditioned_slot1_logits=conditioned,
        )


def init_bc_actor_weights(
    policy: VGCBehaviorMaskablePolicy,
    model_path: Path | str = BC_MODEL_PATH,
) -> None:
    """Load BC checkpoint into the policy feature extractor / actor heads."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(f"BC model not found: {path}")
    bc = load_model(path, device="cpu")
    policy.features_extractor.cloner.load_state_dict(bc.state_dict())


def is_joint_legal(
    mask0: np.ndarray,
    mask1_base: np.ndarray,
    a0: int,
    a1: int,
    *,
    force_switch: bool = False,
) -> bool:
    """Check whether (a0, a1) is legal under sequential joint masking."""
    from src.doubles.battle.move_order import apply_joint_slot1_mask_numpy

    if not (0 <= a0 < ACTION_SIZE and 0 <= a1 < ACTION_SIZE):
        return False
    if not mask0[a0]:
        return False
    mask1 = apply_joint_slot1_mask_numpy(
        mask1_base, a0_canonical=a0, force_switch=force_switch
    )
    return bool(mask1[a1])
