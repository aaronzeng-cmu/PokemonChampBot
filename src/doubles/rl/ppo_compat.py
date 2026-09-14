"""Compatibility helpers for loading PPO checkpoints across policy revisions.

The V3 feature extractor added a small set of temporal embedding parameters.
Older league checkpoints therefore have a policy state dict that is missing
those keys, and their optimizer state has a smaller parameter group.  SB3 can
already fall back to a non-exact policy load for the former, but it still
attempts to restore the incompatible optimizer for the latter.  This module
keeps that compatibility behavior local and opt-in while preserving normal
exact loading for current checkpoints.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch as th
import torch.nn.functional as F
from gymnasium import spaces
from sb3_contrib import MaskablePPO
from stable_baselines3.common.utils import explained_variance

from src.doubles.rl.custom_policy import VGCSequentialMaskableDistribution
from src.core.model.transformer_bot import load_model


class LegacyCompatibleMaskablePPO(MaskablePPO):
    """MaskablePPO variant that skips stale optimizer state on fallback loads."""

    def set_parameters(
        self,
        load_path_or_dict: str | dict[str, Any],
        exact_match: bool = True,
        device: str = "auto",
    ) -> None:
        # BaseAlgorithm.load first tries an exact load, then retries with
        # ``exact_match=False`` when a policy revision is missing parameters.
        # In that fallback path, restoring an optimizer with an old parameter
        # group is unsafe and raises before inference can start.  Policy
        # weights are still loaded; the optimizer is only needed for training.
        if not exact_match and isinstance(load_path_or_dict, dict):
            load_path_or_dict = dict(load_path_or_dict)
            load_path_or_dict.pop("policy.optimizer", None)
        super().set_parameters(
            load_path_or_dict,
            exact_match=exact_match,
            device=device,
        )


class StabilizedMaskablePPO(LegacyCompatibleMaskablePPO):
    """MaskablePPO with a short critic warm-up and optional BC KL anchor.

    The default PPO implementation is unchanged unless one of these controls
    is enabled.  During warm-up, actor/shared representation parameters are
    frozen while the value head learns the reward scale.  The optional anchor
    regularizes the full masked joint distribution against the immutable BC
    checkpoint, rather than only the sampled action.
    """

    def __init__(
        self,
        *args: Any,
        anchor_model_path: str | Path | None = None,
        anchor_kl_coef: float = 0.0,
        anchor_kl_budget: float | None = None,
        anchor_kl_adapt_rate: float = 0.0,
        critic_warmup_updates: int = 0,
        actor_lr_scale: float = 1.0,
        critic_lr_scale: float = 1.0,
        critic_extra_epochs: int = 0,
        critic_only: bool = False,
        **kwargs: Any,
    ) -> None:
        self.anchor_model_path = (
            str(Path(anchor_model_path).resolve())
            if anchor_model_path is not None
            else None
        )
        self.anchor_kl_coef = float(anchor_kl_coef)
        self.anchor_kl_budget = (
            None if anchor_kl_budget is None else float(anchor_kl_budget)
        )
        self.anchor_kl_adapt_rate = float(anchor_kl_adapt_rate)
        self._anchor_kl_coef_current = float(anchor_kl_coef)
        self._last_anchor_kl = 0.0
        self._anchor_kl_budget_exceeded = False
        self.critic_warmup_updates = int(critic_warmup_updates)
        self.actor_lr_scale = float(actor_lr_scale)
        self.critic_lr_scale = float(critic_lr_scale)
        self.critic_extra_epochs = int(critic_extra_epochs)
        self.critic_only = bool(critic_only)
        if self.anchor_kl_coef < 0:
            raise ValueError("anchor_kl_coef must be non-negative")
        if self.anchor_kl_budget is not None and self.anchor_kl_budget <= 0:
            raise ValueError("anchor_kl_budget must be positive when supplied")
        if self.anchor_kl_adapt_rate < 0:
            raise ValueError("anchor_kl_adapt_rate must be non-negative")
        if self.critic_warmup_updates < 0:
            raise ValueError("critic_warmup_updates must be non-negative")
        if not 0.0 < self.actor_lr_scale <= 1.0:
            raise ValueError("actor_lr_scale must be in (0, 1]")
        if self.critic_lr_scale <= 0:
            raise ValueError("critic_lr_scale must be positive")
        if self.critic_extra_epochs < 0:
            raise ValueError("critic_extra_epochs must be non-negative")
        self._anchor_model = None
        self._rollout_updates_completed = 0
        self._actor_parameters: list[th.nn.Parameter] = []
        self._critic_parameters: list[th.nn.Parameter] = []
        self._initializing_stabilized = True
        init_setup_model = bool(kwargs.get("_init_setup_model", True))
        super().__init__(*args, **kwargs)
        self._initializing_stabilized = False
        if init_setup_model and hasattr(self, "policy"):
            self._partition_policy_parameters()
            self._configure_optimizer_groups()

    def _setup_model(self) -> None:
        super()._setup_model()
        # BaseAlgorithm.load constructs the policy later with
        # ``_init_setup_model=False`` and then calls this hook after restoring
        # the saved data dictionary. Recreate the two optimizer groups before
        # SB3 restores optimizer state, otherwise Adam rejects the group count.
        if not getattr(self, "_initializing_stabilized", False) and hasattr(self, "policy"):
            self._partition_policy_parameters()
            if self.actor_lr_scale < 1.0 or getattr(self, "critic_lr_scale", 1.0) != 1.0:
                self._configure_optimizer_groups()

    def __getstate__(self) -> dict[str, Any]:
        state = super().__getstate__()
        # The anchor is loaded lazily and must not be serialized into every
        # PPO checkpoint (which would duplicate a 27 MB BC model).
        state["_anchor_model"] = None
        # These lists contain live Parameter objects and must be rebound to the
        # freshly constructed policy when SB3 reloads a checkpoint.
        state["_actor_parameters"] = []
        state["_critic_parameters"] = []
        return state

    def _excluded_save_params(self) -> list[str]:
        excluded = super()._excluded_save_params()
        excluded.extend(("_anchor_model", "_actor_parameters", "_critic_parameters"))
        return excluded

    def _partition_policy_parameters(self) -> None:
        self._actor_parameters = []
        self._critic_parameters = []
        for name, parameter in self.policy.named_parameters():
            if "value_net" in name or name.endswith(".value_net"):
                self._critic_parameters.append(parameter)
            else:
                self._actor_parameters.append(parameter)
        if not self._critic_parameters:
            # Keep the optimizer valid for custom policies that expose a
            # differently named critic; the warm-up then intentionally has no
            # effect rather than freezing every parameter.
            self._critic_parameters = list(self._actor_parameters)

    def _configure_optimizer_groups(self) -> None:
        critic_lr_scale = float(getattr(self, "critic_lr_scale", 1.0))
        if self.actor_lr_scale >= 1.0 and critic_lr_scale == 1.0:
            return
        optimizer = self.policy.optimizer
        base_lr = float(optimizer.param_groups[0].get("lr", self.learning_rate))
        defaults = {
            key: value for key, value in optimizer.defaults.items() if key != "lr"
        }
        groups = [
            {"params": self._actor_parameters, "lr": base_lr * self.actor_lr_scale, "role": "actor"},
            {"params": self._critic_parameters, "lr": base_lr * critic_lr_scale, "role": "critic"},
        ]
        self.policy.optimizer = type(optimizer)(groups, lr=base_lr, **defaults)

    def _apply_parameter_lr_scales(self) -> None:
        """Apply actor/critic multipliers after SB3 updates the base LR."""
        base_lr = float(self.policy.optimizer.param_groups[0].get("lr", 0.0))
        for group in self.policy.optimizer.param_groups:
            if group.get("role") == "actor":
                group["lr"] = base_lr * self.actor_lr_scale
            elif group.get("role") == "critic":
                group["lr"] = base_lr * self.critic_lr_scale

    def _set_actor_trainable(self, enabled: bool) -> None:
        actor_ids = {id(parameter) for parameter in self._actor_parameters}
        for parameter in self.policy.parameters():
            if id(parameter) in actor_ids:
                parameter.requires_grad_(enabled)

    def set_critic_only(self, enabled: bool = True) -> None:
        """Freeze the BC encoder and actor while fitting only the value head.

        The shared Transformer representation is part of the actor contract;
        updating it would make a critic-only diagnostic look stable while
        silently changing actions.  The value network remains trainable, so
        this mode is intentionally conservative and useful for checking
        whether returns contain any learnable signal before unfreezing PPO.
        """

        self.critic_only = bool(enabled)
        if not self._actor_parameters:
            self._partition_policy_parameters()
        self._set_actor_trainable(not self.critic_only)

    def _get_anchor_model(self):
        if self._anchor_model is None and self.anchor_model_path:
            self._anchor_model = load_model(self.anchor_model_path, device=str(self.device))
            self._anchor_model.eval()
            for parameter in self._anchor_model.parameters():
                parameter.requires_grad_(False)
        return self._anchor_model

    def _anchor_joint_log_probs(self, observations: th.Tensor, masks: th.Tensor) -> th.Tensor | None:
        anchor = self._get_anchor_model()
        if anchor is None:
            return None
        extractor = self.policy.features_extractor
        tokens = extractor._obs_to_tokens(observations)
        pooled = anchor.encode_state(tokens)
        logits0 = anchor.slot0_logits_from_pooled(pooled)
        logits1 = anchor.slot1_logits_from_pooled(pooled)
        conditioned = (
            anchor.all_conditioned_slot1_logits(pooled)
            if bool(getattr(anchor.config, "slot1_conditioned", False))
            else None
        )
        action_logits = th.cat([logits0, logits1], dim=1)
        distribution = VGCSequentialMaskableDistribution()
        distribution.proba_distribution(action_logits, conditioned)
        distribution.apply_masking(masks)
        return distribution.joint_log_probs()

    def _anchor_kl(
        self,
        observations: th.Tensor,
        masks: th.Tensor,
        current_distribution: VGCSequentialMaskableDistribution,
    ) -> th.Tensor:
        reference = self._anchor_joint_log_probs(observations, masks)
        if reference is None:
            return th.zeros((), device=observations.device)
        current = current_distribution.joint_log_probs()
        valid = th.isfinite(reference) & th.isfinite(current)
        probabilities = th.where(valid, reference.exp(), th.zeros_like(reference))
        terms = th.where(
            valid,
            probabilities * (reference - current),
            th.zeros_like(reference),
        )
        return terms.sum(dim=(1, 2)).mean()

    def train(self) -> None:
        # Checkpoints created before the stabilization controls were added do
        # not contain the newer attributes.  Keep them loadable while making
        # resumed training use conservative defaults.
        self.critic_lr_scale = float(getattr(self, "critic_lr_scale", 1.0))
        self.critic_extra_epochs = int(getattr(self, "critic_extra_epochs", 0))
        self.critic_only = bool(getattr(self, "critic_only", False))
        self.anchor_kl_budget = getattr(self, "anchor_kl_budget", None)
        self.anchor_kl_adapt_rate = float(getattr(self, "anchor_kl_adapt_rate", 0.0))
        self._anchor_kl_coef_current = float(
            getattr(self, "_anchor_kl_coef_current", getattr(self, "anchor_kl_coef", 0.0))
        )
        if not self._actor_parameters:
            self._partition_policy_parameters()
            if (self.actor_lr_scale < 1.0 or self.critic_lr_scale != 1.0) and not any(
                group.get("role") == "actor"
                for group in self.policy.optimizer.param_groups
            ):
                self._configure_optimizer_groups()
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        self._apply_parameter_lr_scales()
        warmup = self.critic_only or (
            self._rollout_updates_completed < self.critic_warmup_updates
        )
        if warmup:
            self._set_actor_trainable(False)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses: list[float] = []
        pg_losses: list[float] = []
        value_losses: list[float] = []
        clip_fractions: list[float] = []
        approx_kl_divs: list[float] = []
        anchor_kls: list[float] = []
        continue_training = True
        last_loss = th.zeros((), device=self.device)
        for epoch in range(self.n_epochs):
            epoch_kls: list[float] = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()
                values, log_prob, entropy = self.policy.evaluate_actions(
                    rollout_data.observations,
                    actions,
                    action_masks=rollout_data.action_masks,
                )
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()
                pg_losses.append(float(policy_loss.item()))
                clip_fractions.append(float(th.mean((th.abs(ratio - 1) > clip_range).float()).item()))
                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(float(value_loss.item()))
                entropy_loss = -th.mean(entropy) if entropy is not None else th.mean(log_prob)
                entropy_losses.append(float(entropy_loss.item()))
                anchor_kl = th.zeros((), device=values.device)
                if self._anchor_kl_coef_current > 0:
                    current_distribution = self.policy.get_distribution(
                        rollout_data.observations,
                        action_masks=rollout_data.action_masks,
                    )
                    if not isinstance(current_distribution, VGCSequentialMaskableDistribution):
                        raise TypeError("StabilizedMaskablePPO requires the VGC joint distribution")
                    anchor_kl = self._anchor_kl(
                        rollout_data.observations,
                        rollout_data.action_masks,
                        current_distribution,
                    )
                    anchor_kls.append(float(anchor_kl.detach().item()))
                else:
                    anchor_kls.append(0.0)
                last_loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss
                last_loss = last_loss + self._anchor_kl_coef_current * anchor_kl
                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_value = float(approx_kl)
                    approx_kl_divs.append(approx_kl_value)
                    epoch_kls.append(approx_kl_value)
                if self.target_kl is not None and approx_kl_value > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(
                            f"Early stopping at step {epoch} due to reaching max kl: "
                            f"{approx_kl_value:.2f}"
                        )
                    break
                self.policy.optimizer.zero_grad()
                last_loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()
            self._n_updates += 1
            if not continue_training:
                break
        if warmup and not self.critic_only:
            self._set_actor_trainable(True)

        # Additional value-only passes make the critic useful without granting
        # the actor more opportunities to overshoot the frozen BC anchor.
        extra_value_losses: list[float] = []
        if self.critic_extra_epochs > 0 and self._critic_parameters:
            self._set_actor_trainable(False)
            for _ in range(self.critic_extra_epochs):
                for rollout_data in self.rollout_buffer.get(self.batch_size):
                    values = self.policy.predict_values(rollout_data.observations).flatten()
                    extra_value_loss = F.mse_loss(rollout_data.returns, values)
                    self.policy.optimizer.zero_grad()
                    extra_value_loss.backward()
                    th.nn.utils.clip_grad_norm_(self._critic_parameters, self.max_grad_norm)
                    self.policy.optimizer.step()
                    extra_value_losses.append(float(extra_value_loss.detach().item()))
            if not self.critic_only:
                self._set_actor_trainable(True)

        self._rollout_updates_completed += 1
        explained_var = explained_variance(
            self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten()
        )
        self.logger.record("train/entropy_loss", np.mean(entropy_losses) if entropy_losses else 0.0)
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses) if pg_losses else 0.0)
        self.logger.record("train/value_loss", np.mean(value_losses) if value_losses else 0.0)
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs) if approx_kl_divs else 0.0)
        self.logger.record("train/clip_fraction", np.mean(clip_fractions) if clip_fractions else 0.0)
        self.logger.record("train/loss", float(last_loss.detach().item()))
        self.logger.record("train/explained_variance", explained_var)
        mean_anchor_kl = float(np.mean(anchor_kls) if anchor_kls else 0.0)
        self._last_anchor_kl = mean_anchor_kl
        self._anchor_kl_budget_exceeded = bool(
            self.anchor_kl_budget is not None and mean_anchor_kl > float(self.anchor_kl_budget)
        )
        if self.anchor_kl_budget is not None and self.anchor_kl_adapt_rate > 0:
            if self._anchor_kl_budget_exceeded:
                self._anchor_kl_coef_current = max(
                    self._anchor_kl_coef_current * (1.0 + self.anchor_kl_adapt_rate),
                    float(getattr(self, "anchor_kl_coef", 0.0)),
                )
            elif mean_anchor_kl < float(self.anchor_kl_budget) * 0.5:
                self._anchor_kl_coef_current = max(
                    float(getattr(self, "anchor_kl_coef", 0.0)),
                    self._anchor_kl_coef_current / (1.0 + self.anchor_kl_adapt_rate),
                )
        self.logger.record("train/anchor_kl", mean_anchor_kl)
        self.logger.record("train/anchor_kl_coef", self._anchor_kl_coef_current)
        self.logger.record("train/anchor_kl_budget", float(self.anchor_kl_budget or 0.0))
        self.logger.record(
            "train/anchor_kl_budget_exceeded",
            float(self._anchor_kl_budget_exceeded),
        )
        self.logger.record(
            "train/critic_extra_value_loss",
            np.mean(extra_value_losses) if extra_value_losses else 0.0,
        )
        lr_by_role = {
            group.get("role"): float(group.get("lr", 0.0))
            for group in self.policy.optimizer.param_groups
        }
        fallback_lr = lr_by_role.get(None, 0.0)
        self.logger.record("train/actor_lr", lr_by_role.get("actor", fallback_lr))
        self.logger.record("train/critic_lr", lr_by_role.get("critic", fallback_lr))
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)


def load_maskable_ppo(
    checkpoint: str | Path,
    *,
    device: str = "auto",
) -> MaskablePPO:
    """Load a PPO checkpoint, tolerating known legacy policy revisions."""

    # The stabilized subclass is backwards-compatible with the historical
    # one-group optimizer and preserves its train override when a diagnostic
    # checkpoint is resumed.  With all controls at defaults its update math is
    # the same as MaskablePPO's implementation.
    return StabilizedMaskablePPO.load(str(checkpoint), device=device)
