"""Trained-model policies for the live CV battle loop.

Two thin wrappers turn raw model outputs into the action shapes the
``ActionExecutor`` expects:

* :class:`BCPolicy` -- the per-turn BC transformer. Doubles scores every legal
  action pair (normalized autoregressive scoring for V2b); singles returns one
  masked canonical index.
* :class:`PreviewPolicy` -- the team-preview model. Returns the 1-based roster
  slots to bring (2 leads + 2 back for doubles, 1 lead + back for singles BSS).

Both are defensive: a model failure falls back to a deterministic action that
is legal under validated masks. Missing, malformed, or contradictory masks are
hard faults; live control must skip the turn rather than infer unmasked or emit
``pass`` for a living Pokémon.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from poke_env.data import to_id_str

from src.core.model.preview_model import (
    load_preview_model,
    predict_singles_preview_slots,
    rank_doubles_preview_slots,
    species_ids_from_teams,
)
from src.core.model.transformer_bot import (
    SINGLES_ACTION_SIZE,
    assert_runtime_feature_contract,
    load_model,
)
from src.doubles.rl.ppo_compat import load_maskable_ppo
from src.doubles.battle.joint_action_scorer import (
    JointActionSelection,
    rank_autoregressive_legal_joint_actions,
    score_additive_legal_joint_actions,
    score_autoregressive_legal_joint_actions,
)
from src.doubles.battle.move_order import apply_joint_slot1_mask_numpy
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.doubles.data.log_action_mask import pick_masked_argmax
from src.cv_bridge.control_faults import (
    ControlFault,
    FaultDisposition,
    FaultDomain,
    FaultSeverity,
)

Action = int | tuple[int, int]
Masks = dict[str, np.ndarray] | None


class PolicyDecisionError(ControlFault):
    """A fail-closed policy fault that must prevent live action submission."""

    def __init__(self, code: str, message: str):
        mask_codes = {
            "missing_masks",
            "missing_mask_slot",
            "invalid_mask_shape",
            "empty_mask",
            "no_legal_joint_action",
        }
        super().__init__(
            code=str(code),
            message=str(message),
            domain=FaultDomain.MASK if code in mask_codes else FaultDomain.POLICY,
            severity=FaultSeverity.FATAL,
            disposition=FaultDisposition.SKIP_DECISION,
        )


def _validated_mask(
    masks: Masks,
    key: str,
    *,
    expected_size: int,
) -> np.ndarray:
    if masks is None:
        raise PolicyDecisionError("missing_masks", "policy masks are unavailable")
    if key not in masks or masks[key] is None:
        raise PolicyDecisionError("missing_mask_slot", f"policy mask {key!r} is unavailable")
    raw = np.asarray(masks[key])
    if raw.ndim != 1 or raw.size != int(expected_size):
        raise PolicyDecisionError(
            "invalid_mask_shape",
            f"policy mask {key!r} has shape {raw.shape}; expected ({expected_size},)",
        )
    mask = raw.astype(bool, copy=True)
    if not bool(mask.any()):
        raise PolicyDecisionError(
            "empty_mask",
            f"policy mask {key!r} contains no legal actions",
        )
    return mask


def _validated_doubles_masks(masks: Masks) -> dict[str, np.ndarray]:
    return {
        "slot_a": _validated_mask(masks, "slot_a", expected_size=ACTION_SIZE),
        "slot_b": _validated_mask(masks, "slot_b", expected_size=ACTION_SIZE),
    }


def _first_legal_joint(masks: dict[str, np.ndarray]) -> tuple[int, int]:
    mask_a = masks["slot_a"]
    mask_b = masks["slot_b"]
    force_switch = BCPolicy._infer_force_switch(mask_a, mask_b)
    for a0 in np.flatnonzero(mask_a):
        legal_b = apply_joint_slot1_mask_numpy(
            mask_b,
            a0_canonical=int(a0),
            force_switch=force_switch,
        )
        indices_b = np.flatnonzero(legal_b)
        if indices_b.size:
            return int(a0), int(indices_b[0])
    raise PolicyDecisionError(
        "no_legal_joint_action",
        "slot masks contain no jointly legal doubles action",
    )


class BCPolicy:
    """Per-turn policy backed by the trained BC transformer checkpoint."""

    def __init__(self, model_path: Path | str, *, device: str = "cpu"):
        self.device = device
        self.model_path = Path(model_path).resolve()
        self.model = load_model(self.model_path, device=device)
        # CV live inference uses the process-global tokenizer settings. Fail
        # early if they do not match a contract-bearing checkpoint instead of
        # silently feeding legacy/hash IDs into a typed model.
        assert_runtime_feature_contract(
            self.model,
            context=f"live checkpoint {self.model_path}",
        )
        self.model.eval()
        self.is_singles = self.model.action_space == "singles"
        self.model_sha256 = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        self.last_fault: dict[str, object] | None = None

    def __call__(
        self,
        obs: np.ndarray,
        masks: Masks,
        *,
        roster_species: list[str] | tuple[str, ...] | None = None,
    ) -> Action:
        """Choose an action, optionally with the tracker’s ordered roster.

        Semantic candidates need the six-slot team-preview order to resolve
        switch actions 1–6.  Flat checkpoints ignore this context, so the
        argument remains optional for compatibility with existing callers.
        """
        self.last_fault = None
        if self.is_singles:
            validated: dict[str, np.ndarray] = {
                "slot_a": _validated_mask(
                    masks,
                    "slot_a",
                    expected_size=SINGLES_ACTION_SIZE,
                )
            }
            fallback: Action = int(np.flatnonzero(validated["slot_a"])[0])
        else:
            validated = _validated_doubles_masks(masks)
            fallback = _first_legal_joint(validated)
        try:
            selected = self._select(obs, validated, roster_species=roster_species)
            self._assert_legal_selection(selected, validated)
            return selected
        except PolicyDecisionError:
            raise
        except Exception as exc:
            self.last_fault = {
                "code": "model_inference_error",
                "error": repr(exc),
                "fallback_action": (
                    list(fallback) if isinstance(fallback, tuple) else fallback
                ),
            }
            print(
                f"[POLICY] inference failed ({exc!r}); using legal fallback {fallback}"
            )
            return fallback

    def _assert_legal_selection(
        self,
        action: Action,
        masks: dict[str, np.ndarray],
    ) -> None:
        if self.is_singles:
            index = int(action)
            if not 0 <= index < masks["slot_a"].size or not masks["slot_a"][index]:
                raise RuntimeError(f"model selected illegal singles action {index}")
            return
        if not isinstance(action, tuple) or len(action) != 2:
            raise RuntimeError(f"model returned invalid doubles action shape: {action!r}")
        a0, a1 = int(action[0]), int(action[1])
        if not 0 <= a0 < ACTION_SIZE or not masks["slot_a"][a0]:
            raise RuntimeError(f"model selected illegal slot-A action {a0}")
        legal_b = apply_joint_slot1_mask_numpy(
            masks["slot_b"],
            a0_canonical=a0,
            force_switch=BCPolicy._infer_force_switch(
                masks["slot_a"], masks["slot_b"]
            ),
        )
        if not 0 <= a1 < ACTION_SIZE or not legal_b[a1]:
            raise RuntimeError(f"model selected illegal slot-B action {a1} after {a0}")

    def _select(
        self,
        obs: np.ndarray,
        masks: Masks,
        *,
        roster_species: list[str] | tuple[str, ...] | None = None,
    ) -> Action:
        x = torch.as_tensor(np.asarray(obs), dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.no_grad():
            if self.is_singles:
                logits = self.model(x)[0]
                return self._masked_argmax(
                    logits,
                    masks.get("slot_a") if masks else None,
                )
            if bool(
                getattr(getattr(self.model, "config", None), "semantic_actions", False)
            ):
                # The CV bridge receives the token observation and masks plus
                # the tracker-owned ordered six-slot roster.  The typed token
                # frame resolves active species/moves; the explicit roster is
                # what makes switch IDs 5 and 6 unambiguous.
                from src.doubles.data.semantic_action import (
                    semantic_candidate_feature_tensors,
                )

                vocab_path = getattr(self.model, "semantic_vocab_path", None)
                f0, s0, m0 = semantic_candidate_feature_tensors(
                    x[0],
                    actor_slot=0,
                    vocab_path=vocab_path,
                    roster_species=roster_species,
                )
                f1, s1, m1 = semantic_candidate_feature_tensors(
                    x[0],
                    actor_slot=1,
                    vocab_path=vocab_path,
                    roster_species=roster_species,
                )
                features0 = torch.from_numpy(f0).to(self.device).unsqueeze(0)
                features1 = torch.from_numpy(f1).to(self.device).unsqueeze(0)
                species0 = torch.from_numpy(s0).to(self.device).unsqueeze(0)
                moves0 = torch.from_numpy(m0).to(self.device).unsqueeze(0)
                species1 = torch.from_numpy(s1).to(self.device).unsqueeze(0)
                moves1 = torch.from_numpy(m1).to(self.device).unsqueeze(0)
                pooled = self.model.encode_state(x)
                if bool(getattr(self.model.config, "semantic_residual", False)):
                    # Residual checkpoints expose the same public forward
                    # contract as training: flat logits plus alpha times the
                    # candidate logits.  Keep the flat prior in the deployed
                    # joint decoder rather than silently selecting only the
                    # semantic replacement head.
                    logits0, logits1 = self.model(
                        x,
                        semantic_features0=features0,
                        semantic_features1=features1,
                        semantic_species_ids0=species0,
                        semantic_move_ids0=moves0,
                        semantic_species_ids1=species1,
                        semantic_move_ids1=moves1,
                    )
                    conditional_logits1 = self.model.all_conditioned_policy_slot1_logits(
                        pooled,
                        features1,
                        species_ids1=species1,
                        move_ids1=moves1,
                    )
                    # The conditional tensor is used by the legal joint
                    # scorer; ``logits1`` remains useful for callers that do
                    # not provide both masks.
                    policy = None
                else:
                    policy = self.model.semantic_policy
                    if policy is None:
                        raise RuntimeError("Semantic checkpoint has no semantic policy")
                    logits0 = policy.slot0(
                        pooled, features0, species_ids=species0, move_ids=moves0
                    )
                    logits1 = policy.slot1(
                        pooled, features1, species_ids=species1, move_ids=moves1
                    )
                    conditional_logits1 = self.model.all_conditioned_semantic_slot1_logits(
                        pooled,
                        features1,
                        species_ids1=species1,
                        move_ids1=moves1,
                    )
            elif bool(getattr(getattr(self.model, "config", None), "slot1_conditioned", False)):
                pooled = self.model.encode_state(x)
                logits0 = self.model.slot0_logits_from_pooled(pooled)
                conditional_logits1 = self.model.all_conditioned_slot1_logits(pooled)
                logits1 = None
            else:
                logits0, logits1 = self.model(x)
                conditional_logits1 = None

        if self.is_singles:
            raise AssertionError("Singles inference should return inside no_grad")

        mask_a = masks.get("slot_a") if masks else None
        mask_b = masks.get("slot_b") if masks else None
        force_switch = self._infer_force_switch(mask_a, mask_b)

        if conditional_logits1 is not None:
            row0 = logits0[0]
            rows1 = conditional_logits1[0]
            if mask_a is None or mask_b is None:
                ca0 = self._masked_argmax(row0, mask_a)
                row1 = rows1[ca0]
                if mask_b is not None:
                    mask_b = apply_joint_slot1_mask_numpy(
                        mask_b,
                        a0_canonical=ca0,
                        force_switch=force_switch,
                    )
                return ca0, self._masked_argmax(row1, mask_b)
            selected = score_autoregressive_legal_joint_actions(
                row0,
                lambda a0: rows1[a0],
                mask_a,
                lambda a0: apply_joint_slot1_mask_numpy(
                    mask_b,
                    a0_canonical=a0,
                    force_switch=force_switch,
                ),
            )
            return selected.actions

        assert logits1 is not None
        if mask_a is None or mask_b is None:
            ca0 = self._masked_argmax(logits0[0], mask_a)
            if mask_b is not None:
                mask_b = apply_joint_slot1_mask_numpy(
                    mask_b,
                    a0_canonical=ca0,
                    force_switch=force_switch,
                )
            return ca0, self._masked_argmax(logits1[0], mask_b)

        selected = score_additive_legal_joint_actions(
            logits0[0],
            logits1[0],
            mask_a,
            lambda a0: apply_joint_slot1_mask_numpy(
                mask_b, a0_canonical=a0, force_switch=force_switch
            ),
        )
        return selected.actions

    @staticmethod
    def _infer_force_switch(
        mask_a: np.ndarray | None,
        mask_b: np.ndarray | None,
    ) -> bool:
        """Infer decision kind from the same masks supplied to inference."""
        if mask_a is None or mask_b is None:
            return False
        a = np.asarray(mask_a, dtype=bool)
        b = np.asarray(mask_b, dtype=bool)
        if a.ndim != 1 or b.ndim != 1 or len(a) < 8 or len(b) < 8:
            return False
        return bool(not a[7:].any() or not b[7:].any())

    def contract_metadata(self) -> dict[str, object]:
        """Serializable checkpoint and decoder identity for live artifacts."""
        conditioned = bool(
            getattr(getattr(self.model, "config", None), "slot1_conditioned", False)
        )
        semantic = bool(
            getattr(getattr(self.model, "config", None), "semantic_actions", False)
        )
        residual = bool(
            getattr(getattr(self.model, "config", None), "semantic_residual", False)
        )
        return {
            "policy_kind": "bc",
            "checkpoint": str(self.model_path),
            "checkpoint_sha256": self.model_sha256,
            "action_space": self.model.action_space,
            "slot1_conditioned": conditioned,
            "semantic_actions": semantic,
            "semantic_residual": residual,
            "decoder": (
                "semantic_residual_autoregressive_joint_map"
                if residual
                else "semantic_autoregressive_joint_map"
                if semantic
                else "normalized_autoregressive_joint_map"
                if conditioned
                else "additive_legal_joint_map"
            ),
            "semantic_contract": getattr(self.model, "semantic_contract", None),
            "feature_contract": getattr(self.model, "feature_contract", None),
            "feature_contract_sha256": getattr(
                self.model, "feature_contract_sha256", None
            ),
        }

    def rank_joint_actions(
        self,
        obs: np.ndarray,
        masks: Masks,
        *,
        top_k: int,
        roster_species: list[str] | tuple[str, ...] | None = None,
    ) -> list[JointActionSelection]:
        """Return legal joint actions under the exact BC decoder.

        The live shadow selector uses this method to construct its bounded
        candidate surface.  Keeping ranking here (rather than reimplementing
        logits in the adapter) makes the comparator top-1 assertion explicit
        and guarantees that candidate generation and ordinary BC inference use
        identical conditioning, masks, and tie-breaking.
        """
        if self.is_singles:
            raise PolicyDecisionError(
                "wrong_action_space", "joint action ranking requires a doubles checkpoint"
            )
        validated = _validated_doubles_masks(masks)
        x = torch.as_tensor(
            np.asarray(obs), dtype=torch.long, device=self.device
        ).unsqueeze(0)
        with torch.no_grad():
            config = getattr(self.model, "config", None)
            semantic = bool(getattr(config, "semantic_actions", False))
            conditioned = bool(getattr(config, "slot1_conditioned", False))
            conditional_logits1: torch.Tensor | None = None
            if semantic:
                from src.doubles.data.semantic_action import (
                    semantic_candidate_feature_tensors,
                )

                vocab_path = getattr(self.model, "semantic_vocab_path", None)
                f0, s0, m0 = semantic_candidate_feature_tensors(
                    x[0],
                    actor_slot=0,
                    vocab_path=vocab_path,
                    roster_species=roster_species,
                )
                f1, s1, m1 = semantic_candidate_feature_tensors(
                    x[0],
                    actor_slot=1,
                    vocab_path=vocab_path,
                    roster_species=roster_species,
                )
                features0 = torch.from_numpy(f0).to(self.device).unsqueeze(0)
                features1 = torch.from_numpy(f1).to(self.device).unsqueeze(0)
                species0 = torch.from_numpy(s0).to(self.device).unsqueeze(0)
                moves0 = torch.from_numpy(m0).to(self.device).unsqueeze(0)
                species1 = torch.from_numpy(s1).to(self.device).unsqueeze(0)
                moves1 = torch.from_numpy(m1).to(self.device).unsqueeze(0)
                pooled = self.model.encode_state(x)
                if bool(getattr(config, "semantic_residual", False)):
                    logits0, _ = self.model(
                        x,
                        semantic_features0=features0,
                        semantic_features1=features1,
                        semantic_species_ids0=species0,
                        semantic_move_ids0=moves0,
                        semantic_species_ids1=species1,
                        semantic_move_ids1=moves1,
                    )
                    conditional_logits1 = self.model.all_conditioned_policy_slot1_logits(
                        pooled,
                        features1,
                        species_ids1=species1,
                        move_ids1=moves1,
                    )
                else:
                    policy = self.model.semantic_policy
                    if policy is None:
                        raise RuntimeError("Semantic checkpoint has no semantic policy")
                    logits0 = policy.slot0(
                        pooled, features0, species_ids=species0, move_ids=moves0
                    )
                    conditional_logits1 = self.model.all_conditioned_semantic_slot1_logits(
                        pooled,
                        features1,
                        species_ids1=species1,
                        move_ids1=moves1,
                    )
            elif conditioned:
                pooled = self.model.encode_state(x)
                logits0 = self.model.slot0_logits_from_pooled(pooled)
                conditional_logits1 = self.model.all_conditioned_slot1_logits(pooled)
            else:
                logits0, logits1 = self.model(x)

        force_switch = self._infer_force_switch(
            validated["slot_a"], validated["slot_b"]
        )
        mask_a = validated["slot_a"]
        mask_b = validated["slot_b"]
        if conditional_logits1 is not None:
            return rank_autoregressive_legal_joint_actions(
                logits0[0],
                lambda a0: conditional_logits1[0, a0],
                mask_a,
                lambda a0: apply_joint_slot1_mask_numpy(
                    mask_b, a0_canonical=a0, force_switch=force_switch
                ),
                top_k=top_k,
            )
        # Legacy flat checkpoints use the additive independent-slot decoder;
        # preserve that exact behavior for candidate generation.
        if top_k == 1:
            selected = score_additive_legal_joint_actions(
                logits0[0],
                logits1[0],
                mask_a,
                lambda a0: apply_joint_slot1_mask_numpy(
                    mask_b, a0_canonical=a0, force_switch=force_switch
                ),
            )
            return [selected] if selected.legal_pair_count else []
        # The scorer has a top-1 primitive only for the additive case.  Rank
        # the complete legal surface deterministically without altering logits.
        rows: list[JointActionSelection] = []
        for a0 in np.flatnonzero(mask_a):
            legal_b = apply_joint_slot1_mask_numpy(
                mask_b, a0_canonical=int(a0), force_switch=force_switch
            )
            for a1 in np.flatnonzero(legal_b):
                rows.append(
                    JointActionSelection(
                        int(a0),
                        int(a1),
                        float((logits0[0, int(a0)] + logits1[0, int(a1)]).item()),
                        int(legal_b.sum()),
                    )
                )
        rows.sort(key=lambda item: (-item.score, item.action0, item.action1))
        return rows[: max(1, int(top_k))]

    @staticmethod
    def _masked_argmax(logits: torch.Tensor, mask: np.ndarray | None) -> int:
        if mask is None:
            raise PolicyDecisionError("missing_mask_slot", "masked argmax requires a mask")
        return pick_masked_argmax(logits, mask)


class PPOPolicy:
    """Deterministic live wrapper for the same MaskablePPO policy used in eval."""

    def __init__(self, model_path: Path | str, *, device: str = "cpu"):
        self.device = device
        self.model_path = Path(model_path).resolve()
        self.model = load_maskable_ppo(self.model_path, device=device)
        assert_runtime_feature_contract(
            self.model.policy.features_extractor.cloner,
            context=f"live PPO checkpoint {self.model_path}",
        )
        self.model_sha256 = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        self.is_singles = False
        self.last_fault: dict[str, object] | None = None

    def __call__(self, obs: np.ndarray, masks: Masks) -> tuple[int, int]:
        self.last_fault = None
        validated = _validated_doubles_masks(masks)
        fallback = _first_legal_joint(validated)
        try:
            mask_a = validated["slot_a"]
            mask_b = validated["slot_b"]
            action, _ = self.model.predict(
                np.asarray(obs, dtype=np.float32),
                deterministic=True,
                action_masks=np.concatenate([mask_a, mask_b]),
            )
            pair = np.asarray(action, dtype=np.int64).reshape(2)
            selected = (int(pair[0]), int(pair[1]))
            BCPolicy._assert_legal_selection(self, selected, validated)
            return selected
        except PolicyDecisionError:
            raise
        except Exception as exc:
            self.last_fault = {
                "code": "model_inference_error",
                "error": repr(exc),
                "fallback_action": list(fallback),
            }
            print(
                f"[POLICY] PPO inference failed ({exc!r}); using legal fallback {fallback}"
            )
            return fallback

    def rank_joint_actions(
        self,
        obs: np.ndarray,
        masks: Masks,
        *,
        top_k: int,
    ) -> list[JointActionSelection]:
        """Rank legal pairs with the same normalized decoder as PPO inference."""
        mask_a = self._normalized_mask(masks, "slot_a")
        mask_b = self._normalized_mask(masks, "slot_b")

        policy = self.model.policy
        obs_t = torch.as_tensor(
            np.asarray(obs), dtype=torch.float32, device=policy.device
        ).unsqueeze(0)
        with torch.no_grad():
            features = policy.extract_features(obs_t)
            latent_pi, _ = policy.mlp_extractor(features)
            cloner = policy.features_extractor.cloner
            logits0 = cloner.slot0_logits_from_pooled(latent_pi)[0]
            if bool(cloner.config.slot1_conditioned):
                logits1 = cloner.all_conditioned_slot1_logits(latent_pi)[0]
            else:
                base = cloner.slot1_logits_from_pooled(latent_pi)[0]
                logits1 = base[None, :].expand(logits0.shape[0], -1)

        force_switch = BCPolicy._infer_force_switch(mask_a, mask_b)
        return rank_autoregressive_legal_joint_actions(
            logits0,
            lambda a0: logits1[a0],
            mask_a,
            lambda a0: apply_joint_slot1_mask_numpy(
                mask_b,
                a0_canonical=a0,
                force_switch=force_switch,
            ),
            top_k=top_k,
        )

    @staticmethod
    def _normalized_mask(masks: Masks, key: str) -> np.ndarray:
        return _validated_mask(masks, key, expected_size=ACTION_SIZE)

    def contract_metadata(self) -> dict[str, object]:
        cloner = self.model.policy.features_extractor.cloner
        return {
            "policy_kind": "ppo",
            "checkpoint": str(self.model_path),
            "checkpoint_sha256": self.model_sha256,
            "action_space": "doubles",
            "slot1_conditioned": bool(cloner.config.slot1_conditioned),
            "decoder": "normalized_autoregressive_joint_map",
            "deterministic": True,
            "feature_contract": getattr(cloner, "feature_contract", None),
            "feature_contract_sha256": getattr(
                cloner, "feature_contract_sha256", None
            ),
        }


class PreviewPolicy:
    """Team-preview policy backed by the trained TeamPreviewModel checkpoint."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        battle_format: str = "doubles",
        device: str = "cpu",
        pick_count: int | None = None,
    ):
        self.device = device
        self.battle_format = battle_format
        self.pick_count = pick_count
        self.model = load_preview_model(Path(model_path), device=device)
        self.last_diagnostics: dict[str, object] = {}

    def __call__(self, ally_team: list[str], enemy_team: list[str]) -> list[int]:
        # Keep the full 6-length lists (incl. "unknown") so returned slot indices
        # line up 1:1 with the physical roster_slot_N tap coordinates.
        ally = [to_id_str(s) for s in ally_team]
        enemy = [to_id_str(s) for s in enemy_team]
        if self.battle_format == "singles":
            return predict_singles_preview_slots(
                self.model, ally, enemy, device=self.device, n_brought=self.pick_count or 3
            )
        self.model.eval()
        x = species_ids_from_teams(ally, enemy).to(self.device)
        with torch.no_grad():
            lead_logits, brought_logits = self.model(x)
        ranked = rank_doubles_preview_slots(
            lead_logits[0], brought_logits[0], top_k=3
        )
        best = ranked[0]
        self.last_diagnostics = {
            "slots": list(best.slots),
            "score": best.score,
            "margin_to_second": (
                best.score - ranked[1].score if len(ranked) > 1 else None
            ),
            "top_configurations": [
                {"slots": list(row.slots), "score": row.score} for row in ranked
            ],
            "unknown_ally_slots": [
                index + 1
                for index, species in enumerate(ally)
                if species in {"", "unknown", "none"}
            ],
            "unknown_enemy_slots": [
                index + 1
                for index, species in enumerate(enemy)
                if species in {"", "unknown", "none"}
            ],
        }
        return list(best.slots)
