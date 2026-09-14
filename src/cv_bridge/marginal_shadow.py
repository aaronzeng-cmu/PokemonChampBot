"""Fail-closed live shadow adapter for the deployable marginal selector.

The research dense model is joint-action conditioned, but a CV agent cannot see
the opponent's simultaneous choice.  ``MarginalShadowAdapter`` therefore
scores a bounded V3a-led learner surface with the learner-action-only
checkpoint trained on the fixed V3a/MaxDamage mixture.  It is deliberately
shadow-only: callers receive a proposed action and a complete audit trace, but
the adapter never taps or mutates the battle tracker.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

from src.doubles.battle.joint_action_scorer import JointActionSelection
from src.doubles.battle.move_order import apply_joint_slot1_mask_numpy
from src.doubles.data.action_space_spec import ACTION_SIZE
from src.doubles.data.semantic_action import semantic_candidate_feature_tensors
from src.doubles.rl.dense_transition import dense_target_contract_hash
from src.doubles.rl.marginal_dynamics import MarginalUtilityModel


ROOT = Path(__file__).resolve().parents[2]
ADAPTER_ID = "marginal_selector_shadow_v1"
ESTIMATOR_ID = "v3a_marginal_one_step_utility_v1"


@dataclass(frozen=True)
class MarginalShadowGateConfig:
    """A conservative, validation-calibrated controller for selector v1.

    The marginal model is a one-step utility estimator, so it is never allowed
    to replace a confident V3a decision merely because its score is a little
    larger.  The gate is kept as a versioned artifact and is intentionally
    separate from the consumed holdout lock.
    """

    schema_version: int = 1
    min_marginal_gain: float = 0.4
    max_v3a_policy_margin: float = 0.35
    residual_beta: float = 0.25
    low_enemy_hp_threshold: float = 0.35
    no_progress_streak: int = 2
    tactical_only: bool = True
    max_overrides_per_battle: int = 2

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "MarginalShadowGateConfig":
        gates = payload.get("gates") if isinstance(payload.get("gates"), Mapping) else payload
        if not isinstance(gates, Mapping):
            raise ValueError("marginal shadow controller gates must be an object")
        result = cls(
            schema_version=int(payload.get("schema_version", 1)),
            min_marginal_gain=float(gates.get("min_marginal_gain", cls.min_marginal_gain)),
            max_v3a_policy_margin=float(gates.get("max_v3a_policy_margin", cls.max_v3a_policy_margin)),
            residual_beta=float(gates.get("residual_beta", cls.residual_beta)),
            low_enemy_hp_threshold=float(gates.get("low_enemy_hp_threshold", cls.low_enemy_hp_threshold)),
            no_progress_streak=int(gates.get("no_progress_streak", cls.no_progress_streak)),
            tactical_only=bool(gates.get("tactical_only", cls.tactical_only)),
            max_overrides_per_battle=int(gates.get("max_overrides_per_battle", cls.max_overrides_per_battle)),
        )
        if result.schema_version != 1:
            raise ValueError(f"unsupported marginal shadow controller schema: {result.schema_version}")
        if result.min_marginal_gain < 0:
            raise ValueError("min_marginal_gain must be non-negative")
        if result.max_v3a_policy_margin < 0:
            raise ValueError("max_v3a_policy_margin must be non-negative")
        if result.residual_beta < 0:
            raise ValueError("residual_beta must be non-negative")
        if not 0 < result.low_enemy_hp_threshold <= 1:
            raise ValueError("low_enemy_hp_threshold must be in (0, 1]")
        if result.no_progress_streak < 1 or result.max_overrides_per_battle < 1:
            raise ValueError("no_progress_streak and max_overrides_per_battle must be positive")
        return result

    @classmethod
    def load(cls, path: Path) -> tuple["MarginalShadowGateConfig", dict[str, Any]]:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"marginal shadow controller is unreadable: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("marginal shadow controller must be a JSON object")
        return cls.from_payload(payload), dict(payload)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _locked_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _legal_pair(
    pair: tuple[int, int],
    masks: Mapping[str, Any] | None,
    *,
    force_switch: bool,
) -> bool:
    if not masks or masks.get("slot_a") is None or masks.get("slot_b") is None:
        return False
    try:
        mask_a = np.asarray(masks["slot_a"], dtype=bool).reshape(-1)
        mask_b = np.asarray(masks["slot_b"], dtype=bool).reshape(-1)
    except (TypeError, ValueError):
        return False
    a0, a1 = int(pair[0]), int(pair[1])
    if mask_a.size != ACTION_SIZE or mask_b.size != ACTION_SIZE:
        return False
    if not 0 <= a0 < ACTION_SIZE or not bool(mask_a[a0]):
        return False
    legal_b = apply_joint_slot1_mask_numpy(
        mask_b, a0_canonical=a0, force_switch=bool(force_switch)
    )
    return 0 <= a1 < ACTION_SIZE and bool(legal_b[a1])


def _is_switch(pair: tuple[int, int]) -> bool:
    return 1 <= int(pair[0]) <= 6 or 1 <= int(pair[1]) <= 6


def _tokens(obs: Any) -> np.ndarray:
    array = np.asarray(obs, dtype=np.int64)
    if array.ndim == 3:
        array = array[-1]
    if array.ndim != 2:
        raise ValueError(f"observation must be [tokens,fields], got {array.shape}")
    return array


class MarginalShadowAdapter:
    """Score ordinary move candidates and fall back to untouched V3a."""

    adapter_id = ADAPTER_ID

    def __init__(
        self,
        lock_path: Path | str,
        *,
        device: str = "cpu",
        top_k: int = 6,
        max_elapsed_ms: float = 150.0,
        controller_path: Path | str | None = None,
    ) -> None:
        self.lock_path = _locked_path(lock_path)
        self.device = str(device)
        self.top_k = max(1, int(top_k))
        self.max_elapsed_ms = float(max_elapsed_ms)
        if self.max_elapsed_ms <= 0:
            raise ValueError("max_elapsed_ms must be positive")
        self.controller_path = _locked_path(
            controller_path
            if controller_path is not None
            else self.lock_path.parent / "marginal_shadow_controller_v1.json"
        )
        if not self.controller_path.is_file():
            raise FileNotFoundError(
                f"marginal shadow controller is missing: {self.controller_path}"
            )
        self.gate, self.controller_payload = MarginalShadowGateConfig.load(
            self.controller_path
        )
        # Calibration support is a separate safety gate from the tactical
        # thresholds.  A controller with too few validation overrides is
        # useful for shadow diagnostics (we still expose its ungated choice),
        # but it must fail closed as an action policy.
        support_status = str(
            self.controller_payload.get("support_status") or "supported"
        ).casefold()
        self.controller_supported = support_status not in {
            "unsupported",
            "insufficient_support",
            "disabled",
        }
        self.lock = self._load_lock()
        selector = self.lock.get("deployable_selector") or {}
        baseline = self.lock.get("v3a_baseline") or {}
        contracts = self.lock.get("contracts") or {}
        self.selector_path = _locked_path(str(selector.get("path") or ""))
        self.v3a_checkpoint = _locked_path(str(baseline.get("path") or ""))
        self.typed_vocab = _locked_path(str(contracts.get("typed_vocab") or ""))
        self.expected_selector_sha256 = str(selector.get("sha256") or "").lower()
        self.expected_v3a_sha256 = str(baseline.get("sha256") or "").lower()
        self.expected_vocab_sha256 = str(contracts.get("typed_vocab_sha256") or "").lower()
        # The controller is a post-holdout calibration artifact, not a free
        # standing JSON knob.  Bind it to the exact validation manifest and
        # model lineage recorded by the candidate lock so a copied/edited
        # controller cannot silently become a different deployment policy.
        calibration_split = str(
            self.controller_payload.get("calibration_split") or ""
        ).casefold()
        if calibration_split != "validation":
            raise ValueError(
                "marginal shadow controller must be calibrated on validation; "
                f"got split={calibration_split!r}"
            )
        research_reference = self.lock.get("research_reference") or {}
        expected_validation_manifest = str(
            research_reference.get("validation_manifest_sha256") or ""
        ).lower()
        controller_validation_manifest = str(
            self.controller_payload.get("calibration_artifact_manifest_sha256") or ""
        ).lower()
        if (
            expected_validation_manifest
            and controller_validation_manifest != expected_validation_manifest
        ):
            raise ValueError(
                "marginal shadow controller validation artifact does not match "
                "candidate lock"
            )
        report_value = self.controller_payload.get("calibration_report")
        report_hash = str(
            self.controller_payload.get("calibration_report_sha256") or ""
        ).lower()
        if not isinstance(report_value, str) or not report_hash:
            raise ValueError(
                "marginal shadow controller must bind a calibration report hash"
            )
        report_path = _locked_path(report_value)
        if not report_path.is_file() or _sha256(report_path) != report_hash:
            raise ValueError(
                "marginal shadow controller calibration report hash mismatch"
            )
        if (
            str(self.controller_payload.get("selector_checkpoint_sha256") or "").lower()
            != self.expected_selector_sha256
            or str(self.controller_payload.get("v3a_checkpoint_sha256") or "").lower()
            != self.expected_v3a_sha256
        ):
            raise ValueError(
                "marginal shadow controller model lineage does not match candidate lock"
            )
        for name, path, expected in (
            ("selector", self.selector_path, self.expected_selector_sha256),
            ("V3a", self.v3a_checkpoint, self.expected_v3a_sha256),
            ("typed vocabulary", self.typed_vocab, self.expected_vocab_sha256),
        ):
            if not path.is_file():
                raise FileNotFoundError(f"{name} artifact is missing: {path}")
            actual = _sha256(path)
            if not expected or actual != expected:
                raise ValueError(
                    f"{name} hash mismatch: expected {expected}, got {actual}"
                )
        payload = torch.load(self.selector_path, map_location="cpu")
        if not isinstance(payload, Mapping):
            raise ValueError("marginal selector checkpoint must be an object")
        if str(payload.get("target_contract_sha256") or "") != dense_target_contract_hash():
            raise ValueError("marginal selector target contract mismatch")
        if str(payload.get("v3a_checkpoint_sha256") or "").lower() != self.expected_v3a_sha256:
            raise ValueError("marginal selector V3a lineage does not match candidate lock")
        config = dict(payload.get("model_config") or {})
        state_dict = payload.get("model_state_dict")
        if not config or not isinstance(state_dict, Mapping):
            raise ValueError("marginal selector checkpoint lacks model_config/model_state_dict")
        configured_v3a = _locked_path(str(config.get("v3a_checkpoint") or ""))
        if configured_v3a != self.v3a_checkpoint:
            raise ValueError(
                "marginal selector is bound to a different V3a checkpoint: "
                f"{configured_v3a} != {self.v3a_checkpoint}"
            )
        self.model = MarginalUtilityModel(
            v3a_checkpoint=str(configured_v3a),
            action_dim=int(config.get("action_dim", 64)),
            action_hidden_dim=int(config.get("action_hidden_dim", 128)),
            hidden_dim=int(config.get("hidden_dim", 256)),
            species_vocab_size=int(config.get("species_vocab_size", 4096)),
            move_vocab_size=int(config.get("move_vocab_size", 4096)),
        ).to(self.device)
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()
        self.label_mean = float(payload.get("label_mean", 0.0))
        self.label_std = float(payload.get("label_std", 1.0))
        self.reset()

    def _load_lock(self) -> dict[str, Any]:
        if not self.lock_path.is_file():
            raise FileNotFoundError(f"candidate lock not found: {self.lock_path}")
        payload = json.loads(self.lock_path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("candidate lock must be a JSON object")
        status = str(payload.get("status") or "")
        if status != "holdout_failed":
            raise ValueError(
                "marginal shadow requires the finalized non-promoted holdout lock; "
                f"got status={status!r}"
            )
        receipt = payload.get("holdout_consumption_receipt")
        decision = payload.get("decision_record")
        if not isinstance(receipt, str) or not _locked_path(receipt).is_file():
            raise ValueError("candidate lock has no permanent holdout consumption receipt")
        if not isinstance(decision, str) or not _locked_path(decision).is_file():
            raise ValueError("candidate lock has no immutable holdout decision record")
        # Existence alone is not enough: a copied or replaced receipt must not
        # authorize a different lock.  The decision artifacts are intentionally
        # immutable, so bind both their recorded lock hash and their mutual
        # receipt hash to the exact file loaded by this adapter.
        lock_sha256 = _sha256(self.lock_path)
        receipt_path = _locked_path(receipt)
        decision_path = _locked_path(decision)
        try:
            receipt_payload = json.loads(receipt_path.read_text(encoding="utf-8"))
            decision_payload = json.loads(decision_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"candidate lock receipt/decision is unreadable: {exc}") from exc
        if not isinstance(receipt_payload, Mapping) or not isinstance(decision_payload, Mapping):
            raise ValueError("candidate lock receipt/decision must be JSON objects")
        if str(receipt_payload.get("candidate_lock_sha256_after") or "").lower() != lock_sha256:
            raise ValueError("holdout consumption receipt is not bound to this candidate lock")
        if str(decision_payload.get("candidate_lock_sha256") or "").lower() != lock_sha256:
            raise ValueError("holdout decision is not bound to this candidate lock")
        if str(decision_payload.get("holdout_consumption_receipt") or "") != receipt:
            raise ValueError("holdout decision points at a different consumption receipt")
        if str(decision_payload.get("holdout_consumption_receipt_sha256") or "").lower() != _sha256(receipt_path):
            raise ValueError("holdout decision receipt hash does not match the immutable receipt")
        if receipt_payload.get("holdout_consumed") is not True or receipt_payload.get("selection_access") is not False or receipt_payload.get("training_access") is not False:
            raise ValueError("holdout consumption receipt does not prove sealed non-training use")
        if decision_payload.get("status") != "holdout_failed" or decision_payload.get("promotion") != "closed":
            raise ValueError("holdout decision is not a closed non-promoted decision")
        generator = payload.get("candidate_generator") or {}
        live = generator.get("live_shadow") if isinstance(generator, Mapping) else None
        if not isinstance(live, Mapping) or str(live.get("surface_id") or "") != "recovered_v3a_top_k_only":
            raise ValueError("candidate lock does not bind the live shadow candidate surface")
        if str(live.get("forced_switch") or "") != "baseline_only":
            raise ValueError("live shadow forced-switch policy must remain baseline_only")
        return dict(payload)

    def reset(self) -> None:
        self.decisions = 0
        self.changed = 0
        self.fallbacks = 0
        self._overrides_by_battle: dict[str, int] = defaultdict(int)
        self.last_trace: dict[str, Any] | None = None

    def summary(self) -> dict[str, Any]:
        gate = getattr(self, "gate", MarginalShadowGateConfig())
        controller_path = getattr(self, "controller_path", None)
        return {
            "adapter_id": ADAPTER_ID,
            "estimator": ESTIMATOR_ID,
            "selector_checkpoint": str(self.selector_path),
            "selector_checkpoint_sha256": self.expected_selector_sha256,
            "v3a_checkpoint": str(self.v3a_checkpoint),
            "v3a_checkpoint_sha256": self.expected_v3a_sha256,
            "candidate_surface": "recovered_v3a_top_k_only",
            "top_k": self.top_k,
            "ordinary_moves_only": True,
            "forced_switch": "baseline_only",
            "max_elapsed_ms": self.max_elapsed_ms,
            "controller": {
                "path": str(controller_path) if controller_path is not None else None,
                "sha256": (
                    _sha256(controller_path)
                    if isinstance(controller_path, Path) and controller_path.is_file()
                    else None
                ),
                "gates": {
                    "min_marginal_gain": gate.min_marginal_gain,
                    "max_v3a_policy_margin": gate.max_v3a_policy_margin,
                    "residual_beta": gate.residual_beta,
                    "low_enemy_hp_threshold": gate.low_enemy_hp_threshold,
                    "no_progress_streak": gate.no_progress_streak,
                    "tactical_only": gate.tactical_only,
                    "max_overrides_per_battle": gate.max_overrides_per_battle,
                },
                "support_status": str(
                    getattr(self, "controller_payload", {}).get(
                        "support_status", "supported"
                    )
                ),
                "supported": bool(getattr(self, "controller_supported", True)),
            },
            "decisions": self.decisions,
            "changed": self.changed,
            "fallbacks": self.fallbacks,
        }

    def _fallback(
        self,
        baseline: tuple[int, int],
        *,
        reason: str,
        elapsed_ms: float = 0.0,
        candidates: list[dict[str, Any]] | None = None,
        **extra: Any,
    ) -> tuple[tuple[int, int], dict[str, Any]]:
        self.fallbacks += 1
        gate = getattr(self, "gate", MarginalShadowGateConfig())
        trace: dict[str, Any] = {
            "adapter_id": ADAPTER_ID,
            "estimator": ESTIMATOR_ID,
            "baseline": list(baseline),
            "candidate_selected": list(baseline),
            "selected": list(baseline),
            "activated": False,
            "changed": False,
            "reason": reason,
            "elapsed_ms": float(elapsed_ms),
            "score_margin": None,
            "candidates": candidates or [],
            # ``ungated_selected`` is deliberately present even on a
            # fallback.  It lets shadow runs show what the marginal model
            # wanted without confusing that suggestion with an accepted
            # override.
            "ungated_selected": None,
            "ungated_selected_action": None,
            "ungated_score": None,
            "ungated_marginal_utility": None,
            "ungated_marginal_gain": None,
            "ungated_policy_score": None,
            "ungated_changed": False,
            "controller_supported": bool(getattr(self, "controller_supported", True)),
            "selector_checkpoint_sha256": self.expected_selector_sha256,
            "v3a_checkpoint_sha256": self.expected_v3a_sha256,
            "candidate_surface": "recovered_v3a_top_k_only",
            "forced_switch_reranking": False,
            "controller": {
                "min_marginal_gain": gate.min_marginal_gain,
                "max_v3a_policy_margin": gate.max_v3a_policy_margin,
                "residual_beta": gate.residual_beta,
                "tactical_only": gate.tactical_only,
                "max_overrides_per_battle": gate.max_overrides_per_battle,
            },
        }
        trace.update(extra)
        self.last_trace = trace
        return baseline, trace

    @staticmethod
    def _ungated_selection(
        candidates: list[JointActionSelection],
        marginal_scores: np.ndarray,
        baseline: tuple[int, int],
    ) -> dict[str, Any]:
        """Describe the raw marginal-model choice before conservative gates."""

        values = np.asarray(marginal_scores, dtype=np.float64).reshape(-1)
        if not candidates or values.shape[0] != len(candidates):
            return {
                "ungated_selected": None,
                "ungated_selected_action": None,
                "ungated_score": None,
                "ungated_marginal_utility": None,
                "ungated_marginal_gain": None,
                "ungated_policy_score": None,
                "ungated_changed": False,
                "ungated_reason": "unscored",
            }
        # np.argmax is deterministic for ties and preserves the candidate
        # surface order (which is V3a-ranked), avoiding a hidden action-ID
        # tie-break in the diagnostic stream.
        index = int(np.argmax(values))
        pair = (int(candidates[index].action0), int(candidates[index].action1))
        baseline_index = next(
            (idx for idx, item in enumerate(candidates)
             if (int(item.action0), int(item.action1)) == tuple(baseline)),
            None,
        )
        baseline_value = (
            float(values[baseline_index]) if baseline_index is not None else None
        )
        return {
            "ungated_selected": list(pair),
            "ungated_selected_action": list(pair),
            "ungated_score": float(values[index]),
            "ungated_marginal_utility": float(values[index]),
            "ungated_marginal_gain": (
                float(values[index] - baseline_value)
                if baseline_value is not None
                else None
            ),
            "ungated_policy_score": float(candidates[index].score),
            "ungated_changed": pair != tuple(baseline),
            "ungated_reason": "raw_marginal_argmax",
        }

    @staticmethod
    def _battle_key(state: Any, perception_belief: Mapping[str, Any] | None) -> str:
        for source in (state, perception_belief):
            if isinstance(source, Mapping):
                value = source.get("battle_tag") or source.get("battle_id")
            else:
                value = getattr(source, "battle_tag", None) or getattr(source, "battle_id", None)
            if value:
                return str(value)
        return "default"

    @staticmethod
    def _low_enemy_hp(
        state: Any,
        *,
        enemy_side: str,
        threshold: float,
    ) -> bool:
        mons = getattr(state, "mons", None)
        if not isinstance(mons, Mapping):
            return False
        for slot, mon in mons.items():
            if not str(slot).startswith(str(enemy_side)):
                continue
            if not bool(getattr(mon, "active", False)) or bool(getattr(mon, "fainted", False)):
                continue
            try:
                fraction = float(getattr(mon, "hp_fraction", 0.0))
            except (TypeError, ValueError):
                current = float(getattr(mon, "hp", 0) or 0)
                maximum = float(getattr(mon, "max_hp", 0) or 0)
                fraction = current / maximum if maximum > 0 else 1.0
            if 0.0 < fraction <= float(threshold):
                return True
        return False

    @staticmethod
    def _tactical_trigger(
        state: Any,
        perception_belief: Mapping[str, Any] | None,
        *,
        player_side: str,
        gate: MarginalShadowGateConfig,
    ) -> tuple[bool, list[str], int]:
        enemy_side = "p2" if str(player_side) == "p1" else "p1"
        reasons: list[str] = []
        if MarginalShadowAdapter._low_enemy_hp(
            state,
            enemy_side=enemy_side,
            threshold=gate.low_enemy_hp_threshold,
        ):
            reasons.append("low_enemy_hp")
        sources = (state, perception_belief)
        no_progress = 0
        for source in sources:
            if isinstance(source, Mapping):
                values = (
                    source.get("no_progress_streak"),
                    source.get("no_progress_count"),
                    source.get("stagnation_count"),
                )
            else:
                values = (
                    getattr(source, "no_progress_streak", None),
                    getattr(source, "no_progress_count", None),
                    getattr(source, "stagnation_count", None),
                )
            for value in values:
                try:
                    no_progress = max(no_progress, int(value or 0))
                except (TypeError, ValueError):
                    continue
        if no_progress >= gate.no_progress_streak:
            reasons.append("no_progress")
        if isinstance(perception_belief, Mapping):
            for name in ("low_enemy_hp", "no_progress_escape", "tactical_trigger"):
                if bool(perception_belief.get(name)) and name not in reasons:
                    reasons.append(name)
        return bool(reasons), reasons, no_progress

    def _policy_contract_ok(self, policy: Any) -> bool:
        metadata = policy.contract_metadata() if hasattr(policy, "contract_metadata") else {}
        if not isinstance(metadata, Mapping):
            return False
        return (
            str(metadata.get("policy_kind") or "") == "bc"
            and str(metadata.get("action_space") or "") == "doubles"
            and str(metadata.get("checkpoint_sha256") or "").lower()
            == self.expected_v3a_sha256
        )

    def rerank(
        self,
        baseline: tuple[int, int],
        policy: Any,
        obs: np.ndarray,
        masks: dict[str, np.ndarray] | None,
        state: Any,
        *,
        player_side: str,
        force_switch: bool,
        perception_belief: dict[str, Any] | None = None,
    ) -> tuple[tuple[int, int], dict[str, Any]]:
        started = time.perf_counter()
        self.decisions += 1
        baseline = (int(baseline[0]), int(baseline[1]))
        # Test doubles may construct the adapter without running __init__;
        # retain the historical permissive behavior for those fixtures while
        # production instances always load the versioned conservative gate.
        gate = getattr(
            self,
            "gate",
            MarginalShadowGateConfig(tactical_only=False),
        )
        battle_key = self._battle_key(state, perception_belief)
        override_map = getattr(self, "_overrides_by_battle", {})
        overrides_used = int(override_map.get(battle_key, 0))
        tactical, tactical_reasons, no_progress = self._tactical_trigger(
            state,
            perception_belief,
            player_side=player_side,
            gate=gate,
        )
        if force_switch:
            return self._fallback(baseline, reason="excluded_forced_switch")
        if _is_switch(baseline):
            return self._fallback(baseline, reason="excluded_baseline_switch")
        if not _legal_pair(baseline, masks, force_switch=False):
            return self._fallback(baseline, reason="baseline_illegal")
        if not self._policy_contract_ok(policy):
            return self._fallback(baseline, reason="baseline_checkpoint_mismatch")
        if not hasattr(policy, "rank_joint_actions"):
            return self._fallback(baseline, reason="policy_cannot_rank_candidates")
        try:
            ranked = list(
                policy.rank_joint_actions(
                    obs,
                    masks,
                    # The second score is needed for the V3a uncertainty gate;
                    # top_k=1 callers still receive a deterministic margin.
                    top_k=max(2, self.top_k),
                    roster_species=(
                        list(getattr(state, "team_roster", {}).get(player_side, []))
                        if state is not None
                        else None
                    ),
                )
            )
        except Exception as exc:
            return self._fallback(
                baseline, reason="v3a_candidate_generation_error", error=repr(exc)
            )
        if not ranked:
            return self._fallback(baseline, reason="no_legal_candidates")
        # This is the explicit comparator-top-1 assertion: the baseline passed
        # by the loop must agree with V3a's own ranked top-1, otherwise the
        # adapter refuses to attribute a deviation to the marginal model.
        if tuple(ranked[0].actions) != baseline:
            return self._fallback(
                baseline,
                reason="v3a_top1_mismatch",
                v3a_inference_top1=list(ranked[0].actions),
            )
        candidates = [
            item
            for item in ranked
            if _legal_pair(tuple(item.actions), masks, force_switch=False)
            and not _is_switch(tuple(item.actions))
        ]
        if not any(tuple(item.actions) == baseline for item in candidates):
            candidates.insert(
                0,
                JointActionSelection(baseline[0], baseline[1], 0.0, 0),
            )
        if not candidates:
            return self._fallback(baseline, reason="no_ordinary_move_candidates")

        try:
            token_array = _tokens(obs)
            roster = (
                list(getattr(state, "team_roster", {}).get(player_side, []))
                if state is not None
                else None
            )
            features0, species0, moves0 = semantic_candidate_feature_tensors(
                token_array,
                actor_slot=0,
                vocab_path=self.typed_vocab,
                action_size=ACTION_SIZE,
                roster_species=roster,
            )
            features1, species1, moves1 = semantic_candidate_feature_tensors(
                token_array,
                actor_slot=1,
                vocab_path=self.typed_vocab,
                action_size=ACTION_SIZE,
                roster_species=roster,
            )
            count = len(candidates)
            token_batch = torch.from_numpy(np.repeat(token_array[None, ...], count, axis=0)).long().to(self.device)
            f0 = torch.from_numpy(np.stack([features0[item.action0] for item in candidates])).float().to(self.device)
            f1 = torch.from_numpy(np.stack([features1[item.action1] for item in candidates])).float().to(self.device)
            s0 = torch.tensor([species0[item.action0] for item in candidates], dtype=torch.long, device=self.device)
            m0 = torch.tensor([moves0[item.action0] for item in candidates], dtype=torch.long, device=self.device)
            s1 = torch.tensor([species1[item.action1] for item in candidates], dtype=torch.long, device=self.device)
            m1 = torch.tensor([moves1[item.action1] for item in candidates], dtype=torch.long, device=self.device)
            with torch.no_grad():
                scores = self.model(
                    token_batch,
                    f0,
                    f1,
                    species_ids0=s0,
                    move_ids0=m0,
                    species_ids1=s1,
                    move_ids1=m1,
                ).detach().cpu().numpy()
            scores = scores * self.label_std + self.label_mean
        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            return self._fallback(
                baseline, reason="selector_inference_error", elapsed_ms=elapsed, error=repr(exc)
            )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        rows: list[dict[str, Any]] = []
        baseline_marginal: float | None = None
        baseline_policy: float | None = None
        policy_scores = np.asarray(
            [float(candidate.score) for candidate in candidates], dtype=np.float64
        )
        marginal_scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if marginal_scores.shape[0] != len(candidates):
            return self._fallback(
                baseline,
                reason="selector_score_count_mismatch",
                elapsed_ms=elapsed_ms,
            )
        ungated = self._ungated_selection(candidates, marginal_scores, baseline)
        marginal_scale = float(max(np.std(marginal_scores), 1e-6))
        normalized_marginal = (
            marginal_scores - float(np.mean(marginal_scores))
        ) / marginal_scale
        residual_scores = policy_scores + gate.residual_beta * normalized_marginal
        for index, (candidate, marginal_score) in enumerate(
            zip(candidates, marginal_scores)
        ):
            pair = (int(candidate.action0), int(candidate.action1))
            value = float(marginal_score)
            if pair == baseline:
                baseline_marginal = value
                baseline_policy = float(policy_scores[index])
            rows.append(
                {
                    "action0": pair[0],
                    "action1": pair[1],
                    "score": value,
                    "marginal_utility": value,
                    "marginal_gain": None,
                    "policy_score": float(policy_scores[index]),
                    "normalized_marginal": float(normalized_marginal[index]),
                    "residual_score": float(residual_scores[index]),
                    "legal": True,
                    "choice": None,
                }
            )
        if baseline_marginal is None or baseline_policy is None:
            return self._fallback(
                baseline,
                reason="baseline_missing_from_candidates",
                elapsed_ms=elapsed_ms,
                candidates=rows,
                **ungated,
            )
        for row in rows:
            row["marginal_gain"] = float(
                row["marginal_utility"] - baseline_marginal
            )
        policy_margin = (
            float(policy_scores[0] - policy_scores[1])
            if len(policy_scores) >= 2
            else float("inf")
        )
        alternative_indices = [
            index
            for index, candidate in enumerate(candidates)
            if tuple(candidate.actions) != baseline
            and not _is_switch(tuple(candidate.actions))
            and float(marginal_scores[index] - baseline_marginal)
            >= gate.min_marginal_gain
        ]
        if elapsed_ms > self.max_elapsed_ms:
            return self._fallback(
                baseline,
                reason="latency_limit",
                elapsed_ms=elapsed_ms,
                candidates=rows,
                v3a_policy_margin=policy_margin,
                tactical_trigger=tactical,
                tactical_reasons=tactical_reasons,
                **ungated,
            )
        if not bool(getattr(self, "controller_supported", True)):
            return self._fallback(
                baseline,
                reason="controller_unsupported",
                elapsed_ms=elapsed_ms,
                candidates=rows,
                v3a_policy_margin=policy_margin,
                tactical_trigger=tactical,
                tactical_reasons=tactical_reasons,
                no_progress_streak=no_progress,
                **ungated,
            )
        if not alternative_indices:
            return self._fallback(
                baseline,
                reason="marginal_gain_below_threshold",
                elapsed_ms=elapsed_ms,
                candidates=rows,
                v3a_policy_margin=policy_margin,
                tactical_trigger=tactical,
                tactical_reasons=tactical_reasons,
                **ungated,
            )
        if policy_margin > gate.max_v3a_policy_margin:
            return self._fallback(
                baseline,
                reason="v3a_confident",
                elapsed_ms=elapsed_ms,
                candidates=rows,
                v3a_policy_margin=policy_margin,
                tactical_trigger=tactical,
                tactical_reasons=tactical_reasons,
                **ungated,
            )
        if gate.tactical_only and not tactical:
            return self._fallback(
                baseline,
                reason="no_tactical_trigger",
                elapsed_ms=elapsed_ms,
                candidates=rows,
                v3a_policy_margin=policy_margin,
                tactical_trigger=False,
                tactical_reasons=tactical_reasons,
                no_progress_streak=no_progress,
                **ungated,
            )
        if overrides_used >= gate.max_overrides_per_battle:
            return self._fallback(
                baseline,
                reason="override_budget_exhausted",
                elapsed_ms=elapsed_ms,
                candidates=rows,
                v3a_policy_margin=policy_margin,
                tactical_trigger=tactical,
                tactical_reasons=tactical_reasons,
                overrides_used=overrides_used,
                **ungated,
            )
        selected_index = max(
            alternative_indices,
            key=lambda index: (
                float(residual_scores[index]),
                float(marginal_scores[index]),
                -int(candidates[index].action0),
                -int(candidates[index].action1),
            ),
        )
        # Keep V3a as the default even after a candidate clears the raw utility
        # threshold if the residual does not beat its policy score.
        if float(residual_scores[selected_index]) <= float(residual_scores[0]):
            return self._fallback(
                baseline,
                reason="residual_not_above_v3a",
                elapsed_ms=elapsed_ms,
                candidates=rows,
                v3a_policy_margin=policy_margin,
                tactical_trigger=tactical,
                tactical_reasons=tactical_reasons,
                **ungated,
            )
        selected = (
            int(candidates[selected_index].action0),
            int(candidates[selected_index].action1),
        )
        self._overrides_by_battle[battle_key] = overrides_used + 1
        margin = float(marginal_scores[selected_index] - baseline_marginal)
        trace = {
            "adapter_id": ADAPTER_ID,
            "estimator": ESTIMATOR_ID,
            "baseline": list(baseline),
            "candidate_selected": list(selected),
            "selected": list(selected),
            "activated": True,
            "changed": True,
            "reason": "selected",
            "elapsed_ms": float(elapsed_ms),
            "score_margin": margin,
            "baseline_score": baseline_marginal,
            "baseline_marginal_utility": baseline_marginal,
            "marginal_gain": margin,
            "v3a_policy_score": baseline_policy,
            "selected_policy_score": float(policy_scores[selected_index]),
            "v3a_policy_margin": policy_margin,
            "residual_beta": gate.residual_beta,
            "residual_score": float(residual_scores[selected_index]),
            "tactical_trigger": tactical,
            "tactical_reasons": tactical_reasons,
            "no_progress_streak": no_progress,
            "battle_key": battle_key,
            "overrides_used": overrides_used + 1,
            **ungated,
            "controller_supported": bool(getattr(self, "controller_supported", True)),
            "candidates": rows,
            "selector_checkpoint_sha256": self.expected_selector_sha256,
            "v3a_checkpoint_sha256": self.expected_v3a_sha256,
            "candidate_surface": "recovered_v3a_top_k_only",
            "forced_switch_reranking": False,
            "opponent_action_input": False,
            "controller": {
                "min_marginal_gain": gate.min_marginal_gain,
                "max_v3a_policy_margin": gate.max_v3a_policy_margin,
                "residual_beta": gate.residual_beta,
                "tactical_only": gate.tactical_only,
                "max_overrides_per_battle": gate.max_overrides_per_battle,
            },
        }
        self.changed += 1
        self.last_trace = trace
        return selected, trace


__all__ = [
    "MarginalShadowAdapter",
    "MarginalShadowGateConfig",
    "ADAPTER_ID",
    "ESTIMATOR_ID",
]
