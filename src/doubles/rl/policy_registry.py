"""Checkpoint and continuation-policy bindings for counterfactual data.

The simulator can only make a useful comparison when the policy that produced
each continuation is reproducible.  This module keeps that identity in one
place: a stable policy ID, policy kind/role, checkpoint and team fingerprints,
decoder contract, and supported orientation.  It also provides a small
checkpoint adapter for ranking canonical joint actions from a self-contained
typed observation.  Heuristic policies are deliberately represented as
``heuristic`` bindings; a base-power heuristic must never be mislabeled as the
actual max-damage player.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from src.doubles.battle.joint_action_scorer import (
    JointActionSelection,
    rank_autoregressive_legal_joint_actions,
)
from src.doubles.battle.move_order import apply_joint_slot1_mask_numpy

from config.settings import AUTHORITATIVE_REGULATION, is_authoritative_regulation

POLICY_REGISTRY_SCHEMA_VERSION = 1
SUPPORTED_POLICY_KINDS = frozenset({"bc", "ppo", "max_damage", "random", "heuristic"})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(root: Path, value: str | Path | None) -> Path | None:
    if value is None or not str(value).strip():
        return None
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _orientations(value: Any) -> tuple[str, ...]:
    if value is None:
        return ("p1", "p2")
    if isinstance(value, str):
        values = [part.strip().casefold() for part in value.split(",") if part.strip()]
    else:
        values = [str(part).strip().casefold() for part in value if str(part).strip()]
    if not values:
        raise ValueError("policy orientation must contain p1, p2, or both")
    if "both" in values:
        values = ["p1", "p2"]
    if any(value not in {"p1", "p2"} for value in values):
        raise ValueError(f"unsupported policy orientation: {values!r}")
    return tuple(dict.fromkeys(values))


@dataclass(frozen=True)
class PolicyBinding:
    """Immutable identity for one continuation or candidate policy."""

    policy_id: str
    kind: str
    role: str
    decoder_contract: str
    checkpoint: Path | None = None
    team_path: Path | None = None
    regulation: str = AUTHORITATIVE_REGULATION
    orientations: tuple[str, ...] = ("p1", "p2")
    checkpoint_sha256: str | None = None
    team_sha256: str | None = None
    notes: str | None = None

    def __post_init__(self) -> None:
        policy_id = str(self.policy_id).strip()
        if not policy_id:
            raise ValueError("policy_id is required")
        kind = str(self.kind).strip().casefold()
        if kind not in SUPPORTED_POLICY_KINDS:
            raise ValueError(f"unsupported policy kind {kind!r}")
        decoder = str(self.decoder_contract).strip()
        if not decoder:
            raise ValueError("decoder_contract is required")
        if kind == "max_damage" and decoder != "showdown_max_damage_v1":
            raise ValueError(
                "max_damage policies must use the showdown_max_damage_v1 decoder contract"
            )
        if kind != "max_damage" and decoder == "showdown_max_damage_v1":
            raise ValueError(
                "showdown_max_damage_v1 is reserved for the actual max_damage policy"
            )
        if not is_authoritative_regulation(self.regulation):
            raise ValueError(
                f"counterfactual policy registry is {AUTHORITATIVE_REGULATION}-authoritative"
            )
        object.__setattr__(self, "policy_id", policy_id)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "role", str(self.role).strip() or "unspecified")
        object.__setattr__(self, "decoder_contract", decoder)
        object.__setattr__(self, "regulation", AUTHORITATIVE_REGULATION)
        object.__setattr__(self, "orientations", _orientations(self.orientations))
        if self.checkpoint is not None:
            object.__setattr__(self, "checkpoint", Path(self.checkpoint).resolve())
        if self.team_path is not None:
            object.__setattr__(self, "team_path", Path(self.team_path).resolve())
        for name in ("checkpoint_sha256", "team_sha256"):
            value = getattr(self, name)
            if value is not None:
                value = str(value).strip().lower()
                if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                    raise ValueError(f"{name} must be a SHA-256 hex digest")
                object.__setattr__(self, name, value)

    def fingerprint(self, *, require_files: bool = True) -> "PolicyBinding":
        """Return a binding with verified checkpoint/team fingerprints."""
        checkpoint_hash = self.checkpoint_sha256
        if self.checkpoint is not None:
            if not self.checkpoint.is_file():
                if require_files:
                    raise FileNotFoundError(f"policy checkpoint not found: {self.checkpoint}")
            else:
                actual = _sha256(self.checkpoint)
                if checkpoint_hash is not None and checkpoint_hash != actual:
                    raise ValueError(
                        f"checkpoint hash mismatch for {self.policy_id}: "
                        f"expected {checkpoint_hash}, got {actual}"
                    )
                checkpoint_hash = actual
        team_hash = self.team_sha256
        if self.team_path is not None:
            if not self.team_path.is_file():
                if require_files:
                    raise FileNotFoundError(f"policy team not found: {self.team_path}")
            else:
                actual = _sha256(self.team_path)
                if team_hash is not None and team_hash != actual:
                    raise ValueError(
                        f"team hash mismatch for {self.policy_id}: "
                        f"expected {team_hash}, got {actual}"
                    )
                team_hash = actual
        return replace(
            self,
            checkpoint_sha256=checkpoint_hash,
            team_sha256=team_hash,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "kind": self.kind,
            "role": self.role,
            "regulation": self.regulation,
            "checkpoint": str(self.checkpoint) if self.checkpoint is not None else None,
            "checkpoint_sha256": self.checkpoint_sha256,
            "decoder_contract": self.decoder_contract,
            "team_path": str(self.team_path) if self.team_path is not None else None,
            "team_sha256": self.team_sha256,
            "orientations": list(self.orientations),
            "notes": self.notes,
        }


class PolicyRegistry:
    """Validated collection of checkpoint and heuristic policy bindings."""

    def __init__(
        self,
        bindings: Sequence[PolicyBinding],
        *,
        target_policy_id: str,
        source_path: Path | None = None,
        authoritative_regulation: str = AUTHORITATIVE_REGULATION,
        team_binding_mode: str = "fixed_or_row_bound",
        collection_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if not is_authoritative_regulation(authoritative_regulation):
            raise ValueError(
                f"policy registry must be Regulation {AUTHORITATIVE_REGULATION} authoritative"
            )
        self.source_path = source_path.resolve() if source_path is not None else None
        self.registry_sha256 = (
            _sha256(self.source_path)
            if self.source_path is not None and self.source_path.is_file()
            else None
        )
        self.authoritative_regulation = AUTHORITATIVE_REGULATION
        team_binding_mode = str(team_binding_mode or "fixed_or_row_bound").strip().casefold()
        if team_binding_mode not in {"fixed_or_row_bound", "scheduler_bound"}:
            raise ValueError(
                "policy registry team_binding_mode must be fixed_or_row_bound or scheduler_bound"
            )
        self.team_binding_mode = team_binding_mode
        self.collection_metadata = dict(collection_metadata or {})
        by_id: dict[str, PolicyBinding] = {}
        for binding in bindings:
            if binding.policy_id in by_id:
                raise ValueError(f"duplicate policy_id: {binding.policy_id}")
            if self.team_binding_mode == "scheduler_bound" and binding.team_path is not None:
                raise ValueError(
                    "scheduler-bound policy registry entries must not carry a fixed team_path: "
                    f"{binding.policy_id}"
                )
            by_id[binding.policy_id] = binding
        if target_policy_id not in by_id:
            raise ValueError(f"target policy {target_policy_id!r} is not registered")
        self._bindings = by_id
        self.target_policy_id = target_policy_id

    @classmethod
    def from_file(
        cls,
        path: Path | str,
        *,
        root: Path | None = None,
        require_files: bool = True,
    ) -> "PolicyRegistry":
        path = Path(path).resolve()
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise ValueError("policy registry must be a JSON object")
        if int(payload.get("schema_version", 0)) != POLICY_REGISTRY_SCHEMA_VERSION:
            raise ValueError("unsupported policy registry schema version")
        if not is_authoritative_regulation(
            payload.get("authoritative_regulation", AUTHORITATIVE_REGULATION)
        ):
            raise ValueError(
                f"policy registry must be Regulation {AUTHORITATIVE_REGULATION} authoritative"
            )
        team_binding_mode = str(
            payload.get("team_binding_mode", "fixed_or_row_bound")
        ).strip().casefold()
        collection_metadata = payload.get("collection_metadata")
        if collection_metadata is None:
            collection_metadata = {}
        if not isinstance(collection_metadata, Mapping):
            raise ValueError("policy registry collection_metadata must be an object")
        root = (root or Path(__file__).resolve().parents[3]).resolve()
        raw_policies = payload.get("policies")
        if not isinstance(raw_policies, list) or not raw_policies:
            raise ValueError("policy registry requires a non-empty policies list")
        bindings: list[PolicyBinding] = []
        for raw in raw_policies:
            if not isinstance(raw, Mapping):
                raise ValueError("each policy registry entry must be an object")
            binding = PolicyBinding(
                policy_id=str(raw.get("policy_id", raw.get("id", ""))),
                kind=str(raw.get("kind", "")),
                role=str(raw.get("role", "unspecified")),
                decoder_contract=str(raw.get("decoder_contract", "")),
                checkpoint=_resolve(root, raw.get("checkpoint")),
                team_path=_resolve(root, raw.get("team_path", raw.get("team"))),
                regulation=str(raw.get("regulation", AUTHORITATIVE_REGULATION)),
                orientations=_orientations(raw.get("orientations", raw.get("orientation"))),
                checkpoint_sha256=raw.get("checkpoint_sha256"),
                team_sha256=raw.get("team_sha256"),
                notes=str(raw["notes"]) if raw.get("notes") is not None else None,
            ).fingerprint(require_files=require_files)
            bindings.append(binding)
        target = str(payload.get("target_policy_id", "")).strip()
        if not target:
            raise ValueError("policy registry target_policy_id is required")
        return cls(
            bindings,
            target_policy_id=target,
            source_path=path,
            authoritative_regulation=AUTHORITATIVE_REGULATION,
            team_binding_mode=team_binding_mode,
            collection_metadata=collection_metadata,
        )

    @classmethod
    def default(cls, *, root: Path | None = None, require_files: bool = True) -> "PolicyRegistry":
        root = (root or Path(__file__).resolve().parents[3]).resolve()
        return cls.from_file(
            root / "config" / "counterfactual" / "policy_registry_v2.json",
            root=root,
            require_files=require_files,
        )

    def resolve(self, policy_id: str) -> PolicyBinding:
        try:
            return self._bindings[str(policy_id)]
        except KeyError as exc:
            raise KeyError(f"unknown counterfactual policy: {policy_id}") from exc

    @property
    def target(self) -> PolicyBinding:
        return self.resolve(self.target_policy_id)

    def policy_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._bindings))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": POLICY_REGISTRY_SCHEMA_VERSION,
            "authoritative_regulation": self.authoritative_regulation,
            "target_policy_id": self.target_policy_id,
            "team_binding_mode": self.team_binding_mode,
            "collection_metadata": self.collection_metadata,
            "source_path": str(self.source_path) if self.source_path is not None else None,
            "registry_sha256": self.registry_sha256,
            "policies": [self._bindings[key].to_dict() for key in sorted(self._bindings)],
        }

    def adapter(
        self,
        policy_id: str | None = None,
        *,
        device: str = "cpu",
        expected_contract: Mapping[str, Any] | None = None,
    ) -> "CheckpointPolicyAdapter | None":
        """Instantiate the checkpoint adapter for one registered policy.

        Heuristic/random and actual ``max_damage`` entries intentionally
        return ``None``: their callbacks belong to the simulator driver and
        cannot be faked by loading a checkpoint.
        """
        binding = self.target if policy_id is None else self.resolve(policy_id)
        return build_adapter(binding, device=device, expected_contract=expected_contract)


def team_binding(path: Path | str | None, *, role: str) -> dict[str, Any]:
    """Serialize the actual team used by one side of a generated battle."""
    resolved = Path(path).resolve() if path is not None else None
    return {
        "role": role,
        "path": str(resolved) if resolved is not None else None,
        "sha256": _sha256(resolved) if resolved is not None and resolved.is_file() else None,
    }


def build_policy_context(
    *,
    agent: PolicyBinding,
    opponent: PolicyBinding,
    agent_side: str,
    agent_team: Path | str | None,
    opponent_team: Path | str | None,
) -> dict[str, Any]:
    """Build the row-level policy/orientation/team provenance envelope."""
    if agent_side not in {"p1", "p2"}:
        raise ValueError("agent_side must be p1 or p2")
    opponent_side = "p2" if agent_side == "p1" else "p1"
    return {
        "agent_side": agent_side,
        "opponent_side": opponent_side,
        "agent": agent.to_dict(),
        "opponent": opponent.to_dict(),
        "teams": {
            "agent": team_binding(agent_team, role="agent"),
            "opponent": team_binding(opponent_team, role="opponent"),
        },
    }


class CheckpointPolicyAdapter:
    """Score canonical legal actions from a checkpoint-backed observation."""

    def __init__(
        self,
        binding: PolicyBinding,
        *,
        device: str = "cpu",
        expected_contract: Mapping[str, Any] | None = None,
    ) -> None:
        if binding.kind not in {"bc", "ppo"}:
            raise ValueError(f"{binding.policy_id} is not checkpoint-backed: {binding.kind}")
        if binding.checkpoint is None or not binding.checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {binding.checkpoint}")
        self.binding = binding.fingerprint()
        self.device = device
        self._model = None
        self._ppo_policy = None
        if binding.kind == "bc":
            from src.core.model.transformer_bot import load_model

            self._model = load_model(
                binding.checkpoint,
                device=device,
                expected_contract=dict(expected_contract) if expected_contract is not None else None,
            )
            self._model.eval()
            if bool(getattr(self._model.config, "semantic_actions", False)):
                raise ValueError("CheckpointPolicyAdapter currently supports flat BC checkpoints only")
            if self._model.action_space != "doubles":
                raise ValueError("CheckpointPolicyAdapter requires a doubles checkpoint")
            decoder = (
                "normalized_autoregressive_joint_map"
                if bool(getattr(self._model.config, "slot1_conditioned", False))
                else "additive_legal_joint_map"
            )
            if decoder != self.binding.decoder_contract:
                raise ValueError(
                    f"checkpoint decoder contract mismatch for {binding.policy_id}: "
                    f"registry={self.binding.decoder_contract!r}, model={decoder!r}"
                )
        else:
            # Keep the production decoder in one long-lived wrapper.  Loading
            # a PPO checkpoint for every candidate query is both slow and can
            # make a collection run non-deterministic through repeated setup.
            from src.cv_bridge.bc_policy import PPOPolicy

            self._ppo_policy = PPOPolicy(binding.checkpoint, device=device)
            decoder = str(self._ppo_policy.contract_metadata().get("decoder", ""))
            if decoder != self.binding.decoder_contract:
                raise ValueError(
                    f"checkpoint decoder contract mismatch for {binding.policy_id}: "
                    f"registry={self.binding.decoder_contract!r}, model={decoder!r}"
                )

    def rank_joint_actions(
        self,
        tokens: Any,
        mask_slot0: Any,
        mask_slot1: Any,
        *,
        top_k: int = 1,
        force_switch: bool = False,
    ) -> list[JointActionSelection]:
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        mask0 = np.asarray(mask_slot0, dtype=bool).reshape(-1)
        mask1 = np.asarray(mask_slot1, dtype=bool).reshape(-1)
        if self.binding.kind == "ppo":
            if self._ppo_policy is None:
                raise RuntimeError("PPO adapter was not initialized")
            # Reuse the production PPO decoder while keeping registry metadata
            # separate from the live bridge.
            return self._ppo_policy.rank_joint_actions(
                np.asarray(tokens),
                {"slot_a": mask0, "slot_b": mask1},
                top_k=top_k,
            )
        assert self._model is not None
        x = torch.as_tensor(np.asarray(tokens), dtype=torch.long, device=self.device)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.ndim != 3:
            raise ValueError(f"tokens must be [tokens, fields] or [batch, tokens, fields], got {tuple(x.shape)}")
        with torch.no_grad():
            pooled = self._model.encode_state(x)
            logits0 = self._model.slot0_logits_from_pooled(pooled)[0]
            rows1 = self._model.all_conditioned_slot1_logits(pooled)[0]
        return rank_autoregressive_legal_joint_actions(
            logits0,
            lambda action0: rows1[action0],
            mask0,
            lambda action0: apply_joint_slot1_mask_numpy(
                mask1,
                a0_canonical=action0,
                force_switch=force_switch,
            ),
            top_k=top_k,
        )

    def choose_joint_action(
        self,
        tokens: Any,
        mask_slot0: Any,
        mask_slot1: Any,
        *,
        force_switch: bool = False,
    ) -> tuple[int, int]:
        ranked = self.rank_joint_actions(
            tokens,
            mask_slot0,
            mask_slot1,
            top_k=1,
            force_switch=force_switch,
        )
        return ranked[0].actions if ranked else (0, 0)


def build_adapter(
    binding: PolicyBinding,
    *,
    device: str = "cpu",
    expected_contract: Mapping[str, Any] | None = None,
) -> CheckpointPolicyAdapter | None:
    """Return a runtime adapter for checkpoint policies; heuristics are callbacks."""
    if binding.kind in {"bc", "ppo"}:
        return CheckpointPolicyAdapter(
            binding,
            device=device,
            expected_contract=expected_contract,
        )
    return None
