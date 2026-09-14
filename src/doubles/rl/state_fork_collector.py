"""Pinned Showdown state forks for counterfactual action outcomes.

The collector intentionally separates simulator transport from experiment
policy code.  A backend supplies exact snapshot/restore and rollout methods;
the collector adds provenance, deterministic source-state grouping, and a
JSONL interchange format. This prevents sibling actions and neighboring
trajectory states from leaking across battle-grouped train/validation splits
and keeps Q promotion gated on measured outcomes.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from dataclasses import replace
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Protocol, Sequence

from src.doubles.data.action_space_spec import ACTION_SIZE

SIMULATOR_SCHEMA_VERSION = 1
COUNTERFACTUAL_ARTIFACT_SCHEMA_VERSION = 2


def _json_safe(value: Any) -> Any:
    """Convert common tensor/array values to deterministic JSON values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _json_safe(tolist())
    return str(value)


def _normalize_for_hash(value: Any, *, key: str = "") -> Any:
    """Mirror the bridge's key ordering and timestamp normalization."""
    if isinstance(value, list):
        return [_normalize_for_hash(item, key=key) for item in value]
    if isinstance(value, dict):
        return {
            name: _normalize_for_hash(value[name], key=name)
            for name in sorted(value)
        }
    if isinstance(value, str) and key in {"log", "messageLog", "inputLog"}:
        # The simulator emits a wall-clock ``|t:|`` line.  It is not part of
        # the game state and must not make an otherwise identical fork hash
        # differently after restore.
        return "\n".join(
            "|t:|" if line.startswith("|t:|") else line
            for line in value.split("\n")
        )
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _normalize_for_hash(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def stable_state_hash(state: Any) -> str:
    """Hash a serialized state with stable JSON key ordering."""
    return hashlib.sha256(_canonical_json(state).encode("utf-8")).hexdigest()


def legality_mask_hash(mask_slot0: Any, mask_slot1: Any) -> str:
    """Hash both per-slot legality masks for candidate/artifact lineage."""
    payload = {"slot0": _json_safe(mask_slot0), "slot1": _json_safe(mask_slot1)}
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _mask_value(mask: Any, index: int) -> bool | None:
    if mask is None:
        return None
    try:
        return bool(mask[index])
    except (IndexError, KeyError, TypeError):
        return None


@dataclass(frozen=True)
class CounterfactualCandidate:
    """One validated canonical action plus the exact Showdown choice string."""

    slot0: int
    slot1: int
    choice: str
    legal: bool = True
    legality_mask_hash: str | None = None

    def __post_init__(self) -> None:
        for name, value in (("slot0", self.slot0), ("slot1", self.slot1)):
            value = int(value)
            if not 0 <= value < ACTION_SIZE:
                raise ValueError(
                    f"{name} canonical action must be in [0, {ACTION_SIZE}), got {value}"
                )
            object.__setattr__(self, name, value)
        choice = str(self.choice or "").strip()
        if not choice:
            raise ValueError("Counterfactual candidate requires a Showdown choice string")
        object.__setattr__(self, "choice", choice)
        if self.legality_mask_hash is not None:
            value = str(self.legality_mask_hash).strip().lower()
            if len(value) != 64 or any(ch not in "0123456789abcdef" for ch in value):
                raise ValueError("legality_mask_hash must be a SHA-256 hex digest")
            object.__setattr__(self, "legality_mask_hash", value)

    @property
    def action_pair(self) -> tuple[int, int]:
        return self.slot0, self.slot1

    @property
    def mask_hash(self) -> str | None:
        """Compatibility alias used by older experiment notes."""
        return self.legality_mask_hash

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CounterfactualCandidate":
        if not isinstance(value, Mapping):
            raise ValueError(f"candidate must be an object, got {value!r}")
        slot0 = value.get("slot0", value.get("action_slot0"))
        slot1 = value.get("slot1", value.get("action_slot1"))
        if slot0 is None or slot1 is None:
            raise ValueError("candidate must contain slot0 and slot1 canonical IDs")
        choice = value.get("choice", value.get("showdown_choice"))
        return cls(
            int(slot0),
            int(slot1),
            str(choice or ""),
            bool(value.get("legal", True)),
            value.get("legality_mask_hash", value.get("mask_hash")),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": COUNTERFACTUAL_ARTIFACT_SCHEMA_VERSION,
            "slot0": self.slot0,
            "slot1": self.slot1,
            "choice": self.choice,
            "legal": bool(self.legal),
            "legality_mask_hash": self.legality_mask_hash,
        }


@dataclass(frozen=True)
class CounterfactualSource:
    """Self-contained model observation and simulator source provenance."""

    source_state_hash: str
    agent_side: str = "p1"
    battle_id: str | None = None
    trajectory_id: str | None = None
    source_state_id: str | None = None
    tokens: Any = None
    mask_slot0: Any = None
    mask_slot1: Any = None
    roster_species: tuple[str, ...] = ()
    request_type: str | None = None
    force_switch: Any = None
    snapshot: Any = None
    feature_contract: Mapping[str, Any] | None = None
    feature_contract_sha256: str | None = None
    typed_vocab_sha256: str | None = None
    # Scheduler-owned roster/family lineage.  This is deliberately kept on
    # the source rather than inferred from a fixed policy team binding.
    team_provenance: Mapping[str, Any] | None = None
    # The complete scheduler assignment is retained when a source was
    # generated by the general-team runner.  ``team_provenance`` is the
    # compact row-level lineage used by models; this field keeps the stable
    # episode/rollout pairing needed for matched p1/p2 evaluations and exact
    # schedule replay.
    schedule_assignment: Mapping[str, Any] | None = None
    # Collection-owned coverage labels (ordinary/forced, phase, endgame,
    # pivot, low-HP, choice-lock, ...).  These are advisory metadata for
    # stratified selection and evaluation, but must survive source
    # round-trips so a downstream collector cannot silently discard genuine
    # late/endgame states.
    coverage_strata: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.agent_side not in {"p1", "p2"}:
            raise ValueError(f"agent_side must be p1 or p2, got {self.agent_side!r}")
        if not str(self.source_state_hash):
            raise ValueError("source_state_hash is required")
        object.__setattr__(self, "source_state_hash", str(self.source_state_hash))
        object.__setattr__(self, "roster_species", tuple(str(x) for x in self.roster_species))
        object.__setattr__(
            self,
            "coverage_strata",
            tuple(sorted({str(value) for value in (self.coverage_strata or ()) if str(value)})),
        )
        if self.feature_contract is not None:
            from src.core.training.data_contract import contract_fingerprint

            actual = contract_fingerprint(self.feature_contract)
            if self.feature_contract_sha256 is None:
                object.__setattr__(self, "feature_contract_sha256", actual)
            elif actual != str(self.feature_contract_sha256):
                raise ValueError(
                    "feature_contract_sha256 does not match source feature_contract: "
                    f"{self.feature_contract_sha256} != {actual}"
                )
        if self.team_provenance is not None:
            if not isinstance(self.team_provenance, Mapping):
                raise ValueError("team_provenance must be a mapping when provided")
            object.__setattr__(self, "team_provenance", dict(self.team_provenance))
        if self.schedule_assignment is not None:
            if not isinstance(self.schedule_assignment, Mapping):
                raise ValueError("schedule_assignment must be a mapping when provided")
            object.__setattr__(self, "schedule_assignment", dict(self.schedule_assignment))

    def with_snapshot_hash(self, source_state_hash: str, snapshot: Any) -> "CounterfactualSource":
        return replace(
            self,
            source_state_hash=str(source_state_hash),
            snapshot=self.snapshot if self.snapshot is not None else _json_safe(snapshot),
        )

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CounterfactualSource":
        if not isinstance(value, Mapping):
            raise ValueError(f"source must be an object, got {value!r}")
        contract = value.get("feature_contract")
        coverage = value.get("coverage_strata") or ()
        if isinstance(coverage, str):
            coverage = (coverage,)
        return cls(
            source_state_hash=str(value.get("source_state_hash", "")),
            agent_side=str(value.get("agent_side", "p1")),
            battle_id=value.get("battle_id"),
            trajectory_id=value.get("trajectory_id"),
            source_state_id=value.get("source_state_id"),
            tokens=value.get("tokens"),
            mask_slot0=value.get("mask_slot0"),
            mask_slot1=value.get("mask_slot1"),
            roster_species=tuple(value.get("roster_species") or ()),
            request_type=value.get("request_type"),
            force_switch=value.get("force_switch"),
            snapshot=value.get("snapshot"),
            feature_contract=contract if isinstance(contract, Mapping) else None,
            feature_contract_sha256=value.get("feature_contract_sha256"),
            typed_vocab_sha256=value.get("typed_vocab_sha256"),
            team_provenance=(
                value.get("team_provenance")
                if isinstance(value.get("team_provenance"), Mapping)
                else None
            ),
            schedule_assignment=(
                value.get("schedule_assignment")
                if isinstance(value.get("schedule_assignment"), Mapping)
                else None
            ),
            coverage_strata=tuple(coverage),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": COUNTERFACTUAL_ARTIFACT_SCHEMA_VERSION,
            "source_state_hash": self.source_state_hash,
            "agent_side": self.agent_side,
            "battle_id": self.battle_id,
            "trajectory_id": self.trajectory_id,
            "source_state_id": self.source_state_id,
            "tokens": _json_safe(self.tokens),
            "mask_slot0": _json_safe(self.mask_slot0),
            "mask_slot1": _json_safe(self.mask_slot1),
            "roster_species": list(self.roster_species),
            "request_type": self.request_type,
            "force_switch": _json_safe(self.force_switch),
            "snapshot": _json_safe(self.snapshot),
            "feature_contract": _json_safe(self.feature_contract),
            "feature_contract_sha256": self.feature_contract_sha256,
            "typed_vocab_sha256": self.typed_vocab_sha256,
            "team_provenance": _json_safe(self.team_provenance),
            "schedule_assignment": _json_safe(self.schedule_assignment),
            "coverage_strata": list(self.coverage_strata),
        }


def _read_git_commit(root: Path) -> str | None:
    git = root / ".git"
    if git.is_file():
        text = git.read_text(encoding="utf-8").strip()
        if text.startswith("gitdir:"):
            git = (root / text.split(":", 1)[1].strip()).resolve()
    head = git / "HEAD"
    if not head.is_file():
        return None
    value = head.read_text(encoding="utf-8").strip()
    if value.startswith("ref: "):
        ref = value[5:].strip()
        ref_path = git / ref
        if ref_path.is_file():
            return ref_path.read_text(encoding="utf-8").strip()
        packed = git / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line and not line.startswith("#"):
                    commit, name = line.split(" ", 1)
                    if name == ref:
                        return commit
        return None
    return value


@dataclass(frozen=True)
class SimulatorPin:
    repository: str
    commit: str
    package_version: str
    format_id: str
    dist_sha256: str | None = None

    @classmethod
    def from_file(cls, path: Path) -> "SimulatorPin":
        payload = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            repository=str(payload["repository"]),
            commit=str(payload["commit"]),
            package_version=str(payload["package_version"]),
            format_id=str(payload["format_id"]),
            dist_sha256=(str(payload["dist_sha256"]).lower() if payload.get("dist_sha256") else None),
        )


def verify_simulator_pin(root: Path, pin: SimulatorPin) -> dict[str, str]:
    """Validate the local checkout before a state-fork run."""
    root = root.resolve()
    package_path = root / "package.json"
    if not package_path.is_file():
        raise FileNotFoundError(f"Showdown package.json not found: {package_path}")
    package = json.loads(package_path.read_text(encoding="utf-8"))
    version = str(package.get("version", ""))
    if version != pin.package_version:
        raise ValueError(
            f"Showdown package version mismatch: expected {pin.package_version}, got {version}"
        )
    commit = _read_git_commit(root)
    if commit != pin.commit:
        raise ValueError(
            f"Showdown checkout commit mismatch: expected {pin.commit}, got {commit or '<unknown>'}"
        )
    dist_index = root / "dist" / "sim" / "index.js"
    if not dist_index.is_file():
        raise FileNotFoundError(f"Compiled Showdown simulator not found: {dist_index}")
    dist_sha256 = hashlib.sha256(dist_index.read_bytes()).hexdigest()
    if pin.dist_sha256 and dist_sha256 != pin.dist_sha256:
        raise ValueError(
            "Showdown generated simulator hash mismatch: "
            f"expected {pin.dist_sha256}, got {dist_sha256}"
        )
    return {
        "repository": pin.repository,
        "commit": commit,
        "package_version": version,
        "format_id": pin.format_id,
        "dist_sha256": dist_sha256,
    }


def assert_artifact_simulator_pin(
    samples: Iterable["ForkSample"],
    pin: SimulatorPin,
) -> None:
    """Reject a fork artifact produced by a different generated simulator."""
    rows = list(samples)
    hashes = {str(row.simulator_dist_sha256) for row in rows if row.simulator_dist_sha256}
    commits = {str(row.simulator_commit) for row in rows if row.simulator_commit}
    if pin.dist_sha256 and any(not row.simulator_dist_sha256 for row in rows):
        raise ValueError("Counterfactual artifact is missing generated simulator build hashes")
    if pin.commit and any(not row.simulator_commit for row in rows):
        raise ValueError("Counterfactual artifact is missing simulator commit provenance")
    if pin.dist_sha256 and hashes and hashes != {pin.dist_sha256}:
        raise ValueError(
            "Counterfactual artifact generated-build hash mismatch: "
            f"expected {pin.dist_sha256}, got {sorted(hashes)}"
        )
    if commits and commits != {pin.commit}:
        raise ValueError(
            "Counterfactual artifact simulator commit mismatch: "
            f"expected {pin.commit}, got {sorted(commits)}"
        )


@dataclass(frozen=True)
class RolloutResult:
    return_value: float | None
    final_state_hash: str
    prng_seed: Any
    horizon: int
    terminal: bool
    terminal_status: str | None = None
    censored: bool = False
    hp_difference: float | None = None
    wall_clock_seconds: float | None = None
    # Optional forensic trace.  Normal collection leaves this unset so the
    # large fork artifacts remain compact; audit runners can request a
    # step-level trace from the Showdown backend.
    trace: tuple[Mapping[str, Any], ...] | None = None


@dataclass(frozen=True)
class ForkSample:
    source_state_hash: str
    action: Any
    return_value: float | None
    prng_seed: Any
    opponent_policy_id: str
    opponent_checkpoint: str | None
    horizon: int
    terminal: bool
    state_hash: str
    simulator_commit: str
    source_state_id: str | None = None
    terminal_status: str | None = None
    schema_version: int = COUNTERFACTUAL_ARTIFACT_SCHEMA_VERSION
    source: CounterfactualSource | None = None
    candidate: CounterfactualCandidate | None = None
    censored: bool = False
    hp_difference: float | None = None
    wall_clock_seconds: float | None = None
    simulator_dist_sha256: str | None = None
    agent_policy_id: str | None = None
    agent_checkpoint: str | None = None
    # Complete policy/team/orientation provenance for this rollout.  Kept as
    # an optional trailing field so older positional callers and artifacts
    # remain readable while new rows can be bound to a registry entry.
    policy_context: Mapping[str, Any] | None = None
    # Explicit scheduler-bound team/family lineage for this individual fork.
    team_provenance: Mapping[str, Any] | None = None
    # The configured cap used for this rollout.  ``horizon`` remains the
    # realized number of simulator steps for backwards compatibility.
    requested_horizon: int | None = None
    # Keep the scheduler assignment at fork level as well as on the nested
    # source.  Standalone fork rows are therefore self-describing for
    # orientation/team-pair matching without reloading sources.jsonl.
    schedule_assignment: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.source is not None and self.source.source_state_hash != self.source_state_hash:
            raise ValueError("source_state_hash does not match source artifact")
        if self.policy_context is not None:
            if not isinstance(self.policy_context, Mapping):
                raise ValueError("policy_context must be a mapping when provided")
            object.__setattr__(self, "policy_context", dict(self.policy_context))
        if self.team_provenance is not None:
            if not isinstance(self.team_provenance, Mapping):
                raise ValueError("team_provenance must be a mapping when provided")
            object.__setattr__(self, "team_provenance", dict(self.team_provenance))
        if self.schedule_assignment is not None:
            if not isinstance(self.schedule_assignment, Mapping):
                raise ValueError("schedule_assignment must be a mapping when provided")
            object.__setattr__(self, "schedule_assignment", dict(self.schedule_assignment))
        if self.candidate is None and isinstance(self.action, Mapping):
            if ("slot0" in self.action or "action_slot0" in self.action) and (
                "slot1" in self.action or "action_slot1" in self.action
            ) and ("choice" in self.action or "showdown_choice" in self.action):
                object.__setattr__(self, "candidate", CounterfactualCandidate.from_dict(self.action))

    def as_dict(self) -> dict[str, Any]:
        action = self.candidate.to_dict() if self.candidate is not None else _json_safe(self.action)
        payload = {
            "schema_version": COUNTERFACTUAL_ARTIFACT_SCHEMA_VERSION,
            "source_state_hash": self.source_state_hash,
            "source_state_id": self.source_state_id,
            "action": action,
            "candidate": self.candidate.to_dict() if self.candidate is not None else None,
            "return_value": self.return_value,
            "prng_seed": _json_safe(self.prng_seed),
            "opponent_policy_id": self.opponent_policy_id,
            "opponent_checkpoint": self.opponent_checkpoint,
            "agent_policy_id": self.agent_policy_id,
            "agent_checkpoint": self.agent_checkpoint,
            "policy_context": _json_safe(self.policy_context),
            "team_provenance": _json_safe(self.team_provenance),
            "schedule_assignment": _json_safe(
                self.schedule_assignment
                if self.schedule_assignment is not None
                else (self.source.schedule_assignment if self.source is not None else None)
            ),
            "horizon": int(self.horizon),
            "requested_horizon": (
                int(self.requested_horizon)
                if self.requested_horizon is not None
                else int(self.horizon)
            ),
            "terminal": bool(self.terminal),
            "censored": bool(self.censored),
            "terminal_status": self.terminal_status,
            "hp_difference": self.hp_difference,
            "wall_clock_seconds": self.wall_clock_seconds,
            "state_hash": self.state_hash,
            "simulator_commit": self.simulator_commit,
            "simulator_dist_sha256": self.simulator_dist_sha256,
            "source": self.source.to_dict() if self.source is not None else None,
        }
        return payload

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "ForkSample":
        source_value = value.get("source")
        source = (
            CounterfactualSource.from_dict(source_value)
            if isinstance(source_value, Mapping)
            else None
        )
        # Older pilot rows kept scheduler metadata only at the fork level.
        # Promote it onto the nested source so every downstream dense
        # artifact has one canonical, replayable assignment record.
        schedule_assignment = value.get("schedule_assignment")
        if (
            source is not None
            and source.schedule_assignment is None
            and isinstance(schedule_assignment, Mapping)
        ):
            source = replace(source, schedule_assignment=dict(schedule_assignment))
        candidate_value = value.get("candidate")
        if not isinstance(candidate_value, Mapping):
            candidate_value = value.get("action")
        candidate = (
            CounterfactualCandidate.from_dict(candidate_value)
            if isinstance(candidate_value, Mapping)
            and ("choice" in candidate_value or "showdown_choice" in candidate_value)
            else None
        )
        return cls(
            source_state_hash=str(value.get("source_state_hash") or (source.source_state_hash if source else "")),
            action=value.get("action"),
            return_value=(float(value["return_value"]) if value.get("return_value") is not None else None),
            prng_seed=value.get("prng_seed"),
            opponent_policy_id=str(value.get("opponent_policy_id", "")),
            opponent_checkpoint=value.get("opponent_checkpoint"),
            horizon=int(value.get("horizon", 0)),
            terminal=bool(value.get("terminal", False)),
            state_hash=str(value.get("state_hash", "")),
            simulator_commit=str(value.get("simulator_commit", "")),
            source_state_id=value.get("source_state_id"),
            terminal_status=value.get("terminal_status"),
            schema_version=int(value.get("schema_version", COUNTERFACTUAL_ARTIFACT_SCHEMA_VERSION)),
            source=source,
            candidate=candidate,
            censored=bool(value.get("censored", False)),
            hp_difference=value.get("hp_difference"),
            wall_clock_seconds=value.get("wall_clock_seconds"),
            simulator_dist_sha256=value.get("simulator_dist_sha256"),
            agent_policy_id=value.get("agent_policy_id"),
            agent_checkpoint=value.get("agent_checkpoint"),
            policy_context=(
                value.get("policy_context")
                if isinstance(value.get("policy_context"), Mapping)
                else None
            ),
            team_provenance=(
                value.get("team_provenance")
                if isinstance(value.get("team_provenance"), Mapping)
                else None
            ),
            requested_horizon=(
                int(value["requested_horizon"])
                if value.get("requested_horizon") is not None
                else int(value.get("horizon", 0))
            ),
            schedule_assignment=(
                value.get("schedule_assignment")
                if isinstance(value.get("schedule_assignment"), Mapping)
                else (source.schedule_assignment if source is not None else None)
            ),
        )


class StateForkBackend(Protocol):
    def snapshot(self) -> Any: ...

    def restore(self, snapshot: Any) -> None: ...

    def state_hash(self, snapshot: Any | None = None) -> str: ...

    def rollout(
        self,
        action: Any,
        *,
        agent_side: str,
        agent_policy: Callable[[Mapping[str, Any]], Any] | None,
        opponent_policy: Callable[[Mapping[str, Any]], Any],
        horizon: int,
        prng_seed: Any | None,
        wall_clock_cap_s: float | None = None,
        trace: list[Mapping[str, Any]] | None = None,
    ) -> RolloutResult: ...


class StateForkCollector:
    """Fork one source snapshot across multiple legal candidate actions."""

    def __init__(
        self,
        backend: StateForkBackend,
        *,
        simulator_commit: str,
        simulator_dist_sha256: str | None = None,
    ) -> None:
        self.backend = backend
        self.simulator_commit = simulator_commit
        self.simulator_dist_sha256 = simulator_dist_sha256

    def collect(
        self,
        actions: Sequence[Any],
        *,
        agent_side: str,
        opponent_policy_id: str,
        opponent_checkpoint: str | None,
        opponent_policy: Callable[[Mapping[str, Any]], Any],
        agent_policy: Callable[[Mapping[str, Any]], Any] | None = None,
        horizon: int,
        requested_horizon: int | None = None,
        prng_seed: Any | None = None,
        prng_seeds: Sequence[Any] | None = None,
        source_state_id: str | None = None,
        source: CounterfactualSource | None = None,
        strict_candidates: bool = False,
        wall_clock_cap_s: float | None = None,
        agent_policy_id: str | None = None,
        agent_checkpoint: str | None = None,
        policy_context: Mapping[str, Any] | None = None,
    ) -> list[ForkSample]:
        if not actions:
            return []
        if agent_side not in {"p1", "p2"}:
            raise ValueError(f"agent_side must be p1 or p2, got {agent_side!r}")
        if horizon <= 0:
            raise ValueError("horizon must be positive")
        if requested_horizon is not None and requested_horizon <= 0:
            raise ValueError("requested_horizon must be positive when provided")
        if wall_clock_cap_s is not None and wall_clock_cap_s <= 0:
            raise ValueError("wall_clock_cap_s must be positive when provided")
        base = self.backend.snapshot()
        source_hash = self.backend.state_hash(base)
        effective_source_state_id = source_state_id
        if source is not None:
            if source.source_state_hash and source.source_state_hash != source_hash:
                raise ValueError(
                    "source artifact hash does not match simulator snapshot: "
                    f"{source.source_state_hash} != {source_hash}"
                )
            if source.snapshot is not None and stable_state_hash(source.snapshot) != source_hash:
                raise ValueError(
                    "source snapshot hash does not match the backend state: "
                    f"{stable_state_hash(source.snapshot)} != {source_hash}"
                )
            source = source.with_snapshot_hash(source_hash, base)
            effective_source_state_id = source_state_id or source.source_state_id
        else:
            source = CounterfactualSource(
                source_state_hash=source_hash,
                agent_side=agent_side,
                source_state_id=source_state_id,
                snapshot=_json_safe(base),
            )
        seeds = list(prng_seeds) if prng_seeds is not None else [prng_seed]
        if not seeds:
            raise ValueError("prng_seeds must contain at least one future seed")
        output: list[ForkSample] = []
        try:
            for action in actions:
                candidate: CounterfactualCandidate | None = None
                try:
                    if isinstance(action, CounterfactualCandidate):
                        candidate = action
                    elif isinstance(action, Mapping) and (
                        "slot0" in action or "action_slot0" in action
                    ):
                        candidate = CounterfactualCandidate.from_dict(action)
                    elif strict_candidates:
                        raise ValueError(
                            "strict counterfactual collection requires each action to contain "
                            "slot0, slot1, and exact Showdown choice"
                        )
                except (TypeError, ValueError):
                    raise
                rollout_action = candidate.choice if candidate is not None else action
                if candidate is not None:
                    mask_hash = legality_mask_hash(source.mask_slot0, source.mask_slot1) if (
                        source.mask_slot0 is not None and source.mask_slot1 is not None
                    ) else None
                    if candidate.legality_mask_hash is None and mask_hash is not None:
                        candidate = replace(candidate, legality_mask_hash=mask_hash)
                    elif (
                        candidate.legality_mask_hash is not None
                        and mask_hash is not None
                        and candidate.legality_mask_hash != mask_hash
                    ):
                        raise ValueError(
                            "candidate legality_mask_hash does not match source masks"
                        )
                    if candidate.legal:
                        legal0 = _mask_value(source.mask_slot0, candidate.slot0)
                        legal1 = _mask_value(source.mask_slot1, candidate.slot1)
                        if legal0 is False or legal1 is False:
                            raise ValueError(
                                f"candidate {candidate.action_pair} is illegal under source masks"
                            )
                for future_seed in seeds:
                    self.backend.restore(base)
                    # Checkpoint continuation adapters keep a short token
                    # history.  A sibling action or future seed must start
                    # from the exact same source packet; otherwise a previous
                    # rollout can leak frames into the next policy query.
                    for policy in (agent_policy, opponent_policy):
                        reset = getattr(policy, "reset", None)
                        if callable(reset):
                            reset()
                    rollout_kwargs = {
                        "agent_side": agent_side,
                        "agent_policy": agent_policy,
                        "opponent_policy": opponent_policy,
                        "horizon": horizon,
                        "prng_seed": future_seed,
                    }
                    if wall_clock_cap_s is not None:
                        rollout_kwargs["wall_clock_cap_s"] = wall_clock_cap_s
                    outcome = self.backend.rollout(rollout_action, **rollout_kwargs)
                    return_value = (
                        float(outcome.return_value)
                        if outcome.return_value is not None and outcome.terminal and not outcome.censored
                        else None
                    )
                    output.append(
                        ForkSample(
                            source_state_hash=source_hash,
                            source_state_id=effective_source_state_id,
                            action=(candidate.to_dict() if candidate is not None else action),
                            return_value=return_value,
                            prng_seed=outcome.prng_seed if outcome.prng_seed is not None else future_seed,
                            opponent_policy_id=opponent_policy_id,
                            opponent_checkpoint=opponent_checkpoint,
                            horizon=int(outcome.horizon),
                            requested_horizon=(
                                int(requested_horizon)
                                if requested_horizon is not None
                                else int(horizon)
                            ),
                            terminal=bool(outcome.terminal),
                            state_hash=outcome.final_state_hash,
                            simulator_commit=self.simulator_commit,
                            terminal_status=outcome.terminal_status,
                            schema_version=COUNTERFACTUAL_ARTIFACT_SCHEMA_VERSION,
                            source=source,
                            candidate=candidate,
                            censored=bool(outcome.censored or not outcome.terminal),
                            hp_difference=outcome.hp_difference,
                            wall_clock_seconds=outcome.wall_clock_seconds,
                            simulator_dist_sha256=self.simulator_dist_sha256,
                            agent_policy_id=agent_policy_id,
                            agent_checkpoint=agent_checkpoint,
                            policy_context=policy_context,
                            team_provenance=(
                                source.team_provenance
                                if source is not None
                                else None
                            ),
                            schedule_assignment=(
                                source.schedule_assignment
                                if source is not None
                                else None
                            ),
                        )
                    )
        finally:
            self.backend.restore(base)
        return output


def source_state_split(
    samples: Sequence[ForkSample],
    *,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> dict[str, list[ForkSample]]:
    """Split by source state hash so sibling candidate actions stay together."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    groups: dict[str, list[ForkSample]] = {}
    for sample in samples:
        groups.setdefault(sample.source_state_hash, []).append(sample)
    train: list[ForkSample] = []
    validation: list[ForkSample] = []
    threshold = int(validation_fraction * 10_000)
    for source_hash in sorted(groups):
        digest = hashlib.sha256(f"{seed}:{source_hash}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % 10_000
        (validation if bucket < threshold else train).extend(groups[source_hash])
    return {"train": train, "validation": validation}


def battle_group_id(sample: ForkSample) -> str:
    """Return the strongest available trajectory identity for a fork row.

    Counterfactual source states are usually many observations from one battle.
    Splitting only by ``source_state_hash`` therefore leaks neighboring states
    into validation.  Prefer the explicit battle ID, then trajectory ID, and
    finally the source hash for old/incomplete artifacts.
    """
    source = sample.source
    if source is not None:
        for field in ("battle_id", "trajectory_id"):
            value = getattr(source, field, None)
            if value is not None and str(value).strip():
                return f"{field}:{str(value).strip()}"
    return f"source_state:{sample.source_state_hash}"


def _battle_groups(
    samples: Sequence[ForkSample],
) -> tuple[dict[str, list[ForkSample]], dict[str, str]]:
    groups: dict[str, list[ForkSample]] = {}
    state_to_group: dict[str, str] = {}
    for sample in samples:
        group = battle_group_id(sample)
        source_hash = str(sample.source_state_hash)
        previous = state_to_group.setdefault(source_hash, group)
        if previous != group:
            raise ValueError(
                "source state appears under multiple battle groups: "
                f"{source_hash} -> {previous!r}, {group!r}"
            )
        groups.setdefault(group, []).append(sample)
    return groups, state_to_group


def battle_group_split(
    samples: Sequence[ForkSample],
    *,
    validation_fraction: float = 0.2,
    seed: int = 0,
) -> dict[str, Any]:
    """Split whole battle trajectories, never sibling or neighboring states.

    The return value includes the assigned group IDs so callers can assert the
    no-crossing invariant and report exactly which battles were held out.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    groups, _state_to_group = _battle_groups(samples)
    threshold = int(validation_fraction * 10_000)
    train: list[ForkSample] = []
    validation: list[ForkSample] = []
    assignments: dict[str, str] = {}
    for group in sorted(groups):
        digest = hashlib.sha256(f"{seed}:{group}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:4], "big") % 10_000
        split = "validation" if bucket < threshold else "train"
        assignments[group] = split
        (validation if split == "validation" else train).extend(groups[group])
    train_groups = {group for group, split in assignments.items() if split == "train"}
    validation_groups = {group for group, split in assignments.items() if split == "validation"}
    overlap = train_groups & validation_groups
    if overlap:
        raise RuntimeError(f"battle-group leakage detected: {sorted(overlap)[:3]}")
    return {
        "train": train,
        "validation": validation,
        "train_battles": sorted(train_groups),
        "validation_battles": sorted(validation_groups),
        "battle_assignments": assignments,
    }


def battle_group_kfold(
    samples: Sequence[ForkSample],
    *,
    n_splits: int = 5,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """Create deterministic source-state-disjoint folds grouped by battle."""
    if n_splits < 2:
        raise ValueError("n_splits must be at least 2")
    groups, _state_to_group = _battle_groups(samples)
    ordered = sorted(
        groups,
        key=lambda group: hashlib.sha256(f"{seed}:{group}".encode("utf-8")).digest(),
    )
    assignments = {
        group: index % n_splits for index, group in enumerate(ordered)
    }
    folds: list[dict[str, Any]] = []
    for fold in range(n_splits):
        validation_groups = {
            group for group, assigned in assignments.items() if assigned == fold
        }
        train_groups = set(groups) - validation_groups
        train = [sample for group in sorted(train_groups) for sample in groups[group]]
        validation = [
            sample for group in sorted(validation_groups) for sample in groups[group]
        ]
        overlap = train_groups & validation_groups
        if overlap:
            raise RuntimeError(
                f"battle-group leakage detected in fold {fold}: {sorted(overlap)[:3]}"
            )
        folds.append(
            {
                "fold": fold,
                "train": train,
                "validation": validation,
                "train_battles": sorted(train_groups),
                "validation_battles": sorted(validation_groups),
                "battle_assignments": dict(assignments),
            }
        )
    return folds


def write_jsonl(path: Path, samples: Iterable[ForkSample | Mapping[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for sample in samples:
            payload = sample.as_dict() if isinstance(sample, ForkSample) else _json_safe(dict(sample))
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_jsonl(path: Path) -> list[ForkSample]:
    """Reload validated counterfactual records without a state index."""
    rows: list[ForkSample] = []
    # Every candidate row carries the self-contained source observation for
    # auditability.  Intern that immutable source object while loading so a
    # medium/large artifact does not hold one copy of tokens/snapshot per
    # candidate.  The public return type remains a list for compatibility.
    source_cache: dict[str, CounterfactualSource] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                sample = ForkSample.from_dict(row)
                if sample.source is not None:
                    cached = source_cache.get(sample.source_state_hash)
                    if cached is None:
                        source_cache[sample.source_state_hash] = sample.source
                    else:
                        sample = replace(sample, source=cached)
                rows.append(sample)
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid counterfactual artifact at line {line_number}: {exc}") from exc
    return rows


def aggregate_rollouts(
    samples: Iterable[ForkSample | Mapping[str, Any]],
    *,
    group_by_opponent_policy: bool = False,
) -> list[dict[str, Any]]:
    """Aggregate repeated future seeds by source state and canonical action.

    Censored/nonterminal rows never become zero-valued labels.  Groups with no
    terminal observations or a constant return range are retained for audit,
    but marked ``rankable=False`` so evaluators can report them separately.
    """
    groups: dict[tuple[str, str | None, int | None, int | None], dict[str, Any]] = {}
    source_dict_cache: dict[str, dict[str, Any]] = {}
    for item in samples:
        sample = item if isinstance(item, ForkSample) else ForkSample.from_dict(item)
        candidate = sample.candidate
        if candidate is None and isinstance(sample.action, Mapping):
            try:
                candidate = CounterfactualCandidate.from_dict(sample.action)
            except (TypeError, ValueError):
                candidate = None
        if candidate is not None:
            # Canonical IDs define the action identity.  The Showdown string
            # is retained for replay, but must not split repeated observations
            # of the same canonical joint action.
            key = (
                sample.source_state_hash,
                str(sample.opponent_policy_id) if group_by_opponent_policy else None,
                candidate.slot0,
                candidate.slot1,
            )
            action = candidate.to_dict()
        else:
            key = (
                sample.source_state_hash,
                str(sample.opponent_policy_id) if group_by_opponent_policy else None,
                None,
                None,
            )
            action = _json_safe(sample.action)
        source_dict = None
        if sample.source is not None:
            source_dict = source_dict_cache.get(sample.source_state_hash)
            if source_dict is None:
                source_dict = sample.source.to_dict()
                source_dict_cache[sample.source_state_hash] = source_dict
        group = groups.setdefault(
            key,
            {
                "source_state_hash": sample.source_state_hash,
                "source_battle_id": sample.source.battle_id if sample.source else None,
                "source": source_dict,
                "opponent_policy_id": (
                    str(sample.opponent_policy_id) if group_by_opponent_policy else None
                ),
                "action": action,
                "candidate": candidate.to_dict() if candidate else None,
                "returns": [],
                "prng_seeds": [],
                "terminal_count": 0,
                "censored_count": 0,
                "row_count": 0,
                "simulator_commit": sample.simulator_commit,
                "simulator_dist_sha256": sample.simulator_dist_sha256,
                "choice_variants": [],
                "opponent_policy_ids": [],
                "agent_policy_ids": [],
                "policy_contexts": [],
                "team_provenance": [],
            },
        )
        group["row_count"] += 1
        if candidate is not None and candidate.choice not in group["choice_variants"]:
            group["choice_variants"].append(candidate.choice)
        if sample.opponent_policy_id and sample.opponent_policy_id not in group["opponent_policy_ids"]:
            group["opponent_policy_ids"].append(sample.opponent_policy_id)
        if sample.agent_policy_id and sample.agent_policy_id not in group["agent_policy_ids"]:
            group["agent_policy_ids"].append(sample.agent_policy_id)
        if sample.policy_context is not None:
            context = _json_safe(sample.policy_context)
            if context not in group["policy_contexts"]:
                group["policy_contexts"].append(context)
        if sample.team_provenance is not None:
            provenance = _json_safe(sample.team_provenance)
            if provenance not in group["team_provenance"]:
                group["team_provenance"].append(provenance)
        if sample.prng_seed is not None:
            group["prng_seeds"].append(_json_safe(sample.prng_seed))
        if sample.censored or not sample.terminal or sample.return_value is None:
            group["censored_count"] += 1
        else:
            group["terminal_count"] += 1
            group["returns"].append(float(sample.return_value))
    output: list[dict[str, Any]] = []
    for group in groups.values():
        values = group.pop("returns")
        group["return_values"] = values
        group["return_mean"] = float(sum(values) / len(values)) if values else None
        group["return_std"] = (
            float((sum((v - group["return_mean"]) ** 2 for v in values) / (len(values) - 1)) ** 0.5)
            if len(values) > 1
            else 0.0 if values else None
        )
        group["return_range"] = float(max(values) - min(values)) if values else None
        # A constant return across repeated seeds is a stable action label,
        # not an unrankable state.  The evaluator checks the range *across
        # sibling actions*; this flag is retained only as a repeated-seed
        # variance diagnostic.
        group["zero_return_range"] = bool(values) and group["return_range"] <= 1e-12
        group["rankable"] = bool(values)
        output.append(group)
    output.sort(
        key=lambda row: (
            row["source_state_hash"],
            str(row.get("opponent_policy_id") or ""),
            _canonical_json(row["action"]),
        )
    )
    return output


class ShowdownBattleBridge:
    """Synchronous client for ``showdown_state_fork_bridge.js``."""

    def __init__(
        self,
        *,
        simulator_root: Path,
        bridge_path: Path | None = None,
        node_executable: str = "node",
    ) -> None:
        bridge = bridge_path or Path(__file__).resolve().parents[3] / "scripts" / "showdown_state_fork_bridge.js"
        self._process = subprocess.Popen(
            [node_executable, str(bridge), str(simulator_root.resolve())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            bufsize=1,
        )
        self._next_id = 1
        self._lock = threading.Lock()

    def close(self) -> None:
        if self._process.stdin:
            self._process.stdin.close()
        if self._process.poll() is None:
            self._process.terminate()
            self._process.wait(timeout=5)

    def __enter__(self) -> "ShowdownBattleBridge":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _request(self, op: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            if self._process.poll() is not None:
                error = self._process.stderr.read() if self._process.stderr else ""
                raise RuntimeError(f"Showdown bridge exited: {error}")
            request_id = self._next_id
            self._next_id += 1
            message = {"id": request_id, "op": op, **payload}
            assert self._process.stdin is not None and self._process.stdout is not None
            self._process.stdin.write(json.dumps(message) + "\n")
            self._process.stdin.flush()
            line = self._process.stdout.readline()
            if not line:
                error = self._process.stderr.read() if self._process.stderr else ""
                raise RuntimeError(f"Showdown bridge returned EOF: {error}")
            result = json.loads(line)
            if result.get("id") != request_id:
                raise RuntimeError(f"Showdown bridge response ID mismatch: {result}")
            if not result.get("ok"):
                raise RuntimeError(result.get("error", "Unknown Showdown bridge error"))
            return result

    def create(self, options: Mapping[str, Any]) -> dict[str, Any]:
        return self._request("create", options=dict(options))

    def restore(self, state: Any) -> dict[str, Any]:
        return self._request("restore", state=state)

    def snapshot(self) -> dict[str, Any]:
        return self._request("snapshot")

    def roundtrip(self) -> dict[str, Any]:
        return self._request("roundtrip")

    def reseed(self, seed: Any) -> dict[str, Any]:
        """Reset the simulator PRNG to a caller-supplied future seed."""
        return self._request("reseed", seed=_json_safe(seed))

    def request(self) -> dict[str, Any]:
        return self._request("request")

    def choose(self, side: str, choice: str) -> dict[str, Any]:
        return self._request("choose", side=side, choice=choice)

    def auto(self, choices: Sequence[str] | None = None) -> dict[str, Any]:
        """Commit simulator auto-choices for any pending actionable sides.

        Showdown can expose a ``wait`` request for one side while the other
        side still has a pending move/switch choice.  The mirror harness uses
        this operation only to advance both clones to the next actionable
        boundary; it never replaces an agent candidate in a fork rollout.
        """

        payload: dict[str, Any] = {}
        if choices is not None:
            payload["choices"] = list(choices)
        return self._request("auto", **payload)

    def max_damage_choice(self, side: str) -> dict[str, Any]:
        """Ask the pinned Showdown simulator for its native max-damage choice.

        The bridge keeps this operation inside the simulator because damage
        depends on mechanics that cannot be reconstructed reliably from the
        Python request projection.  The operation is read-only with respect to
        the live battle: the Node bridge restores the exact state before it
        returns the selected legal Showdown choice.
        """
        return self._request("max_damage_choice", side=side)


class ShowdownForkBackend:
    """Backend using a live ``Battle`` object in the Node bridge."""

    def __init__(
        self,
        bridge: ShowdownBattleBridge,
        *,
        agent_name: str | None = None,
        wall_clock_cap_s: float | None = None,
    ) -> None:
        self.bridge = bridge
        self.agent_name = agent_name
        self.wall_clock_cap_s = wall_clock_cap_s

    def snapshot(self) -> Any:
        return self.bridge.snapshot()["state"]

    def restore(self, snapshot: Any) -> None:
        self.bridge.restore(snapshot)

    def state_hash(self, snapshot: Any | None = None) -> str:
        if snapshot is None:
            return str(self.bridge.snapshot()["state_hash"])
        return stable_state_hash(snapshot)

    @staticmethod
    def _side_request(request: Mapping[str, Any], side: str) -> Mapping[str, Any] | None:
        for item in request.get("sides", []):
            if item and item.get("id") == side:
                return item
        return None

    @staticmethod
    def _reward(summary: Mapping[str, Any], *, agent_side: str, agent_name: str | None) -> tuple[float, str | None]:
        winner = summary.get("winner")
        if not winner:
            return 0.0, None
        sides = summary.get("sides") or []
        name_by_side = {str(row.get("id")): str(row.get("name")) for row in sides if row}
        agent_name = agent_name or name_by_side.get(agent_side)
        won = winner == agent_side or (agent_name is not None and winner == agent_name)
        if not won and winner not in name_by_side.values():
            return 0.0, str(winner)
        return (1.0 if won else -1.0), str(winner)

    def rollout(
        self,
        action: Any,
        *,
        agent_side: str,
        agent_policy: Callable[[Mapping[str, Any]], Any] | None,
        opponent_policy: Callable[[Mapping[str, Any]], Any],
        horizon: int,
        prng_seed: Any | None,
        wall_clock_cap_s: float | None = None,
        trace: list[Mapping[str, Any]] | None = None,
    ) -> RolloutResult:
        started = time.monotonic()
        if prng_seed is not None:
            # Battle.fromJSON restores the source PRNG state.  Reset after the
            # restore so every sibling action sees the same explicitly logged
            # future seed (common-random-number evaluation).
            self.bridge.reseed(prng_seed)
        first = True
        steps = 0
        terminal_status: str | None = None
        initial = self.bridge.request()
        summary = initial["summary"]
        opponent_side = "p2" if agent_side == "p1" else "p1"
        while steps < horizon and not summary.get("ended"):
            cap = wall_clock_cap_s if wall_clock_cap_s is not None else self.wall_clock_cap_s
            if cap is not None and time.monotonic() - started >= cap:
                terminal_status = "censored_wall_clock"
                break
            request = self.bridge.request()
            summary = request["summary"]
            if summary.get("ended"):
                break
            agent_req = self._side_request(request, agent_side)
            opponent_req = self._side_request(request, opponent_side)
            trace_event: dict[str, Any] | None = None
            if trace is not None:
                trace_event = {
                    "step": int(steps),
                    "turn": int(summary.get("turn") or 0),
                    "before_state_hash": self.state_hash(),
                    "before_prng_seed": summary.get("prngSeed"),
                    "request_state": summary.get("requestState"),
                    "agent_request_state": agent_req.get("requestState") if agent_req else None,
                    "opponent_request_state": opponent_req.get("requestState") if opponent_req else None,
                    "agent_choice": None,
                    "opponent_choice": None,
                    "choice_events": [],
                }
            if agent_req and agent_req.get("requestState"):
                selected = action if first else (
                    agent_policy(request) if agent_policy is not None else action
                )
                if selected is None:
                    raise ValueError("agent policy returned no action")
                response = self.bridge.choose(agent_side, str(selected))
                accepted = response["accepted"]
                if not accepted:
                    raise ValueError(
                        f"Showdown rejected agent action {selected!r}: "
                        f"{response.get('choice_errors', '')}"
                    )
                if trace_event is not None:
                    trace_event["agent_choice"] = str(selected)
                    trace_event["choice_events"].append(
                        {
                            "side": agent_side,
                            "choice": str(selected),
                            "state_hash": response.get("state_hash"),
                            "summary": response.get("summary"),
                            "log_tail": list(response.get("log_tail") or [])[-8:],
                        }
                    )
            if opponent_req and opponent_req.get("requestState"):
                selected_opp = opponent_policy(request)
                if selected_opp is None:
                    raise ValueError("opponent policy returned no action")
                response = self.bridge.choose(opponent_side, str(selected_opp))
                accepted = response["accepted"]
                if not accepted:
                    raise ValueError(
                        f"Showdown rejected opponent action {selected_opp!r}: "
                        f"{response.get('choice_errors', '')}"
                    )
                if trace_event is not None:
                    trace_event["opponent_choice"] = str(selected_opp)
                    trace_event["choice_events"].append(
                        {
                            "side": opponent_side,
                            "choice": str(selected_opp),
                            "state_hash": response.get("state_hash"),
                            "summary": response.get("summary"),
                            "log_tail": list(response.get("log_tail") or [])[-8:],
                        }
                    )
            if not (agent_req and agent_req.get("requestState")) and not (
                opponent_req and opponent_req.get("requestState")
            ):
                # A synchronous Battle object has no work to advance while it
                # is between requests.  Do not manufacture a horizon step (or
                # spin until the cap) for such a snapshot.
                break
            first = False
            steps += 1
            summary = self.bridge.request()["summary"]
            if trace_event is not None:
                trace_event["after_state_hash"] = self.state_hash()
                trace_event["after_prng_seed"] = summary.get("prngSeed")
                trace_event["after_turn"] = int(summary.get("turn") or 0)
                trace_event["ended"] = bool(summary.get("ended"))
                trace.append(trace_event)
        reward, winner = self._reward(summary, agent_side=agent_side, agent_name=self.agent_name)
        if summary.get("ended"):
            terminal_status = "win" if reward > 0 else "loss" if reward < 0 else "tie"
        else:
            terminal_status = terminal_status or "censored_horizon"
        sides = {str(row.get("id")): row for row in (summary.get("sides") or []) if row}
        agent_row = sides.get(agent_side) or {}
        opponent_row = sides.get(opponent_side) or {}
        agent_max = float(agent_row.get("totalMaxHp") or 0.0)
        opponent_max = float(opponent_row.get("totalMaxHp") or 0.0)
        hp_difference = None
        if agent_max > 0 and opponent_max > 0:
            hp_difference = float(
                float(agent_row.get("totalHp") or 0.0) / agent_max
                - float(opponent_row.get("totalHp") or 0.0) / opponent_max
            )
        elapsed = time.monotonic() - started
        return RolloutResult(
            return_value=reward if summary.get("ended") else None,
            final_state_hash=self.state_hash(),
            prng_seed=prng_seed if prng_seed is not None else summary.get("prngSeed"),
            horizon=steps,
            terminal=bool(summary.get("ended")),
            terminal_status=terminal_status or winner,
            censored=not bool(summary.get("ended")),
            hp_difference=hp_difference,
            wall_clock_seconds=elapsed,
            trace=tuple(trace) if trace is not None else None,
        )
