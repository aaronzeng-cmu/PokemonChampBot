"""Fast, fixed validation decisions for monitoring PPO policy drift."""

from __future__ import annotations

import json
import hashlib
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.core.training.mmap_dataset import DoublesMmapStore
from src.core.training.replay_splits import load_split_indices
from src.doubles.data.action_codec import format_log_action_pair
from src.doubles.data.action_space_spec import ACTION_UNKNOWN
from src.doubles.data.log_action_mask import base_slot_masks
from src.doubles.data.replay_parser import find_sample_view_state
from src.doubles.rl.custom_policy import is_joint_legal


@dataclass(frozen=True)
class ValidationProbe:
    global_index: int
    category: str
    replay_id: str
    turn: int
    side: str
    sample_kind: str
    state: str
    token_ids: np.ndarray
    mask0: np.ndarray
    mask1: np.ndarray
    truth: tuple[int, int]
    truth_label: str
    view: Any | None = None

    @property
    def action_mask(self) -> np.ndarray:
        return np.concatenate([self.mask0, self.mask1]).astype(bool, copy=False)


@torch.inference_mode()
def evaluate_zero_update_parity(
    model: Any,
    probes: Sequence[ValidationProbe],
    *,
    bc_model_path: Path,
    device: str = "cpu",
) -> dict[str, Any]:
    """Verify a freshly initialized PPO policy reproduces its BC parent.

    This is intentionally evaluated through the same deterministic joint-MAP
    decoder used by deployment.  A PPO checkpoint that starts with a different
    action on any fixed probe is not a valid continuation of the BC policy.
    """
    from src.cv_bridge.bc_policy import BCPolicy

    parent = BCPolicy(bc_model_path, device=device)
    mismatches: list[dict[str, Any]] = []
    for probe in probes:
        roster: list[str] = []
        if probe.view is not None:
            roster = list(
                (getattr(probe.view, "team_roster", {}) or {}).get(probe.side, [])
                or []
            )
        masks = {"slot_a": probe.mask0, "slot_b": probe.mask1}
        expected = parent._select(
            probe.token_ids,
            masks,
            roster_species=roster,
        )
        if isinstance(expected, int):
            expected_pair = (int(expected),)
        else:
            expected_pair = tuple(int(value) for value in expected)
        predicted, _ = model.predict(
            np.asarray(probe.token_ids, dtype=np.float32),
            deterministic=True,
            action_masks=probe.action_mask,
        )
        predicted_values = np.asarray(predicted, dtype=np.int64).reshape(-1)
        predicted_pair = tuple(int(value) for value in predicted_values[:2])
        if predicted_pair != expected_pair:
            mismatches.append(
                {
                    "global_index": probe.global_index,
                    "replay_id": probe.replay_id,
                    "turn": probe.turn,
                    "side": probe.side,
                    "expected": list(expected_pair),
                    "predicted": list(predicted_pair),
                }
            )
    total = len(probes)
    return {
        "schema_version": 1,
        "bc_model": str(Path(bc_model_path).resolve()),
        "bc_model_sha256": hashlib.sha256(Path(bc_model_path).read_bytes()).hexdigest(),
        "probe_count": total,
        "exact_matches": total - len(mismatches),
        "mismatch_count": len(mismatches),
        "passed": bool(total > 0 and not mismatches),
        "mismatches": mismatches,
    }


def _balanced_examples(examples: list[dict], count: int) -> list[dict]:
    if count <= 0:
        return []
    categories: dict[str, list[dict]] = {}
    for example in examples:
        categories.setdefault(str(example.get("category", "other")), []).append(example)
    selected: list[dict] = []
    offsets = {category: 0 for category in categories}
    while len(selected) < min(count, len(examples)):
        added = False
        for category, rows in categories.items():
            offset = offsets[category]
            if offset < len(rows):
                selected.append(rows[offset])
                offsets[category] += 1
                added = True
                if len(selected) >= count:
                    break
        if not added:
            break
    return selected


def load_validation_probes(
    *,
    report_path: Path,
    measurement_manifest: Path,
    raw_logs: Path,
    source_name: str | None = None,
    count: int = 12,
) -> list[ValidationProbe]:
    """Load a balanced subset of preselected, authoritative MB validation rows."""
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if report.get("split") != "validation" or not report.get("inspection_only"):
        raise ValueError("Validation probes require an inspection-only validation report")
    report_source = report.get("source")
    source_name = str(source_name or report_source or "reg_mb")
    if report_source is not None and str(report_source) != source_name:
        raise ValueError(
            f"Validation probe source mismatch: report={report_source!r}, "
            f"requested={source_name!r}"
        )
    mmap_dir, validation_indices, source = load_split_indices(
        measurement_manifest, source_name, str(report.get("split", "validation"))
    )
    expected_fingerprint = source["report"]["metadata_fingerprint_sha256"]
    if report.get("measurement_fingerprint_sha256") != expected_fingerprint:
        raise ValueError("Validation probe report does not match the measurement lineage")
    allowed = {int(index) for index in validation_indices}
    store = DoublesMmapStore(mmap_dir)
    probes: list[ValidationProbe] = []

    for example in _balanced_examples(list(report.get("examples", [])), count):
        global_index = int(example["global_index"])
        if global_index not in allowed:
            raise ValueError(f"Probe row {global_index} is not in MB validation")
        stored = store.get(global_index)
        meta = stored["meta"]
        for field in ("replay_id", "turn", "side", "sample_kind"):
            if str(meta[field]) != str(example[field]):
                raise ValueError(f"Probe metadata drift at row {global_index}: {field}")
        view = find_sample_view_state(
            raw_logs,
            replay_id=str(meta["replay_id"]),
            turn=int(meta["turn"]),
            side=str(meta["side"]),
            sample_kind=str(meta["sample_kind"]),
        )
        if view is None:
            raise FileNotFoundError(
                f"Could not reconstruct validation probe {meta['replay_id']} turn {meta['turn']}"
            )
        if str(meta["sample_kind"]) == "force_switch":
            # The stored masks are the exact pre-choice masks for partial
            # replacement samples; their post-choice replay view cannot recover them.
            mask0 = stored["mask_slot0"].numpy().astype(bool)
            mask1 = stored["mask_slot1"].numpy().astype(bool)
        else:
            mask0, mask1 = base_slot_masks(
                view,
                str(meta["side"]),
                str(meta["sample_kind"]),
            )
        probes.append(
            ValidationProbe(
                global_index=global_index,
                category=str(example["category"]),
                replay_id=str(meta["replay_id"]),
                turn=int(meta["turn"]),
                side=str(meta["side"]),
                sample_kind=str(meta["sample_kind"]),
                state=str(example["state"]),
                token_ids=stored["tokens"].numpy().astype(np.float32),
                mask0=np.asarray(mask0, dtype=bool),
                mask1=np.asarray(mask1, dtype=bool),
                truth=(
                    int(stored["action_slot0"]),
                    int(stored["action_slot1"]),
                ),
                truth_label=str(example["logged_action_label"]),
                view=view,
            )
        )
    if not probes:
        raise ValueError("Validation probe report selected no examples")
    return probes


def _action_label(probe: ValidationProbe, actions: tuple[int, int]) -> str:
    if probe.view is None:
        return f"slot0={actions[0]}, slot1={actions[1]}"
    return format_log_action_pair(probe.view, probe.side, *actions)


@torch.inference_mode()
def evaluate_validation_probes(
    model: Any,
    probes: Sequence[ValidationProbe],
    *,
    step: int,
    candidate_id: str,
    run_start_actions: Sequence[tuple[int, int]] | None = None,
) -> dict:
    """Score deterministic PPO decisions on fixed validation states."""
    observations = np.stack([probe.token_ids for probe in probes]).astype(np.float32)
    action_masks = np.stack([probe.action_mask for probe in probes]).astype(bool)
    predicted, _ = model.predict(
        observations,
        deterministic=True,
        action_masks=action_masks,
    )
    predicted = np.asarray(predicted, dtype=np.int64).reshape(len(probes), 2)

    policy = model.policy
    obs_tensor, _ = policy.obs_to_tensor(observations)
    action_tensor = torch.as_tensor(predicted, dtype=torch.long, device=policy.device)
    mask_tensor = torch.as_tensor(action_masks, dtype=torch.bool, device=policy.device)
    _values, log_prob, entropy = policy.evaluate_actions(
        obs_tensor,
        action_tensor,
        action_masks=mask_tensor,
    )
    probabilities = torch.exp(log_prob).detach().cpu().numpy()
    entropies = (
        entropy.detach().cpu().numpy()
        if entropy is not None
        else np.full(len(probes), np.nan)
    )

    slot_hits = valid_slots = joint_hits = valid_joint = 0
    legal_count = 0
    agreement = 0
    examples: list[dict] = []
    for index, (probe, raw_actions) in enumerate(zip(probes, predicted, strict=True)):
        actions = (int(raw_actions[0]), int(raw_actions[1]))
        truth0, truth1 = probe.truth
        valid0 = truth0 != ACTION_UNKNOWN
        valid1 = truth1 != ACTION_UNKNOWN
        valid_slots += int(valid0) + int(valid1)
        slot_hits += int(valid0 and actions[0] == truth0)
        slot_hits += int(valid1 and actions[1] == truth1)
        joint_correct: bool | None = None
        if valid0 and valid1:
            valid_joint += 1
            joint_correct = actions == probe.truth
            joint_hits += int(joint_correct)
        legal = is_joint_legal(
            probe.mask0,
            probe.mask1,
            *actions,
            force_switch=probe.sample_kind == "force_switch",
        )
        legal_count += int(legal)
        start_actions = (
            tuple(run_start_actions[index]) if run_start_actions is not None else None
        )
        if start_actions is not None:
            agreement += int(actions == start_actions)
        examples.append(
            {
                "global_index": probe.global_index,
                "category": probe.category,
                "replay_id": probe.replay_id,
                "turn": probe.turn,
                "side": probe.side,
                "sample_kind": probe.sample_kind,
                "state": probe.state,
                "logged_actions": list(probe.truth),
                "logged_action_label": probe.truth_label,
                "run_start_actions": list(start_actions) if start_actions else None,
                "run_start_action_label": (
                    _action_label(probe, start_actions) if start_actions else None
                ),
                "candidate_actions": list(actions),
                "candidate_action_label": _action_label(probe, actions),
                "candidate_probability": float(probabilities[index]),
                "policy_entropy": float(entropies[index]),
                "legal": legal,
                "joint_correct": joint_correct,
                "changed_from_run_start": (
                    actions != start_actions if start_actions is not None else None
                ),
            }
        )

    count = len(probes)
    metrics = {
        "slot_top1": slot_hits / max(1, valid_slots),
        "joint_top1": joint_hits / max(1, valid_joint),
        "legal_rate": legal_count / count,
        "mean_selected_probability": float(np.mean(probabilities)),
        "mean_policy_entropy": float(np.nanmean(entropies)),
        "run_start_joint_agreement": (
            agreement / count if run_start_actions is not None else None
        ),
    }
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inspection_only": True,
        "candidate_id": candidate_id,
        "step": int(step),
        "probe_count": count,
        "metrics": metrics,
        "examples": examples,
        "note": (
            "Fixed MB validation probes are a behavior-drift diagnostic, not a "
            "promotion gate or training source."
        ),
    }


def write_validation_probe_report(report: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    latest = output_dir / "latest.json"
    temporary = output_dir / "latest.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(latest)
    with (output_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(report, separators=(",", ":")) + "\n")
