#!/usr/bin/env python3
"""Compare two BC checkpoints on exact inputs captured during live battles.

This is an offline shadow evaluation. It reads ``model_context.jsonl`` files,
never opens the game, and never sends controller input. Historical policy
previews are reported only as a drift reference; they are not expert labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.model.transformer_bot import load_model
from src.doubles.battle.joint_action_scorer import (
    score_additive_legal_joint_actions,
    score_autoregressive_legal_joint_actions,
)
from src.doubles.battle.move_order import apply_joint_slot1_mask_numpy


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}") from exc
            if isinstance(row, dict):
                yield row


def _context_identity(root: Path, path: Path, report: dict[str, Any]) -> str:
    relative = path.relative_to(root)
    parts = relative.parts
    session = parts[0] if len(parts) > 0 else "unknown_session"
    battle = parts[2] if len(parts) > 2 else "unknown_battle"
    decision = int(report.get("decision_index") or 0)
    return f"{session}/{battle}/decision_{decision:03d}"


def _load_contexts(root: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Load exact inputs, keeping the last copy of a repeated decision."""
    by_id: dict[str, dict[str, Any]] = {}
    raw_rows = 0
    skipped_without_input = 0
    for path in sorted(root.glob("session_*/battles/battle_*/model_context.jsonl")):
        for wrapper in _jsonl(path):
            raw_rows += 1
            report = wrapper.get("report", wrapper)
            if not isinstance(report, dict) or not isinstance(report.get("model_input"), dict):
                skipped_without_input += 1
                continue
            identity = _context_identity(root, path, report)
            by_id[identity] = {
                "id": identity,
                "path": str(path),
                "report": report,
            }
    return list(by_id.values()), {
        "raw_rows": raw_rows,
        "skipped_without_exact_input": skipped_without_input,
        "duplicate_exact_rows": raw_rows - skipped_without_input - len(by_id),
    }


def _predict(
    model: torch.nn.Module,
    token_batch: torch.Tensor,
    contexts: list[dict[str, Any]],
) -> list[tuple[int, int]]:
    conditioned = bool(getattr(getattr(model, "config", None), "slot1_conditioned", False))
    with torch.no_grad():
        if conditioned:
            pooled = model.encode_state(token_batch)
            logits0 = model.slot0_logits_from_pooled(pooled)
            conditional_logits1 = model.all_conditioned_slot1_logits(pooled)
            logits1 = None
        else:
            logits0, logits1 = model(token_batch)
            conditional_logits1 = None

    predictions: list[tuple[int, int]] = []
    for index, context in enumerate(contexts):
        report = context["report"]
        model_input = report["model_input"]
        mask0 = np.asarray(model_input["slot_a_mask"], dtype=bool)
        mask1 = np.asarray(model_input["slot_b_mask"], dtype=bool)
        force_switch = bool(report.get("force_switch"))
        if mask0.shape != (logits0.shape[-1],) or mask1.shape != (logits0.shape[-1],):
            raise ValueError(
                f"{context['id']} mask shape does not match action space: "
                f"{mask0.shape}, {mask1.shape}, expected {(logits0.shape[-1],)}"
            )
        final_mask1 = lambda a0: apply_joint_slot1_mask_numpy(
            mask1,
            a0_canonical=a0,
            force_switch=force_switch,
        )
        if conditioned:
            assert conditional_logits1 is not None
            selection = score_autoregressive_legal_joint_actions(
                logits0[index],
                lambda a0, i=index: conditional_logits1[i, a0],
                mask0,
                final_mask1,
            )
        else:
            assert logits1 is not None
            selection = score_additive_legal_joint_actions(
                logits0[index], logits1[index], mask0, final_mask1
            )
        predictions.append(selection.actions)
    return predictions


def _action_kind(action: int) -> str:
    if action == 0:
        return "pass"
    if 1 <= action <= 6:
        return "switch"
    return "move"


def _recorded_preview(report: dict[str, Any]) -> tuple[int, int] | None:
    preview = report.get("policy_preview")
    if not isinstance(preview, dict):
        return None
    a0, a1 = preview.get("argmax_a"), preview.get("argmax_b_joint")
    if isinstance(a0, int) and isinstance(a1, int):
        return a0, a1
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("logs/deploy"))
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--candidate-label", default="candidate")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--details-out", type=Path)
    args = parser.parse_args()

    root = args.root.resolve()
    baseline_path = args.baseline.resolve()
    candidate_path = args.candidate.resolve()
    contexts, ingestion = _load_contexts(root)
    if not contexts:
        raise ValueError(f"No exact model inputs found below {root}")

    token_arrays = [np.asarray(row["report"]["model_input"]["token_ids"]) for row in contexts]
    expected_shape = token_arrays[0].shape
    if any(tokens.shape != expected_shape for tokens in token_arrays):
        raise ValueError("Captured token tensors do not all have the same shape")

    baseline = load_model(baseline_path, device=args.device)
    candidate = load_model(candidate_path, device=args.device)
    baseline.eval()
    candidate.eval()

    baseline_predictions: list[tuple[int, int]] = []
    candidate_predictions: list[tuple[int, int]] = []
    for start in range(0, len(contexts), args.batch_size):
        end = start + args.batch_size
        batch_contexts = contexts[start:end]
        batch = torch.as_tensor(
            np.stack(token_arrays[start:end]), dtype=torch.long, device=args.device
        )
        baseline_predictions.extend(_predict(baseline, batch, batch_contexts))
        candidate_predictions.extend(_predict(candidate, batch, batch_contexts))

    changed_joint = 0
    changed_slots = 0
    force_changed = 0
    recorded_total = 0
    baseline_recorded_matches = 0
    candidate_recorded_matches = 0
    transition_counts: Counter[str] = Counter()
    session_counts: Counter[str] = Counter()
    details: list[dict[str, Any]] = []

    for context, base_pred, candidate_pred in zip(
        contexts, baseline_predictions, candidate_predictions, strict=True
    ):
        report = context["report"]
        changed = base_pred != candidate_pred
        changed_joint += int(changed)
        changed_slots += int(base_pred[0] != candidate_pred[0]) + int(
            base_pred[1] != candidate_pred[1]
        )
        force_changed += int(changed and bool(report.get("force_switch")))
        session_counts[context["id"].split("/", 1)[0]] += 1
        for old, new in zip(base_pred, candidate_pred, strict=True):
            if old != new:
                transition_counts[f"{_action_kind(old)}->{_action_kind(new)}"] += 1

        recorded = _recorded_preview(report)
        if recorded is not None:
            recorded_total += 1
            baseline_recorded_matches += int(base_pred == recorded)
            candidate_recorded_matches += int(candidate_pred == recorded)

        human_state = report.get("human_state") or {}
        details.append(
            {
                "decision_id": context["id"],
                "force_switch": bool(report.get("force_switch")),
                "baseline_action": list(base_pred),
                "candidate_action": list(candidate_pred),
                "changed": changed,
                "recorded_preview_action": list(recorded) if recorded is not None else None,
                "board": {
                    "our_actives": [m.get("species") for m in human_state.get("our_actives", [])],
                    "opp_actives": [m.get("species") for m in human_state.get("opp_actives", [])],
                },
            }
        )

    sample_count = len(contexts)
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation": "offline_saved_live_context_shadow",
        "quality_label_note": (
            "No expert labels are used. Agreement with recorded_policy_preview measures "
            "checkpoint drift only and must not be interpreted as action quality."
        ),
        "input_root": str(root),
        "ingestion": ingestion,
        "counts": {
            "exact_decisions": sample_count,
            "ordinary_turns": sum(not bool(row["report"].get("force_switch")) for row in contexts),
            "force_switch_decisions": sum(bool(row["report"].get("force_switch")) for row in contexts),
            "changed_joint_decisions": changed_joint,
            "changed_slots": changed_slots,
            "changed_force_switch_decisions": force_changed,
            "recorded_preview_available": recorded_total,
            "baseline_recorded_preview_matches": baseline_recorded_matches,
            "candidate_recorded_preview_matches": candidate_recorded_matches,
        },
        "metrics": {
            "joint_disagreement_rate": changed_joint / sample_count,
            "slot_disagreement_rate": changed_slots / (2 * sample_count),
            "baseline_recorded_preview_agreement": baseline_recorded_matches / max(1, recorded_total),
            "candidate_recorded_preview_agreement": candidate_recorded_matches / max(1, recorded_total),
        },
        "models": {
            args.baseline_label: {
                "path": str(baseline_path),
                "sha256": _sha256(baseline_path),
                "slot1_conditioned": bool(
                    getattr(getattr(baseline, "config", None), "slot1_conditioned", False)
                ),
            },
            args.candidate_label: {
                "path": str(candidate_path),
                "sha256": _sha256(candidate_path),
                "slot1_conditioned": bool(
                    getattr(getattr(candidate, "config", None), "slot1_conditioned", False)
                ),
            },
        },
        "contexts_by_session": dict(sorted(session_counts.items())),
        "changed_slot_action_kinds": dict(sorted(transition_counts.items())),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    details_out = args.details_out or args.out.with_name(f"{args.out.stem}_details.jsonl")
    details_out.parent.mkdir(parents=True, exist_ok=True)
    with details_out.open("w", encoding="utf-8") as handle:
        for row in details:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")

    print(json.dumps(report, indent=2))
    print(f"Details: {details_out.resolve()}")


if __name__ == "__main__":
    main()
