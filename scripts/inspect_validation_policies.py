#!/usr/bin/env python3
"""Generate human-readable exact-validation examples for two V2b policies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_joint_decoder import _load_exact_rows, _record, _rates
from src.core.data.state_tokenizer import human_readable_state
from src.core.model.transformer_bot import VGCBehaviorCloner, load_model
from src.core.training.mmap_dataset import DoublesMmapStore
from src.core.training.replay_splits import load_split_indices
from src.doubles.battle.joint_action_scorer import (
    score_autoregressive_legal_joint_actions,
)
from src.doubles.data.action_codec import format_log_action_pair
from src.doubles.data.action_space_spec import ACTION_UNKNOWN
from src.doubles.data.log_action_mask import _apply_joint_turn_constraints
from src.doubles.data.replay_parser import find_sample_view_state
from src.doubles.evaluation.bc_examples import format_state_brief


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class PolicyPrediction:
    actions: tuple[int, int]
    confidence: float
    truth_probability: float | None


def _ordered_global_indices(
    mmap_dir: Path, indices: np.ndarray
) -> tuple[list[int], list[dict]]:
    """Mirror the exact-row evaluator's replay-sorted output order."""
    store = DoublesMmapStore(mmap_dir)
    by_replay: dict[str, list[int]] = defaultdict(list)
    for raw_index in indices:
        global_index = int(raw_index)
        replay_id = str(store.get(global_index)["meta"]["replay_id"])
        by_replay[replay_id].append(global_index)
    ordered = [
        global_index
        for replay_id in sorted(by_replay)
        for global_index in sorted(by_replay[replay_id])
    ]
    metadata = [store.get(index)["meta"] for index in ordered]
    return ordered, metadata


def _legal_log_probability(
    logits: torch.Tensor, mask: np.ndarray, action: int
) -> float | None:
    legal = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    if action == ACTION_UNKNOWN or not 0 <= action < len(legal) or not bool(legal[action]):
        return None
    legal_indices = torch.nonzero(legal, as_tuple=False).flatten()
    offset = int(torch.nonzero(legal_indices == action, as_tuple=False)[0].item())
    return float(torch.log_softmax(logits[legal_indices], dim=0)[offset].item())


def _score_model(
    model_path: Path,
    tokens: torch.Tensor,
    y0: torch.Tensor,
    y1: torch.Tensor,
    masks0: list[np.ndarray],
    masks1: list[np.ndarray],
    sample_kinds: list[str],
    *,
    batch_size: int,
    device: str,
) -> tuple[VGCBehaviorCloner, list[PolicyPrediction], dict]:
    model = load_model(model_path, device=device)
    if model.action_space != "doubles" or not model.config.slot1_conditioned:
        raise SystemExit(f"Inspection currently requires a V2b doubles checkpoint: {model_path}")
    predictions: list[PolicyPrediction] = []
    metrics = {"slot_hits": 0, "joint_hits": 0, "valid_slots": 0, "valid_joint_samples": 0}

    for start in tqdm(
        range(0, len(tokens), batch_size),
        desc=f"Scoring {model_path.stem}",
        unit="batch",
    ):
        stop = min(start + batch_size, len(tokens))
        xb = tokens[start:stop].to(device)
        with torch.no_grad():
            pooled = model.encode_state(xb)
            logits0_batch = model.slot0_logits_from_pooled(pooled).cpu()
            logits1_batch = model.all_conditioned_slot1_logits(pooled).cpu()

        for offset in range(stop - start):
            row = start + offset
            force_switch = sample_kinds[row] == "force_switch"
            logits0 = logits0_batch[offset]
            logits1 = logits1_batch[offset]
            selected = score_autoregressive_legal_joint_actions(
                logits0,
                lambda a0, logits1=logits1: logits1[a0],
                masks0[row],
                lambda a0, row=row: _apply_joint_turn_constraints(
                    masks1[row], a0=a0, force_switch=force_switch
                ),
            )
            truth0 = int(y0[row])
            truth1 = int(y1[row])
            logp0 = _legal_log_probability(logits0, masks0[row], truth0)
            truth_mask1 = _apply_joint_turn_constraints(
                masks1[row], a0=truth0, force_switch=force_switch
            )
            logp1 = (
                _legal_log_probability(logits1[truth0], truth_mask1, truth1)
                if logp0 is not None and truth0 != ACTION_UNKNOWN
                else None
            )
            truth_probability = (
                math.exp(logp0 + logp1)
                if logp0 is not None and logp1 is not None
                else None
            )
            pred = selected.actions
            _record(metrics, pred, truth0, truth1)
            predictions.append(
                PolicyPrediction(
                    actions=pred,
                    confidence=math.exp(selected.score),
                    truth_probability=truth_probability,
                )
            )
    return model, predictions, _rates(metrics)


def _joint_candidates(
    model: VGCBehaviorCloner,
    token: torch.Tensor,
    mask0: np.ndarray,
    mask1: np.ndarray,
    *,
    force_switch: bool,
    device: str,
    top_k: int,
) -> list[tuple[tuple[int, int], float]]:
    with torch.no_grad():
        pooled = model.encode_state(token.unsqueeze(0).to(device))
        logits0 = model.slot0_logits_from_pooled(pooled)[0].cpu()
        logits1 = model.all_conditioned_slot1_logits(pooled)[0].cpu()
    legal0 = torch.nonzero(torch.as_tensor(mask0, dtype=torch.bool), as_tuple=False).flatten()
    logp0 = torch.log_softmax(logits0[legal0], dim=0)
    choices: list[tuple[tuple[int, int], float]] = []
    for offset, raw_a0 in enumerate(legal0):
        a0 = int(raw_a0.item())
        final1 = _apply_joint_turn_constraints(
            mask1, a0=a0, force_switch=force_switch
        )
        legal1 = torch.nonzero(
            torch.as_tensor(final1, dtype=torch.bool), as_tuple=False
        ).flatten()
        if not len(legal1):
            continue
        logp1 = torch.log_softmax(logits1[a0, legal1], dim=0)
        for inner, raw_a1 in enumerate(legal1):
            probability = math.exp(float((logp0[offset] + logp1[inner]).item()))
            choices.append(((a0, int(raw_a1.item())), probability))
    choices.sort(key=lambda item: (-item[1], item[0]))
    return choices[:top_k]


def _is_joint_correct(prediction: PolicyPrediction, truth: tuple[int, int]) -> bool:
    return prediction.actions == truth


def _take_diverse(
    pool: list[int], count: int, metadata: list[dict], used: set[int]
) -> list[int]:
    selected: list[int] = []
    replays = {str(metadata[index]["replay_id"]) for index in used}
    for index in pool:
        replay_id = str(metadata[index]["replay_id"])
        if index in used or replay_id in replays:
            continue
        selected.append(index)
        used.add(index)
        replays.add(replay_id)
        if len(selected) >= count:
            return selected
    for index in pool:
        if index in used:
            continue
        selected.append(index)
        used.add(index)
        if len(selected) >= count:
            break
    return selected


def _format_probability(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--baseline-name", default="baseline")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", default="reg_mb")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--raw-logs", type=Path, default=Path("data/raw_logs/reg_mb"))
    parser.add_argument("--examples-per-category", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    if args.split == "test":
        raise SystemExit("This inspection tool intentionally refuses the sealed test split")
    mmap_dir, indices, source = load_split_indices(
        args.manifest.resolve(), args.source, args.split
    )
    tokens, y0, y1, masks0, masks1, sample_kinds, replay_count = _load_exact_rows(
        mmap_dir, indices, args.raw_logs.resolve()
    )
    global_indices, metadata = _ordered_global_indices(mmap_dir, indices)
    if len(global_indices) != len(tokens):
        raise RuntimeError("Exact-row metadata order does not match reconstructed tensors")

    baseline_path = args.baseline.resolve()
    candidate_path = args.candidate.resolve()
    baseline_model, baseline, baseline_metrics = _score_model(
        baseline_path,
        tokens,
        y0,
        y1,
        masks0,
        masks1,
        sample_kinds,
        batch_size=args.batch_size,
        device=args.device,
    )
    candidate_model, candidate, candidate_metrics = _score_model(
        candidate_path,
        tokens,
        y0,
        y1,
        masks0,
        masks1,
        sample_kinds,
        batch_size=args.batch_size,
        device=args.device,
    )

    categories: dict[str, list[int]] = defaultdict(list)
    fully_labeled = 0
    for row, (truth0, truth1) in enumerate(zip(y0.tolist(), y1.tolist(), strict=True)):
        if truth0 == ACTION_UNKNOWN or truth1 == ACTION_UNKNOWN:
            continue
        fully_labeled += 1
        truth = (int(truth0), int(truth1))
        base_ok = _is_joint_correct(baseline[row], truth)
        cand_ok = _is_joint_correct(candidate[row], truth)
        if cand_ok and not base_ok:
            category = "candidate_gain"
        elif base_ok and not cand_ok:
            category = "candidate_regression"
        elif base_ok and cand_ok:
            category = "both_correct"
        elif baseline[row].actions == candidate[row].actions:
            category = "both_wrong_agree"
        else:
            category = "both_wrong_disagree"
        categories[category].append(row)

    def priority(index: int) -> tuple[float, float, int]:
        return (
            -max(baseline[index].confidence, candidate[index].confidence),
            -abs(baseline[index].confidence - candidate[index].confidence),
            global_indices[index],
        )

    for pool in categories.values():
        pool.sort(key=priority)
    force_switch_pool = [
        row
        for row in range(len(tokens))
        if sample_kinds[row] == "force_switch"
        and (
            int(y0[row]) != ACTION_UNKNOWN
            or int(y1[row]) != ACTION_UNKNOWN
        )
    ]
    force_switch_pool.sort(key=priority)

    used: set[int] = set()
    selected: list[tuple[str, int]] = []
    selection_order = (
        ("candidate_gain", categories["candidate_gain"]),
        ("candidate_regression", categories["candidate_regression"]),
        ("both_wrong_disagree", categories["both_wrong_disagree"]),
        ("both_wrong_agree", categories["both_wrong_agree"]),
        ("both_correct", categories["both_correct"]),
        ("force_switch", force_switch_pool),
    )
    for category, pool in selection_order:
        picked = _take_diverse(
            pool, args.examples_per_category, metadata, used
        )
        selected.extend((category, row) for row in picked)

    comparison_counts = {name: len(pool) for name, pool in sorted(categories.items())}
    selected_rows: list[dict] = []
    markdown = [
        "# Regulation MB validation policy examples",
        "",
        "> Inspection only: these rows belong to validation and must never be used for training or hyperparameter fitting.",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Exact source: `{args.source}/{args.split}` — {len(tokens):,} rows, {replay_count:,} replays",
        f"Baseline: `{args.baseline_name}` — {baseline_metrics['slot_top1']:.2%} slot / {baseline_metrics['joint_top1']:.2%} joint",
        f"Candidate: `{args.candidate_name}` — {candidate_metrics['slot_top1']:.2%} slot / {candidate_metrics['joint_top1']:.2%} joint",
        "",
        "Comparison counts among fully labelled joint decisions:",
        "",
    ]
    for name, count in comparison_counts.items():
        markdown.append(f"- `{name}`: {count:,}")

    for number, (category, row) in enumerate(selected, start=1):
        meta = metadata[row]
        view = find_sample_view_state(
            args.raw_logs.resolve(),
            replay_id=str(meta["replay_id"]),
            turn=int(meta["turn"]),
            side=str(meta["side"]),
            sample_kind=str(meta["sample_kind"]),
        )
        if view is None:
            raise RuntimeError(f"Could not reconstruct view for validation row {global_indices[row]}")
        truth = (int(y0[row]), int(y1[row]))
        truth_label = format_log_action_pair(view, str(meta["side"]), *truth)
        base_top = _joint_candidates(
            baseline_model,
            tokens[row],
            masks0[row],
            masks1[row],
            force_switch=sample_kinds[row] == "force_switch",
            device=args.device,
            top_k=args.top_k,
        )
        cand_top = _joint_candidates(
            candidate_model,
            tokens[row],
            masks0[row],
            masks1[row],
            force_switch=sample_kinds[row] == "force_switch",
            device=args.device,
            top_k=args.top_k,
        )
        state_text = format_state_brief(human_readable_state(view, str(meta["side"])))

        def choices_to_rows(choices: list[tuple[tuple[int, int], float]]) -> list[dict]:
            return [
                {
                    "actions": list(actions),
                    "probability": probability,
                    "label": format_log_action_pair(view, str(meta["side"]), *actions),
                    "is_logged_action": actions == truth,
                }
                for actions, probability in choices
            ]

        base_choices = choices_to_rows(base_top)
        cand_choices = choices_to_rows(cand_top)
        selected_rows.append(
            {
                "example": number,
                "category": category,
                "global_index": global_indices[row],
                "replay_id": meta["replay_id"],
                "turn": int(meta["turn"]),
                "side": meta["side"],
                "sample_kind": meta["sample_kind"],
                "state": state_text,
                "logged_actions": list(truth),
                "logged_action_label": truth_label,
                args.baseline_name: {
                    "prediction": list(baseline[row].actions),
                    "confidence": baseline[row].confidence,
                    "logged_action_probability": baseline[row].truth_probability,
                    "top_joint_actions": base_choices,
                },
                args.candidate_name: {
                    "prediction": list(candidate[row].actions),
                    "confidence": candidate[row].confidence,
                    "logged_action_probability": candidate[row].truth_probability,
                    "top_joint_actions": cand_choices,
                },
            }
        )
        markdown.extend(
            [
                "",
                f"## Example {number}: {category.replace('_', ' ')}",
                "",
                f"`{meta['replay_id']}` turn {meta['turn']} `{meta['side']}` / `{meta['sample_kind']}` — dataset row `{global_indices[row]}`",
                "",
                "```text",
                state_text,
                "```",
                "",
                f"Logged action: `{truth_label}`",
            ]
        )
        for name, prediction, choices in (
            (args.baseline_name, baseline[row], base_choices),
            (args.candidate_name, candidate[row], cand_choices),
        ):
            predicted_label = format_log_action_pair(
                view, str(meta["side"]), *prediction.actions
            )
            markdown.extend(
                [
                    "",
                    f"{name}: `{predicted_label}` — top-pair {_format_probability(prediction.confidence)}, logged-pair {_format_probability(prediction.truth_probability)}",
                    "",
                ]
            )
            for rank, choice in enumerate(choices, start=1):
                marker = " ← logged" if choice["is_logged_action"] else ""
                markdown.append(
                    f"{rank}. {_format_probability(choice['probability'])} — `{choice['label']}`{marker}"
                )

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inspection_only": True,
        "measurement_manifest": str(args.manifest.resolve()),
        "measurement_fingerprint_sha256": source["report"]["metadata_fingerprint_sha256"],
        "source": args.source,
        "split": args.split,
        "samples": len(tokens),
        "replays": replay_count,
        "fully_labeled_joint_samples": fully_labeled,
        "comparison_counts": comparison_counts,
        "baseline": {
            "name": args.baseline_name,
            "model": str(baseline_path),
            "sha256": _sha256(baseline_path),
            "metrics": baseline_metrics,
        },
        "candidate": {
            "name": args.candidate_name,
            "model": str(candidate_path),
            "sha256": _sha256(candidate_path),
            "metrics": candidate_metrics,
        },
        "examples": selected_rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(markdown) + "\n", encoding="utf-8")
    json_path = args.out.with_suffix(".json")
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "examples"}, indent=2))
    print(f"Markdown examples: {args.out.resolve()}")
    print(f"JSON examples: {json_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
