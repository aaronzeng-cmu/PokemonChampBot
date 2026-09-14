#!/usr/bin/env python3
"""Evaluate a frozen-actor PPO critic on held-out baseline packets.

The general-team baseline captures exact observation/mask packets from V3a
battles on validation families.  This evaluator replays those packets offline
through a critic-only checkpoint, so the value head is tested on families that
were not used for its training rollouts.  Battle outcomes are terminal-return
proxies: the same battle-level return is attached to each decision packet.  No
counterfactual action ranking is claimed by this report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.ppo_compat import load_maskable_ppo  # noqa: E402
from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS  # noqa: E402
from src.doubles.data.action_space_spec import ACTION_SIZE  # noqa: E402


DEFAULT_BASELINE = ROOT / "models/experiments/general_team_baseline_v2/baseline_real.json"
DEFAULT_CHECKPOINT = ROOT / "models/experiments/general_team_critic_only_v1/candidate.zip"
DEFAULT_VOCAB = ROOT / "config/datasets/reg_mb_typed_vocab_v2.json"


def _resolve(value: Path | str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_or_none(value: float | None) -> float | None:
    if value is None or not math.isfinite(float(value)):
        return None
    return float(value)


def _explained_variance(labels: np.ndarray, predictions: np.ndarray) -> float | None:
    if labels.size == 0 or float(np.var(labels)) <= 1e-12:
        return None
    return _finite_or_none(1.0 - float(np.var(labels - predictions) / np.var(labels)))


def _correlation(labels: np.ndarray, predictions: np.ndarray) -> float | None:
    if labels.size < 2:
        return None
    labels_centered = labels - labels.mean()
    predictions_centered = predictions - predictions.mean()
    denominator = float(np.sqrt(np.sum(labels_centered**2) * np.sum(predictions_centered**2)))
    if denominator <= 1e-12:
        return None
    return _finite_or_none(float(np.sum(labels_centered * predictions_centered) / denominator))


def _metric_block(labels: Iterable[float], predictions: Iterable[float]) -> dict[str, object]:
    y = np.asarray(list(labels), dtype=np.float64)
    p = np.asarray(list(predictions), dtype=np.float64)
    if y.size != p.size:
        raise ValueError("labels and predictions must have equal length")
    return {
        "count": int(y.size),
        "label_mean": _finite_or_none(float(y.mean())) if y.size else None,
        "prediction_mean": _finite_or_none(float(p.mean())) if p.size else None,
        "prediction_std": _finite_or_none(float(p.std())) if p.size else None,
        "mse": _finite_or_none(float(np.mean((y - p) ** 2))) if y.size else None,
        "explained_variance": _explained_variance(y, p),
        "pearson_return_correlation": _correlation(y, p),
    }


def _extract_packets(
    report: dict[str, Any], *, source_candidate_id: str
) -> tuple[list[dict[str, Any]], list[str]]:
    if report.get("status") != "completed":
        raise ValueError(f"baseline report status is not completed: {report.get('status')!r}")
    if report.get("split") != "validation":
        raise ValueError(
            "critic packet evaluation requires the sealed validation split, "
            f"got {report.get('split')!r}"
        )
    packets: list[dict[str, Any]] = []
    skipped: list[str] = []
    for row_index, row in enumerate(report.get("records") or []):
        if row.get("candidate_id") != source_candidate_id:
            continue
        if row.get("timed_out") or row.get("turn_limit_hit") or row.get("same_turn_limit_hit"):
            skipped.append(f"row {row_index}: reliability failure")
            continue
        points = float(row.get("points", 0.5))
        for packet_index, trace in enumerate(row.get("trace_actions") or []):
            packet = trace.get("packet") if isinstance(trace, dict) else None
            if not isinstance(packet, dict):
                skipped.append(f"row {row_index} packet {packet_index}: missing packet")
                continue
            try:
                observation = np.asarray(packet.get("observation"), dtype=np.float32)
                mask = np.asarray(packet.get("mask"), dtype=bool)
                action = np.asarray(packet.get("action"), dtype=np.int64).reshape(-1)
            except (TypeError, ValueError):
                skipped.append(f"row {row_index} packet {packet_index}: malformed packet")
                continue
            if (
                observation.shape != (STACKED_N_TOKENS, N_FIELDS)
                or mask.shape != (ACTION_SIZE * 2,)
                or action.shape != (2,)
            ):
                skipped.append(f"row {row_index} packet {packet_index}: malformed packet")
                continue
            packets.append(
                {
                    "observation": observation,
                    "mask": mask,
                    "action": action,
                    "points": points,
                    "schedule_index": row.get("schedule_index"),
                    "learner_family_id": row.get("learner_family_id"),
                    "orientation": row.get("orientation"),
                    "opponent_policy_id": row.get("opponent_policy_id"),
                    "battle_key": (
                        row.get("schedule_index"),
                        row.get("opponent_policy_id"),
                        row.get("learner_team_id"),
                    ),
                }
            )
    if not packets:
        raise ValueError("baseline report contained no usable packets")
    return packets, skipped


def _predict_values(model: Any, observations: list[np.ndarray], *, batch_size: int) -> np.ndarray:
    values: list[np.ndarray] = []
    model.policy.set_training_mode(False)
    for start in range(0, len(observations), batch_size):
        batch = torch.as_tensor(
            np.asarray(observations[start : start + batch_size]),
            dtype=torch.float32,
            device=model.device,
        )
        with torch.no_grad():
            predicted = model.policy.predict_values(batch).detach().cpu().numpy().reshape(-1)
        values.append(predicted)
    return np.concatenate(values) if values else np.empty(0, dtype=np.float32)


def _packet_action_parity(model: Any, packets: list[dict[str, Any]]) -> dict[str, object]:
    matches = mismatches = 0
    examples: list[dict[str, object]] = []
    model.policy.set_training_mode(False)
    for packet in packets:
        action, _ = model.predict(
            packet["observation"],
            deterministic=True,
            action_masks=packet["mask"],
        )
        actual = np.asarray(action, dtype=np.int64).reshape(-1)
        expected = packet["action"]
        if actual.shape == expected.shape and np.array_equal(actual, expected):
            matches += 1
        else:
            mismatches += 1
            if len(examples) < 20:
                examples.append(
                    {
                        "battle_key": list(packet["battle_key"]),
                        "expected": expected.tolist(),
                        "actual": actual.tolist(),
                    }
                )
    return {
        "packet_count": len(packets),
        "exact_matches": matches,
        "mismatch_count": mismatches,
        "action_match_rate": (matches / len(packets)) if packets else None,
        "passed": mismatches == 0 and bool(packets),
        "mismatches": examples,
    }


def evaluate(
    checkpoint: Path,
    baseline_report: Path,
    *,
    source_candidate_id: str,
    device: str,
    batch_size: int,
) -> dict[str, Any]:
    report = json.loads(baseline_report.read_text(encoding="utf-8"))
    packets, skipped = _extract_packets(report, source_candidate_id=source_candidate_id)
    model = load_maskable_ppo(checkpoint, device=device)
    predictions = _predict_values(
        model,
        [packet["observation"] for packet in packets],
        batch_size=batch_size,
    )
    labels = np.asarray([packet["points"] for packet in packets], dtype=np.float64)
    packet_metrics = _metric_block(labels, predictions)

    grouped: dict[tuple[Any, ...], list[int]] = defaultdict(list)
    family_grouped: dict[str, list[int]] = defaultdict(list)
    orientation_grouped: dict[str, list[int]] = defaultdict(list)
    policy_grouped: dict[str, list[int]] = defaultdict(list)
    for index, packet in enumerate(packets):
        grouped[packet["battle_key"]].append(index)
        family_grouped[str(packet["learner_family_id"])].append(index)
        orientation_grouped[str(packet["orientation"])].append(index)
        policy_grouped[str(packet["opponent_policy_id"])].append(index)

    def aggregate(groups: dict[Any, list[int]]) -> dict[str, Any]:
        group_labels = [float(labels[indexes].mean()) for indexes in groups.values()]
        group_predictions = [float(predictions[indexes].mean()) for indexes in groups.values()]
        return {
            "groups": len(groups),
            "metrics": _metric_block(group_labels, group_predictions),
        }

    def aggregate_slice(indexes: list[int]) -> dict[str, Any]:
        """Compute battle-macro metrics inside one orientation/policy slice."""

        slice_groups: dict[tuple[Any, ...], list[int]] = defaultdict(list)
        for index in indexes:
            slice_groups[packets[index]["battle_key"]].append(index)
        return aggregate(slice_groups)

    output = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "baseline_report": str(baseline_report),
        "baseline_report_sha256": _sha256(baseline_report),
        "source_candidate_id": source_candidate_id,
        "source_split": report.get("split"),
        "label_definition": "terminal battle points repeated on each held-out decision packet; diagnostic return proxy, not counterfactual action supervision",
        "packet_count": len(packets),
        "skipped_packet_count": len(skipped),
        "skipped_examples": skipped[:20],
        "packet_metrics": packet_metrics,
        "battle_macro": aggregate(grouped),
        "family_macro": aggregate(family_grouped),
        "orientation_macro": {
            orientation: aggregate_slice(indexes)
            for orientation, indexes in orientation_grouped.items()
        },
        "opponent_policy_macro": {
            policy: aggregate_slice(indexes) for policy, indexes in policy_grouped.items()
        },
        "actor_packet_parity": _packet_action_parity(model, packets),
        "critic_only_contract": bool(getattr(model, "critic_only", False)),
        "timesteps": int(getattr(model, "num_timesteps", 0)),
    }
    return output


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--baseline-report", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--source-candidate-id", default="v3a")
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--mechanics-encoding", action="store_true", default=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    checkpoint = _resolve(args.checkpoint)
    baseline_report = _resolve(args.baseline_report)
    typed_vocab = _resolve(args.typed_vocab)
    if not checkpoint.is_file():
        parser.error(f"checkpoint not found: {checkpoint}")
    if not baseline_report.is_file():
        parser.error(f"baseline report not found: {baseline_report}")
    if not typed_vocab.is_file():
        parser.error(f"typed vocabulary not found: {typed_vocab}")
    os.environ["POKEMON_TYPED_VOCAB"] = str(typed_vocab)
    os.environ["POKEMON_MECHANICS_ENCODING"] = "1" if args.mechanics_encoding else "0"
    output = _resolve(args.out) if args.out is not None else checkpoint.with_suffix(".heldout_critic.json")
    result = evaluate(
        checkpoint,
        baseline_report,
        source_candidate_id=args.source_candidate_id,
        device=args.device,
        batch_size=args.batch_size,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(output),
                "packet_count": result["packet_count"],
                "battle_explained_variance": result["battle_macro"]["metrics"]["explained_variance"],
                "family_explained_variance": result["family_macro"]["metrics"]["explained_variance"],
                "actor_packet_parity": result["actor_packet_parity"]["passed"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
