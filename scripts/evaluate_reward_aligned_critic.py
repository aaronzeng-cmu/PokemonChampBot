#!/usr/bin/env python3
"""Evaluate a frozen-actor critic against exact transition return-to-go labels.

The companion collector stores the observation packet and the reward emitted
by :class:`CleanVGCRLEnv` for every decision.  This evaluator deliberately
does not repeat the battle outcome on each packet: it uses the backward,
per-transition discounted return-to-go and reports terminal outcome metrics as
a separate diagnostic.  All primary estimates are computed on uncensored
episodes from the sealed validation split and include family bootstrap
intervals.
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

from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS  # noqa: E402
from src.doubles.data.action_space_spec import ACTION_SIZE  # noqa: E402
from src.doubles.rl.ppo_compat import load_maskable_ppo  # noqa: E402
from src.doubles.rl.transition_dataset import discounted_return_to_go  # noqa: E402


DEFAULT_ROLLOUTS = ROOT / "models/experiments/general_team_reward_aligned_v1/validation_rollouts.json"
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
    return _finite_or_none(
        1.0 - float(np.var(labels - predictions) / np.var(labels))
    )


def _correlation(labels: np.ndarray, predictions: np.ndarray) -> float | None:
    if labels.size < 2:
        return None
    labels_centered = labels - labels.mean()
    predictions_centered = predictions - predictions.mean()
    denominator = float(
        np.sqrt(np.sum(labels_centered**2) * np.sum(predictions_centered**2))
    )
    if denominator <= 1e-12:
        return None
    return _finite_or_none(
        float(np.sum(labels_centered * predictions_centered) / denominator)
    )


def _metric_block(
    labels: Iterable[float], predictions: Iterable[float]
) -> dict[str, object]:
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


def _bootstrap_metric(
    groups: list[tuple[float, float]],
    *,
    seed: int,
    replicates: int,
) -> dict[str, object]:
    """Bootstrap grouped (family or battle) macro metrics with replacement."""

    if not groups or replicates <= 0:
        return {"groups": len(groups), "replicates": 0}
    rng = np.random.default_rng(seed)
    labels = np.asarray([row[0] for row in groups], dtype=np.float64)
    predictions = np.asarray([row[1] for row in groups], dtype=np.float64)
    values: dict[str, list[float]] = {
        "explained_variance": [],
        "pearson_return_correlation": [],
        "mse": [],
    }
    for _ in range(int(replicates)):
        indexes = rng.integers(0, len(groups), size=len(groups))
        metrics = _metric_block(labels[indexes], predictions[indexes])
        for name in values:
            value = metrics.get(name)
            if value is not None:
                values[name].append(float(value))
    interval: dict[str, object] = {}
    for name, samples in values.items():
        if not samples:
            interval[name] = None
            continue
        low, high = np.quantile(np.asarray(samples), [0.025, 0.975])
        interval[name] = {
            "estimate": _metric_block(labels, predictions).get(name),
            "lower_95": float(low),
            "upper_95": float(high),
        }
    return {"groups": len(groups), "replicates": int(replicates), **interval}


def _packet_action_parity(model: Any, packets: list[dict[str, Any]]) -> dict[str, object]:
    matches = mismatches = 0
    examples: list[dict[str, object]] = []
    model.policy.set_training_mode(False)
    for packet in packets:
        action, _ = model.predict(
            packet["observation"],
            deterministic=True,
            action_masks=packet["action_mask"],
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
                        "transition_index": packet["transition_index"],
                        "expected": expected.tolist(),
                        "actual": actual.tolist(),
                    }
                )
    return {
        "packet_count": len(packets),
        "exact_matches": matches,
        "mismatch_count": mismatches,
        "action_match_rate": matches / len(packets) if packets else None,
        "passed": bool(packets) and mismatches == 0,
        "mismatches": examples,
    }


def _predict_values(
    model: Any, packets: list[dict[str, Any]], *, batch_size: int
) -> np.ndarray:
    predictions: list[np.ndarray] = []
    model.policy.set_training_mode(False)
    for start in range(0, len(packets), batch_size):
        batch = torch.as_tensor(
            np.asarray(
                [packet["observation"] for packet in packets[start : start + batch_size]],
                dtype=np.float32,
            ),
            dtype=torch.float32,
            device=model.device,
        )
        with torch.no_grad():
            values = model.policy.predict_values(batch).detach().cpu().numpy().reshape(-1)
        predictions.append(values)
    return np.concatenate(predictions) if predictions else np.empty(0, dtype=np.float32)


def _load_packets(report: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int], list[str]]:
    status = str(report.get("status"))
    if status not in {"completed", "completed_with_errors"}:
        raise ValueError(f"rollout report is not complete: {status!r}")
    if report.get("split") != "validation":
        raise ValueError(
            "reward-aligned critic evaluation requires the sealed validation split; "
            f"got {report.get('split')!r}"
        )
    expected_hash = report.get("reward_contract_hash")
    expected_transition_hash = report.get("transition_contract_hash")
    packets: list[dict[str, Any]] = []
    row_counts = {"rows": 0, "usable_rows": 0, "censored_rows": 0, "error_rows": 0}
    skipped: list[str] = []
    for row_index, row in enumerate(report.get("rows") or []):
        row_counts["rows"] += 1
        if row.get("status") == "error":
            row_counts["error_rows"] += 1
            skipped.append(f"row {row_index}: collection error")
            continue
        row_hash = row.get("reward_contract_hash")
        transition_hash = row.get("transition_contract_hash")
        if expected_hash is not None and row_hash not in {None, expected_hash}:
            raise ValueError(f"row {row_index} has a mixed reward contract hash")
        if expected_transition_hash is not None and transition_hash not in {
            None,
            expected_transition_hash,
        }:
            raise ValueError(f"row {row_index} has a mixed transition contract hash")
        if row.get("censored") or row.get("truncated"):
            row_counts["censored_rows"] += 1
            skipped.append(f"row {row_index}: censored trajectory")
            continue
        transitions = row.get("transitions") or []
        assignment = row.get("team_assignment") or {}
        learner = assignment.get("learner") or {}
        opponent = assignment.get("opponent") or {}
        row_packet_start = len(packets)
        valid = True
        observed_rewards: list[float] = []
        observed_discounts: list[float] = []
        observed_terminated: list[bool] = []
        observed_truncated: list[bool] = []
        observed_returns: list[float] = []
        for transition_index, transition in enumerate(transitions):
            try:
                observation = np.asarray(transition["observation"], dtype=np.float32)
                action_mask = np.asarray(transition["action_mask"], dtype=bool)
                action = np.asarray(transition["action"], dtype=np.int64).reshape(-1)
                label = float(transition["return_to_go"])
                reward = float(transition["reward"])
                discount = float(transition["discount"])
                terminated = bool(transition["terminated"])
                truncated = bool(transition["truncated"])
                if expected_hash is not None and transition.get(
                    "reward_contract_hash"
                ) not in {None, expected_hash}:
                    raise ValueError("transition reward contract mismatch")
                if expected_transition_hash is not None and transition.get(
                    "transition_contract_hash"
                ) not in {None, expected_transition_hash}:
                    raise ValueError("transition contract mismatch")
                if (
                    observation.shape != (STACKED_N_TOKENS, N_FIELDS)
                    or action_mask.shape != (ACTION_SIZE * 2,)
                    or action.shape != (2,)
                    or not math.isfinite(label)
                ):
                    raise ValueError("shape or label mismatch")
                observed_rewards.append(reward)
                observed_discounts.append(discount)
                observed_terminated.append(terminated)
                observed_truncated.append(truncated)
                observed_returns.append(label)
            except (KeyError, TypeError, ValueError):
                valid = False
                skipped.append(
                    f"row {row_index} transition {transition_index}: malformed packet"
                )
                break
            packets.append(
                {
                    "observation": observation,
                    "action_mask": action_mask,
                    "action": action,
                    "return_to_go": label,
                    "terminal_points": float(row.get("points", 0.5)),
                    "transition_index": transition.get("transition_index", transition_index),
                    "battle_key": (
                        assignment.get("episode_index", row.get("schedule_index")),
                        row.get("policy_id"),
                        learner.get("team_id", row.get("learner_team_id")),
                    ),
                    "battle_id": assignment.get("episode_index", row.get("schedule_index")),
                    "learner_family_id": learner.get(
                        "family_id", row.get("learner_family_id")
                    ),
                    "opponent_family_id": opponent.get(
                        "family_id", row.get("opponent_family_id")
                    ),
                    "orientation": assignment.get("orientation", row.get("orientation")),
                    "opponent_policy_id": row.get("policy_id"),
                }
            )
        if valid:
            try:
                expected_returns = discounted_return_to_go(
                    observed_rewards,
                    observed_discounts,
                    terminated=observed_terminated,
                    truncated=observed_truncated,
                )
                if not np.allclose(
                    np.asarray(observed_returns, dtype=np.float64),
                    np.asarray(expected_returns, dtype=np.float64),
                    atol=1e-6,
                    rtol=1e-6,
                ):
                    raise ValueError("return_to_go does not match rewards and discounts")
            except ValueError as exc:
                valid = False
                skipped.append(f"row {row_index}: invalid return-to-go contract ({exc})")
        if valid:
            row_counts["usable_rows"] += 1
        else:
            # A partially appended row must not leak into evaluation.
            del packets[row_packet_start:]
    if not packets:
        raise ValueError("rollout report contained no usable uncensored transition packets")
    return packets, row_counts, skipped


def _group_metrics(
    packets: list[dict[str, Any]], predictions: np.ndarray, key_name: str
) -> tuple[dict[str, object], list[tuple[float, float]]]:
    grouped: dict[Any, list[int]] = defaultdict(list)
    for index, packet in enumerate(packets):
        grouped[packet[key_name]].append(index)
    groups = [
        (
            float(np.asarray([packets[index]["return_to_go"] for index in indexes]).mean()),
            float(predictions[indexes].mean()),
        )
        for indexes in grouped.values()
    ]
    return {
        "groups": len(groups),
        "metrics": _metric_block(
            [row[0] for row in groups], [row[1] for row in groups]
        ),
    }, groups


def evaluate(
    checkpoint: Path,
    rollout_report: Path,
    *,
    typed_vocab: Path,
    device: str,
    batch_size: int,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    report = json.loads(rollout_report.read_text(encoding="utf-8"))
    packets, row_counts, skipped = _load_packets(report)
    model = load_maskable_ppo(checkpoint, device=device)
    predictions = _predict_values(model, packets, batch_size=batch_size)
    labels = np.asarray([packet["return_to_go"] for packet in packets], dtype=np.float64)
    packet_metrics = _metric_block(labels, predictions)
    battle_macro, battle_groups = _group_metrics(packets, predictions, "battle_key")
    family_macro, family_groups = _group_metrics(
        packets, predictions, "learner_family_id"
    )
    orientation: dict[str, Any] = {}
    opponent_policy: dict[str, Any] = {}
    for field, output in (
        ("orientation", orientation),
        ("opponent_policy_id", opponent_policy),
    ):
        values: dict[Any, list[int]] = defaultdict(list)
        for index, packet in enumerate(packets):
            values[packet[field]].append(index)
        for value, indexes in values.items():
            output[str(value)] = _metric_block(
                labels[indexes], predictions[indexes]
            )
    terminal_labels: dict[Any, list[float]] = defaultdict(list)
    terminal_predictions: dict[Any, list[float]] = defaultdict(list)
    for index, packet in enumerate(packets):
        terminal_labels[packet["battle_key"]].append(packet["terminal_points"])
        terminal_predictions[packet["battle_key"]].append(float(predictions[index]))
    terminal_battle_groups = [
        (float(np.mean(terminal_labels[key])), float(np.mean(terminal_predictions[key])))
        for key in terminal_labels
    ]
    result = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "rollout_report": str(rollout_report),
        "rollout_report_sha256": _sha256(rollout_report),
        "typed_vocab": str(typed_vocab),
        "typed_vocab_sha256": _sha256(typed_vocab),
        "source_split": report.get("split"),
        "reward_contract": report.get("reward_contract"),
        "reward_contract_hash": report.get("reward_contract_hash"),
        "transition_contract_hash": report.get("transition_contract_hash"),
        "label_definition": "exact transition reward plus recorded discount, backed up to return_to_go; censored episodes excluded",
        "row_counts": row_counts,
        "packet_count": len(packets),
        "skipped_examples": skipped[:50],
        "packet_metrics": packet_metrics,
        "battle_macro": battle_macro,
        "family_macro": family_macro,
        "orientation_metrics": orientation,
        "opponent_policy_metrics": opponent_policy,
        "terminal_outcome_diagnostic": {
            "label_definition": "terminal battle points, reported separately from reward-aligned labels",
            "battle_macro": {
                "groups": len(terminal_battle_groups),
                "metrics": _metric_block(
                    [row[0] for row in terminal_battle_groups],
                    [row[1] for row in terminal_battle_groups],
                ),
            },
        },
        "family_bootstrap": _bootstrap_metric(
            family_groups,
            seed=bootstrap_seed,
            replicates=bootstrap_replicates,
        ),
        "battle_bootstrap": _bootstrap_metric(
            battle_groups,
            seed=bootstrap_seed + 1,
            replicates=bootstrap_replicates,
        ),
        "actor_packet_parity": _packet_action_parity(model, packets),
        "critic_only_contract": bool(getattr(model, "critic_only", False)),
        "timesteps": int(getattr(model, "num_timesteps", 0)),
    }
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--rollout-report", type=Path, default=DEFAULT_ROLLOUTS)
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260830)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.batch_size <= 0 or args.bootstrap_replicates <= 0:
        parser.error("batch size and bootstrap replicates must be positive")
    checkpoint = _resolve(args.checkpoint)
    rollout_report = _resolve(args.rollout_report)
    typed_vocab = _resolve(args.typed_vocab)
    if not checkpoint.is_file() or not rollout_report.is_file() or not typed_vocab.is_file():
        parser.error("checkpoint, rollout report, and typed vocabulary must exist")
    os.environ["POKEMON_TYPED_VOCAB"] = str(typed_vocab)
    os.environ["POKEMON_MECHANICS_ENCODING"] = "1"
    output = (
        _resolve(args.out)
        if args.out is not None
        else rollout_report.with_name("reward_aligned_critic.json")
    )
    result = evaluate(
        checkpoint,
        rollout_report,
        typed_vocab=typed_vocab,
        device=args.device,
        batch_size=args.batch_size,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(output),
                "packet_count": result["packet_count"],
                "battle_explained_variance": result["battle_macro"]["metrics"][
                    "explained_variance"
                ],
                "family_explained_variance": result["family_macro"]["metrics"][
                    "explained_variance"
                ],
                "family_correlation": result["family_macro"]["metrics"][
                    "pearson_return_correlation"
                ],
                "actor_packet_parity": result["actor_packet_parity"]["passed"],
                "censored_rows": result["row_counts"]["censored_rows"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
