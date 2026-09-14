#!/usr/bin/env python3
"""Train a deployable learner-action-only marginal utility selector.

The research dense model receives both sides' exact actions.  This script
collapses the fixed V3a/MaxDamage continuation mixture *before* fitting a
small head, so deployment only needs the state packet and the learner's legal
candidate.  No validation or holdout artifact is used for fitting.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.state_tokenizer import N_FIELDS  # noqa: E402
from src.doubles.data.semantic_action import SEMANTIC_FEATURE_DIM  # noqa: E402
from src.doubles.rl.dense_dynamics import vectorize_dense_target  # noqa: E402
from src.doubles.rl.dense_transition import (  # noqa: E402
    dense_target_contract_hash,
    load_dense_artifact,
)
from src.doubles.rl.marginal_dynamics import MarginalUtilityModel  # noqa: E402


DEFAULT_POLICIES = ("bc_v3a_typed_recovered", "opponent:max-damage-v1")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))


def _utility(row: Any) -> float:
    values = vectorize_dense_target(row.target)
    damage = values["damage"].detach().cpu().numpy()
    faint = values["faint_event"].detach().cpu().numpy()
    # Dense v2 is agent-relative: positions 0:6 are ours and 6:12 are the
    # opponent's roster.  This is the same one-step utility used by the dense
    # ranking evaluator, not the terminal win/loss proxy.
    ours = float(damage[:6].sum() + 0.25 * faint[:6].sum())
    theirs = float(damage[6:].sum() + 0.25 * faint[6:].sum())
    return theirs - ours


def _family_id(source: Any) -> str:
    provenance = source.team_provenance or {}
    learner = provenance.get("learner") if isinstance(provenance, Mapping) else {}
    if not isinstance(learner, Mapping):
        learner = {}
    return str(
        provenance.get("agent_family_id")
        or learner.get("family_id")
        or source.battle_id
        or source.source_state_hash
    )


@dataclass(frozen=True)
class MarginalExample:
    source_state_hash: str
    action_key: tuple[int, int, str]
    tokens: np.ndarray
    features0: np.ndarray
    features1: np.ndarray
    species0: int
    move0: int
    species1: int
    move1: int
    label: float
    family_id: str
    battle_id: str
    orientation: str
    policy_counts: tuple[tuple[str, int], ...]
    # Scheduler-bound pair identifier.  Keeping this beside the example lets
    # evaluation bootstrap true p1/p2 orientation pairs rather than treating
    # the expanded policy/phase cells as independent observations.
    orientation_pair_id: str = ""


def _source_tokens(source: Any) -> np.ndarray:
    array = np.asarray(source.tokens, dtype=np.int64)
    if array.ndim == 3:
        array = array[-1]
    if array.ndim != 2 or array.shape[-1] != N_FIELDS:
        raise ValueError(
            f"source {source.source_state_hash} token shape must be [tokens,{N_FIELDS}], got {array.shape}"
        )
    return array


def _action_payload(row: Any, slot: str) -> tuple[np.ndarray, int, int]:
    payload = row.agent_semantic or {}
    item = payload.get(slot)
    if not isinstance(item, Mapping):
        raise ValueError(f"transition is missing agent_semantic.{slot}")
    features = np.asarray(item.get("features") or [], dtype=np.float32)
    if features.shape != (SEMANTIC_FEATURE_DIM,):
        raise ValueError(
            f"agent_semantic.{slot} width mismatch: expected {SEMANTIC_FEATURE_DIM}, got {features.shape}"
        )
    return (
        features,
        int(item.get("species_vocab_id", 0)),
        int(item.get("move_vocab_id", 0)),
    )


def build_examples(
    transitions: Iterable[Any],
    sources: Mapping[str, Any],
    *,
    policies: tuple[str, ...] = DEFAULT_POLICIES,
    policy_weights: Mapping[str, float] | None = None,
    require_all_policies: bool = True,
) -> tuple[list[MarginalExample], dict[str, Any]]:
    """Average common-seed one-step labels for each source/action.

    A policy is first averaged over its available future seeds and then the
    configured policy mixture is averaged.  This prevents a continuation
    with more duplicate/adaptive rows from receiving extra weight.
    """

    policy_set = tuple(dict.fromkeys(str(value) for value in policies if str(value)))
    if not policy_set:
        raise ValueError("at least one continuation policy is required")
    weights = {policy: float((policy_weights or {}).get(policy, 1.0)) for policy in policy_set}
    if any(value < 0 for value in weights.values()) or not any(weights.values()):
        raise ValueError("policy weights must be non-negative with a positive total")
    grouped: dict[tuple[str, tuple[int, int, str]], dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    representative: dict[tuple[str, tuple[int, int, str]], Any] = {}
    for row in transitions:
        policy = str(row.opponent_policy_id)
        if policy not in policy_set:
            continue
        action = row.agent_candidate
        key = (row.source_state_hash, (int(action.slot0), int(action.slot1), str(action.choice)))
        grouped[key][policy].append(_utility(row))
        representative.setdefault(key, row)

    examples: list[MarginalExample] = []
    missing_groups = 0
    used_policy_rows: dict[str, int] = defaultdict(int)
    for key in sorted(grouped):
        by_policy = grouped[key]
        missing = [policy for policy in policy_set if not by_policy.get(policy)]
        if missing and require_all_policies:
            missing_groups += 1
            continue
        weighted_sum = 0.0
        total_weight = 0.0
        for policy in policy_set:
            values = by_policy.get(policy) or []
            if not values:
                continue
            weight = weights[policy]
            weighted_sum += weight * float(np.mean(values))
            total_weight += weight
            used_policy_rows[policy] += len(values)
        if total_weight <= 0:
            continue
        row = representative[key]
        source = sources[row.source_state_hash]
        f0, s0, m0 = _action_payload(row, "slot0")
        f1, s1, m1 = _action_payload(row, "slot1")
        examples.append(
            MarginalExample(
                source_state_hash=str(row.source_state_hash),
                action_key=key[1],
                tokens=_source_tokens(source),
                features0=f0,
                features1=f1,
                species0=s0,
                move0=m0,
                species1=s1,
                move1=m1,
                label=float(weighted_sum / total_weight),
                family_id=_family_id(source),
                battle_id=str(source.battle_id or source.trajectory_id or ""),
                orientation=str(source.agent_side),
                policy_counts=tuple(sorted((policy, len(by_policy.get(policy) or [])) for policy in policy_set)),
                orientation_pair_id=str(
                    (getattr(source, "schedule_assignment", None) or {}).get("orientation_pair_id")
                    if isinstance(getattr(source, "schedule_assignment", None), Mapping)
                    else ""
                ),
            )
        )
    return examples, {
        "policies": list(policy_set),
        "policy_weights": weights,
        "require_all_policies": bool(require_all_policies),
        "candidate_groups": len(grouped),
        "examples": len(examples),
        "groups_missing_policy": missing_groups,
        "policy_rows_used": dict(sorted(used_policy_rows.items())),
    }


def _family_split(examples: list[MarginalExample], fraction: float, seed: int) -> tuple[list[MarginalExample], list[MarginalExample]]:
    if not 0.0 <= fraction < 1.0:
        raise ValueError("validation fraction must be in [0, 1)")
    families = sorted({example.family_id for example in examples})
    if fraction == 0.0 or len(families) < 2:
        return list(examples), []
    threshold = int(float(fraction) * 10_000)
    validation_families = {
        family
        for family in families
        if int.from_bytes(hashlib.sha256(f"{int(seed)}:{family}".encode()).digest()[:4], "big") % 10_000 < threshold
    }
    if not validation_families:
        validation_families = {families[-1]}
    if len(validation_families) == len(families):
        validation_families.remove(families[0])
    train = [example for example in examples if example.family_id not in validation_families]
    validation = [example for example in examples if example.family_id in validation_families]
    return train, validation


def _tensor_batch(examples: list[MarginalExample], device: str) -> tuple[torch.Tensor, ...]:
    return (
        torch.from_numpy(np.stack([example.tokens for example in examples])).long().to(device),
        torch.from_numpy(np.stack([example.features0 for example in examples])).float().to(device),
        torch.from_numpy(np.stack([example.features1 for example in examples])).float().to(device),
        torch.tensor([example.species0 for example in examples], dtype=torch.long, device=device),
        torch.tensor([example.move0 for example in examples], dtype=torch.long, device=device),
        torch.tensor([example.species1 for example in examples], dtype=torch.long, device=device),
        torch.tensor([example.move1 for example in examples], dtype=torch.long, device=device),
        torch.tensor([example.label for example in examples], dtype=torch.float32, device=device),
    )


def _forward_batch(model: MarginalUtilityModel, values: tuple[torch.Tensor, ...]) -> torch.Tensor:
    tokens, features0, features1, species0, move0, species1, move1, _labels = values
    return model(
        tokens,
        features0,
        features1,
        species_ids0=species0,
        move_ids0=move0,
        species_ids1=species1,
        move_ids1=move1,
    )


def _predict(
    model: MarginalUtilityModel,
    examples: list[MarginalExample],
    device: str,
    batch_size: int,
    *,
    labels_mean: float = 0.0,
    labels_std: float = 1.0,
) -> np.ndarray:
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(examples), max(1, int(batch_size))):
            values = _tensor_batch(examples[start : start + batch_size], device)
            predictions.append(_forward_batch(model, values).detach().cpu().numpy())
    output = np.concatenate(predictions) if predictions else np.empty((0,), dtype=np.float32)
    return output * float(labels_std) + float(labels_mean)


def _metrics(
    model: MarginalUtilityModel,
    examples: list[MarginalExample],
    device: str,
    batch_size: int,
    *,
    labels_mean: float,
    labels_std: float,
) -> dict[str, Any]:
    if not examples:
        return {"examples": 0, "mse": None, "mae": None, "correlation": None}
    prediction = _predict(
        model,
        examples,
        device,
        batch_size,
        labels_mean=labels_mean,
        labels_std=labels_std,
    )
    target = np.asarray([example.label for example in examples], dtype=np.float64)
    correlation = None
    if len(target) > 1 and np.std(target) > 1e-12 and np.std(prediction) > 1e-12:
        correlation = float(np.corrcoef(target, prediction)[0, 1])
    return {
        "examples": len(examples),
        "families": len({example.family_id for example in examples}),
        "mse": float(np.mean((prediction - target) ** 2)),
        "mae": float(np.mean(np.abs(prediction - target))),
        "correlation": correlation,
    }


def _train(
    model: MarginalUtilityModel,
    examples: list[MarginalExample],
    *,
    labels_mean: float,
    labels_std: float,
    device: str,
    epochs: int,
    max_updates: int,
    batch_size: int,
    lr: float,
) -> list[dict[str, float]]:
    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=float(lr),
    )
    history: list[dict[str, float]] = []
    update = 0
    model.train()
    for epoch in range(max(1, int(epochs))):
        order = list(range(len(examples)))
        random.shuffle(order)
        for start in range(0, len(order), max(1, int(batch_size))):
            batch = [examples[index] for index in order[start : start + batch_size]]
            values = _tensor_batch(batch, device)
            labels = (values[-1] - float(labels_mean)) / float(labels_std)
            prediction = _forward_batch(model, values)
            loss = nn.functional.mse_loss(prediction, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            history.append({"epoch": float(epoch), "update": float(update), "loss": float(loss.item())})
            update += 1
            if update >= int(max_updates):
                return history
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--v3a-checkpoint", type=Path, default=Path("models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--policy-weights", default="0.5,0.5")
    parser.add_argument("--validation-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-updates", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--allow-missing-policy", action="store_true")
    args = parser.parse_args()
    args.artifact = args.artifact.resolve()
    args.v3a_checkpoint = args.v3a_checkpoint.resolve()
    args.out_dir = args.out_dir.resolve()
    if not args.artifact.exists() or not args.v3a_checkpoint.is_file():
        raise SystemExit("artifact and V3a checkpoint must exist")
    _seed_everything(args.seed)
    manifest, sources, transitions = load_dense_artifact(args.artifact)
    if manifest.get("target_contract_sha256") != dense_target_contract_hash():
        raise SystemExit("dense target contract mismatch")
    policies = tuple(value.strip() for value in str(args.policies).split(",") if value.strip())
    raw_weights = [float(value.strip()) for value in str(args.policy_weights).split(",") if value.strip()]
    if len(raw_weights) != len(policies):
        raise SystemExit("--policy-weights must have one value per --policies entry")
    examples, aggregation = build_examples(
        transitions,
        sources,
        policies=policies,
        policy_weights=dict(zip(policies, raw_weights)),
        require_all_policies=not args.allow_missing_policy,
    )
    if not examples:
        raise SystemExit("no complete learner-action marginal examples were found")
    train_examples, validation_examples = _family_split(examples, args.validation_fraction, args.seed)
    labels = np.asarray([example.label for example in train_examples], dtype=np.float64)
    labels_mean = float(np.mean(labels))
    labels_std = float(max(np.std(labels), 1e-6))
    model = MarginalUtilityModel(
        v3a_checkpoint=args.v3a_checkpoint,
        species_vocab_size=4096,
        move_vocab_size=4096,
    ).to(args.device)
    history = _train(
        model,
        train_examples,
        labels_mean=labels_mean,
        labels_std=labels_std,
        device=args.device,
        epochs=args.epochs,
        max_updates=args.max_updates,
        batch_size=args.batch_size,
        lr=args.lr,
    )
    train_metrics = _metrics(
        model,
        train_examples,
        args.device,
        args.batch_size,
        labels_mean=labels_mean,
        labels_std=labels_std,
    )
    validation_metrics = _metrics(
        model,
        validation_examples,
        args.device,
        args.batch_size,
        labels_mean=labels_mean,
        labels_std=labels_std,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = args.artifact.parent if args.artifact.is_file() else args.artifact
    checkpoint = args.out_dir / f"marginal_utility_seed{args.seed}.pt"
    config = {
        "action_dim": model.action_dim,
        "state_dim": model.state_dim,
        "hidden_dim": 256,
        "action_hidden_dim": 128,
        "species_vocab_size": 4096,
        "move_vocab_size": 4096,
        "v3a_checkpoint": str(args.v3a_checkpoint),
        "policies": list(policies),
        "policy_weights": dict(zip(policies, raw_weights)),
        "label_definition": "equal-weight continuation-policy mean of per-seed one-step dense utility",
    }
    torch.save(
        {
            "schema_version": 1,
            "artifact_kind": "learner_action_only_marginal_utility",
            "artifact_manifest_sha256": _sha256(artifact_root / "manifest.json"),
            "target_contract_sha256": dense_target_contract_hash(),
            "v3a_checkpoint_sha256": _sha256(args.v3a_checkpoint),
            "seed": args.seed,
            "label_mean": labels_mean,
            "label_std": labels_std,
            "model_config": config,
            "model_state_dict": model.state_dict(),
        },
        checkpoint,
    )
    report = {
        "schema_version": 1,
        "artifact_kind": "learner_action_only_marginal_utility",
        "artifact": str(args.artifact),
        "artifact_manifest_sha256": _sha256(artifact_root / "manifest.json"),
        "target_contract_sha256": dense_target_contract_hash(),
        "v3a_checkpoint": str(args.v3a_checkpoint),
        "v3a_checkpoint_sha256": _sha256(args.v3a_checkpoint),
        "seed": args.seed,
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "train_families": sorted({example.family_id for example in train_examples}),
        "validation_families": sorted({example.family_id for example in validation_examples}),
        "aggregation": aggregation,
        "label_mean": labels_mean,
        "label_std": labels_std,
        "training": {
            "epochs": args.epochs,
            "max_updates": args.max_updates,
            "updates_completed": len(history),
            "batch_size": args.batch_size,
            "lr": args.lr,
            "history_tail": history[-10:],
        },
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "checkpoint": str(checkpoint),
        "deployment_contract": {
            "inputs": "state tokens plus learner slot-A/slot-B legal candidate semantic features and categorical IDs",
            "opponent_action_input": False,
            "candidate_surface": "caller supplies only legal learner candidates",
            "continuation_mixture": dict(zip(policies, raw_weights)),
        },
        "promotion": "offline_selector_only; disconnected_from_holdout_live_reranking_ppo_and_recursive_search",
    }
    (args.out_dir / "marginal_utility_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "checkpoint": str(checkpoint),
        "train_examples": len(train_examples),
        "validation_examples": len(validation_examples),
        "train_mse": train_metrics.get("mse"),
        "validation_mse": validation_metrics.get("mse"),
        "report": str(args.out_dir / "marginal_utility_report.json"),
    }, indent=2))


if __name__ == "__main__":
    main()
