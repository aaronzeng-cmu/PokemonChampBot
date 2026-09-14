#!/usr/bin/env python3
"""Run a small offline value-head forensic control.

The PPO critic-only runs saved rewards and provenance, but their historical
``transitions.jsonl`` files were written before observation capture was
enabled.  This utility accepts either those JSONL episode files or a
packet-complete rollout report and makes that limitation explicit.  When
packets are available it freezes the recovered V3a/PPO representation, fits a
linear value head and a small two-layer MLP to standardized exact
return-to-go labels, and performs a tiny-subset overfit check.

This is a diagnostic only.  It never creates a PPO checkpoint and its output
must not be used as a promotion gate.  The default packet source is the
existing reward-aligned validation artifact because it is the only saved
artifact that contains the exact observations needed for an offline
representation test; the older training transition logs are still scanned
and reported as provenance, including their missing-observation count.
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
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS  # noqa: E402
from src.doubles.data.action_space_spec import ACTION_SIZE  # noqa: E402
from src.doubles.rl.ppo_compat import load_maskable_ppo  # noqa: E402
from src.doubles.rl.transition_dataset import discounted_return_to_go  # noqa: E402


DEFAULT_CHECKPOINT = ROOT / "models/experiments/general_team_reward_aligned_v1/critic_seed_20260827/candidate_init.zip"
DEFAULT_PACKETS = ROOT / "models/experiments/general_team_reward_aligned_v1/validation_rollouts.json"
DEFAULT_TRAINING = (
    ROOT / "models/experiments/general_team_reward_aligned_v1/critic_seed_20260827/transitions.jsonl",
    ROOT / "models/experiments/general_team_reward_aligned_v1/critic_seed_20260828_repaired/transitions.jsonl",
    ROOT / "models/experiments/general_team_reward_aligned_v1/critic_seed_20260829/transitions.jsonl",
)
DEFAULT_VOCAB = ROOT / "config/datasets/reg_mb_typed_vocab_v2.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(value: Path | str) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _read_json_or_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a report object, a list report, or JSONL episode objects."""

    if path.suffix.lower() == ".jsonl":
        rows: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{line_number} is not an object")
                rows.append(value)
        return rows
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, dict):
        nested = value.get("rows")
        if isinstance(nested, list):
            return [row for row in nested if isinstance(row, dict)]
        return [value]
    if isinstance(value, list):
        return [row for row in value if isinstance(row, dict)]
    raise ValueError(f"{path} must contain an object, list, or JSONL objects")


def _episode_transitions(row: dict[str, Any]) -> list[dict[str, Any]]:
    values = row.get("transitions")
    if not isinstance(values, list):
        return []
    return [value for value in values if isinstance(value, dict)]


def _training_inventory(paths: Iterable[Path]) -> dict[str, Any]:
    """Audit saved training records without pretending they contain packets."""

    files: list[dict[str, Any]] = []
    total_rows = total_transitions = packet_transitions = 0
    for path in paths:
        rows = _read_json_or_jsonl(path)
        row_transitions = sum(len(_episode_transitions(row)) for row in rows)
        packets = sum(
            1
            for row in rows
            for transition in _episode_transitions(row)
            if "observation" in transition and "action_mask" in transition
        )
        total_rows += len(rows)
        total_transitions += row_transitions
        packet_transitions += packets
        files.append(
            {
                "path": str(path),
                "sha256": _sha256(path),
                "episodes": len(rows),
                "transitions": row_transitions,
                "packet_transitions": packets,
            }
        )
    return {
        "files": files,
        "episodes": total_rows,
        "transitions": total_transitions,
        "packet_transitions": packet_transitions,
        "missing_observation_transitions": total_transitions - packet_transitions,
        "packet_complete": total_transitions > 0 and packet_transitions == total_transitions,
    }


def _load_packets(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = _read_json_or_jsonl(path)
    packets: list[dict[str, Any]] = []
    skipped = defaultdict(int)
    report_meta: dict[str, Any] = {}
    if path.suffix.lower() != ".jsonl":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            report_meta = {
                key: raw.get(key)
                for key in (
                    "status",
                    "split",
                    "reward_contract",
                    "reward_contract_hash",
                    "transition_contract_hash",
                    "corpus_manifest_sha256",
                    "v3a_model_sha256",
                )
                if key in raw
            }
    for row_index, row in enumerate(rows):
        if row.get("status") == "error" or row.get("censored") or row.get("truncated"):
            skipped["censored_or_error_episode"] += 1
            continue
        transitions = _episode_transitions(row)
        if not transitions:
            skipped["no_transitions"] += 1
            continue
        assignment = row.get("team_assignment") or {}
        learner = assignment.get("learner") or {}
        opponent = assignment.get("opponent") or {}
        rewards: list[float] = []
        discounts: list[float] = []
        terminated: list[bool] = []
        truncated: list[bool] = []
        parsed: list[dict[str, Any]] = []
        valid = True
        for transition_index, transition in enumerate(transitions):
            try:
                observation = np.asarray(transition["observation"], dtype=np.float32)
                action_mask = np.asarray(transition["action_mask"], dtype=bool)
                action = np.asarray(transition["action"], dtype=np.int64).reshape(-1)
                reward = float(transition["reward"])
                discount = float(transition["discount"])
                term = bool(transition["terminated"])
                trunc = bool(transition["truncated"])
                if observation.shape != (STACKED_N_TOKENS, N_FIELDS):
                    raise ValueError("observation shape")
                if action_mask.shape != (ACTION_SIZE * 2,):
                    raise ValueError("action mask shape")
                if action.shape != (2,) or not math.isfinite(reward):
                    raise ValueError("action/reward shape")
            except (KeyError, TypeError, ValueError):
                valid = False
                skipped["malformed_packet"] += 1
                break
            rewards.append(reward)
            discounts.append(discount)
            terminated.append(term)
            truncated.append(trunc)
            parsed.append(
                {
                    "observation": observation,
                    "action_mask": action_mask,
                    "action": action,
                    "reward": reward,
                    "discount": discount,
                    "terminated": term,
                    "truncated": trunc,
                    "return_to_go": transition.get("return_to_go"),
                    "transition_index": int(transition.get("transition_index", transition_index)),
                    "battle_key": (
                        assignment.get("episode_index", row.get("schedule_index", row_index)),
                        row.get("policy_id", row.get("candidate_id")),
                        learner.get("team_id", row.get("learner_team_id")),
                    ),
                    "battle_id": assignment.get("episode_index", row.get("schedule_index", row_index)),
                    "learner_family_id": learner.get(
                        "family_id", row.get("learner_family_id", "unknown")
                    ),
                    "opponent_family_id": opponent.get(
                        "family_id", row.get("opponent_family_id", "unknown")
                    ),
                    "orientation": assignment.get("orientation", row.get("orientation")),
                    "opponent_policy_id": row.get("policy_id", row.get("opponent_id")),
                }
            )
        if not valid:
            continue
        expected = discounted_return_to_go(
            rewards,
            discounts,
            terminated=terminated,
            truncated=truncated,
        )
        for item, label in zip(parsed, expected):
            recorded = item.get("return_to_go")
            if recorded is not None and not math.isclose(float(recorded), float(label), rel_tol=1e-6, abs_tol=1e-6):
                skipped["return_to_go_mismatch"] += 1
                valid = False
                break
            item["return_to_go"] = float(label)
        if valid:
            packets.extend(parsed)
    if not packets:
        raise ValueError(f"No packet-complete transitions found in {path}")
    return packets, {"rows": len(rows), "packets": len(packets), "skipped": dict(skipped), **report_meta}


def _split_by_family(packets: list[dict[str, Any]], validation_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    families = sorted({str(packet["learner_family_id"]) for packet in packets})
    if len(families) < 2:
        split = max(1, int(round(len(packets) * validation_fraction)))
        return list(range(len(packets) - split)), list(range(len(packets) - split, len(packets)))
    ordered = sorted(
        families,
        key=lambda family: hashlib.sha256(f"{seed}:{family}".encode("utf-8")).digest(),
    )
    n_validation = max(1, min(len(ordered) - 1, int(round(len(ordered) * validation_fraction))))
    validation = set(ordered[:n_validation])
    train_idx = [index for index, packet in enumerate(packets) if str(packet["learner_family_id"]) not in validation]
    val_idx = [index for index, packet in enumerate(packets) if str(packet["learner_family_id"]) in validation]
    return train_idx, val_idx


class _LinearHead(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.net = nn.Linear(dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


class _TwoLayerHead(nn.Module):
    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)


def _metric(labels: np.ndarray, predictions: np.ndarray) -> dict[str, float | None]:
    if len(labels) == 0:
        return {"count": 0, "mse_standardized": None, "r2_standardized": None, "pearson": None}
    mse = float(np.mean((labels - predictions) ** 2))
    variance = float(np.var(labels))
    centered_l = labels - labels.mean()
    centered_p = predictions - predictions.mean()
    denom = float(np.sqrt(np.sum(centered_l**2) * np.sum(centered_p**2)))
    return {
        "count": int(len(labels)),
        "mse_standardized": mse,
        "r2_standardized": (1.0 - mse / variance) if variance > 1e-12 else None,
        "pearson": float(np.sum(centered_l * centered_p) / denom) if denom > 1e-12 else None,
    }


def _fit_head(
    name: str,
    head: nn.Module,
    features: torch.Tensor,
    labels: torch.Tensor,
    train_idx: list[int],
    validation_idx: list[int],
    *,
    lr: float,
    updates: int,
    tiny_count: int,
    tiny_updates: int,
) -> dict[str, Any]:
    if not train_idx:
        raise ValueError("forensic train split is empty")
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    train_tensor = torch.as_tensor(train_idx, dtype=torch.long, device=features.device)
    tiny_tensor = train_tensor[: max(1, min(tiny_count, len(train_idx)))]
    tiny_head = (
        _LinearHead(features.shape[1])
        if isinstance(head, _LinearHead)
        else _TwoLayerHead(features.shape[1], 64)
    ).to(features.device)
    tiny_optimizer = torch.optim.Adam(tiny_head.parameters(), lr=max(lr, 1e-2))
    tiny_target = labels[tiny_tensor]
    tiny_losses: list[float] = []
    for _ in range(tiny_updates):
        prediction = tiny_head(features[tiny_tensor])
        loss = nn.functional.mse_loss(prediction, tiny_target)
        tiny_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        tiny_optimizer.step()
        tiny_losses.append(float(loss.detach().item()))
    history: list[float] = []
    for _ in range(updates):
        prediction = head(features[train_tensor])
        loss = nn.functional.mse_loss(prediction, labels[train_tensor])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        history.append(float(loss.detach().item()))
    with torch.no_grad():
        train_predictions = head(features[train_tensor]).cpu().numpy()
        validation_tensor = torch.as_tensor(validation_idx, dtype=torch.long, device=features.device)
        validation_predictions = head(features[validation_tensor]).cpu().numpy() if validation_idx else np.empty(0)
        tiny_predictions = tiny_head(features[tiny_tensor]).cpu().numpy()
    return {
        "name": name,
        "updates": int(updates),
        "learning_rate": float(lr),
        "final_train_loss": history[-1] if history else None,
        "train": _metric(labels[train_tensor].cpu().numpy(), train_predictions),
        "validation": _metric(labels[validation_tensor].cpu().numpy(), validation_predictions) if validation_idx else _metric(np.empty(0), np.empty(0)),
        "tiny_subset": {
            "count": int(len(tiny_tensor)),
            "updates": int(tiny_updates),
            "final_mse_standardized": float(tiny_losses[-1]) if tiny_losses else None,
            "overfit_passed": bool(tiny_losses and tiny_losses[-1] <= 1e-3),
            "prediction_metrics": _metric(tiny_target.cpu().numpy(), tiny_predictions),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--packets", type=Path, default=DEFAULT_PACKETS)
    parser.add_argument("--training-transitions", type=Path, nargs="*", default=list(DEFAULT_TRAINING))
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--out", type=Path, default=Path("models/experiments/offline_value_forensic_v1/forensic_report.json"))
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--tiny-updates", type=int, default=1500)
    parser.add_argument("--tiny-count", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be in (0, 1)")
    if args.updates <= 0 or args.tiny_updates <= 0 or args.tiny_count <= 0 or args.lr <= 0:
        parser.error("updates, tiny-updates, tiny-count, and lr must be positive")
    checkpoint = _resolve(args.checkpoint)
    packets_path = _resolve(args.packets)
    training_paths = [_resolve(value) for value in args.training_transitions]
    typed_vocab = _resolve(args.typed_vocab)
    if not checkpoint.is_file():
        raise SystemExit(f"checkpoint not found: {checkpoint}")
    if not packets_path.is_file():
        raise SystemExit(f"packet source not found: {packets_path}")
    if not typed_vocab.is_file():
        raise SystemExit(f"typed vocabulary not found: {typed_vocab}")
    for path in training_paths:
        if not path.is_file():
            raise SystemExit(f"training transition file not found: {path}")
    os.environ["POKEMON_TYPED_VOCAB"] = str(typed_vocab)
    os.environ["POKEMON_MECHANICS_ENCODING"] = "1"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    packets, packet_meta = _load_packets(packets_path)
    training_meta = _training_inventory(training_paths)
    model = load_maskable_ppo(checkpoint, device=args.device)
    model.policy.set_training_mode(False)
    observations = torch.as_tensor(np.asarray([packet["observation"] for packet in packets], dtype=np.float32), dtype=torch.float32, device=model.device)
    with torch.no_grad():
        features = model.policy.extract_features(observations)
        _latent_pi, latent_vf = model.policy.mlp_extractor(features)
    features = latent_vf.detach()
    labels_np = np.asarray([float(packet["return_to_go"]) for packet in packets], dtype=np.float32)
    train_idx, validation_idx = _split_by_family(packets, args.validation_fraction, args.seed)
    mean = float(labels_np[train_idx].mean())
    std = float(labels_np[train_idx].std())
    if std <= 1e-8:
        std = 1.0
    labels = torch.as_tensor((labels_np - mean) / std, dtype=torch.float32, device=features.device)
    linear = _LinearHead(features.shape[1]).to(features.device)
    mlp = _TwoLayerHead(features.shape[1], 64).to(features.device)
    results = [
        _fit_head("linear", linear, features, labels, train_idx, validation_idx, lr=args.lr, updates=args.updates, tiny_count=args.tiny_count, tiny_updates=args.tiny_updates),
        _fit_head("mlp_2layer", mlp, features, labels, train_idx, validation_idx, lr=args.lr, updates=args.updates, tiny_count=args.tiny_count, tiny_updates=args.tiny_updates),
    ]
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "diagnostic_completed",
        "deployment_status": "diagnostic_only",
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256(checkpoint),
        "typed_vocab": str(typed_vocab),
        "typed_vocab_sha256": _sha256(typed_vocab),
        "packet_source": str(packets_path),
        "packet_source_sha256": _sha256(packets_path),
        "packet_source_metadata": packet_meta,
        "training_transition_inventory": training_meta,
        "training_packet_limitation": (
            "historical training transition logs contain exact rewards/provenance but no observations; "
            "the saved reward-aligned packet artifact is used for the representation fit"
            if training_meta["missing_observation_transitions"]
            else "training transition logs are packet-complete"
        ),
        "packet_count": len(packets),
        "feature_shape": list(features.shape[1:]),
        "label_definition": "exact discounted return-to-go reconstructed from recorded reward, discount, terminal and truncation flags",
        "label_standardization": {"mean": mean, "std": std, "fit_split": "learner_family_grouped"},
        "split": {
            "train_packets": len(train_idx),
            "validation_packets": len(validation_idx),
            "train_families": sorted({str(packets[i]["learner_family_id"]) for i in train_idx}),
            "validation_families": sorted({str(packets[i]["learner_family_id"]) for i in validation_idx}),
        },
        "heads": results,
        "interpretation": {
            "tiny_subset_overfit_is_optimizer_check": True,
            "representation_fit_is_not_a_training_split_estimate": True,
            "no_ppo_run_launched": True,
        },
    }
    out = _resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
