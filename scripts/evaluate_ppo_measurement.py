#!/usr/bin/env python3
"""Score a MaskablePPO checkpoint on the authoritative typed MB split.

Unlike the fixed-probe monitor, this evaluates every row in a replay-grouped
split and uses the deployed masked joint decoder.  It is intentionally kept
separate from the BC evaluator because a PPO checkpoint carries its own
policy/distribution contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_joint_decoder import _load_exact_rows  # noqa: E402
from src.core.training.data_contract import (  # noqa: E402
    assert_contract_compatible,
    build_feature_contract,
    contract_fingerprint,
)
from src.core.training.replay_splits import load_split_indices  # noqa: E402
from src.doubles.data.action_space_spec import ACTION_UNKNOWN  # noqa: E402
from src.doubles.rl.custom_policy import is_joint_legal  # noqa: E402
from src.doubles.rl.ppo_compat import load_maskable_ppo  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@torch.inference_mode()
def evaluate(
    *,
    model_path: Path,
    manifest: Path,
    source: str,
    split: str,
    batch_size: int,
    device: str,
    raw_logs: Path = Path("data/raw_logs/reg_mb"),
    typed_vocab: Path | None = None,
    mechanics_encoding: bool = True,
) -> dict:
    if typed_vocab is not None:
        os.environ["POKEMON_TYPED_VOCAB"] = str(typed_vocab.resolve())
    os.environ["POKEMON_MECHANICS_ENCODING"] = "1" if mechanics_encoding else "0"
    mmap_dir, indices, source_record = load_split_indices(manifest, source, split)
    source_report = source_record.get("report") or {}
    source_contract = source_report.get("feature_contract")
    requested_contract = build_feature_contract(
        typed_vocab_path=typed_vocab,
        mechanics_encoding=mechanics_encoding,
    )
    if source_contract:
        assert_contract_compatible(
            source_contract,
            requested_contract,
            context=f"measurement source {source}",
        )
    (
        tokens,
        labels0,
        labels1,
        exact_masks0,
        exact_masks1,
        _sample_kinds,
        _roster_species,
        replay_count,
    ) = _load_exact_rows(mmap_dir, indices, raw_logs.resolve())
    dataset = TensorDataset(
        tokens,
        labels0,
        labels1,
        torch.as_tensor(np.stack(exact_masks0), dtype=torch.bool),
        torch.as_tensor(np.stack(exact_masks1), dtype=torch.bool),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    model = load_maskable_ppo(model_path, device=device)
    model.policy.set_training_mode(False)
    cloner_contract = getattr(
        model.policy.features_extractor.cloner, "feature_contract", None
    )
    expected_contract = source_contract or requested_contract
    if expected_contract and not cloner_contract:
        raise ValueError(
            "PPO checkpoint has no feature contract; refusing exact measurement "
            "against a contract-bearing source"
        )
    assert_contract_compatible(
        expected_contract,
        cloner_contract,
        context=f"PPO checkpoint {model_path}",
    )

    totals = {
        "samples": 0,
        "valid_slots": 0,
        "valid_joint_samples": 0,
        "slot_hits": 0,
        "joint_hits": 0,
        "legal_joint_predictions": 0,
        "illegal_slot_predictions": 0,
    }
    selected_logprob_sum = 0.0
    entropy_sum = 0.0
    entropy_count = 0

    for xb, y0, y1, mask0, mask1 in loader:
        observations = xb.numpy().astype(np.float32, copy=False)
        action_masks = np.concatenate(
            [mask0.numpy().astype(bool, copy=False), mask1.numpy().astype(bool, copy=False)],
            axis=1,
        )
        predicted, _ = model.predict(
            observations,
            deterministic=True,
            action_masks=action_masks,
        )
        predicted = np.asarray(predicted, dtype=np.int64).reshape(-1, 2)
        y0_np, y1_np = y0.numpy(), y1.numpy()
        valid0 = y0_np != ACTION_UNKNOWN
        valid1 = y1_np != ACTION_UNKNOWN
        valid_joint = valid0 & valid1
        pred0, pred1 = predicted[:, 0], predicted[:, 1]
        rows = np.arange(len(pred0))
        legal0 = (
            (pred0 >= 0)
            & (pred0 < mask0.shape[1])
            & mask0.numpy()[rows, np.clip(pred0, 0, mask0.shape[1] - 1)]
        )
        legal1 = (
            (pred1 >= 0)
            & (pred1 < mask1.shape[1])
            & mask1.numpy()[rows, np.clip(pred1, 0, mask1.shape[1] - 1)]
        )

        totals["samples"] += int(len(predicted))
        totals["valid_slots"] += int(valid0.sum() + valid1.sum())
        totals["valid_joint_samples"] += int(valid_joint.sum())
        totals["slot_hits"] += int(((pred0 == y0_np) & valid0).sum())
        totals["slot_hits"] += int(((pred1 == y1_np) & valid1).sum())
        totals["joint_hits"] += int(((pred0 == y0_np) & (pred1 == y1_np) & valid_joint).sum())
        joint_legal = np.asarray(
            [
                is_joint_legal(
                    mask0[row].numpy(),
                    mask1[row].numpy(),
                    int(pred0[row]),
                    int(pred1[row]),
                    force_switch=bool(
                        not mask0[row, 7:].any() or not mask1[row, 7:].any()
                    ),
                )
                for row in range(len(predicted))
            ],
            dtype=bool,
        )
        totals["legal_joint_predictions"] += int(joint_legal.sum())
        totals["illegal_slot_predictions"] += int(
            (valid0 & ~legal0).sum() + (valid1 & ~legal1).sum()
        )

        obs_tensor, _ = model.policy.obs_to_tensor(observations)
        actions_tensor = torch.as_tensor(
            predicted, dtype=torch.long, device=model.policy.device
        )
        masks_tensor = torch.as_tensor(
            action_masks, dtype=torch.bool, device=model.policy.device
        )
        _values, log_prob, entropy = model.policy.evaluate_actions(
            obs_tensor, actions_tensor, action_masks=masks_tensor
        )
        selected_logprob_sum += float(log_prob.detach().sum().cpu())
        if entropy is not None:
            entropy_sum += float(entropy.detach().sum().cpu())
            entropy_count += int(len(predicted))

    valid_slots = max(1, totals["valid_slots"])
    valid_joint = max(1, totals["valid_joint_samples"])
    contract = expected_contract
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(model_path.resolve()),
        "model_sha256": _sha256(model_path),
        "measurement_manifest": str(manifest.resolve()),
        "source": source,
        "regulation": source_record.get("regulation"),
        "split": split,
        "samples_requested": int(len(indices)),
        "raw_logs": str(raw_logs.resolve()),
        "exact_reparse_verified": True,
        "replays_reconstructed": int(replay_count),
        "feature_contract": contract,
        "feature_contract_sha256": contract_fingerprint(contract) if contract else None,
        "typed_vocab": str(typed_vocab.resolve()) if typed_vocab else None,
        "typed_vocab_sha256": _sha256(typed_vocab) if typed_vocab else None,
        "mechanics_encoding": bool(mechanics_encoding),
        "counts": totals,
        "metrics": {
            "deployed_slot_top1": totals["slot_hits"] / valid_slots,
            "deployed_joint_top1": totals["joint_hits"] / valid_joint,
            "legal_joint_rate": totals["legal_joint_predictions"] / max(1, totals["samples"]),
            "illegal_slot_rate": totals["illegal_slot_predictions"] / valid_slots,
            "mean_selected_joint_probability": float(
                np.exp(selected_logprob_sum / max(1, totals["samples"]))
            ),
            "mean_joint_logprob": selected_logprob_sum / max(1, totals["samples"]),
            "mean_policy_entropy": entropy_sum / max(1, entropy_count),
        },
        "metric_note": (
            "Every row in the requested replay-grouped split is evaluated with "
            "the deployed deterministic masked autoregressive joint decoder. "
            "Normal-turn masks are independently reconstructed from exact source "
            "replays; partial force-switch rows retain their authoritative stored "
            "pre-choice masks. Accuracy is over the collected typed MB candidate "
            "surface."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", default="reg_mb_typed_v3")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--raw-logs", type=Path, default=Path("data/raw_logs/reg_mb"))
    parser.add_argument("--typed-vocab", type=Path, default=None)
    parser.add_argument("--mechanics-encoding", action="store_true", default=True)
    parser.add_argument("--no-mechanics-encoding", dest="mechanics_encoding", action="store_false")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    report = evaluate(
        model_path=args.model.resolve(),
        manifest=args.manifest.resolve(),
        source=args.source,
        split=args.split,
        batch_size=args.batch_size,
        device=args.device,
        raw_logs=args.raw_logs.resolve(),
        typed_vocab=args.typed_vocab.resolve() if args.typed_vocab else None,
        mechanics_encoding=args.mechanics_encoding,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
