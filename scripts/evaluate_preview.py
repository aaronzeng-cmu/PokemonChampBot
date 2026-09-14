#!/usr/bin/env python3
"""Compare preview checkpoints on one replay-grouped validation partition."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from config.settings import PREVIEW_DATASET_PATH, PREVIEW_MODEL_PATH
from scripts.train_preview import replay_grouped_indices
from src.core.model.preview_model import (
    decode_doubles_preview_batch,
    load_preview_model,
)


def _legacy_slots(lead_logits: torch.Tensor, brought_logits: torch.Tensor) -> list[int]:
    leads = torch.argsort(lead_logits, descending=True).tolist()[:2]
    remaining = [index for index in range(6) if index not in leads]
    backline = sorted(
        remaining, key=lambda index: float(brought_logits[index]), reverse=True
    )[:2]
    return leads + backline


def evaluate(
    model_path: Path,
    dataset: TensorDataset,
    validation_indices: list[int],
    *,
    device: str,
    batch_size: int,
) -> dict:
    model = load_preview_model(model_path, device=device)
    loader = DataLoader(
        Subset(dataset, validation_indices), batch_size=batch_size
    )
    counts = {
        "constrained_lead_exact": 0,
        "constrained_brought_exact": 0,
        "constrained_joint_exact": 0,
        "legacy_lead_exact": 0,
        "legacy_brought_exact": 0,
        "legacy_joint_exact": 0,
        "decoder_disagreement": 0,
    }
    total = 0
    started = time.perf_counter()
    with torch.no_grad():
        for xb, labels_lead, labels_brought in loader:
            lead_logits, brought_logits = model(xb.to(device))
            constrained = decode_doubles_preview_batch(
                lead_logits, brought_logits
            ).cpu()
            legacy = torch.as_tensor(
                [
                    _legacy_slots(lead_logits[row], brought_logits[row])
                    for row in range(xb.shape[0])
                ],
                dtype=torch.long,
            )
            for prefix, slots in (("constrained", constrained), ("legacy", legacy)):
                predicted_leads = torch.zeros_like(labels_lead).scatter_(
                    1, slots[:, :2], 1.0
                )
                predicted_brought = torch.zeros_like(labels_brought).scatter_(
                    1, slots, 1.0
                )
                lead_ok = (predicted_leads == labels_lead).all(dim=1)
                brought_ok = (predicted_brought == labels_brought).all(dim=1)
                counts[f"{prefix}_lead_exact"] += int(lead_ok.sum().item())
                counts[f"{prefix}_brought_exact"] += int(brought_ok.sum().item())
                counts[f"{prefix}_joint_exact"] += int(
                    (lead_ok & brought_ok).sum().item()
                )
            counts["decoder_disagreement"] += int(
                (constrained != legacy).any(dim=1).sum().item()
            )
            total += xb.shape[0]
    elapsed = time.perf_counter() - started
    return {
        "model": str(model_path),
        "samples": total,
        **{key: value / max(1, total) for key, value in counts.items()},
        "elapsed_seconds": elapsed,
        "milliseconds_per_sample": elapsed * 1000.0 / max(1, total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PREVIEW_DATASET_PATH)
    parser.add_argument(
        "--model", type=Path, action="append", default=None,
        help="Repeat to compare checkpoints; defaults to models/preview_model.pt.",
    )
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(args.dataset, map_location="cpu", weights_only=False)
    meta = payload.get("meta") or [
        {"replay_id": f"legacy-{index}"}
        for index in range(payload["species_ids"].shape[0])
    ]
    train_indices, validation_indices = replay_grouped_indices(
        meta, seed=args.seed, val_frac=args.val_frac
    )
    dataset = TensorDataset(
        payload["species_ids"], payload["leads"], payload["brought"]
    )
    models = args.model or [PREVIEW_MODEL_PATH]
    report = {
        "schema_version": 1,
        "dataset": str(args.dataset),
        "seed": args.seed,
        "split": "sha256_replay_grouped",
        "train_samples": len(train_indices),
        "validation_samples": len(validation_indices),
        "regulations": sorted(
            {str(row.get("regulation")) for row in meta if row.get("regulation")}
        ),
        "models": [
            evaluate(
                model_path,
                dataset,
                validation_indices,
                device=device,
                batch_size=args.batch_size,
            )
            for model_path in models
        ],
    }
    encoded = json.dumps(report, indent=2)
    print(encoded)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(encoded + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
