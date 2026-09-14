#!/usr/bin/env python3
"""Train TeamPreviewModel with replay-grouped validation and legal decoding."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, TensorDataset

from config.settings import (
    PREVIEW_DATASET_PATH,
    PREVIEW_MODEL_PATH,
    SINGLES_PREVIEW_DATASET_PATH,
    SINGLES_PREVIEW_MODEL_PATH,
)
from src.core.model.preview_model import (
    TeamPreviewModel,
    decode_doubles_preview_batch,
    save_preview_model,
)


def replay_grouped_indices(
    meta: list[dict], *, seed: int, val_frac: float
) -> tuple[list[int], list[int]]:
    """Stable replay-grouped split; both sides of one game stay together."""
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be between zero and one")
    train: list[int] = []
    validation: list[int] = []
    threshold = int(val_frac * 1_000_000)
    for index, row in enumerate(meta):
        replay_id = str(row.get("replay_id", index))
        digest = hashlib.sha256(f"{seed}:{replay_id}".encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 1_000_000
        (validation if bucket < threshold else train).append(index)
    if not train or not validation:
        raise ValueError("Replay-grouped split produced an empty partition")
    return train, validation


def _doubles_exact_metrics(
    lead_logits: torch.Tensor,
    brought_logits: torch.Tensor,
    labels_lead: torch.Tensor,
    labels_brought: torch.Tensor,
) -> tuple[int, int, int]:
    slots = decode_doubles_preview_batch(lead_logits, brought_logits)
    predicted_leads = torch.zeros_like(labels_lead).scatter_(1, slots[:, :2], 1.0)
    predicted_brought = torch.zeros_like(labels_brought).scatter_(1, slots, 1.0)
    lead_ok = (predicted_leads == labels_lead).all(dim=1)
    brought_ok = (predicted_brought == labels_brought).all(dim=1)
    return (
        int(lead_ok.sum().item()),
        int(brought_ok.sum().item()),
        int((lead_ok & brought_ok).sum().item()),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train team preview model")
    parser.add_argument("--format", choices=("doubles", "singles"), default="doubles")
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20260825)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    if args.format == "singles":
        args.dataset = args.dataset or SINGLES_PREVIEW_DATASET_PATH
        args.out = args.out or SINGLES_PREVIEW_MODEL_PATH
        log_subdir = "singles"
    else:
        args.dataset = args.dataset or PREVIEW_DATASET_PATH
        args.out = args.out or PREVIEW_MODEL_PATH
        log_subdir = "doubles"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load(args.dataset, map_location="cpu", weights_only=False)
    x = data["species_ids"]
    y_leads = data["leads"]
    y_brought = data["brought"]
    meta = data.get("meta") or [
        {"replay_id": f"legacy-{index}"} for index in range(x.shape[0])
    ]
    train_indices, val_indices = replay_grouped_indices(
        meta, seed=args.seed, val_frac=args.val_frac
    )
    dataset = TensorDataset(x, y_leads, y_brought)
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        Subset(dataset, val_indices), batch_size=args.batch_size
    )

    model = TeamPreviewModel().to(device)
    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    best_val = float("inf")
    stale_epochs = 0
    history: list[dict] = []
    regulations = sorted(
        {str(row.get("regulation")) for row in meta if row.get("regulation")}
    )

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, lead_b, brought_b in train_loader:
            xb = xb.to(device)
            lead_b = lead_b.to(device)
            brought_b = brought_b.to(device)
            optimizer.zero_grad()
            pred_lead, pred_brought = model(xb)
            loss = loss_fn(pred_lead, lead_b) + loss_fn(pred_brought, brought_b)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)

        model.eval()
        val_loss = 0.0
        lead_hits = brought_hits = joint_hits = total = 0
        with torch.no_grad():
            for xb, lead_b, brought_b in val_loader:
                xb = xb.to(device)
                lead_b = lead_b.to(device)
                brought_b = brought_b.to(device)
                pred_lead, pred_brought = model(xb)
                loss = loss_fn(pred_lead, lead_b) + loss_fn(pred_brought, brought_b)
                val_loss += loss.item() * xb.size(0)
                total += xb.size(0)
                if args.format == "doubles":
                    hits = _doubles_exact_metrics(
                        pred_lead.cpu(),
                        pred_brought.cpu(),
                        lead_b.cpu(),
                        brought_b.cpu(),
                    )
                    lead_hits += hits[0]
                    brought_hits += hits[1]
                    joint_hits += hits[2]
                else:
                    lead_pred = torch.zeros_like(pred_lead).scatter_(
                        1, pred_lead.argmax(dim=1, keepdim=True), 1.0
                    )
                    brought_count = int(brought_b[0].sum().item())
                    brought_idx = pred_brought.topk(brought_count, dim=1).indices
                    brought_pred = torch.zeros_like(pred_brought).scatter_(
                        1, brought_idx, 1.0
                    )
                    lead_ok = (lead_pred == lead_b).all(dim=1)
                    brought_ok = (brought_pred == brought_b).all(dim=1)
                    lead_hits += int(lead_ok.sum().item())
                    brought_hits += int(brought_ok.sum().item())
                    joint_hits += int((lead_ok & brought_ok).sum().item())

        train_loss /= len(train_indices)
        val_loss /= len(val_indices)
        metrics = {
            "epoch": epoch,
            "format": args.format,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_lead_exact": lead_hits / total,
            "val_brought_exact": brought_hits / total,
            "val_joint_exact": joint_hits / total,
        }
        history.append(metrics)
        print(json.dumps(metrics), flush=True)
        if val_loss < best_val:
            best_val = val_loss
            stale_epochs = 0
            save_preview_model(
                model,
                args.out,
                extra={
                    "best_epoch": epoch,
                    "val_loss": val_loss,
                    "format": args.format,
                    "seed": args.seed,
                    "dataset": str(args.dataset),
                    "regulations": regulations,
                    "split": "sha256_replay_grouped",
                    "train_samples": len(train_indices),
                    "validation_samples": len(val_indices),
                    "decoder": "constrained_joint_map",
                },
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping: val loss plateaued for {args.patience} epochs.")
                break

    log_dir = args.out.parent.parent / "logs" / "preview_training" / log_subdir
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    summary_path = log_dir / f"train_summary_{stamp}.json"
    summary_path.write_text(
        json.dumps(
            {
                "history": history,
                "best_val": best_val,
                "seed": args.seed,
                "dataset": str(args.dataset),
                "regulations": regulations,
                "train_samples": len(train_indices),
                "validation_samples": len(val_indices),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved model -> {args.out}")


if __name__ == "__main__":
    main()
