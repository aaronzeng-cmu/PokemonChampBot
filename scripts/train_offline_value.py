#!/usr/bin/env python3
"""Train an offline multi-horizon V/Q/AWAC/CRR diagnostic on replay outcomes.

This is deliberately an evaluation artifact, not a deployment path.  It uses
only the replay winner and terminal turn as weak return labels and keeps the
BC encoder frozen, making the result a clean test of whether offline value
signals are learnable before investing in a full RL bridge.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.model.transformer_bot import load_model
from src.doubles.data.action_space_spec import ACTION_UNKNOWN
from src.core.training.mmap_dataset import DoublesMmapStore, build_chunked_dataset
from src.core.training.replay_splits import load_split_indices


class _Rows(Dataset):
    def __init__(self, base: Dataset, y0: torch.Tensor, y1: torch.Tensor, targets: torch.Tensor):
        self.base, self.y0, self.y1, self.targets = base, y0, y1, targets

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int):
        x, _, _, _, _ = self.base[i]
        return x, self.y0[i], self.y1[i], self.targets[i]


def _outcomes(raw_logs: Path) -> dict[str, tuple[str, int]]:
    out: dict[str, tuple[str, int]] = {}
    for path in raw_logs.rglob("*.log"):
        text = path.read_text(encoding="utf-8", errors="ignore")
        replay = path.stem
        players = {m.group(1): m.group(2).strip() for m in re.finditer(r"\|player\|(p[12])\|([^|]+)", text)}
        winner = next((m.group(1).strip() for m in re.finditer(r"\|win\|([^|]+)", text)), "")
        side = next((s for s, name in players.items() if name == winner), "")
        turns = [int(m.group(1)) for m in re.finditer(r"\|turn\|(\d+)", text)]
        if side:
            out[replay] = (side, max(turns, default=1))
    return out


def _make_targets(meta: list[dict], outcomes: dict[str, tuple[str, int]], gamma: float, horizons: list[int]) -> torch.Tensor:
    result = torch.zeros((len(meta), len(horizons)), dtype=torch.float32)
    for i, row in enumerate(meta):
        winner, terminal = outcomes.get(str(row.get("replay_id", "")), ("", int(row.get("turn", 1))))
        sign = 1.0 if winner == row.get("side") else -1.0 if winner in {"p1", "p2"} else 0.0
        delta = max(0, terminal - int(row.get("turn", 1)))
        for j, horizon in enumerate(horizons):
            result[i, j] = sign * (gamma ** min(delta, horizon))
    return result


class _ValueHeads(nn.Module):
    def __init__(self, dim: int, action_size: int):
        super().__init__()
        self.v = nn.Sequential(nn.Linear(dim, 256), nn.GELU(), nn.Linear(256, 3))
        self.a0 = nn.Embedding(action_size, 32)
        self.a1 = nn.Embedding(action_size, 32)
        self.q = nn.Sequential(nn.Linear(dim + 64, 256), nn.GELU(), nn.Linear(256, 3))
        self.awac = nn.Linear(dim, action_size * 2)
        self.crr = nn.Linear(dim, action_size * 2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/experiments/bc_reg_mb_policy_v3a_pos_w1_5.pt"))
    parser.add_argument("--manifest", type=Path, default=Path("data/measurements/reg_mb_v1/manifest.json"))
    parser.add_argument("--raw-logs", type=Path, default=Path("data/raw_logs/reg_mb"))
    parser.add_argument("--source", default="reg_mb")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--out", type=Path, default=Path("data/measurements/reg_mb_v1/reports/offline_value_v1.json"))
    parser.add_argument("--heads-out", type=Path, default=Path("models/experiments/offline_value_v1_heads.pt"))
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    horizons = [1, 4, 16]
    mmap_dir, train_idx, _ = load_split_indices(args.manifest.resolve(), args.source, "train")
    _, val_idx, _ = load_split_indices(args.manifest.resolve(), args.source, "validation")
    store = DoublesMmapStore(mmap_dir)
    outcomes = _outcomes(args.raw_logs)

    def build(indices: np.ndarray):
        base = build_chunked_dataset(mmap_dir, indices)
        meta = [store.get(int(i))["meta"] for i in indices]
        y0 = torch.tensor([store.get(int(i))["action_slot0"] for i in indices], dtype=torch.long)
        y1 = torch.tensor([store.get(int(i))["action_slot1"] for i in indices], dtype=torch.long)
        targets = _make_targets(meta, outcomes, 0.99, horizons)
        return _Rows(base, y0, y1, targets), len(meta), int((targets[:, 0] != 0).sum())

    train, train_n, train_labeled = build(train_idx)
    val, val_n, val_labeled = build(val_idx)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val, batch_size=args.batch_size, shuffle=False, pin_memory=True)
    model = load_model(args.model, device=device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    heads = _ValueHeads(model.config.d_model, model.config.action_size).to(device)
    opt = torch.optim.AdamW(heads.parameters(), lr=args.lr, weight_decay=1e-4)
    mse = nn.SmoothL1Loss()
    history: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        heads.train()
        train_loss = 0.0
        for xb, y0, y1, targets in train_loader:
            xb, y0, y1, targets = xb.to(device), y0.to(device), y1.to(device), targets.to(device)
            with torch.no_grad():
                pooled = model.encode_state(xb)
            v = heads.v(pooled)
            q = heads.q(torch.cat([pooled, heads.a0(y0.clamp_min(0)), heads.a1(y1.clamp_min(0))], dim=1))
            advantage = (q.detach() - v.detach()).mean(dim=1)
            awac_weight = torch.exp((advantage / 0.25).clamp(-5, 5)).detach()
            crr_weight = (advantage >= 0).float().detach()
            logits_awac = heads.awac(pooled)
            logits_crr = heads.crr(pooled)
            ce_awac = nn.functional.cross_entropy(logits_awac[:, :model.config.action_size], y0, reduction="none", ignore_index=ACTION_UNKNOWN) + nn.functional.cross_entropy(logits_awac[:, model.config.action_size:], y1, reduction="none", ignore_index=ACTION_UNKNOWN)
            ce_crr = nn.functional.cross_entropy(logits_crr[:, :model.config.action_size], y0, reduction="none", ignore_index=ACTION_UNKNOWN) + nn.functional.cross_entropy(logits_crr[:, model.config.action_size:], y1, reduction="none", ignore_index=ACTION_UNKNOWN)
            loss = mse(v, targets) + mse(q, targets) + (awac_weight * ce_awac).mean() * 0.1 + (crr_weight * ce_crr).mean() * 0.1
            opt.zero_grad(); loss.backward(); opt.step()
            train_loss += float(loss.item()) * len(xb)
        heads.eval(); sums = {"v": 0.0, "q": 0.0, "awac0": 0.0, "awac1": 0.0, "crr0": 0.0, "crr1": 0.0, "n": 0}
        with torch.no_grad():
            for xb, y0, y1, targets in val_loader:
                xb, y0, y1, targets = xb.to(device), y0.to(device), y1.to(device), targets.to(device)
                pooled = model.encode_state(xb); v = heads.v(pooled); q = heads.q(torch.cat([pooled, heads.a0(y0.clamp_min(0)), heads.a1(y1.clamp_min(0))], dim=1))
                la, lc = heads.awac(pooled), heads.crr(pooled)
                n = len(xb); sums["v"] += float(((v-targets)**2).sum()); sums["q"] += float(((q-targets)**2).sum()); sums["awac0"] += float((la[:,:model.config.action_size].argmax(1)==y0).sum()); sums["awac1"] += float((la[:,model.config.action_size:].argmax(1)==y1).sum()); sums["crr0"] += float((lc[:,:model.config.action_size].argmax(1)==y0).sum()); sums["crr1"] += float((lc[:,model.config.action_size:].argmax(1)==y1).sum()); sums["n"] += n
        history.append({"epoch": epoch, "train_loss": train_loss / train_n, "val_v_mse": sums["v"] / max(1, sums["n"] * 3), "val_q_mse": sums["q"] / max(1, sums["n"] * 3), "awac_slot_top1": (sums["awac0"] + sums["awac1"]) / max(1, sums["n"] * 2), "crr_slot_top1": (sums["crr0"] + sums["crr1"]) / max(1, sums["n"] * 2)})
        print(json.dumps(history[-1]), flush=True)
    args.heads_out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"schema_version": 1, "model": str(args.model), "model_config": model.config.__dict__, "heads": heads.state_dict(), "horizons": horizons, "gamma": 0.99}, args.heads_out)
    report = {"schema_version": 1, "model": str(args.model), "heads": str(args.heads_out), "encoder_frozen": True, "horizons": horizons, "gamma": 0.99, "train_rows": train_n, "validation_rows": val_n, "train_labeled_rows": train_labeled, "validation_labeled_rows": val_labeled, "outcome_replays": len(outcomes), "history": history}
    args.out.parent.mkdir(parents=True, exist_ok=True); args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
