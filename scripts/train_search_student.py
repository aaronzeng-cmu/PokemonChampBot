"""Train a NativeSlotPolicyV2 student on fork-search targets (expert iteration step).

Policy loss: cross-entropy to the recorded target distribution (search strategy on searched turns,
the teacher policy elsewhere). Value loss: MSE to ``lam * value_search + (1 - lam) * outcome``.
Either fine-tune an existing checkpoint (``--init``, same width) or train a wider model from
scratch (``--width 512``). 5% of games are held out for validation.

  python scripts/train_search_student.py --data build/search_targets/v3_run1 --init <v3 final.pt> --out build/students/v3_exit1
  python scripts/train_search_student.py --data build/search_targets/v3_run1 --width 512 --cond-dim 64 --out build/students/w512_1
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.selfplay.common import parameter_hash  # noqa: E402
from src.doubles.selfplay.md_channel_session import SLOT_SIZE, champions_vgc_action_table, champions_vgc_columns  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402

MASK_WIDTH = 2569


def load_shards(paths: list[str]) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {}
    for p in sorted(paths):
        with np.load(p) as d:
            for k in d.files:
                parts.setdefault(k, []).append(d[k])
    return {k: np.concatenate(v) for k, v in parts.items()}


def batch_tensors(data: dict[str, np.ndarray], idx: np.ndarray, device: str, lam: float):
    obs = torch.as_tensor(data["obs"][idx].astype(np.float32), device=device)
    mask = torch.as_tensor(np.unpackbits(data["mask"][idx], axis=1)[:, :MASK_WIDTH].astype(bool), device=device)
    tidx = torch.as_tensor(data["tgt_idx"][idx].astype(np.int64), device=device)
    tp = torch.as_tensor(data["tgt_p"][idx], device=device)
    vt = lam * data["value_search"][idx] + (1.0 - lam) * data["outcome"][idx]
    return obs, mask, tidx, tp, torch.as_tensor(vt, dtype=torch.float32, device=device)


def losses(model, obs, mask, tidx, tp, vt):
    logs, val = model(obs, mask)
    valid = tidx >= 0
    picked = logs.gather(1, tidx.clamp(min=0))
    picked = torch.where(valid, picked, torch.zeros_like(picked))
    finite = torch.isfinite(picked) | ~valid
    pol = -(tp * torch.where(finite, picked, torch.full_like(picked, -30.0))).sum(1).mean()
    top1 = (logs.argmax(1) == tidx[:, 0]).float().mean()
    return pol, ((val - vt) ** 2).mean(), top1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--init", type=Path, default=None, help="checkpoint to fine-tune (sets width / cond_dim)")
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--cond-dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--lam", type=float, default=0.5, help="value target weight on the search value vs the outcome")
    ap.add_argument("--searched-only", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)

    paths = [p for d in args.data for p in glob.glob(str(d / "shard_*.npz"))]
    data = load_shards(paths)
    n = len(data["obs"])
    keep = np.flatnonzero(data["searched"]) if args.searched_only else np.arange(n)
    games = np.unique(data["game"])
    rng = np.random.default_rng(args.seed)
    val_games = set(rng.choice(games, size=max(1, len(games) // 20), replace=False).tolist())
    is_val = np.array([g in val_games for g in data["game"]])
    train_idx, val_idx = keep[~is_val[keep]], keep[is_val[keep]]
    print(f"records {n} (searched {int(data['searched'].sum())}) | train {len(train_idx)} val {len(val_idx)}", flush=True)

    layout = SlotObservation.from_columns(champions_vgc_columns())
    width, cond = args.width, args.cond_dim
    init_cfg = None
    if args.init is not None:
        raw = torch.load(args.init, weights_only=True, map_location="cpu")
        init_cfg = raw["config"]
        width, cond = int(init_cfg["width"]), int(init_cfg["cond_dim"])
    model = NativeSlotPolicyV2(layout, champions_vgc_action_table(), SLOT_SIZE, width=width, cond_dim=cond).to(args.device)
    if args.init is not None:
        model.load_state_dict(raw["model"], strict=True)
    print(f"model width={width} cond={cond} params={sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * max(1, len(train_idx) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)

    def evaluate() -> dict[str, float]:
        model.eval()
        tot = {"policy": 0.0, "value": 0.0, "top1": 0.0}
        with torch.no_grad():
            for s in range(0, len(val_idx), 4096):
                b = batch_tensors(data, val_idx[s:s + 4096], args.device, args.lam)
                pol, vl, t1 = losses(model, *b)
                w = len(b[0])
                tot["policy"] += float(pol) * w
                tot["value"] += float(vl) * w
                tot["top1"] += float(t1) * w
        model.train()
        return {k: v / max(1, len(val_idx)) for k, v in tot.items()}

    history = [{"epoch": 0, **evaluate()}]
    print(f"epoch 0 val {history[-1]}", flush=True)
    t0 = time.perf_counter()
    model.train()
    for epoch in range(1, args.epochs + 1):
        perm = rng.permutation(train_idx)
        for s in range(0, len(perm) - args.batch + 1, args.batch):
            pol, vl, _ = losses(model, *batch_tensors(data, perm[s:s + args.batch], args.device, args.lam))
            loss = pol + args.value_coef * vl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        history.append({"epoch": epoch, "seconds": round(time.perf_counter() - t0, 1), **evaluate()})
        print(f"epoch {epoch} val {history[-1]}", flush=True)
        model.eval()
        payload = {
            "model": model.state_dict(),
            "config": {**(init_cfg or {}), "width": width, "cond_dim": cond, "student_of": [str(d) for d in args.data],
                       "init": str(args.init) if args.init else None, "lr": args.lr, "lam": args.lam},
            "history": history,
        }
        torch.save(payload, args.out / "final.pt")
        model.train()
    model.eval()
    summary = {"model_sha256": parameter_hash(model), "records": int(n), "train": int(len(train_idx)),
               "val": int(len(val_idx)), "history": history, "args": {k: str(v) for k, v in vars(args).items()}}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"model_sha256": summary["model_sha256"][:12], "final": history[-1]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
