"""Matched action-head updates from paired terminal games, with a uniform-label control."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.encore_branches import MODES
from scripts.qualify_md_checkpoint import load_model
from src.doubles.selfplay.common import fresh_output, parameter_hash, require, seed_runtime, strict_json
from src.doubles.selfplay.md_channel_session import champions_vgc_columns
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.provenance import file_hash, write_json

HEADS = ("action_encoder.", "action_score.", "condition_first.", "condition_second.")
ARMS = ("uniform", "outcome")


def targets(rows, masks, draws):
    """Deduplicate aliases (including the parent), weight both opponent modes equally."""
    width = max(len(set(row["choices"].values())) for row in rows)
    actions = np.zeros((len(rows), width), dtype=np.int64)
    scores = np.full(actions.shape, -np.inf, dtype=np.float32)
    for i, row in enumerate(rows):
        unique = sorted(set(row["choices"].values()))
        require(masks[i, unique].all(), "Illegal branch choice")
        for j, action in enumerate(unique):
            points = np.asarray([row["scores"][m][str(action)] for m in MODES])
            require(points.shape == (2, draws) and np.isin(points, [0, 0.5, 1]).all(), "Invalid scores")
            actions[i, j], scores[i, j] = action, points.mean()
    return actions, scores


def splits(rows, excluded):
    indices, families = {}, {}
    for split in ("train", "validation"):
        ids = [i for i, r in enumerate(rows) if r["split"] == split]
        require(ids, "Both training and validation required")
        indices[split] = ids
        families[split] = {rows[i][k] for i in ids for k in ("own_family", "foe_family")}
        require(not families[split].intersection(excluded), "Panel overlap")
    require(families["train"].isdisjoint(families["validation"]), "Family leakage")
    return indices


def kl(parent, current, mask):
    return (parent.exp() * (parent - current).masked_fill(~mask, 0)).sum(1).mean()


def logs(model, obs, mask):
    return torch.cat([model(x, m)[0] for x, m in zip(obs.split(64), mask.split(64), strict=True)])


def train(args):
    out = fresh_output(args.out)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    seed_runtime(args.seed)
    meta = strict_json(args.data / "rollouts.json")
    require(file_hash(args.data / "inputs.npz") == meta["inputs_sha256"], "Branch inputs changed")
    indices = splits(meta["rows"], meta["excluded"])
    device = args.device

    def tensor(x):
        return torch.as_tensor(x, device=device)

    with np.load(args.data / "inputs.npz") as data:
        actions, scores = map(tensor, targets(meta["rows"], data["mask"], meta["draws"]))
        obs, mask, anc_obs, anc_mask = (tensor(data[k]) for k in ("obs", "mask", "anchor_obs", "anchor_mask"))
        anchors = {s: tensor(np.flatnonzero(np.isin(data["anchor_ids"], ids))) for s, ids in indices.items()}
    valid = scores.isfinite()
    changed = (scores.amax(1) > scores.masked_fill(~valid, torch.inf).amin(1))
    tr, val = tensor(indices["train"]), tensor(indices["validation"])
    tr = tr[changed[tr]]
    require(len(tr) and all(len(a) for a in anchors.values()), "Insufficient training examples")
    models, optimizers = {}, {}
    for arm in ARMS:
        model, sha = load_model(args.parent, SlotObservation.from_columns(champions_vgc_columns()), device)
        require(sha == meta["parent_sha256"], "Parent mismatch")
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith(HEADS))
        models[arm] = model
        optimizers[arm] = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    with torch.no_grad():
        teacher = logs(model, anc_obs, anc_mask)
    labels = {"uniform": torch.zeros_like(scores).masked_fill(~valid, -torch.inf).softmax(1),
              "outcome": (6 * scores).softmax(1)}

    @torch.no_grad()
    def evaluate(model):
        a = anchors["validation"]
        drift = kl(teacher[a], logs(model, anc_obs[a], anc_mask[a]), anc_mask[a])
        restricted = logs(model, obs[val], mask[val]).gather(1, actions[val]).masked_fill(~valid[val], -torch.inf)
        q = scores[val].masked_fill(~valid[val], 0)
        return dict(anchor_kl=float(drift), expected=float((restricted.softmax(1) * q).sum(1).mean()),
                    greedy=float(q.gather(1, restricted.argmax(1, keepdim=True)).mean()))

    protocol = dict(parent_sha256=sha, rollouts_sha256=file_hash(args.data / "rollouts.json"),
                    seed=args.seed, lr=args.lr, epochs=args.epochs, kl_budget=args.kl_budget, kl_weight=args.kl_weight,
                    train_rows=len(indices["train"]), informative=len(tr), validation_rows=len(val),
                    anchors={s: len(a) for s, a in anchors.items()}, parent=evaluate(model))
    curves = []
    selected = None
    for epoch in range(1, args.epochs + 1):
        for batch in tr[torch.randperm(len(tr), device=device)].split(32):
            a = anchors["train"]
            a = a[torch.randint(len(a), (len(batch),), device=device)]
            for arm, model in models.items():
                optimizer = optimizers[arm]
                optimizer.zero_grad(set_to_none=True)
                logits = model(obs[batch], mask[batch])[0].gather(1, actions[batch])
                logp = logits.masked_fill(~valid[batch], -torch.inf).log_softmax(1).masked_fill(~valid[batch], 0)
                ce = -(labels[arm][batch] * logp).sum(1).mean()
                drift = kl(teacher[a], model(anc_obs[a], anc_mask[a])[0], anc_mask[a])
                (ce + args.kl_weight * drift).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step()
        metrics = {arm: evaluate(m) for arm, m in models.items()}
        curves.append(metrics)
        print(epoch, metrics, flush=True)
        # Same update count in both arms. Select by held-out drift only, before any panel runs.
        if all(v["anchor_kl"] <= args.kl_budget for v in metrics.values()):
            selected = epoch
            states = {k: {name: p.detach().cpu().clone() for name, p in m.state_dict().items()}
                      for k, m in models.items()}
    require(selected is not None, "No common epoch within KL budget")
    protocol.update(selected_epoch=selected, curves=curves)
    write_json(out / "protocol.json", protocol)
    payload = torch.load(args.parent, map_location="cpu", weights_only=True)
    for arm, model in models.items():
        model.load_state_dict(states[arm])
        folder = out / arm
        folder.mkdir()
        config = dict(payload["config"], branch_arm=arm, branch_epoch=selected, branch_parent=sha)
        torch.save(dict(payload, config=config, model=states[arm]), folder / "final.pt")
        write_json(folder / "summary.json", dict(status="complete", model_sha256=parameter_hash(model),
                   epoch=selected, metrics=curves[selected - 1][arm]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=2026121212)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--lr", type=float, default=0.00001)
    parser.add_argument("--kl-weight", type=float, default=20.)
    parser.add_argument("--kl-budget", type=float, default=0.05)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
