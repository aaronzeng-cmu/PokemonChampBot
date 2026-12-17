"""Distil a frozen NativeSlotPolicyV2 teacher (v3) into a wider student (default width 512).

Rounds of pikapro VecEnv games (the trainer's matchup sampler, half open / half closed team sheets):
even rounds the teacher plays both sides, odd rounds the student plays one side against the teacher
(DAgger, so the student also learns on states it reaches). Loss on every decision: KL(teacher || student)
over legal joint actions + value MSE to the teacher's value. The result initialises PPO for the wider
model (``imitation_checkpoint`` in the trainer config).

  python scripts/distill_wide_student.py --rounds 600 --out build/students/w512_distill
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.selfplay_slot_v2_train import _gather, _sample_matchups, _SlotVector  # noqa: E402
from src.doubles.selfplay.common import parameter_hash  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402


def load(path: Path, layout, table, slot_size, device):
    raw = torch.load(path, weights_only=True, map_location="cpu")
    cfg = raw["config"]
    m = NativeSlotPolicyV2(layout, table, slot_size, width=int(cfg["width"]), cond_dim=int(cfg["cond_dim"])).to(device)
    m.load_state_dict(raw["model"], strict=True)
    return m.eval(), cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher", type=Path, default=ROOT / "cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt")
    ap.add_argument("--roster", type=Path, default=ROOT / "data/reg_md/md_train_roster_v4.json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--cond-dim", type=int, default=64)
    ap.add_argument("--rounds", type=int, default=600)
    ap.add_argument("--games", type=int, default=256, help="games per round (half open, half closed sheets)")
    ap.add_argument("--epochs", type=int, default=2, help="passes over each round's decisions")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--value-coef", type=float, default=0.5)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    roster_raw = json.loads(args.roster.read_text(encoding="utf-8"))
    roster = [t.split("]") for t in roster_raw["packed_teams"]]
    md_idx = np.asarray(roster_raw["md_indices"], dtype=np.int64)
    carry_idx = np.asarray(roster_raw["carryover_indices"], dtype=np.int64)
    options = {"threads": args.threads, "masks": "joint", "opponent": "external", "reward": "terminal",
               "hp": "percent", "max_turns": 200, "spin_us": 0}
    probe = VecEnv(FORMAT, n=1, teams=(("]".join(roster[0]), "]".join(roster[1])),), **options)
    layout = SlotObservation.from_columns(probe.observation["columns"])
    slot_size = pk.ActionSpace(FORMAT).slot_size
    table = action_table(FORMAT)
    del probe

    torch.manual_seed(args.seed)
    teacher, tcfg = load(args.teacher, layout, table, slot_size, args.device)
    student = NativeSlotPolicyV2(layout, table, slot_size, width=args.width, cond_dim=args.cond_dim).to(args.device)
    print(f"teacher width {tcfg['width']} -> student width {args.width} "
          f"({sum(p.numel() for p in student.parameters()):,} params)", flush=True)
    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.rounds, eta_min=args.lr * 0.05)
    rng = np.random.default_rng(args.seed)
    history, t0, decisions = [], time.perf_counter(), 0

    for rnd in range(args.rounds):
        groups = _sample_matchups(rng, roster, args.games, md_indices=md_idx, carryover_indices=carry_idx, md_prob=0.85)
        obs_l, mask_l = [], []
        student.eval()
        for j, (mode, pairs) in enumerate(groups):
            env = _SlotVector(VecEnv(FORMAT, n=len(pairs), teams=pairs, ots=(mode == "ots"), **options), layout)
            if rnd % 2 == 0:
                streams, _ = _gather(env, teacher, None, len(pairs), None, args.seed + 2 * rnd + j, args.device)
            else:
                sides = rng.integers(0, 2, len(pairs))
                streams, _ = _gather(env, student, teacher, len(pairs), sides, args.seed + 2 * rnd + j, args.device)
            for stream in streams:
                for o, m, *_ in stream:
                    obs_l.append(o)
                    mask_l.append(m)
            del env
        obs = torch.as_tensor(np.stack(obs_l), device=args.device)
        mask = torch.as_tensor(np.stack(mask_l), device=args.device)
        with torch.inference_mode():
            t_lp, t_v = teacher(obs, mask)
        t_lp, t_v = t_lp.clone(), t_v.clone()
        student.train()
        n = len(obs)
        decisions += n
        kl_sum = agree_sum = 0.0
        for _ in range(args.epochs):
            perm = torch.randperm(n, device=args.device)
            for s in range(0, n, args.batch):
                b = perm[s:s + args.batch]
                s_lp, s_v = student(obs[b], mask[b])
                tp = t_lp[b].exp()
                diff = torch.where(mask[b], t_lp[b] - s_lp, torch.zeros_like(s_lp))
                kl = (tp * torch.nan_to_num(diff, nan=0.0, posinf=0.0, neginf=0.0)).sum(1).mean()
                loss = kl + args.value_coef * ((s_v - t_v[b]) ** 2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                kl_sum += float(kl.detach()) * len(b)
                agree_sum += float((s_lp.argmax(1) == t_lp[b].argmax(1)).float().sum())
        sched.step()
        rec = {"round": rnd + 1, "decisions": n, "kl": kl_sum / (n * args.epochs),
               "top1_agree": agree_sum / (n * args.epochs), "seconds": round(time.perf_counter() - t0, 1)}
        history.append(rec)
        if (rnd + 1) % 10 == 0 or rnd == 0:
            print(json.dumps(rec), flush=True)
        if (rnd + 1) % 50 == 0 or rnd + 1 == args.rounds:
            student.eval()
            torch.save({"model": student.state_dict(),
                        "config": {**tcfg, "width": args.width, "cond_dim": args.cond_dim,
                                   "distilled_from": str(args.teacher), "distill_rounds": rnd + 1,
                                   "distill_decisions": decisions}},
                       args.out / "final.pt")
    student.eval()
    (args.out / "summary.json").write_text(json.dumps({
        "model_sha256": parameter_hash(student), "decisions": decisions, "history": history,
        "args": {k: str(v) for k, v in vars(args).items()}}, indent=2), encoding="utf-8")
    print(json.dumps({"done": True, "decisions": decisions, "last": history[-1]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
