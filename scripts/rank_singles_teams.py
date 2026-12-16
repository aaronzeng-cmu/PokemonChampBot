"""Rank Champions Singles teams by how they fare when the frozen singles policy plays both sides.

Every candidate team plays every team of an opponent field from both seats, ``--repeats`` times with
different battle seeds, natively in pikapro (no Showdown). Both players are the same checkpoint sampling
at temperature 1 (as in training/evaluation), so a team's score is "how well this team does when both
sides play like the bot". Reports win rate with a 95% Wilson interval per candidate, plus per-opponent
results for the top teams.

The singles sealed final panel is never read (it stays closed for model gating). The human panels are
evaluation-only: they may be an opponent field or candidates here, never a training roster.

    python scripts/rank_singles_teams.py --out build/singles_team_rank_v1.json
    python scripts/rank_singles_teams.py --candidates my_team --extra teams/my_singles_team.txt --out ...
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import require  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.singles.selfplay.native_singles_showdown import (  # noqa: E402
    apply_preview_mask_mode,
    load_native_singles_checkpoint,
)

FMT = REGULATION.singles_format
DEFAULT_CHECKPOINT = ROOT / "build/singles_tranche4_8m_seed0/final.pt"
ENV_OPTS = {"masks": "joint", "reward": "terminal", "hp": "percent", "max_turns": 200}
SEALED = "md_singles_final_panel"  # never opened here
POOLS = {
    "roster_v2": ROOT / "data/reg_md/md_singles_train_roster_v2.json",
    "dev": ROOT / "config/selfplay/md_singles_dev_pool_v1.json",
    "human_v1": ROOT / "config/selfplay/md_singles_human_panel_v1.json",
    "human_v2": ROOT / "config/selfplay/md_singles_human_panel_v2.json",
}


def load_pool(name: str) -> list[dict]:
    path = POOLS[name]
    require(SEALED not in path.name, "the sealed final panel is never used")
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data.get("teams"), list):
        return [{"team_id": t["team_id"], "pool": name, "packed_team": t["packed_team"]} for t in data["teams"]]
    ids, packed = data["team_ids"], data["packed_teams"]  # roster files keep parallel lists
    return [{"team_id": i, "pool": name, "packed_team": p} for i, p in zip(ids, packed)]


def load_extra(path: Path) -> dict:
    """A Showdown export (.txt) packed for pikapro, or a JSON object with ``packed_team``."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        obj = json.loads(text)
        return {"team_id": obj.get("team_id", path.stem), "pool": "extra", "packed_team": obj["packed_team"]}
    pk = load_pikapro()
    packed = pk.pack(text, FMT) if hasattr(pk, "pack") else None
    require(packed, f"cannot pack {path}: give a JSON with packed_team")
    return {"team_id": path.stem, "pool": "extra", "packed_team": packed}


def wilson(wins: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = wins / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(centre - half, 4), round(centre + half, 4))


def play_mirror(model, layout, slot_size: int, preview_mode: str, pairs: list[tuple[str, str]], seed: int,
                threads: int) -> tuple[np.ndarray, np.ndarray]:
    """Score (1 win / 0.5 tie / 0 loss for player 0) and truncation flag per pair; policy on both sides."""
    from pikapro.rl import VecEnv

    n = len(pairs)
    env = VecEnv(FMT, n=n, teams=pairs, ots=False, threads=threads, opponent="external", seed=seed, **ENV_OPTS)
    step = env.reset(seed=seed)
    first = step.episode.copy()
    active = np.ones(n, dtype=bool)
    score = np.zeros(n)
    truncated = np.zeros(n, dtype=bool)
    gen = torch.Generator().manual_seed(seed)
    guard = 0
    while active.any():
        guard += 1
        require(guard < 4000, "native games did not finish")
        wire = np.full((n, 2), -1, dtype=np.int64)
        for side in (0, 1):
            lanes = np.flatnonzero(step.needs_action[:, side] & active & (step.episode == first))
            if not len(lanes):
                continue
            obs = np.stack([layout.encode(step.obs[lane, side], env.view(int(lane), side)) for lane in lanes])
            mask = apply_preview_mask_mode(step.masks[lanes, side], slot_size, preview_mode)
            with torch.inference_mode():
                lp, _ = model(torch.as_tensor(obs), torch.as_tensor(mask))
            wire[lanes, side] = torch.multinomial(lp.exp(), 1, generator=gen).flatten().numpy()
        step = env.step(wire)
        require(not env.take_errors(), "native battle failed")
        done = np.flatnonzero(active & (step.terminated | step.truncated))
        for lane in done:
            r = int(step.reward[lane, 0])
            score[lane] = 1.0 if r > 0 else (0.0 if r < 0 else 0.5)
            truncated[lane] = bool(step.truncated[lane])
        active[done] = False
    env.close()
    return score, truncated


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--candidates", nargs="*", default=["roster_v2", "human_v1", "human_v2", "dev"],
                    help=f"pools to rank ({', '.join(POOLS)}), or none with --extra")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="more candidate teams (.txt export or .json)")
    ap.add_argument("--candidate-ids", nargs="*", default=None, help="keep only these team ids from the pools")
    ap.add_argument("--from-rank", type=Path, default=None, help="take the --top-from best teams of an earlier run")
    ap.add_argument("--top-from", type=int, default=12)
    ap.add_argument("--field", nargs="*", default=["dev", "human_v1", "human_v2"], help="opponent pools")
    ap.add_argument("--repeats", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=2048, help="battles per VecEnv batch")
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    load_pikapro()
    torch.set_num_threads(max(1, args.threads))
    model, layout, slot_size, info = load_native_singles_checkpoint(args.checkpoint, FMT, device="cpu")
    candidates = [t for name in args.candidates if name in POOLS for t in load_pool(name)]
    keep = set(args.candidate_ids or [])
    if args.from_rank:
        prior = json.loads(args.from_rank.read_text(encoding="utf-8"))["ranking"][:args.top_from]
        keep |= {r["team_id"] for r in prior}
    if keep:
        candidates = [t for t in candidates if t["team_id"] in keep]
    candidates += [load_extra(p) for p in args.extra]
    field = [t for name in args.field for t in load_pool(name)]
    require(candidates and field, "need candidates and an opponent field")

    # Every (candidate, opponent) pair, both seats; a team never meets an identical team text.
    jobs = []  # (candidate index, opponent index, candidate seat)
    for ci, cand in enumerate(candidates):
        for oi, opp in enumerate(field):
            if cand["packed_team"] == opp["packed_team"]:
                continue
            jobs.append((ci, oi, 0))
            jobs.append((ci, oi, 1))
    t0 = time.perf_counter()
    wins = np.zeros(len(candidates))
    games = np.zeros(len(candidates), dtype=int)
    trunc = 0
    per_opp: dict[tuple[int, int], list[float]] = {}
    for rep in range(args.repeats):
        for start in range(0, len(jobs), args.chunk):
            batch = jobs[start:start + args.chunk]
            pairs = [(candidates[ci]["packed_team"], field[oi]["packed_team"]) if seat == 0
                     else (field[oi]["packed_team"], candidates[ci]["packed_team"]) for ci, oi, seat in batch]
            score, truncated = play_mirror(model, layout, slot_size, info["preview_mode"], pairs,
                                           args.seed + 1000 * rep + start, args.threads)
            trunc += int(truncated.sum())
            for (ci, oi, seat), s in zip(batch, score):
                own = s if seat == 0 else 1.0 - s
                wins[ci] += own
                games[ci] += 1
                per_opp.setdefault((ci, oi), []).append(own)
        print(f"[rank] repeat {rep + 1}/{args.repeats}: {int(games.sum())} games, "
              f"{time.perf_counter() - t0:.0f}s", flush=True)

    rows = []
    for ci, cand in enumerate(candidates):
        lo, hi = wilson(wins[ci], int(games[ci]))
        rows.append({"team_id": cand["team_id"], "pool": cand["pool"], "games": int(games[ci]),
                     "win_rate": round(float(wins[ci] / max(1, games[ci])), 4), "ci95": [lo, hi],
                     "packed_team": cand["packed_team"]})
    order = sorted(range(len(rows)), key=lambda i: -rows[i]["win_rate"])
    for i in order[:args.top]:
        rows[i]["vs_field"] = {field[oi]["team_id"]: round(float(np.mean(v)), 3)
                               for (ci, oi), v in per_opp.items() if ci == i}
    ranked = [rows[i] for i in order]
    write_json(args.out, {
        "schema": "singles-team-rank-v1", "format_id": FMT, "checkpoint": info["checkpoint"],
        "checkpoint_sha256": info["checkpoint_sha256"], "model_sha256": info["model_sha256"],
        "candidate_pools": args.candidates, "extra": [str(p) for p in args.extra], "field_pools": args.field,
        "field_size": len(field), "repeats": args.repeats, "seed": args.seed, "games": int(games.sum()),
        "truncated": trunc, "seconds": round(time.perf_counter() - t0, 1), "ranking": ranked})
    for r in ranked[:args.top]:
        print(f"{r['win_rate']:.3f} [{r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}] {r['pool']:9} {r['team_id']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
