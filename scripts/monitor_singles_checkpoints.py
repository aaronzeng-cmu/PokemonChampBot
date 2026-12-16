"""Preview-collapse and forgetting monitor for native Champions Singles checkpoints (native pikapro, no Showdown).

For each checkpoint (a trainer's ``checkpoints/round-*.pt`` milestones and ``final.pt``, or explicit paths)
and each team pool (dev v1, the human M-D panel):

- **Preview diagnostic.** Every ordered pairing (own team i, opponent team j, canonical team order) is reset
  in a ``VecEnv``; the policy's full distribution over the 120 bring-3 actions is read without sampling.
  Reports normalized entropy, top-action probability, the most likely lead's share per own team
  (``lead_top_share``: 1.0 means the same lead against everything) and how much the lead distribution moves
  with the opponent (``lead_opponent_tv``: mean total-variation distance from the team's average; 0 means
  the preview ignores the opponent's six).
- **Forgetting monitor.** Every unordered pairing, both legs, played natively against pikapro's built-in
  ``simple_heuristics`` and ``max_base_power`` (the candidate samples at temperature 1 from a seeded
  generator; the battle seed is fixed). These are trend lines, not the protocol's Showdown scores.

    python scripts/monitor_singles_checkpoints.py --run build/singles_tranche1_1m_learned_seed0 \\
        --extra build/singles_pilot_65k_learned_preview_seed0/final.pt --out build/singles_tranche1_monitor.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from itertools import combinations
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
POOLS = {
    "dev": ROOT / "config/selfplay/md_singles_dev_pool_v1.json",
    "human_md": ROOT / "config/selfplay/md_singles_human_panel_v1.json",
}
ENV_OPTS = {"masks": "joint", "reward": "terminal", "hp": "percent", "max_turns": 200}


def _encode(layout, step, env, lanes, side: int) -> np.ndarray:
    return np.stack([layout.encode(step.obs[lane, side], env.view(int(lane), side)) for lane in lanes])


def preview_diagnostic(model, layout, slot_size: int, preview_mode: str, teams: list[dict], threads: int) -> dict:
    from pikapro.rl import VecEnv

    pairs = [(a["packed_team"], b["packed_team"]) for a in teams for b in teams if a is not b]
    owners = [i for i, a in enumerate(teams) for b in teams if a is not b]
    env = VecEnv(FMT, n=len(pairs), teams=pairs, ots=False, threads=threads, opponent="external", **ENV_OPTS)
    step = env.reset(seed=1)
    lanes = np.arange(len(pairs))
    require(step.needs_action[:, 0].all(), "Preview not pending on every lane")
    mask = apply_preview_mask_mode(step.masks[lanes, 0], slot_size, preview_mode)
    with torch.inference_mode():
        lp, _ = model(torch.as_tensor(_encode(layout, step, env, lanes, 0)), torch.as_tensor(mask))
    probs = lp.exp().numpy()
    legal = np.flatnonzero(mask[0])
    slots = {}
    for a in legal:  # the action -> slot mapping is the same on every lane; spot-check two others
        choice = str(env.describe(0, 0, int(a)))
        require(choice == str(env.describe(len(pairs) - 1, 0, int(a))), "Preview action meaning differs by lane")
        slots[int(a)] = [int(c) - 1 for c in choice.split()[1]]
    n_legal = mask.sum(axis=1)
    ent = -(probs * np.where(mask, lp.numpy(), 0.0)).sum(axis=1) / np.log(np.maximum(n_legal, 2))
    per_team = []
    tops, tvs = [], []
    for ti, team in enumerate(teams):
        rows = [k for k, o in enumerate(owners) if o == ti]
        lead = np.zeros((len(rows), 6))
        brought = np.zeros(6)
        for r_i, r in enumerate(rows):
            for a, sl in slots.items():
                lead[r_i, sl[0]] += probs[r, a]
                brought[sl] += probs[r, a]
        mean_lead = lead.mean(axis=0)
        tv = 0.5 * np.abs(lead - mean_lead).sum(axis=1).mean()
        top = int(mean_lead.argmax())
        tops.append(float(mean_lead[top]))
        tvs.append(float(tv))
        per_team.append({
            "team_id": team["team_id"],
            "top_lead": team["species"][top],
            "top_lead_share": round(float(mean_lead[top]), 3),
            "lead_opponent_tv": round(float(tv), 3),
            "bring_rate": {sp: round(float(b) / len(rows), 3) for sp, b in zip(team["species"], brought)},
        })
    return {
        "pairings": len(pairs),
        "entropy_norm": round(float(ent.mean()), 4),
        "maxprob": round(float(probs.max(axis=1).mean()), 4),
        "lead_top_share": round(float(np.mean(tops)), 4),
        "lead_opponent_tv": round(float(np.mean(tvs)), 4),
        "per_team": per_team,
    }


def play_vs_builtin(model, layout, slot_size: int, preview_mode: str, teams: list[dict], opponent: str,
                    seed: int, threads: int) -> dict:
    from pikapro.rl import VecEnv

    pairs = []
    for ti, tj in combinations(range(len(teams)), 2):
        pairs.append((teams[ti]["packed_team"], teams[tj]["packed_team"]))
        pairs.append((teams[tj]["packed_team"], teams[ti]["packed_team"]))
    n = len(pairs)
    env = VecEnv(FMT, n=n, teams=pairs, ots=False, threads=threads, opponent=opponent, **ENV_OPTS)
    step = env.reset(seed=seed)
    first = step.episode.copy()
    active = np.ones(n, dtype=bool)
    score = np.zeros(n)
    turns_cap = np.zeros(n, dtype=bool)
    gen = torch.Generator().manual_seed(seed)
    guard = 0
    while active.any():
        guard += 1
        require(guard < 2000, "Native monitor games did not finish")
        lanes = np.flatnonzero(step.needs_action[:, 0] & active & (step.episode == first))
        wire = np.full((n, 2), -1, dtype=np.int64)
        if len(lanes):
            mask = apply_preview_mask_mode(step.masks[lanes, 0], slot_size, preview_mode)
            with torch.inference_mode():
                lp, _ = model(torch.as_tensor(_encode(layout, step, env, lanes, 0)), torch.as_tensor(mask))
            wire[lanes, 0] = torch.multinomial(lp.exp(), 1, generator=gen).flatten().numpy()
        step = env.step(wire)
        require(not env.take_errors(), "Native monitor battle failed")
        done = np.flatnonzero(active & (step.terminated | step.truncated))
        for lane in done:
            r = int(step.reward[lane, 0])
            score[lane] = 1.0 if r > 0 else (0.0 if r < 0 else 0.5)
            turns_cap[lane] = bool(step.truncated[lane])
        active[done] = False
    return {"games": n, "score": round(float(score.mean()), 4), "truncated": int(turns_cap.sum())}


def _checkpoints(run: Path | None, extra: list[Path]) -> list[Path]:
    paths: list[Path] = []
    if run is not None:
        paths += sorted((run / "checkpoints").glob("round-*.pt"))
        if (run / "final.pt").is_file():
            paths.append(run / "final.pt")
    return paths + list(extra)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=None, help="trainer output dir (milestones + final.pt)")
    ap.add_argument("--extra", type=Path, nargs="*", default=[], help="more checkpoints, e.g. pilot finals")
    ap.add_argument("--pools", nargs="*", default=list(POOLS))
    ap.add_argument("--opponents", nargs="*", default=["simple_heuristics", "max_base_power"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    load_pikapro()
    torch.set_num_threads(max(1, args.threads))
    pools = {name: json.loads(POOLS[name].read_text(encoding="utf-8"))["teams"] for name in args.pools}
    prior = json.loads(args.out.read_text(encoding="utf-8")) if args.out.is_file() else {"checkpoints": {}}
    done = prior.get("checkpoints", {})
    for path in _checkpoints(args.run, args.extra):
        key = path.resolve().relative_to(ROOT).as_posix() if path.resolve().is_relative_to(ROOT) else str(path)
        model, layout, slot_size, info = load_native_singles_checkpoint(path, FMT, device="cpu")
        if key in done and done[key].get("model_sha256") == info["model_sha256"]:
            continue
        model.eval()
        t0 = time.perf_counter()
        m = re.search(r"round-(\d+)", path.name)
        entry = {"model_sha256": info["model_sha256"], "preview_mode": info["preview_mode"],
                 "games_trained": (info.get("cursor") or {}).get("games"),
                 "round": int(m.group(1)) if m else (info.get("cursor") or {}).get("rounds"), "pools": {}}
        for name, teams in pools.items():
            res = {"preview": preview_diagnostic(model, layout, slot_size, info["preview_mode"], teams, args.threads)}
            for opp in args.opponents:
                res[f"vs_{opp}"] = play_vs_builtin(model, layout, slot_size, info["preview_mode"], teams, opp,
                                                    args.seed, args.threads)
            entry["pools"][name] = res
        entry["seconds"] = round(time.perf_counter() - t0, 1)
        done[key] = entry
        line = " ".join(
            f"{name}: ent={r['preview']['entropy_norm']:.3f} lead_top={r['preview']['lead_top_share']:.3f} "
            f"lead_tv={r['preview']['lead_opponent_tv']:.3f} "
            + " ".join(f"{k[3:]}={v['score']:.3f}" for k, v in r.items() if k.startswith("vs_"))
            for name, r in entry["pools"].items()
        )
        print(f"[monitor] {key} games={entry['games_trained']} | {line} ({entry['seconds']}s)", flush=True)
        write_json(args.out, {"schema": "singles-checkpoint-monitor-v1", "format_id": FMT,
                              "pools": {k: POOLS[k].relative_to(ROOT).as_posix() for k in pools},
                              "opponents": args.opponents, "seed": args.seed, "checkpoints": done})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
