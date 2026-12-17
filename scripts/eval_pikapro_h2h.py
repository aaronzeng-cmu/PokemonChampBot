"""Head-to-head of two NativeSlotPolicyV2 checkpoints in pikapro (no search): mirrored seats per team pair.

Fast development check before a Showdown gate. ``--teams`` takes a roster (``packed_teams``) or a
panel (``teams[].packed_team``); half the pairs play open team sheets unless ``--ots-prob``.

  python scripts/eval_pikapro_h2h.py --a <student final.pt> --b <v3 final.pt> --pairs 200 --play greedy
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pikapro as pk  # noqa: E402

from scripts.qualify_md_checkpoint import load_model  # noqa: E402
from src.doubles.selfplay.fork_search import BattleSeat  # noqa: E402
from src.doubles.selfplay.md_channel_session import champions_vgc_columns  # noqa: E402
from src.doubles.selfplay.native_slot_policy import SlotObservation  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT  # noqa: E402


def team_list(path: Path) -> list[str]:
    d = json.loads(path.read_text(encoding="utf-8"))
    if "packed_teams" in d:
        idx = d.get("md_indices") or range(len(d["packed_teams"]))
        return [d["packed_teams"][i] for i in idx]
    return [t["packed_team"] for t in d["teams"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--a", type=Path, required=True)
    ap.add_argument("--b", type=Path, required=True)
    ap.add_argument("--teams", type=Path, default=ROOT / "config/selfplay/md_final_panel_v1.json")
    ap.add_argument("--pairs", type=int, default=200)
    ap.add_argument("--play", choices=("greedy", "sample"), default="greedy")
    ap.add_argument("--ots-prob", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    layout = SlotObservation.from_columns(champions_vgc_columns())
    models = [load_model(args.a, layout, args.device), load_model(args.b, layout, args.device)]
    teams = team_list(args.teams)
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    wins = {"ots": [0, 0], "cts": [0, 0]}
    t0 = time.perf_counter()
    for p in range(args.pairs):
        ta, tb = rng.sample(teams, 2)
        seed = rng.randrange(1 << 30)
        ots = rng.random() < args.ots_prob
        for a_side in (0, 1):
            seat = BattleSeat(pk.Battle(FORMAT, (ta, tb), seed=seed), (ta, tb), ots=ots)
            guard = 0
            while not seat.battle.over and guard < 400:
                guard += 1
                choices = {}
                for side in (0, 1):
                    if seat.battle.request_kind(side) in (None, "wait", ""):
                        continue
                    ch = seat.channel(side)
                    if not ch.needs_action:
                        continue
                    model = models[0 if side == a_side else 1][0]
                    with torch.inference_mode():
                        logs, _ = model(torch.as_tensor(model.layout.encode_channel(ch)[None], device=args.device),
                                        torch.as_tensor(ch.mask[None], device=args.device))
                    probs = logs[0].exp().cpu().numpy()
                    act = int(np.argmax(probs)) if args.play == "greedy" else int(np_rng.choice(len(probs), p=probs / probs.sum()))
                    choices[side] = ch.choice(act)
                for side, cmd in choices.items():
                    try:
                        seat.battle.submit(side, cmd)
                    except ValueError:
                        pass  # hidden Disable / trapping: the updated request is answered on the next pass
            key = "ots" if ots else "cts"
            wins[key][0] += seat.battle.winner == a_side
            wins[key][1] += 1
        if (p + 1) % 50 == 0:
            w, g = wins["ots"][0] + wins["cts"][0], wins["ots"][1] + wins["cts"][1]
            print(f"pairs {p + 1}: A wins {w}/{g} = {w / g:.3f} ({time.perf_counter() - t0:.0f}s)", flush=True)
    w, g = wins["ots"][0] + wins["cts"][0], wins["ots"][1] + wins["cts"][1]
    wr = w / g
    res = {"a": str(args.a), "b": str(args.b), "a_sha": models[0][1][:12], "b_sha": models[1][1][:12],
           "teams": str(args.teams), "play": args.play, "games": g, "a_wins": w, "a_win_rate": round(wr, 4),
           "ci95": round(1.96 * (wr * (1 - wr) / g) ** 0.5, 4),
           "ots": {"games": wins["ots"][1], "a_win_rate": round(wins["ots"][0] / max(1, wins["ots"][1]), 4)},
           "cts": {"games": wins["cts"][1], "a_win_rate": round(wins["cts"][0] / max(1, wins["cts"][1]), 4)}}
    print(json.dumps(res))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
