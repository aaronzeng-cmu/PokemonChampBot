"""Generate search-improved policy targets for a student policy (expert iteration, M-D doubles).

Self-play on pikapro battles from the training roster. On every simultaneous open-team-sheet move
turn each side runs ``ForkSearcher`` (one-turn matrix game on forked battles, critic leaves) and
plays a move sampled from the search strategy; other decisions (team preview, forced switches)
sample the policy. Every decision is recorded with its target distribution (search strategy, or
the policy's own top actions), the search / policy value and, once the game ends, its outcome.

Shards: ``<out>/shard_<worker>_<n>.npz`` with obs (f16, N x 1860), mask (packed bits), tgt_idx /
tgt_p (N x 8, -1 / 0 padded), value_search, value_policy, outcome, searched, side, turn, game.

  python scripts/fork_search_datagen.py --games 2000 --workers 8 --out build/search_targets/run1
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

TOP_T = 8


def _worker(wid: int, args: argparse.Namespace, games: list[tuple[int, int, int, bool]], out: Path) -> dict:
    import torch
    import pikapro as pk

    from src.doubles.selfplay.fork_search import BattleSeat, ForkSearchConfig, ForkSearcher
    from src.doubles.selfplay.md_channel_session import champions_vgc_columns
    from src.doubles.selfplay.native_slot_policy import SlotObservation
    from src.doubles.selfplay.pikapro_env import FORMAT
    from scripts.qualify_md_checkpoint import load_model

    torch.set_num_threads(1)
    layout = SlotObservation.from_columns(champions_vgc_columns())
    model, model_hash = load_model(Path(args.checkpoint), layout, args.device)
    layout = model.layout
    cfg = ForkSearchConfig(top_k_row=args.top_k_row, top_k_col=args.top_k_col,
                           chance_draws=args.chance_draws, worst_case_weight=args.alpha)
    searcher = ForkSearcher(model, layout, device=args.device, config=cfg)
    roster = json.loads(Path(args.roster).read_text(encoding="utf-8"))["packed_teams"]

    buf: dict[str, list] = {k: [] for k in ("obs", "mask", "tgt_idx", "tgt_p", "value_search", "value_policy",
                                            "outcome", "searched", "side", "turn", "game")}
    shard_n, n_rec, n_searched, t0 = 0, 0, 0, time.perf_counter()

    def flush() -> None:
        nonlocal shard_n
        if not buf["obs"]:
            return
        arrays = {k: np.asarray(v) for k, v in buf.items()}
        arrays["mask"] = np.packbits(np.stack(buf["mask"]).astype(bool), axis=1)
        arrays["obs"] = np.stack(buf["obs"]).astype(np.float16)
        np.savez_compressed(out / f"shard_{wid:02d}_{shard_n:04d}.npz", **arrays)
        shard_n += 1
        for v in buf.values():
            v.clear()

    def sparse(dist_idx: np.ndarray, dist_p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        keep = np.argsort(-dist_p)[:TOP_T]
        idx = np.full(TOP_T, -1, np.int32)
        p = np.zeros(TOP_T, np.float32)
        idx[: len(keep)] = dist_idx[keep]
        p[: len(keep)] = dist_p[keep] / max(float(dist_p[keep].sum()), 1e-12)
        return idx, p

    for game_id, ia, ib, ots in games:
        start, searched_before = len(buf["obs"]), n_searched
        try:
            teams = (roster[ia], roster[ib])
            rng = random.Random(game_id * 7919 + args.seed)
            np_rng = np.random.default_rng(game_id + args.seed)
            seat = BattleSeat(pk.Battle(FORMAT, teams, seed=rng.randrange(1 << 30)), teams, ots=ots)
            guard = 0
            while not seat.battle.over and guard < 300:
                guard += 1
                choices = {}
                for side in (0, 1):
                    if seat.battle.request_kind(side) in (None, "wait", ""):
                        continue
                    if ots:
                        res = searcher.search(seat, side, rng)
                        ch, probs = res["channel"], res["probs"]
                    else:
                        ch, probs, v0 = searcher.policy(seat, side)
                        res = {"searched": False, "policy_value": v0, "value": v0}
                    if not ch.needs_action:
                        continue
                    if res["searched"]:
                        rows, strat = np.asarray(res["rows"]), np.asarray(res["strategy"], np.float64)
                        strat = np.clip(strat, 0, None)
                        strat = strat / strat.sum()
                        act = int(rows[np_rng.choice(len(rows), p=strat)])
                        idx, p = sparse(rows, strat)
                        n_searched += 1
                    else:
                        legal = np.flatnonzero(probs > 0)
                        p_legal = probs[legal] / probs[legal].sum()
                        act = int(legal[np_rng.choice(len(legal), p=p_legal)])
                        idx, p = sparse(legal, p_legal)
                    buf["obs"].append(layout.encode_channel(ch))
                    buf["mask"].append(ch.mask)
                    buf["tgt_idx"].append(idx)
                    buf["tgt_p"].append(p)
                    buf["value_search"].append(float(res["value"]))
                    buf["value_policy"].append(float(res["policy_value"]))
                    buf["outcome"].append(0.0)
                    buf["searched"].append(bool(res["searched"]))
                    buf["side"].append(side)
                    buf["turn"].append(int(seat.battle.turn))
                    buf["game"].append(game_id)
                    choices[side] = (seat.command(side, act), len(buf["obs"]) - 1)
                for side, (cmd, rec) in choices.items():
                    try:
                        seat.battle.submit(side, cmd)
                    except ValueError:
                        # Rejected for information no request showed (hidden Disable / trapping): Showdown sends an
                        # updated request; drop this record and choose again on the next pass.
                        for v in buf.values():
                            del v[rec]
                        for other, (ocmd, orec) in choices.items():
                            if orec > rec:
                                choices[other] = (ocmd, orec - 1)
            winner = seat.battle.winner if seat.battle.over else None
            for k in range(start, len(buf["obs"])):
                buf["outcome"][k] = 0.0 if winner is None else (1.0 if buf["side"][k] == winner else -1.0)
        except Exception as exc:  # noqa: BLE001 - one bad game must not end the worker's run
            for v in buf.values():
                del v[start:]
            n_searched = searched_before
            print(f"[w{wid}] game {game_id} skipped: {exc!r}", flush=True)
            continue
        n_rec += len(buf["obs"]) - start
        if len(buf["obs"]) >= args.shard_size:
            flush()
            print(f"[w{wid}] games {game_id} records {n_rec} searched {n_searched} "
                  f"{n_rec / (time.perf_counter() - t0):.0f} rec/s", flush=True)
    flush()
    return {"worker": wid, "records": n_rec, "searched": n_searched, "model_sha256": model_hash,
            "seconds": time.perf_counter() - t0}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", default=str(ROOT / "cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt"))
    ap.add_argument("--roster", default=str(ROOT / "data/reg_md/md_train_roster_v4.json"))
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--ots-prob", type=float, default=1.0, help="share of open-team-sheet games (only these are searched)")
    ap.add_argument("--carryover-prob", type=float, default=0.15)
    ap.add_argument("--top-k-row", type=int, default=6)
    ap.add_argument("--top-k-col", type=int, default=3)
    ap.add_argument("--chance-draws", type=int, default=2)
    ap.add_argument("--alpha", type=float, default=0.4)
    ap.add_argument("--shard-size", type=int, default=20000)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"{args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    roster = json.loads(Path(args.roster).read_text(encoding="utf-8"))
    md, carry = list(roster["md_indices"]), list(roster["carryover_indices"])
    rng = random.Random(args.seed)
    plan = []
    for g in range(args.games):
        pick = lambda: rng.choice(carry) if (carry and rng.random() < args.carryover_prob) else rng.choice(md)  # noqa: E731
        a, b = pick(), pick()
        while b == a:
            b = pick()
        plan.append((g, a, b, rng.random() < args.ots_prob))
    chunks = [plan[w::args.workers] for w in range(args.workers)]
    (args.out / "config.json").write_text(json.dumps({**{k: str(v) for k, v in vars(args).items()}}, indent=2), encoding="utf-8")
    ctx = mp.get_context("spawn")
    with ctx.Pool(args.workers) as pool:
        results = pool.starmap(_worker, [(w, args, chunks[w], args.out) for w in range(args.workers)])
    summary = {"records": sum(r["records"] for r in results), "searched": sum(r["searched"] for r in results),
               "workers": results}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "workers"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
