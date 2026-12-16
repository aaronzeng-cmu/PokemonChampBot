"""Qualify a NativeSlotPolicyV2 checkpoint on the pinned Showdown engine (promotion gate).

Mirrored CTS+OTS games (both seats, release multinomial sampling) for:
  1. candidate vs MDJointHeuristic on the dev pool,
  2. candidate vs incumbent on the sealed final panel (two coprime pairings),
  3. candidate vs optional baseline on the final panel,
  4. candidate and incumbent vs MDJointHeuristic on the final panel (paired delta),
  5. candidate vs incumbent with the Switch Ranked team (teams/reg_md_team.txt).

This produced the v2 promotion evidence (md_tranche_v2_5m_85md_seed0 vs md_tranche_5m_seed0).
A final panel is single-use: seal a fresh one (scripts/build_md_v2_datasets.py) for each new candidate.

  python scripts/qualify_md_checkpoint.py --candidate cluster_artifacts/<run>/final.pt \\
      --final-panel config/selfplay/md_final_panel_v2.json --out tmp/md-qualify-<run>/report.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION
from scripts.selfplay_md_zero_shot_eval import MDJointHeuristic
from src.cv_bridge.switch_live_advisor import DEFAULT_DEX_PATH, DEFAULT_TEAM_PATH, load_own_team_from_export
from src.doubles.selfplay.md_channel_session import (
    SLOT_SIZE,
    ShowdownChannelSession,
    champions_vgc_action_table,
    champions_vgc_columns,
    load_champions_dex,
    open_channel_session,
)
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.common import fresh_output, require, showdown_engine_root
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.slot_v2_search import SearchBridge

FORMAT_ID = REGULATION.doubles_format


def load_model(path: Path, layout: SlotObservation, device: str) -> tuple[NativeSlotPolicyV2, str]:
    raw = torch.load(path, weights_only=True, map_location="cpu")
    cfg = raw["config"]
    m = NativeSlotPolicyV2(
        layout.configured(cfg),
        champions_vgc_action_table(),
        SLOT_SIZE,
        width=int(cfg["width"]),
        cond_dim=int(cfg["cond_dim"]),
    ).to(device).eval()
    m.load_state_dict(raw["model"], strict=True)
    h = hashlib.sha256()
    for k in sorted(m.state_dict().keys()):
        h.update(k.encode("utf-8"))
        h.update(m.state_dict()[k].detach().cpu().numpy().tobytes())
    return m, h.hexdigest()


def runtime_from_export(path: Path) -> list[dict[str, Any]]:
    """A Champions Showdown export (.txt) as the bridge's runtime team."""
    own_specs, _ = load_own_team_from_export(Path(path), DEFAULT_DEX_PATH)
    return [
        {
            "name": m.species,
            "species": m.species,
            "item": m.item,
            "ability": m.ability,
            "moves": m.moves,
            "nature": m.nature,
            "evs": m.evs,
            "ivs": {"hp": 31, "atk": 31, "def": 31, "spa": 31, "spd": 31, "spe": 31},
            "level": 50,
            "gender": "",
        }
        for m in own_specs
    ]


def boot_ci(scores: list[float], seed: int = 20261205) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    arr = np.asarray(scores, dtype=np.float64)
    means = [arr[rng.integers(len(arr), size=len(arr))].mean() for _ in range(4000)]
    return float(arr.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def play_game(
    br: SearchBridge,
    gid: str,
    mode: str,
    t0_runtime: list[dict[str, Any]],
    t1_runtime: list[dict[str, Any]],
    cand_side: int,
    cand_actor: Any,
    opp_actor: Any,
    layout: SlotObservation,
    device: str,
    rseed: list[int],
    pseed: int,
) -> tuple[float, int]:
    views = br.call({
        "op": "reset",
        "id": gid,
        "config": {
            "format_id": FORMAT_ID,
            "teams": [t0_runtime, t1_runtime],
            "seed": rseed,
            "information_mode": mode,
        },
    })["views"]
    chs: list[Any] = [None, None]
    curs = [0, 0]
    gens = [
        torch.Generator(device=device).manual_seed(pseed),
        torch.Generator(device=device).manual_seed(pseed + 300000),
    ]
    np_rngs = [np.random.default_rng(pseed + 10000), np.random.default_rng(pseed + 20000)]
    actors = [cand_actor if cand_side == 0 else opp_actor, cand_actor if cand_side == 1 else opp_actor]
    rejections = 0

    for _ in range(180):
        if all(v["request"]["phase"] == "terminal" for v in views):
            break
        choices: list[Any] = [None, None]
        for s in (0, 1):
            rv = views[s]["request"]
            if not rv["requires_action"]:
                continue
            actor = actors[s]
            pkt = br.call({"op": "player_channel", "id": gid, "side": s, "cursor": curs[s]})
            if chs[s] is None:
                if isinstance(actor, MDJointHeuristic):
                    chs[s] = ShowdownChannelSession(FORMAT_ID, masks="joint", username=f"p{s + 1}", team=pkt["own_team"])
                else:
                    chs[s] = open_channel_session(FORMAT_ID, masks="joint", username=f"p{s + 1}", team=pkt["own_team"])
            if pkt["lines"]:
                chs[s].feed_many(pkt["lines"])
            curs[s] = pkt["next_cursor"]
            chs[s].feed("|request|" + json.dumps(pkt["request"], separators=(",", ":")))
            if isinstance(actor, MDJointHeuristic):
                cmd = actor.choose_command(chs[s], pkt["request"], pkt["commands"])
                k = pkt["commands"].index(cmd)
            else:
                obs = actor.layout.encode_channel(chs[s])
                mask = chs[s].mask.copy()
                idx_map = {}
                for c in pkt["commands"]:
                    try:
                        enc = chs[s].encode_command(c)
                        if 0 <= enc < len(mask):
                            idx_map[enc] = c
                    except Exception:
                        pass
                com = np.zeros_like(mask)
                if idx_map:
                    idxs = list(idx_map)
                    com[idxs] = mask[idxs]
                    if not com.any():
                        com[idxs] = True
                if not com.any():
                    k = 0
                else:
                    with torch.inference_mode():
                        lp, _ = actor(
                            torch.as_tensor(obs[None, :], device=device),
                            torch.as_tensor(com[None, :], device=device),
                        )
                        probs = lp[0].exp()
                        if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
                            probs = torch.as_tensor(com, dtype=torch.float32, device=device)
                        act = int(torch.multinomial(probs, 1, generator=gens[s]))
                    cmd = idx_map.get(act) or chs[s].choice(act)
                    k = pkt["commands"].index(cmd)
            choices[s] = (
                {"decision_id": rv["decision_id"], "order": rv["preview_orders"][k]}
                if rv["phase"] == "preview"
                else {"decision_id": rv["decision_id"], "codes": rv["legal_pairs"][k]}
            )
        st = br.call({"op": "step", "id": gid, "choices": choices})
        if not st["accepted"]:
            rejections += 1
            raise RuntimeError(f"Rejected step in {gid}: {st}")
        views = st["views"]
        if all(v["request"]["phase"] == "terminal" for v in views):
            rw = st["rewards"][cand_side]
            br.call({"op": "close", "id": gid})
            return 0.5 * (rw + 1.0), rejections
    br.call({"op": "close", "id": gid})
    return 0.5, rejections


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidate", type=Path, required=True, help="Candidate final.pt")
    ap.add_argument("--incumbent", type=Path, default=ROOT / "cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt",
                    help="Promoted checkpoint to beat (default: v3, promoted Dec 8)")
    ap.add_argument("--baseline", type=Path, default=ROOT / "cluster_artifacts/w256_10m_seed0/final.pt",
                    help="Optional older reference checkpoint; skipped when missing")
    ap.add_argument("--dev-pool", type=Path, default=ROOT / "data/reg_md/md_dev_pool_v1.json")
    ap.add_argument("--final-panel", type=Path, required=True,
                    help="Sealed, unspent final panel JSON (md_final_panel_v1.json is spent)")
    ap.add_argument("--engine-root", type=Path, default=None,
                    help="Pinned Showdown checkout (default: from data/<reg>/showdown_*_manifest.json)")
    ap.add_argument("--out", type=Path, required=True, help="Report JSON path (its directory must not exist)")
    ap.add_argument("--switch-team-only", action="store_true",
                    help="only run arm 5 (Switch team, candidate vs incumbent) against every final-panel team")
    ap.add_argument("--repeats", type=int, default=4, help="seed repeats per opponent for --switch-team-only / --pilot-teams")
    ap.add_argument("--pilot-teams", type=Path, nargs="*", default=[],
                    help="paired pilot test: candidate and incumbent each pilot these Showdown exports against the same "
                         "frozen opponent, opposing team, mode, seat and seeds")
    ap.add_argument("--pilot-opponent", choices=("heuristic", "baseline"), default="heuristic",
                    help="frozen opponent policy for --pilot-teams (baseline = --baseline checkpoint)")
    args = ap.parse_args()
    out_dir = fresh_output(args.out.parent)
    eng_root = args.engine_root.resolve() if args.engine_root else showdown_engine_root()

    t0_all = time.perf_counter()
    layout = SlotObservation.from_columns(champions_vgc_columns())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dex = load_champions_dex()
    heur = MDJointHeuristic(dex)

    mv2, h_v2 = load_model(args.candidate, layout, device)
    mv1, h_v1 = load_model(args.incumbent, layout, device)
    mbase, h_base = load_model(args.baseline, layout, device) if args.baseline.is_file() else (None, None)

    dev = json.loads(args.dev_pool.read_text(encoding="utf-8"))["teams"]
    final_raw = json.loads(args.final_panel.read_text(encoding="utf-8"))
    final60 = final_raw["teams"]
    final_sha = hashlib.sha256(args.final_panel.read_bytes()).hexdigest()

    # Load user's exact Switch team as runtime_team JSON
    user_runtime = runtime_from_export(DEFAULT_TEAM_PATH)

    print(f"Device={device} | candidate={h_v2[:12]} incumbent={h_v1[:12]} base={(h_base or '-')[:12]} | final60={len(final60)} (sha={final_sha[:12]})", flush=True)

    def eval_pairs(
        br: SearchBridge,
        tag: str,
        cand_actor: Any,
        opp_actor: Any,
        pair_list: list[tuple[list[dict[str, Any]], list[dict[str, Any]], str]],
        seed_base: int,
    ) -> dict[str, Any]:
        t0 = time.perf_counter()
        by_mode: dict[str, list[float]] = {"cts": [], "ots": []}
        by_coh: dict[str, list[float]] = {}
        pair_avgs: list[float] = []
        tot_rej = 0
        idx = 0
        for ta, tb, coh in pair_list:
            p_sc = []
            for mode in ("cts", "ots"):
                for cside in (0, 1):
                    idx += 1
                    sc, rej = play_game(
                        br, f"{tag}_{idx}", mode, ta, tb, cside,
                        cand_actor, opp_actor, layout, device,
                        [2026, 12, 5, seed_base + idx], seed_base * 100 + idx,
                    )
                    tot_rej += rej
                    by_mode[mode].append(sc)
                    by_coh.setdefault(coh, []).append(sc)
                    p_sc.append(sc)
            pair_avgs.append(float(np.mean(p_sc)))
        m, lo, hi = boot_ci(pair_avgs)
        elo = 400.0 * np.log10(max(m, 1e-4) / max(1.0 - m, 1e-4))
        cts_wr = float(np.mean(by_mode["cts"]))
        ots_wr = float(np.mean(by_mode["ots"]))
        coh_summary = {k: round(float(np.mean(v)), 4) for k, v in by_coh.items()}
        dt = round(time.perf_counter() - t0, 1)
        print(
            f"[{dt:5.1f}s] {tag:36s}: {m:6.2%} (95% CI {lo:6.2%} - {hi:6.2%}, Elo {elo:+6.1f}, "
            f"CTS={cts_wr:.2%}, OTS={ots_wr:.2%}, n={idx}, rej={tot_rej}, coh={coh_summary})",
            flush=True,
        )
        return {
            "overall": m, "ci95": [lo, hi], "elo": elo,
            "cts": cts_wr, "ots": ots_wr, "cohorts": coh_summary,
            "pair_avgs": pair_avgs, "n_games": idx, "n_pairs": len(pair_list),
            "rejections": tot_rej, "wall_seconds": dt,
        }

    dev_pairs = [(dev[i]["runtime_team"], dev[(i + 13) % len(dev)]["runtime_team"], dev[i]["cohort"]) for i in range(len(dev))]
    # Two coprime cyclic pairings over the 60 sealed families (offsets 17 & 23 -> 480 games for tight v2 vs v1 CI!)
    f60_pairs = [(final60[i]["runtime_team"], final60[(i + 17) % len(final60)]["runtime_team"], "final60") for i in range(len(final60))]
    f60_pairs_2 = [(final60[i]["runtime_team"], final60[(i + 23) % len(final60)]["runtime_team"], "final60") for i in range(len(final60))]
    user_pairs = [(user_runtime, final60[i * 2]["runtime_team"], "user_switch_team") for i in range(min(30, len(final60) // 2))]

    report: dict[str, Any] = {
        "v2_model_sha256": h_v2,
        "v1_model_sha256": h_v1,
        "base_model_sha256": h_base,
        "final60_sha256": final_sha,
        "arms": {},
        "key_note": "arm keys keep the v2 qualification names: v2 = --candidate, v1 = --incumbent, base = --baseline",
    }

    if args.pilot_teams:
        # Paired pilot test: only the pilot of the own team differs between the two arms. The opponent
        # policy is frozen and independent of both candidates; game seeds depend only on the game index.
        opp_actor = heur if args.pilot_opponent == "heuristic" else mbase
        require(opp_actor is not None, "--pilot-opponent baseline needs an existing --baseline checkpoint")
        report["pilot_opponent"] = args.pilot_opponent
        report["pilot"] = {}
        with SearchBridge(eng_root) as br:
            for team_path in args.pilot_teams:
                own = runtime_from_export(team_path)
                tag = Path(team_path).stem
                per_opp: dict[str, list[float]] = {"candidate": [], "incumbent": []}
                by_mode: dict[str, dict[str, list[float]]] = {"candidate": {"cts": [], "ots": []},
                                                              "incumbent": {"cts": [], "ots": []}}
                t0 = time.perf_counter()
                games = rejections = 0
                for oi, opp in enumerate(final60):
                    for who, actor in (("candidate", mv2), ("incumbent", mv1)):
                        scores = []
                        for r in range(args.repeats):
                            for mode in ("cts", "ots"):
                                for side in (0, 1):
                                    k = ((oi * args.repeats + r) * 2 + (mode == "ots")) * 2 + side
                                    t_a, t_b = (own, opp["runtime_team"]) if side == 0 else (opp["runtime_team"], own)
                                    sc, rj = play_game(br, f"pilot_{who}_{tag}_{k}", mode, t_a, t_b, side, actor,
                                                       opp_actor, layout, device, [2026, 12, 8, 7000 + k], 7000000 + k)
                                    scores.append(sc)
                                    by_mode[who][mode].append(sc)
                                    rejections += rj
                                    games += 1
                        per_opp[who].append(float(np.mean(scores)))
                diffs = [a - b for a, b in zip(per_opp["candidate"], per_opp["incumbent"])]
                dm, dlo, dhi = boot_ci(diffs, seed=8080)
                cm, clo, chi = boot_ci(per_opp["candidate"], seed=8081)
                im, ilo, ihi = boot_ci(per_opp["incumbent"], seed=8082)
                dt = round(time.perf_counter() - t0, 1)
                print(f"  >> {tag}: candidate pilots {cm:6.2%} ({clo:6.2%}-{chi:6.2%}), incumbent pilots {im:6.2%} "
                      f"({ilo:6.2%}-{ihi:6.2%}); paired difference {dm * 100:+.2f} pp (95% CI {dlo * 100:+.2f} to "
                      f"{dhi * 100:+.2f} pp) vs {args.pilot_opponent}, n={games}, rej={rejections}, {dt}s", flush=True)
                report["pilot"][tag] = {
                    "team": str(team_path), "opponents": len(final60), "repeats": args.repeats, "games": games,
                    "rejections": rejections, "wall_seconds": dt,
                    "candidate": {"score": cm, "ci95": [clo, chi],
                                  "cts": float(np.mean(by_mode["candidate"]["cts"])),
                                  "ots": float(np.mean(by_mode["candidate"]["ots"]))},
                    "incumbent": {"score": im, "ci95": [ilo, ihi],
                                  "cts": float(np.mean(by_mode["incumbent"]["cts"])),
                                  "ots": float(np.mean(by_mode["incumbent"]["ots"]))},
                    "paired_difference_pp": {"mean": dm * 100, "ci95": [dlo * 100, dhi * 100]},
                    "per_opponent": per_opp,
                }
        report["total_wall_seconds"] = round(time.perf_counter() - t0_all, 1)
        out_dir.mkdir(parents=True)
        out_path = out_dir / args.out.name
        report["inputs"] = {"candidate": str(args.candidate), "incumbent": str(args.incumbent),
                            "final_panel": str(args.final_panel), "pilot_teams": [str(p) for p in args.pilot_teams],
                            "engine_root": str(eng_root), "format_id": FORMAT_ID}
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Pilot comparison complete in {report['total_wall_seconds']}s -> {out_path}", flush=True)
        return

    if args.switch_team_only:
        # Diagnostic, not a promotion gate: the panel teams are held out of v1 and v2 training,
        # so they are the fair opponents for a wider Switch-team comparison than arm 5's 30.
        all_user_pairs = [(user_runtime, t["runtime_team"], "user_switch_team") for t in final60]
        with SearchBridge(eng_root) as br:
            runs = [eval_pairs(br, f"Switch team, all panel opp, repeat {r + 1}", mv2, mv1, all_user_pairs, 6000 + 1000 * r)
                    for r in range(args.repeats)]
        per_opp = [float(np.mean(vals)) for vals in zip(*(run["pair_avgs"] for run in runs))]
        m, lo, hi = boot_ci(per_opp, seed=4242)
        elo = 400.0 * np.log10(max(m, 1e-4) / max(1.0 - m, 1e-4))
        n = sum(run["n_games"] for run in runs)
        print(f"  >> Switch team, candidate vs incumbent, {len(final60)} held-out opponents, n={n}: "
              f"{m:6.2%} (95% CI {lo:6.2%} - {hi:6.2%}, Elo {elo:+6.1f})", flush=True)
        report["arms"]["switch_team_all_panel"] = {
            "overall": m, "ci95": [lo, hi], "elo": elo, "n_games": n, "n_opponents": len(final60),
            "repeats": args.repeats, "per_opponent": per_opp,
            "cts": float(np.mean([run["cts"] for run in runs])), "ots": float(np.mean([run["ots"] for run in runs])),
            "rejections": sum(run["rejections"] for run in runs),
        }
        report["total_wall_seconds"] = round(time.perf_counter() - t0_all, 1)
        out_dir.mkdir(parents=True)
        out_path = out_dir / args.out.name
        report["inputs"] = {"candidate": str(args.candidate), "incumbent": str(args.incumbent),
                            "final_panel": str(args.final_panel), "team": str(DEFAULT_TEAM_PATH),
                            "engine_root": str(eng_root), "format_id": FORMAT_ID}
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"Switch-team comparison complete in {report['total_wall_seconds']}s -> {out_path}", flush=True)
        return

    with SearchBridge(eng_root) as br:
        # 1. dev24 vs MDJointHeuristic (matched comparison to zero-shot 71.88%, pilot 73.96%, v1 80.21%)
        report["arms"]["v2_vs_heur_dev24"] = eval_pairs(br, "candidate vs MDJointHeuristic (dev24)", mv2, heur, dev_pairs, 1000)

        # 2. Sealed 60-family PRIMARY PROMOTION GATE: v2 vs v1 (480 mirrored games across 2 coprime pairings!)
        r_p1 = eval_pairs(br, "candidate vs incumbent (SEALED 60, pairing 1)", mv2, mv1, f60_pairs, 2000)
        r_p2 = eval_pairs(br, "candidate vs incumbent (SEALED 60, pairing 2)", mv2, mv1, f60_pairs_2, 2500)
        report["arms"]["v2_vs_v1_final60_p1"] = r_p1
        report["arms"]["v2_vs_v1_final60_p2"] = r_p2
        comb_avgs = [0.5 * (a + b) for a, b in zip(r_p1["pair_avgs"], r_p2["pair_avgs"])]
        cm, clo, chi = boot_ci(comb_avgs, seed=777)
        celo = 400.0 * np.log10(max(cm, 1e-4) / max(1.0 - cm, 1e-4))
        c_cts = 0.5 * (r_p1["cts"] + r_p2["cts"])
        c_ots = 0.5 * (r_p1["ots"] + r_p2["ots"])
        print(f"  >> COMBINED candidate vs incumbent (SEALED 60, n=480): {cm:6.2%} (95% CI {clo:6.2%} - {chi:6.2%}, Elo {celo:+6.1f}, CTS={c_cts:.2%}, OTS={c_ots:.2%})", flush=True)
        report["arms"]["v2_vs_v1_final60_combined480"] = {
            "overall": cm, "ci95": [clo, chi], "elo": celo, "cts": c_cts, "ots": c_ots, "n_games": 480, "n_families": 60,
        }

        # 3. Sealed final panel: candidate vs older baseline (240 mirrored games), when available
        if mbase is not None:
            report["arms"]["v2_vs_base_final60"] = eval_pairs(br, "candidate vs baseline (SEALED final panel)", mv2, mbase, f60_pairs, 3000)

        # 4. Sealed 60-family matched heuristic comparison: v2 vs heur AND v1 vs heur (240 games each, paired delta!)
        r_v2_h = eval_pairs(br, "candidate vs MDJointHeuristic (SEALED 60)", mv2, heur, f60_pairs, 4000)
        r_v1_h = eval_pairs(br, "incumbent vs MDJointHeuristic (SEALED 60)", mv1, heur, f60_pairs, 4000)
        report["arms"]["v2_vs_heur_final60"] = r_v2_h
        report["arms"]["v1_vs_heur_final60"] = r_v1_h
        deltas = [a - b for a, b in zip(r_v2_h["pair_avgs"], r_v1_h["pair_avgs"])]
        dm, dlo, dhi = boot_ci(deltas, seed=999)
        print(f"  >> Paired (candidate - incumbent) vs MDJointHeuristic on SEALED 60: {dm*100:+.2f} pp (95% CI {dlo*100:+.2f} to {dhi*100:+.2f} pp)", flush=True)
        report["paired_v2_minus_v1_heur_final60"] = {"mean_pp": dm * 100, "ci95_pp": [dlo * 100, dhi * 100]}

        # 5. User's Switch Ranked team mirrored H2H: v2 vs v1 against 30 sealed M-D teams (120 games)
        report["arms"]["v2_vs_v1_user_switch_team"] = eval_pairs(br, "candidate vs incumbent (User Switch Team, 30 opp)", mv2, mv1, user_pairs, 5000)

    report["total_wall_seconds"] = round(time.perf_counter() - t0_all, 1)
    # Strip per-pair arrays before writing compact JSON summary? Keep them for full auditability!
    out_dir.mkdir(parents=True)
    out_path = out_dir / args.out.name
    report["inputs"] = {"candidate": str(args.candidate), "incumbent": str(args.incumbent),
                        "baseline": str(args.baseline) if mbase is not None else None,
                        "dev_pool": str(args.dev_pool), "final_panel": str(args.final_panel),
                        "engine_root": str(eng_root), "format_id": FORMAT_ID}
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nALL QUALIFICATION ARMS COMPLETE in {report['total_wall_seconds']}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
