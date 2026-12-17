"""Pre-sized mirrored round-robin of frozen Singles incumbents on pinned Showdown (dev families).

Evaluates the three frozen Regulation M-D Singles baselines on the 24 family-disjoint dev teams
(``config/selfplay/md_singles_dev_pool_v1.json``, zero legacy checkpoint exposure) under
``REGULATION.singles_format`` on pinned Showdown ``fa76963``:

  1. ``max_damage``: ``SinglesMaxDamagePlayer``
  2. ``bc_transformer``: ``SinglesTransformerPlayer`` (frozen BC + preview model)
  3. ``rl_ppo``: ``SinglesRLReplayPlayer`` (cold-restored MaskablePPO ``best_model.zip`` + preview model)

For every agent pair (A, B), plays mirrored side-swapped matches across fixed dev family pairings
so both policies pilot each team, reporting overall & cohort-split win rates, Wilson 95% CIs,
family-pair-clustered bootstrap 95% CIs, Mega events, technical failures, and the selected
strongest reproducible incumbent.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from poke_env.ps_client.account_configuration import AccountConfiguration
from poke_env.ps_client.server_configuration import ServerConfiguration
from poke_env.teambuilder import Teambuilder

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from config.settings import SINGLES_BC_MODEL_PATH, SINGLES_PREVIEW_MODEL_PATH, SINGLES_TEAM_PATH  # noqa: E402
from src.doubles.selfplay.common import require, showdown_engine_root  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.singles.max_damage_player import SinglesMaxDamagePlayer  # noqa: E402
from src.singles.preview_orchestrator import SinglesPreviewOrchestrator  # noqa: E402
from src.singles.rl.checkpoints import load_singles_rl_checkpoint  # noqa: E402
from src.singles.rl.rl_replay_player import SinglesRLReplayPlayer  # noqa: E402
from src.singles.teampreview import battle_team_summary, opponent_team_summary  # noqa: E402
from src.singles.transformer_player import SinglesTransformerPlayer  # noqa: E402

RL_CKPT = ROOT / "models/rl_checkpoints_singles/best_model.zip"
DEV_POOL_PATH = ROOT / "config/selfplay/md_singles_dev_pool_v1.json"


class SequentialPackedTeambuilder(Teambuilder):
    """Yields a fixed sequence of already-packed Showdown teams in exact order."""

    def __init__(self, packed_teams: list[str]):
        self._packed = list(packed_teams)
        self._idx = 0

    def yield_team(self) -> str:
        t = self._packed[self._idx % len(self._packed)]
        self._idx += 1
        return t


def _wait_port(host: str, port: int, timeout: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f"Local Showdown server did not open {host}:{port} within {timeout}s")


def wilson_ci95(wins: float, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = wins / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def clustered_bootstrap_ci95(pair_scores: list[float], *, seed: int = 20261206, reps: int = 4000) -> tuple[float, float]:
    """95% percentile bootstrap CI resampled over matched family-pair units (mirrored pair mean)."""
    if not pair_scores:
        return (0.0, 1.0)
    arr = np.asarray(pair_scores, dtype=np.float64)
    if len(arr) == 1:
        return (round(float(arr[0]), 4), round(float(arr[0]), 4))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(reps, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return (round(float(lo), 4), round(float(hi), 4))


def _build_player(kind: str, *, fmt: str, team: Teambuilder | str, srv_cfg: ServerConfiguration,
                  tag_prefix: str, preview: SinglesPreviewOrchestrator, rl_model: Any, device: str):
    acct = AccountConfiguration.generate(tag_prefix, rand=True)
    if kind == "max_damage":
        return SinglesMaxDamagePlayer(
            battle_format=fmt,
            team=team,
            max_concurrent_battles=1,
            account_configuration=acct,
            server_configuration=srv_cfg,
        )
    if kind == "bc_transformer":
        return SinglesTransformerPlayer(
            model_path=SINGLES_BC_MODEL_PATH,
            battle_format=fmt,
            team=team,
            device=device,
            preview=preview,
            capture_battle_log=True,
            max_concurrent_battles=1,
            account_configuration=acct,
            server_configuration=srv_cfg,
        )
    if kind == "rl_ppo":
        return SinglesRLReplayPlayer(
            rl_model,
            deterministic=True,
            battle_format=fmt,
            team=team,
            device=device,
            preview=preview,
            capture_battle_log=True,
            max_concurrent_battles=1,
            account_configuration=acct,
            server_configuration=srv_cfg,
        )
    raise ValueError(f"Unknown baseline kind: {kind}")


async def _run_mirrored_matchup(
    kind_a: str,
    kind_b: str,
    pairings: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    fmt: str,
    srv_cfg: ServerConfiguration,
    preview: SinglesPreviewOrchestrator,
    rl_model: Any,
    device: str,
) -> dict[str, Any]:
    """Run mirrored side-swapped battles for (kind_a vs kind_b) on fixed dev family pairings."""
    t0 = time.perf_counter()
    # Two games per pairing: leg 0 -> A gets t0, B gets t1; leg 1 -> A gets t1, B gets t0
    teams_a: list[str] = []
    teams_b: list[str] = []
    game_meta: list[dict[str, Any]] = []
    for p_idx, (t0_ent, t1_ent) in enumerate(pairings):
        teams_a.append(t0_ent["packed_team"])
        teams_b.append(t1_ent["packed_team"])
        game_meta.append({
            "pair_idx": p_idx,
            "leg": 0,
            "a_team_id": t0_ent["team_id"],
            "b_team_id": t1_ent["team_id"],
            "a_cohort": t0_ent["cohort"],
            "b_cohort": t1_ent["cohort"],
            "pair_cohort": t0_ent["cohort"] if t0_ent["cohort"] == t1_ent["cohort"] else "mixed",
        })
        teams_a.append(t1_ent["packed_team"])
        teams_b.append(t0_ent["packed_team"])
        game_meta.append({
            "pair_idx": p_idx,
            "leg": 1,
            "a_team_id": t1_ent["team_id"],
            "b_team_id": t0_ent["team_id"],
            "a_cohort": t1_ent["cohort"],
            "b_cohort": t0_ent["cohort"],
            "pair_cohort": t0_ent["cohort"] if t0_ent["cohort"] == t1_ent["cohort"] else "mixed",
        })

    p_a = _build_player(
        kind_a, fmt=fmt, team=SequentialPackedTeambuilder(teams_a), srv_cfg=srv_cfg,
        tag_prefix=f"A{kind_a[:4]}", preview=preview, rl_model=rl_model, device=device,
    )
    p_b = _build_player(
        kind_b, fmt=fmt, team=SequentialPackedTeambuilder(teams_b), srv_cfg=srv_cfg,
        tag_prefix=f"B{kind_b[:4]}", preview=preview, rl_model=rl_model, device=device,
    )
    await p_a.battle_against(p_b, n_battles=len(game_meta))

    rows: list[dict[str, Any]] = []
    tech_failures = 0
    mega_events = 0
    ordered_battles = list(p_a.battles.items())
    require(len(ordered_battles) == len(game_meta), f"Expected {len(game_meta)} battles, got {len(ordered_battles)}")

    by_pair: dict[int, list[float]] = {}
    by_cohort: dict[str, list[float]] = {}

    for (tag, battle), meta in zip(ordered_battles, game_meta, strict=True):
        summary = battle_team_summary(battle)
        opp_summary = opponent_team_summary(battle)
        brought = summary.get("brought") or []
        opp_brought = opp_summary.get("brought") or []
        proto = getattr(p_a, "_protocol_logs", {}).get(tag, [])
        megas = sum(1 for ln in proto if ln.startswith("|-mega|"))
        mega_events += megas
        ok = bool(battle.finished) and len(brought) <= 3 and len(opp_brought) <= 3
        if not ok:
            tech_failures += 1
        score_a = 1.0 if battle.won else (0.5 if battle.won is None else 0.0)
        by_pair.setdefault(meta["pair_idx"], []).append(score_a)
        by_cohort.setdefault(meta["pair_cohort"], []).append(score_a)
        rows.append({
            **meta,
            "battle_tag": tag,
            "finished": bool(battle.finished),
            "a_won": battle.won,
            "score_a": score_a,
            "turn": int(battle.turn),
            "a_brought_count": len(brought),
            "b_brought_count": len(opp_brought),
            "mega_events": megas,
            "ok": ok,
        })

    wins_a = sum(1 for r in rows if r["score_a"] == 1.0)
    draws = sum(1 for r in rows if r["score_a"] == 0.5)
    losses_a = sum(1 for r in rows if r["score_a"] == 0.0)
    total = len(rows)
    wr_a = (wins_a + 0.5 * draws) / max(total, 1)
    pair_means = [float(np.mean(v)) for _, v in sorted(by_pair.items())]
    cohort_summary = {}
    for ch, vals in sorted(by_cohort.items()):
        cw = sum(vals)
        cohort_summary[ch] = {
            "games": len(vals),
            "score": round(cw, 2),
            "win_rate": round(cw / max(len(vals), 1), 4),
            "wilson_ci95": list(wilson_ci95(cw, len(vals))),
        }

    return {
        "matchup": f"{kind_a}_vs_{kind_b}",
        "player_a": kind_a,
        "player_b": kind_b,
        "games": total,
        "wins_a": wins_a,
        "draws": draws,
        "losses_a": losses_a,
        "win_rate_a": round(wr_a, 4),
        "wilson_ci95_a": list(wilson_ci95(wins_a + 0.5 * draws, total)),
        "clustered_bootstrap_ci95_a": list(clustered_bootstrap_ci95(pair_means)),
        "technical_failures": tech_failures,
        "mega_events": mega_events,
        "wall_seconds": round(time.perf_counter() - t0, 2),
        "by_cohort": cohort_summary,
        "rows": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dev-pool", type=Path, default=DEV_POOL_PATH)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--port", type=int, default=8127)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/evidence/singles-baseline-round-robin-v1.json")
    args = ap.parse_args()

    fmt = REGULATION.singles_format
    srv_dir = showdown_engine_root().resolve()
    dev = json.loads(args.dev_pool.read_text(encoding="utf-8"))
    teams = dev["teams"]
    require(len(teams) >= 4, f"Need >=4 dev teams in {args.dev_pool}")

    # Pair within cohort first so carryover and cbd_m9_synthetic cohorts are cleanly balanced
    carry = [t for t in teams if t["cohort"] == "carryover_legacy_bss"]
    cbd = [t for t in teams if t["cohort"] == "cbd_m9_synthetic"]
    pairings: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for grp in (carry, cbd):
        for i in range(0, len(grp) - 1, 2):
            pairings.append((grp[i], grp[i + 1]))
    # If odd leftovers exist, pair them
    leftovers = ([carry[-1]] if len(carry) % 2 == 1 else []) + ([cbd[-1]] if len(cbd) % 2 == 1 else [])
    if len(leftovers) == 2:
        pairings.append((leftovers[0], leftovers[1]))

    print(
        f"[singles-rr] format={fmt} dev_teams={len(teams)} pairings={len(pairings)} "
        f"(24 mirrored games/pair = {len(pairings)*2*3} total battles)",
        flush=True,
    )

    srv_cfg = ServerConfiguration(f"ws://127.0.0.1:{args.port}/showdown/websocket", "https://play.pokemonshowdown.com/action.php?")
    server = subprocess.Popen(
        ["node", "pokemon-showdown", "start", "--no-security", str(args.port)],
        cwd=str(srv_dir), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _wait_port("127.0.0.1", args.port, timeout=30.0)
        preview = SinglesPreviewOrchestrator(model_path=SINGLES_PREVIEW_MODEL_PATH, device=args.device)
        rl_model = load_singles_rl_checkpoint(RL_CKPT, device=args.device)

        agents = ("max_damage", "bc_transformer", "rl_ppo")
        matchups_out: dict[str, Any] = {}
        totals: dict[str, dict[str, float]] = {a: {"wins": 0.0, "games": 0} for a in agents}

        for i in range(len(agents)):
            for j in range(i + 1, len(agents)):
                a, b = agents[i], agents[j]
                res = asyncio.run(
                    _run_mirrored_matchup(
                        a, b, pairings,
                        fmt=fmt, srv_cfg=srv_cfg, preview=preview, rl_model=rl_model, device=args.device,
                    )
                )
                matchups_out[res["matchup"]] = res
                score_a = res["wins_a"] + 0.5 * res["draws"]
                score_b = res["losses_a"] + 0.5 * res["draws"]
                totals[a]["wins"] += score_a
                totals[a]["games"] += res["games"]
                totals[b]["wins"] += score_b
                totals[b]["games"] += res["games"]
                print(
                    f"  {a} vs {b}: {res['wins_a']}-{res['losses_a']}-{res['draws']} "
                    f"(WR={res['win_rate_a']*100:.1f}%, clusterCI={res['clustered_bootstrap_ci95_a']}, "
                    f"tech_fail={res['technical_failures']}, {res['wall_seconds']}s)",
                    flush=True,
                )

        # Also evaluate all 3 frozen agents piloting the owner's fixed Singles team vs MaxDamage on 12 dev teams
        fixed_team_text = SINGLES_TEAM_PATH.read_text(encoding="utf-8")
        fixed_results: dict[str, Any] = {}
        opp_12 = [t["packed_team"] for t in (carry[:6] + cbd[:6])]
        for a in agents:
            t0 = time.perf_counter()
            pa = _build_player(
                a, fmt=fmt, team=fixed_team_text, srv_cfg=srv_cfg,
                tag_prefix=f"Fx{a[:4]}", preview=preview, rl_model=rl_model, device=args.device,
            )
            pb = _build_player(
                "max_damage", fmt=fmt, team=SequentialPackedTeambuilder(opp_12), srv_cfg=srv_cfg,
                tag_prefix="FxOpp", preview=preview, rl_model=rl_model, device=args.device,
            )
            asyncio.run(pa.battle_against(pb, n_battles=len(opp_12)))
            wins = sum(1 for b in pa.battles.values() if b.won)
            total = len(pa.battles)
            fixed_results[a] = {
                "games": total,
                "wins": wins,
                "win_rate": round(wins / max(total, 1), 4),
                "wilson_ci95": list(wilson_ci95(wins, total)),
                "wall_seconds": round(time.perf_counter() - t0, 2),
            }
            print(f"  [fixed owner team] {a} vs MaxDamage: {wins}/{total} ({fixed_results[a]['win_rate']*100:.1f}%)", flush=True)

        standings = []
        for a in agents:
            g = int(totals[a]["games"])
            w = float(totals[a]["wins"])
            standings.append({
                "agent": a,
                "games": g,
                "score": round(w, 2),
                "overall_win_rate": round(w / max(g, 1), 4),
                "wilson_ci95": list(wilson_ci95(w, g)),
                "fixed_owner_team_vs_max_damage": fixed_results[a],
            })
        standings.sort(key=lambda r: (r["overall_win_rate"], r["fixed_owner_team_vs_max_damage"]["win_rate"]), reverse=True)
        incumbent = standings[0]["agent"]

        report = {
            "schema": "singles-baseline-round-robin-v1",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "regulation": REGULATION.code,
            "singles_format": fmt,
            "showdown_engine_dir": str(srv_dir),
            "dev_pool": {
                "path": args.dev_pool.relative_to(ROOT).as_posix(),
                "sha256": file_hash(args.dev_pool),
                "teams": len(teams),
                "pairings": len(pairings),
            },
            "checkpoints": {
                "bc_model": {"path": SINGLES_BC_MODEL_PATH.relative_to(ROOT).as_posix(), "sha256": file_hash(SINGLES_BC_MODEL_PATH)},
                "preview_model": {"path": SINGLES_PREVIEW_MODEL_PATH.relative_to(ROOT).as_posix(), "sha256": file_hash(SINGLES_PREVIEW_MODEL_PATH)},
                "rl_best_model": {"path": RL_CKPT.relative_to(ROOT).as_posix(), "sha256": file_hash(RL_CKPT)},
                "fixed_owner_team": {"path": SINGLES_TEAM_PATH.relative_to(ROOT).as_posix(), "sha256": file_hash(SINGLES_TEAM_PATH)},
            },
            "selected_strongest_incumbent": incumbent,
            "standings": standings,
            "matchups": matchups_out,
            "fixed_owner_team_arm": fixed_results,
            "all_technical_failures": sum(m["technical_failures"] for m in matchups_out.values()),
        }
        write_json(args.out, report)
        print(f"\n[singles-rr] Selected strongest incumbent: {incumbent} | Saved {args.out}", flush=True)
        return 0
    finally:
        server.terminate()
        try:
            server.wait(timeout=5)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
