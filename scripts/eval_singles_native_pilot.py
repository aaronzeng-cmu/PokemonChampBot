"""Evaluate the 65,536-game M-D Singles pilot arms on pinned Showdown under the frozen protocol.

Runs ``config/selfplay/md_singles_pilot_eval_protocol_v1.json``: every native candidate against
the frozen ``max_damage`` incumbent and pikapro's independent ``simple_heuristics`` on all 276
dev-family pairings (two legs each, matched team-order shuffles), learned vs fixed preview
head-to-head, and the owner's fixed Singles team arm. Each matchup is saved as it finishes
(``<out>/matchups/<id>.json``) so an interrupted run resumes; the report applies gates G1-G4.

    python scripts/eval_singles_native_pilot.py --out build/singles_pilot_eval_v1
    python scripts/eval_singles_native_pilot.py --out build/x --matchups fixed_preview_vs_max_damage --limit 8
    python scripts/eval_singles_native_pilot.py --out build/singles_pilot_eval_v1 --analyze-only

Later protocols reuse the runner: a matchup may name a ``pool`` from the protocol's ``pools``
(default ``dev``, played ``blocks`` times with base seeds ``BASE_SEED + block``), the fixed-team arm
is optional, and ``decision_kind: "tranche"`` applies the tranche rules (G1/G2/G4 plus G5 scaling
against the pilot) to ``primary_candidate``. ``decision_kind: "roster"`` compares a candidate trained on a new
roster against same-recipe ``roster_baselines`` trained on the old one: G1/G2/G4 plus H1 (pooled head-to-head
on the human M-D panel) and H2 (pooled head-to-head on dev, non-inferiority), thresholds in ``roster_thresholds``.
``decision_kind: "pooled"`` is the general form: ``pooled_gates`` name lists of matchups whose games are pooled
and a family-bootstrap lower-bound threshold each, and ``verdict_order`` gives the first verdict whose required
gates (the primary candidate's G gates or pooled gates) all pass.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import socket
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import require, showdown_engine_root  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.singles.selfplay.pilot_eval import (  # noqa: E402
    dev_pair_schedule,
    fixed_team_schedule,
    paired_difference,
    summarize_scores,
)

PROTOCOL = ROOT / "config/selfplay/md_singles_pilot_eval_protocol_v1.json"
BASE_SEED = 20261207


def _wait_port(port: int, timeout: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f"Local Showdown server did not open 127.0.0.1:{port} within {timeout}s")


def _brought(choice: str | None, species: list[str]) -> list[str] | None:
    """Species brought by a ``team 312``-style choice (1-based slots in the order the team was sent)."""
    if not choice:
        return None
    digits = [c for c in choice.replace("/team", "").replace("team", "") if c.isdigit()]
    return [species[int(d) - 1] for d in digits[:3] if 0 < int(d) <= len(species)]


class PikaproAgent:
    """A pikapro ShowdownClient playing a native checkpoint or a built-in policy."""

    def __init__(self, kind: str, username: str, server: str, fmt: str, *, native: dict | None = None):
        self.kind, self.username, self.server, self.fmt = kind, username, server, fmt
        self.native = native
        self.client = None
        self.handler = None
        if native is not None:
            from src.singles.selfplay.native_singles_showdown import NativeSinglesShowdownHandler

            self.handler = NativeSinglesShowdownHandler(
                native["model"], native["layout"], native["slot_size"], fmt, username,
                preview_mode=native["info"]["preview_mode"], sampling="sample",
            )

    async def start(self) -> None:
        from pikapro.showdown import ShowdownClient

        self.client = ShowdownClient(self.username, server=self.server, handler=self.handler, max_concurrent=1)
        await self.client.__aenter__()

    async def stop(self) -> None:
        if self.client is not None:
            await self.client.__aexit__(None, None, None)

    async def play(self, *, opponent: str, team: str, challenger: bool, game_seed: int, seat: int) -> dict[str, Any]:
        from pikapro.showdown import SessionHandler

        if self.native is not None:
            self.handler.seed = BASE_SEED * 1000 + 2 * game_seed + seat
            handler = self.handler
        else:
            handler = SessionHandler(self.kind, seed=BASE_SEED + game_seed)
        if challenger:
            res = (await self.client.challenge(opponent, self.fmt, team, n=1, handler=handler))[0]
        else:
            res = (await self.client.accept_challenges(opponent, n=1, team=team, format=self.fmt, handler=handler))[0]
        extras = dict(getattr(res, "extras", {}) or {})
        failure = (not res.finished) or bool(res.invalid) or bool(res.unavailable) or bool(res.fallbacks) \
            or bool(extras.get("mask_fallbacks")) or bool(extras.get("unknown_lines"))
        return {
            "won": res.won, "tie": bool(res.tie), "finished": bool(res.finished), "turns": int(res.turns or 0),
            "side": res.side, "invalid": int(res.invalid or 0), "unavailable": int(res.unavailable or 0),
            "fallbacks": int(res.fallbacks or 0), "reason": res.reason,
            "preview_choice": extras.get("preview_choice"), "preview_prob": extras.get("preview_prob"),
            "decisions": extras.get("decisions"), "decision_ms_p95": extras.get("decision_ms_p95"),
            "technical_failure": bool(failure),
        }


class MaxDamageAgent:
    """The frozen poke_env ``SinglesMaxDamagePlayer`` incumbent, one game at a time."""

    def __init__(self, username: str, port: int, fmt: str):
        from poke_env.ps_client.account_configuration import AccountConfiguration
        from poke_env.ps_client.server_configuration import ServerConfiguration
        from poke_env.teambuilder import Teambuilder

        from src.singles.max_damage_player import SinglesMaxDamagePlayer
        from src.singles.teampreview import random_teampreview_command

        class _Team(Teambuilder):
            current = ""

            def yield_team(self) -> str:
                return self.current

        class _Seeded(SinglesMaxDamagePlayer):
            preview_rng = random.Random(0)
            previews: dict[str, str] = {}

            def teampreview(self, battle):
                cmd = random_teampreview_command(battle, rng=self.preview_rng)
                self.previews[battle.battle_tag] = cmd
                return cmd

        self.username, self.fmt = username, fmt
        self.team = _Team()
        srv = ServerConfiguration(f"ws://127.0.0.1:{port}/showdown/websocket", "https://play.pokemonshowdown.com/action.php?")
        self.player = _Seeded(
            battle_format=fmt, team=self.team, max_concurrent_battles=1,
            account_configuration=AccountConfiguration(username, None), server_configuration=srv,
        )

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        from poke_env.concurrency import handle_threaded_coroutines

        await handle_threaded_coroutines(self.player.ps_client.stop_listening(), self.player.ps_client.loop)

    async def play(self, *, opponent: str, team: str, challenger: bool, game_seed: int, seat: int) -> dict[str, Any]:
        before = set(self.player.battles)
        self.player.preview_rng = random.Random(BASE_SEED + game_seed)
        self.team.current = team
        if challenger:
            await self.player.send_challenges(opponent, 1)
        else:
            await self.player.accept_challenges(opponent, 1, packed_team=team)
        new = [b for tag, b in self.player.battles.items() if tag not in before]
        require(len(new) == 1, f"MaxDamage expected one new battle, got {len(new)}")
        battle = new[0]
        tie = bool(battle.finished) and battle.won is None
        return {
            "won": battle.won, "tie": tie, "finished": bool(battle.finished), "turns": int(battle.turn),
            "side": getattr(battle, "player_role", None), "invalid": 0, "unavailable": 0, "fallbacks": 0,
            "reason": None, "preview_choice": self.player.previews.get(battle.battle_tag),
            "preview_prob": None, "decisions": None, "decision_ms_p95": None,
            "technical_failure": not bool(battle.finished),
        }


def _outcome(res_a: dict, res_b: dict) -> tuple[str, float]:
    """A's outcome; a technical failure loses for the side that had it."""
    if res_a["technical_failure"] and not res_b["technical_failure"]:
        return "loss", 0.0
    if res_b["technical_failure"] and not res_a["technical_failure"]:
        return "win", 1.0
    if res_a["technical_failure"]:
        return "loss", 0.0
    if res_a["won"] is True:
        return "win", 1.0
    if res_a["won"] is False:
        return "loss", 0.0
    return "draw", 0.5


async def run_matchup(spec: dict, games: list[dict], agents: dict[str, Any], *, log_every: int = 50) -> list[dict]:
    a, b = agents["a"], agents["b"]  # keyed by seat: a policy may play itself (fixed_team_max_damage)
    rows = []
    t0 = time.perf_counter()
    for g in games:
        a_chall = bool(g["a_challenges"])
        play_a = lambda chall: a.play(opponent=b.username, team=g["a_packed"], challenger=chall,  # noqa: E731
                                      seat=0, game_seed=g["game_index"])
        play_b = lambda chall: b.play(opponent=a.username, team=g["b_packed"], challenger=chall,  # noqa: E731
                                      seat=1, game_seed=g["game_index"])
        # The acceptor starts listening first, then the challenger sends the challenge.
        acceptor = asyncio.create_task(play_b(False) if a_chall else play_a(False))
        await asyncio.sleep(0.05)
        first = await (play_a(True) if a_chall else play_b(True))
        second = await acceptor
        res_a, res_b = (first, second) if a_chall else (second, first)
        outcome, score = _outcome(res_a, res_b)
        rows.append({
            **{k: v for k, v in g.items() if k not in ("a_packed", "b_packed")},
            "outcome_a": outcome,
            "score_a": score,
            "technical_failure": res_a["technical_failure"] or res_b["technical_failure"],
            "turns": max(res_a["turns"], res_b["turns"]),
            "a_brought": _brought(res_a["preview_choice"], g["a_species"]),
            "b_brought": _brought(res_b["preview_choice"], g["b_species"]),
            "a_preview_prob": res_a["preview_prob"],
            "b_preview_prob": res_b["preview_prob"],
            "a_result": {k: res_a[k] for k in ("won", "finished", "invalid", "unavailable", "fallbacks", "reason", "decision_ms_p95")},
            "b_result": {k: res_b[k] for k in ("won", "finished", "invalid", "unavailable", "fallbacks", "reason", "decision_ms_p95")},
        })
        if len(rows) % log_every == 0 or len(rows) == len(games):
            s = sum(r["score_a"] for r in rows) / len(rows)
            tf = sum(1 for r in rows if r["technical_failure"])
            print(f"  [{spec['id']}] {len(rows)}/{len(games)} score_a={s:.3f} tech_fail={tf} "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)
    return rows


def _preview_stats(rows: list[dict], side: str) -> dict[str, Any]:
    leads: dict[str, int] = {}
    brought: dict[str, int] = {}
    for r in rows:
        picks = r.get(f"{side}_brought") or []
        if picks:
            leads[picks[0]] = leads.get(picks[0], 0) + 1
        for sp in picks:
            brought[sp] = brought.get(sp, 0) + 1
    top = lambda d: dict(sorted(d.items(), key=lambda kv: -kv[1])[:12])  # noqa: E731
    probs = [r[f"{side}_preview_prob"] for r in rows if r.get(f"{side}_preview_prob") is not None]
    return {"top_leads": top(leads), "top_brought": top(brought),
            "mean_preview_prob": round(float(np.mean(probs)), 4) if probs else None}


def _expected_ids(protocol: dict) -> list[str]:
    ids = [m["id"] for m in protocol["matchups"]]
    if protocol.get("fixed_team_arm"):
        ids += [f"fixed_team_{p}" for p in protocol["fixed_team_arm"]["pilots"]]
    return ids


def _check_candidate(key: str, cand: dict, ckpt: Path, info: dict) -> None:
    """Enforce what the frozen protocol pins for a native candidate: preview mode, and when given the
    checkpoint file hash and a named preview head (free-text head notes are not checked)."""
    from src.singles.selfplay.native_singles_policy import PREVIEW_HEADS

    require(info["preview_mode"] == cand["preview_mode"], f"{key}: preview mode {info['preview_mode']}")
    if cand.get("checkpoint_sha256"):
        require(file_hash(ckpt) == cand["checkpoint_sha256"], f"{key}: {ckpt} differs from the pinned checkpoint_sha256")
    if cand.get("preview_head") in PREVIEW_HEADS:
        require(info["preview_head"] == cand["preview_head"], f"{key}: checkpoint has preview head {info['preview_head']}")


def _pools(protocol: dict) -> dict[str, dict]:
    pools = {"dev": {**protocol["dev_pool"], "blocks": 1}}
    for name, spec in (protocol.get("pools") or {}).items():
        pools[name] = {"blocks": 1, **spec}
    return pools


def pool_schedule(teams: list[dict], blocks: int) -> list[dict]:
    """``dev_pair_schedule`` repeated ``blocks`` times (base seed + block), game indices kept unique."""
    games: list[dict] = []
    for block in range(blocks):
        for g in dev_pair_schedule(teams, BASE_SEED + block):
            games.append({**g, "game_index": len(games), "block": block})
    return games


def _tranche_decision(protocol: dict, summaries: dict, gates: dict) -> dict[str, Any]:
    primary = protocol["primary_candidate"]
    baseline = protocol["scaling_baseline"]
    g = gates.get(primary, {})
    h2h = summaries.get(f"{primary}_vs_{baseline}")
    g5 = None
    if h2h:
        lb = h2h["family_bootstrap_ci95_a"][0]
        g5 = {"score": h2h["score_a"], "family_ci95": h2h["family_bootstrap_ci95_a"], "pass": lb > 0.50,
              "point_above_half": h2h["score_a"] > 0.50}
        g["G5_scaling_vs_pilot"] = g5
    base_ok = all((g.get(k) or {}).get("pass") for k in ("G1_head_to_head", "G2_independent_non_inferiority", "G4_technical"))
    if base_ok and g5 and g5["pass"]:
        verdict = "ADVANCE"
    elif base_ok:
        verdict = "HOLD"
    else:
        verdict = "DIAGNOSE"
    human = {mid: {k: s[k] for k in ("score_a", "games", "wilson_ci95_a", "family_bootstrap_ci95_a", "technical_failures")}
             for mid, s in summaries.items() if mid.endswith("__human_md")}
    return {"verdict": verdict, "primary_candidate": primary, "scaling_baseline": baseline,
            "G5_scaling_vs_pilot": g5, "human_md_panel": human}


def _roster_decision(protocol: dict, results: dict, summaries: dict, gates: dict) -> dict[str, Any]:
    """New-roster candidate vs same-recipe baselines on the old roster, pooled over the baselines' seeds."""
    cand = protocol["primary_candidate"]
    baselines = protocol["roster_baselines"]
    thr = protocol["roster_thresholds"]

    def pooled(suffix: str, threshold: float) -> dict[str, Any] | None:
        ids = [f"{cand}_vs_{b}{suffix}" for b in baselines]
        if any(mid not in results for mid in ids):
            return None
        s = summarize_scores([r for mid in ids for r in results[mid]["rows"]], seed=BASE_SEED)
        return {"matchups": ids, "games": s["games"], "score": s["score_a"], "wilson_ci95": s["wilson_ci95_a"],
                "family_ci95": s["family_bootstrap_ci95_a"], "threshold_lb": threshold,
                "pass": s["family_bootstrap_ci95_a"][0] > threshold}

    h1 = pooled("__human_md", float(thr["H1_human_md_lb"]))
    h2 = pooled("", float(thr["H2_dev_lb"]))
    g = gates.get(cand, {})
    base_ok = all((g.get(k) or {}).get("pass") for k in ("G1_head_to_head", "G2_independent_non_inferiority", "G4_technical"))
    if base_ok and h2 and h2["pass"] and h1 and h1["pass"]:
        verdict = "ADOPT"
    elif base_ok and h2 and h2["pass"]:
        verdict = "NON_INFERIOR"
    else:
        verdict = "REJECT"
    human = {mid: {k: s[k] for k in ("score_a", "games", "wilson_ci95_a", "family_bootstrap_ci95_a", "technical_failures")}
             for mid, s in summaries.items() if mid.endswith("__human_md")}
    return {"verdict": verdict, "primary_candidate": cand, "roster_baselines": baselines,
            "H1_human_md_vs_old_roster": h1, "H2_dev_vs_old_roster": h2, "human_md_panel": human}


def _pooled_decision(protocol: dict, results: dict, summaries: dict, gates: dict) -> dict[str, Any]:
    """Pooled head-to-head gates and an ordered verdict list (see the module docstring)."""
    cand = protocol["primary_candidate"]
    status = {k: bool((v or {}).get("pass")) for k, v in gates.get(cand, {}).items() if isinstance(v, dict)}
    pooled = {}
    for name, spec in protocol["pooled_gates"].items():
        ids = list(spec["matchups"])
        if any(mid not in results for mid in ids):
            pooled[name] = None
            status[name] = False
            continue
        s = summarize_scores([r for mid in ids for r in results[mid]["rows"]], seed=BASE_SEED)
        pooled[name] = {"matchups": ids, "games": s["games"], "score": s["score_a"], "wilson_ci95": s["wilson_ci95_a"],
                        "family_ci95": s["family_bootstrap_ci95_a"], "threshold_lb": float(spec["lb"]),
                        "pass": s["family_bootstrap_ci95_a"][0] > float(spec["lb"])}
        status[name] = pooled[name]["pass"]
    verdict = next(v["verdict"] for v in protocol["verdict_order"] if all(status.get(g) for g in v["requires"]))
    human = {mid: {k: s[k] for k in ("score_a", "games", "wilson_ci95_a", "family_bootstrap_ci95_a", "technical_failures")}
             for mid, s in summaries.items() if mid.endswith("__human_md")}
    return {"verdict": verdict, "primary_candidate": cand, "pooled_gates": pooled, "human_md_panel": human}


def analyze(out: Path, protocol: dict, protocol_path: Path = PROTOCOL) -> dict[str, Any]:
    mdir = out / "matchups"
    results = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(mdir.glob("*.json"))}
    summaries = {}
    for mid, res in results.items():
        rows = res["rows"]
        summaries[mid] = {
            **summarize_scores(rows, seed=BASE_SEED),
            "mean_turns": round(float(np.mean([r["turns"] for r in rows])), 2) if rows else None,
            "preview_a": _preview_stats(rows, "a"),
            "preview_b": _preview_stats(rows, "b"),
            "wall_seconds": res.get("wall_seconds"),
        }
    gates: dict[str, Any] = {}
    for cand in protocol["candidates"]:
        g: dict[str, Any] = {}
        h2h = summaries.get(f"{cand}_vs_max_damage")  # gates use the dev pool; other pools carry a __<pool> suffix
        if h2h:
            lb = h2h["family_bootstrap_ci95_a"][0]
            g["G1_head_to_head"] = {"score": h2h["score_a"], "family_ci95": h2h["family_bootstrap_ci95_a"],
                                    "pass": lb > 0.50, "point_above_half": h2h["score_a"] > 0.50}
        cs, ms = results.get(f"{cand}_vs_simple_heuristics"), results.get("max_damage_vs_simple_heuristics")
        if cs and ms:
            diff = paired_difference(cs["rows"], ms["rows"], seed=BASE_SEED)
            g["G2_independent_non_inferiority"] = {**diff, "pass": diff["family_bootstrap_ci95"][0] > -0.05}
        cand_ids = [k for k in results if k.startswith(f"{cand}_vs_") or f"_vs_{cand}" in k or k == f"fixed_team_{cand}"]
        tf = sum(summaries[k]["technical_failures"] for k in cand_ids)
        g["G4_technical"] = {"technical_failures": tf, "matchups": cand_ids, "pass": tf == 0}
        ft = summaries.get(f"fixed_team_{cand}")
        if ft:
            g["G3_fixed_team"] = {"score": ft["score_a"], "wilson_ci95": ft["wilson_ci95_a"],
                                  "games": ft["games"],
                                  "max_damage_same_games": (summaries.get("fixed_team_max_damage") or {}).get("score_a")}
        g["all_pass"] = all(g.get(k, {}).get("pass") for k in ("G1_head_to_head", "G2_independent_non_inferiority", "G4_technical"))
        gates[cand] = g

    def _decision() -> dict[str, Any]:
        passing = [c for c, g in gates.items() if g.get("all_pass")]
        if passing:
            verdict = "SCALE"
        elif any((g.get("G1_head_to_head") or {}).get("point_above_half") for g in gates.values()):
            verdict = "INCONCLUSIVE"
        else:
            verdict = "DIAGNOSE"
        lf = summaries.get("learned_preview_vs_fixed_preview")
        learned_h2h_lb = lf["family_bootstrap_ci95_a"][0] if lf else None
        both_g1 = (set(gates) == {"fixed_preview", "learned_preview"}
                   and all((g.get("G1_head_to_head") or {}).get("pass") for g in gates.values()))
        lp = (gates.get("learned_preview", {}).get("G1_head_to_head") or {}).get("score", -1)
        fp = (gates.get("fixed_preview", {}).get("G1_head_to_head") or {}).get("score", -1)
        prefer_learned = (learned_h2h_lb is not None and learned_h2h_lb > 0.50) or (both_g1 and lp > fp)
        arm = ("learned_preview" if prefer_learned else "fixed_preview") if len(gates) > 1 else next(iter(gates), None)
        return {"verdict": verdict, "passing_arms": passing,
                "preview_arm": arm,
                "learned_vs_fixed_family_ci95": lf["family_bootstrap_ci95_a"] if lf else None}

    report = {
        "schema": "singles-pilot-eval-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {"path": protocol_path.resolve().relative_to(ROOT).as_posix(), "sha256": file_hash(protocol_path)},
        "candidates": {mid: res.get("candidates") for mid, res in results.items() if res.get("candidates")},
        "complete": sorted(results) == sorted(_expected_ids(protocol)),
        "summaries": summaries,
        "gates": gates,
        "decision": (_tranche_decision(protocol, summaries, gates) if protocol.get("decision_kind") == "tranche"
                     else _roster_decision(protocol, results, summaries, gates) if protocol.get("decision_kind") == "roster"
                     else _pooled_decision(protocol, results, summaries, gates) if protocol.get("decision_kind") == "pooled"
                     else _decision()),
    }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--protocol", type=Path, default=PROTOCOL)
    ap.add_argument("--matchups", nargs="*", default=None, help="matchup ids (default: all, plus the fixed-team arm)")
    ap.add_argument("--limit", type=int, default=None, help="games per matchup (smoke runs only)")
    ap.add_argument("--port", type=int, default=8131)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    fmt = REGULATION.singles_format
    require(protocol["singles_format"] == fmt, "Protocol format differs from REGULATION.singles_format")
    pools = _pools(protocol)
    for name, pool in pools.items():
        require(file_hash(ROOT / pool["path"]) == pool["sha256"], f"Pool {name} changed since freeze")
    if protocol.get("fixed_owner_team"):
        require(file_hash(ROOT / protocol["fixed_owner_team"]["path"]) == protocol["fixed_owner_team"]["sha256"], "Owner team changed")
    (args.out / "matchups").mkdir(parents=True, exist_ok=True)

    if not args.analyze_only:
        from pikapro.showdown import pack_team

        from src.doubles.selfplay.pikapro_env import load_pikapro
        from src.singles.selfplay.native_singles_showdown import load_native_singles_checkpoint

        load_pikapro()
        dev = json.loads((ROOT / protocol["dev_pool"]["path"]).read_text(encoding="utf-8"))["teams"]
        schedules = {}
        for name, pool in pools.items():
            teams = json.loads((ROOT / pool["path"]).read_text(encoding="utf-8"))["teams"]
            schedules[name] = pool_schedule(teams, int(pool["blocks"]))
        specs = [dict(m) for m in protocol["matchups"]]
        for m in specs:
            require(len(schedules[m.get("pool", "dev")]) == int(m["games"]), f"{m['id']}: schedule size differs from the protocol")
        if protocol.get("fixed_team_arm"):
            owner_text = (ROOT / protocol["fixed_owner_team"]["path"]).read_text(encoding="utf-8")
            owner_packed = pack_team(owner_text, fmt)
            owner_species = [m.split("|")[1] or m.split("|")[0] for m in owner_packed.split("]")]
            schedules["fixed_team"] = fixed_team_schedule(owner_packed, owner_species, dev, BASE_SEED,
                                                          int(protocol["fixed_team_arm"]["repeats_per_dev_team"]))
            require(len(schedules["fixed_team"]) == 96, "Fixed-team schedule size differs from the protocol")
            specs += [{"id": f"fixed_team_{p}", "a": p, "b": "max_damage", "pool": "fixed_team"}
                      for p in protocol["fixed_team_arm"]["pilots"]]
        if args.matchups:
            specs = [s for s in specs if s["id"] in set(args.matchups)]
        todo = [s for s in specs if not (args.out / "matchups" / f"{s['id']}.json").exists()]
        print(f"[singles-pilot-eval] {len(todo)} matchup(s) to run: {[s['id'] for s in todo]}", flush=True)

        natives: dict[str, dict] = {}
        for key, cand in protocol["candidates"].items():
            if any(key in (s["a"], s["b"]) for s in todo):
                ckpt = ROOT / cand["checkpoint"]
                require(ckpt.is_file(), f"Missing candidate checkpoint {ckpt}")
                model, layout, slot_size, info = load_native_singles_checkpoint(ckpt, fmt, device="cpu")
                _check_candidate(key, cand, ckpt, info)
                natives[key] = {"model": model, "layout": layout, "slot_size": slot_size, "info": info}

        server = subprocess.Popen(["node", "pokemon-showdown", "start", "--no-security", str(args.port)],
                                  cwd=str(showdown_engine_root().resolve()),
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            _wait_port(args.port)
            srv = f"localhost:{args.port}"
            tag = f"{int(time.time()) % 100000:05d}"
            for spec in todo:
                agents: dict[str, Any] = {}
                for seat, key in (("a", spec["a"]), ("b", spec["b"])):
                    user = f"{seat}{key.replace('_', '')[:9]}{tag}"
                    if key == "max_damage":
                        agents[seat] = MaxDamageAgent(user, args.port, fmt)
                    elif key == "simple_heuristics":
                        agents[seat] = PikaproAgent(key, user, srv, fmt)
                    else:
                        agents[seat] = PikaproAgent(key, user, srv, fmt, native=natives[key])
                games = schedules[spec.get("pool", "dev")]
                if args.limit:
                    games = games[: args.limit]

                async def _run(spec=spec, agents=agents, games=games):
                    for ag in agents.values():
                        await ag.start()
                    try:
                        return await run_matchup(spec, games, agents)
                    finally:
                        for ag in agents.values():
                            await ag.stop()

                t0 = time.perf_counter()
                rows = asyncio.run(_run())
                payload = {
                    "matchup": spec["id"], "a": spec["a"], "b": spec["b"], "games": len(rows),
                    "limited": bool(args.limit), "wall_seconds": round(time.perf_counter() - t0, 1),
                    "candidates": {k: natives[k]["info"] for k in (spec["a"], spec["b"]) if k in natives},
                    "rows": rows,
                }
                write_json(args.out / "matchups" / f"{spec['id']}.json", payload)
        finally:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()

    report = analyze(args.out, protocol, args.protocol)
    write_json(args.out / "report.json", report)
    for mid, s in report["summaries"].items():
        print(f"{mid:40s} n={s['games']:3d} score_a={s['score_a']:.3f} family95={s['family_bootstrap_ci95_a']} "
              f"W-D-L={s['wins_a']}-{s['draws']}-{s['losses_a']} tech_fail={s['technical_failures']}", flush=True)
    print(json.dumps(report["decision"], indent=2), flush=True)
    print(f"[singles-pilot-eval] report -> {args.out / 'report.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
