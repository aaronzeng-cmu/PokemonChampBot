#!/usr/bin/env python
"""Play the promoted NativeSlotPolicyV2 on a Pokémon Showdown server.

Default: start the pinned engine (vendor/showdown-engine) as a local server, play
``--games`` battles of the current-regulation doubles format against a pikapro
built-in opponent, write a JSON report and stop the server.

Examples::

    conda activate PokemonChampBot
    # local smoke: 4 games vs pikapro's simple_heuristics
    python scripts/play_showdown_v2.py --games 4
    # local server you already run; wait for a human to challenge "slotv2"
    python scripts/play_showdown_v2.py --server localhost:8000 --accept --games 3
    # challenge a named user on a server
    python scripts/play_showdown_v2.py --server localhost:8000 --challenge alice --games 1

``--server`` takes anything ``pikapro.showdown.server_config`` accepts (``local``,
``arena``, a URL, ``host:port``). Servers that need a login read credentials from
their environment (VGC Arena: ``ARENA_BOT_NAME``/``ARENA_BOT_TOKEN``); this script
never asks for or stores a password. The policy samples from its own distribution
(no search); it never plays on the public ladder unless ``--ladder`` is given.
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
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

import _path_setup  # noqa: F401
from config.regulation import REGULATION
from config.settings import SHOWDOWN_DIR, TEAM_PATH
from src.doubles.selfplay.common import ROOT, require
from src.doubles.selfplay.md_channel_session import SLOT_SIZE, champions_vgc_action_table, champions_vgc_columns
from src.doubles.selfplay.native_slot_policy import SlotObservation
from src.doubles.selfplay.native_slot_policy_v2 import NativeSlotPolicyV2
from src.doubles.selfplay.pikapro_env import load_pikapro
from src.doubles.selfplay.slot_v2_showdown_handler import SlotV2ShowdownHandler

DEFAULT_CHECKPOINT = ROOT / "cluster_artifacts/md_tranche_v3_5m_spread_prio_seed0/final.pt"
DEFAULT_OPPONENT_POOL = ROOT / f"data/{REGULATION.slug}/md_competitive_teams.json"
LOCAL_PORT = 8123


def load_policy(checkpoint: Path, device: str):
    layout = SlotObservation.from_columns(champions_vgc_columns())
    loaded = torch.load(checkpoint, weights_only=True, map_location="cpu")
    cfg = loaded["config"]
    layout = layout.configured(cfg)
    model = NativeSlotPolicyV2(layout, champions_vgc_action_table(), SLOT_SIZE,
                               width=int(cfg["width"]), cond_dim=int(cfg["cond_dim"])).to(device).eval()
    model.load_state_dict(loaded["model"], strict=True)
    return model, layout


def opponent_teams(path: Path) -> list[str]:
    if not path.is_file():
        return []
    teams = json.loads(path.read_text(encoding="utf-8")).get("teams") or []
    return [t["packed_team"] for t in teams if t.get("packed_team")]


def wait_port(port: int, timeout: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.25)
    raise RuntimeError(f"Local Showdown server did not open 127.0.0.1:{port} within {timeout}s")


def result_row(result) -> dict:
    return {key: getattr(result, key, None) for key in
            ("room", "opponent", "won", "tie", "finished", "turns", "invalid", "unavailable", "fallbacks", "reason")}


async def play(args, model, layout, team: str) -> dict:
    from pikapro.showdown import SessionHandler, ShowdownClient

    fmt = REGULATION.doubles_format
    log: list = []
    me = SlotV2ShowdownHandler(model, layout, team, fmt, args.username, seed=args.seed, log=log)
    client_kwargs = {"server": args.server, "timer": args.timer, "log_dir": str(args.out.with_suffix("")) if args.room_logs else None}
    rows = []
    if args.accept or args.challenge or args.ladder:
        async with ShowdownClient(args.username, handler=me, **client_kwargs) as client:
            if args.accept:
                print(f"{args.username} is waiting for {args.games} challenge(s) in {fmt} on {args.server}", flush=True)
                results = await client.accept_challenges(None, n=args.games, team=team, format=fmt)
            elif args.challenge:
                results = await client.challenge(args.challenge, fmt, team, n=args.games)
            else:
                results = await client.ladder(args.games, fmt, team=team)
            rows = [result_row(r) for r in results]
    else:
        pool = opponent_teams(args.opponent_pool)
        require(pool, f"No packed opponent teams in {args.opponent_pool}")
        rng = random.Random(args.seed)
        opponent = f"opp-{args.opponent}"[:18]  # Showdown names are at most 18 characters
        for game in range(args.games):
            opp_team = rng.choice(pool)
            opp = SessionHandler(args.opponent, seed=args.seed + game)
            async with ShowdownClient(args.username, handler=me, **client_kwargs) as a, \
                       ShowdownClient(opponent, handler=opp, server=args.server) as b:
                accept = asyncio.create_task(b.accept_challenges(args.username, n=1, team=opp_team, format=fmt))
                result = (await a.challenge(opponent, fmt, team, n=1))[0]
                await accept
            rows.append(result_row(result))
            print(f"game {game + 1}/{args.games}: won={result.won} turns={result.turns} "
                  f"invalid={result.invalid} fallbacks={result.fallbacks}", flush=True)
    decision_ms = [entry["ms"] for entry in log if "ms" in entry]
    wins = sum(1 for row in rows if row["won"])
    return {
        "format": fmt,
        "server": args.server,
        "mode": "accept" if args.accept else "challenge" if args.challenge else "ladder" if args.ladder else f"local_vs_{args.opponent}",
        "checkpoint": str(args.checkpoint),
        "team": str(args.team),
        "games": len(rows),
        "wins": wins,
        "invalid_choices": sum(int(row["invalid"] or 0) for row in rows),
        "fallbacks": sum(int(row["fallbacks"] or 0) for row in rows),
        "decisions": len(decision_ms),
        "decision_ms_p50": float(np.percentile(decision_ms, 50)) if decision_ms else None,
        "decision_ms_p95": float(np.percentile(decision_ms, 95)) if decision_ms else None,
        "results": rows,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--team", type=Path, default=TEAM_PATH, help="Showdown export of the bot's team")
    p.add_argument("--server", default=None, help=f"default: start a local server on port {LOCAL_PORT}")
    p.add_argument("--username", default="slotv2")
    p.add_argument("--games", type=int, default=4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--accept", action="store_true", help="wait for challenges instead of playing a built-in bot")
    mode.add_argument("--challenge", metavar="USER", help="challenge USER")
    mode.add_argument("--ladder", action="store_true", help="search the server's ladder")
    p.add_argument("--opponent", default="simple_heuristics", choices=("random", "max_base_power", "simple_heuristics"))
    p.add_argument("--opponent-pool", type=Path, default=DEFAULT_OPPONENT_POOL,
                   help="JSON with packed_team entries (local built-in games)")
    p.add_argument("--timer", action="store_true")
    p.add_argument("--room-logs", action="store_true", help="save each room's protocol next to the report")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, default=None, help="report path (default: logs/showdown_v2/<time>.json)")
    args = p.parse_args(argv)

    load_pikapro()
    require(args.checkpoint.is_file(), f"Checkpoint not found: {args.checkpoint}")
    require(args.team.is_file(), f"Team file not found: {args.team}")
    from pikapro.showdown import pack_team

    team = pack_team(args.team.read_text(encoding="utf-8"), REGULATION.doubles_format)
    model, layout = load_policy(args.checkpoint, args.device)
    args.out = args.out or ROOT / "logs/showdown_v2" / f"{datetime.now():%Y%m%d_%H%M%S}.json"
    args.out.parent.mkdir(parents=True, exist_ok=True)

    server = None
    if args.server is None:
        require((SHOWDOWN_DIR / "dist/sim").is_dir(), f"No Showdown build at {SHOWDOWN_DIR}; run scripts/setup_showdown_engine.py")
        server = subprocess.Popen(["node", "pokemon-showdown", "start", "--no-security", str(LOCAL_PORT)],
                                  cwd=str(SHOWDOWN_DIR), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        args.server = f"localhost:{LOCAL_PORT}"
    try:
        if server is not None:
            wait_port(LOCAL_PORT)
        report = asyncio.run(play(args, model, layout, team))
    finally:
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{report['wins']}/{report['games']} won, invalid={report['invalid_choices']} "
          f"fallbacks={report['fallbacks']} p95={report['decision_ms_p95']} ms -> {args.out}", flush=True)
    return 0 if report["games"] and not report["invalid_choices"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
