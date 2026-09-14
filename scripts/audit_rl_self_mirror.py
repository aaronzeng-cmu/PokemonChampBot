#!/usr/bin/env python3
"""Run an exact RL checkpoint mirror with identical direct-player execution."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from poke_env.ps_client.account_configuration import AccountConfiguration

from config.settings import BATTLE_FORMAT
from src.doubles.players.rl_replay_player import RLReplayPlayer
from src.doubles.rl.clean_vgc_env import _close_player_connections
from src.doubles.rl.league_opponents import resolve_checkpoint
from src.doubles.rl.ppo_compat import load_maskable_ppo
from src.doubles.teams.team_pool import load_agent_team


def _build_player(checkpoint: Path, name: str) -> RLReplayPlayer:
    return RLReplayPlayer(
        rl_model=load_maskable_ppo(checkpoint, device="cpu"),
        device="cpu",
        battle_format=BATTLE_FORMAT,
        team=load_agent_team(),
        max_concurrent_battles=1,
        start_listening=True,
        account_configuration=AccountConfiguration.generate(name, rand=True),
        capture_battle_log=True,
        trace_inference=False,
    )


async def _run_battles(
    candidate: RLReplayPlayer,
    mirror: RLReplayPlayer,
    battles: int,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for battle_index in range(battles):
        candidate.reset_battles()
        mirror.reset_battles()
        candidate_challenges = battle_index % 2 == 0
        challenger, challenged = (
            (candidate, mirror) if candidate_challenges else (mirror, candidate)
        )
        await challenger.battle_against(challenged, n_battles=1)
        battle = next(iter(candidate.battles.values()))
        records.append(
            {
                "battle_index": battle_index,
                "candidate_challenges": candidate_challenges,
                "candidate_role": getattr(battle, "player_role", None),
                "turns": int(battle.turn),
                "outcome": (
                    "win" if battle.won else "loss" if battle.lost else "draw"
                ),
            }
        )
    return records


def _summary(records: list[dict[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for candidate_challenges, label in (
        (True, "candidate_challenges"),
        (False, "mirror_challenges"),
    ):
        rows = [
            row
            for row in records
            if row["candidate_challenges"] is candidate_challenges
        ]
        result[label] = {
            "wins": sum(row["outcome"] == "win" for row in rows),
            "losses": sum(row["outcome"] == "loss" for row in rows),
            "draws": sum(row["outcome"] == "draw" for row in rows),
            "roles": {
                role: sum(row["candidate_role"] == role for row in rows)
                for role in ("p1", "p2")
            },
            "mean_turns": (
                sum(int(row["turns"]) for row in rows) / len(rows) if rows else 0.0
            ),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--battles", type=int, default=200)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.battles <= 0 or args.battles % 2:
        parser.error("--battles must be a positive even number")

    checkpoint = resolve_checkpoint(str(args.checkpoint))
    candidate = _build_player(checkpoint, "SelfMirrorCandidate")
    mirror = _build_player(checkpoint, "SelfMirrorOpponent")
    try:
        records = asyncio.run(_run_battles(candidate, mirror, args.battles))
    finally:
        _close_player_connections([candidate, mirror])

    report = {
        "schema_version": 1,
        "checkpoint": str(checkpoint),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "battles": args.battles,
        "summary": _summary(records),
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["summary"], indent=2), flush=True)
    print(f"Report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
