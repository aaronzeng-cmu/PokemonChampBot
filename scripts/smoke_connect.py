#!/usr/bin/env python3
"""Smoke test: connect to local Showdown and play one battle."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import BATTLE_FORMAT, TEAM_PATH
from src.core.battle.battle_runner import run_battles
from src.doubles.players.max_damage_player import MaxDamagePlayer
from src.doubles.players.vgc_random_player import VGCRandomPlayer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team", type=Path, default=TEAM_PATH)
    parser.add_argument(
        "--show-team-stats",
        action="store_true",
        help="Print the learner's server-resolved level-50 stats after the battle",
    )
    args = parser.parse_args()
    team = args.team.read_text(encoding="utf-8")
    print(f"Format: {BATTLE_FORMAT}")
    print(f"Team: {args.team}")
    agent = VGCRandomPlayer(
        battle_format=BATTLE_FORMAT,
        team=team,
        max_concurrent_battles=1,
    )
    opponent = MaxDamagePlayer(
        battle_format=BATTLE_FORMAT,
        team=team,
        max_concurrent_battles=1,
    )
    result = run_battles(agent, opponent, n_battles=1)
    print(f"Battles: {result.total}, wins: {result.wins}, losses: {result.losses}")
    print(f"Win rate: {result.win_rate:.1%}")
    if args.show_team_stats and agent.battles:
        battle = next(iter(agent.battles.values()))
        for mon in battle.team.values():
            print(f"  {mon.species}: max_hp={mon.max_hp} stats={mon.stats}")


if __name__ == "__main__":
    main()
