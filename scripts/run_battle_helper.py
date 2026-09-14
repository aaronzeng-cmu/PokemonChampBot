#!/usr/bin/env python
"""Run the battle helper over a spec, a replay, or the live tracker feed.

This is the passive companion entry point. It never imports or starts the action
executor, and it does not send input to the game.

Examples::

    conda activate PokemonChampBot

    # one board from a spec document
    python scripts/run_battle_helper.py --spec tests/fixtures/battle_helper/board_grassy_tailwind.json

    # step through a recorded replay
    python scripts/run_battle_helper.py --replay tests/fixtures/battle_helper/replay_three_turns.jsonl

    # machine-readable output for another tool
    python scripts/run_battle_helper.py --spec <file> --json
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, is_dataclass
from enum import Enum
from pathlib import Path

import _path_setup  # noqa: F401

from src.battle_helper.dex import DexUnavailable, get_dex
from src.battle_helper.engine import ChampionsEngine, EngineUnavailable
from src.battle_helper.observation_adapter import SpecSnapshotSource, replay_source
from src.battle_helper.providers.pikalytics import load_pikalytics
from src.battle_helper.render import render_analysis, render_compact_speed_strip
from src.battle_helper.service import BattleHelperService, HelperConfig
from src.battle_helper.spec import load_spec
from src.battle_helper.team_index import build_team_index


def _json_safe(value):
    if is_dataclass(value) and not isinstance(value, type):
        return {key: _json_safe(item) for key, item in asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--spec", type=Path, help="a single battle spec JSON document")
    source.add_argument("--replay", type=Path, help="a JSON list or JSON-lines file of specs")
    parser.add_argument("--index", type=int, default=0, help="which replay entry to analyse (default: first)")
    parser.add_argument("--all", action="store_true", help="analyse every replay entry in order")
    parser.add_argument("--select", default="", help="bundle id to show as the selected candidate")
    parser.add_argument("--no-meta", action="store_true", help="skip the metagame fallback bundles")
    parser.add_argument("--no-teams", action="store_true", help="skip public-team matching entirely")
    parser.add_argument("--json", action="store_true", help="emit the analysis snapshot as JSON")
    parser.add_argument("--strip", action="store_true", help="print only the compact speed strip")
    parser.add_argument("--showdown", type=Path, default=None, help="override the pinned Showdown checkout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        dex = get_dex()
    except DexUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.spec:
        source = SpecSnapshotSource([load_spec(args.spec)], dex, name=f"spec:{args.spec.name}")
    else:
        source = replay_source(args.replay, dex)
    if not len(source):
        print("error: no specs to analyse", file=sys.stderr)
        return 2

    meta = None if args.no_meta else load_pikalytics()
    team_index = build_team_index(dex, meta=meta) if not args.no_teams else None
    config = HelperConfig(include_meta_fallback=not args.no_meta, selected_bundle_id=args.select)

    engine_kwargs = {"showdown_dir": args.showdown} if args.showdown else {}
    try:
        engine = ChampionsEngine(**engine_kwargs)
    except EngineUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3

    with BattleHelperService(
        engine=engine, dex=dex, meta=meta, team_index=team_index, config=config
    ) as service:
        positions = range(len(source)) if args.all else [args.index]
        for position in positions:
            built = source.seek(position)
            if built is None:
                print(f"error: no spec at index {position}", file=sys.stderr)
                return 2
            for issue in built.issues:
                print(f"note: team import issue: {issue}", file=sys.stderr)
            analysis = service.analyze(built.snapshot, own_sets=built.own_sets)
            if args.json:
                print(json.dumps(_json_safe(analysis), indent=2))
            elif args.strip:
                print(render_compact_speed_strip(analysis.speed))
            else:
                if len(list(positions)) > 1:
                    print(f"===== spec {position + 1}/{len(source)} =====")
                print(render_analysis(analysis))
                print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
