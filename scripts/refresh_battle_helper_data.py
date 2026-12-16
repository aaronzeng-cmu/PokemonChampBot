#!/usr/bin/env python
"""Rebuild the battle helper's local caches. Never runs during a battle.

Everything the helper reads at analysis time is local, so refreshing is an
explicit, separate step. This script performs no network access: the public-team
and metagame caches are downloaded by the existing fetchers
(``scripts/fetch_md_competitive_teams.py`` or ``scripts/fetch_opponent_teams.py``,
``scripts/fetch_pikalytics_meta.py``) and this
script only normalizes and indexes what is already on disk.

Examples::

    conda activate PokemonChampBot
    python scripts/refresh_battle_helper_data.py --all
    python scripts/refresh_battle_helper_data.py --dex
    python scripts/refresh_battle_helper_data.py --index --report
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import _path_setup  # noqa: F401

from config.settings import (
    BATTLE_FORMAT,
    BATTLE_HELPER_BATTLE_DATA_PATH,
    BATTLE_HELPER_DEX_PATH,
    BATTLE_HELPER_PUBLIC_TEAMS_DIR,
    BATTLE_HELPER_SINGLES_DEX_PATH,
    BATTLE_HELPER_DIR,
    OPPONENT_CSV_CACHE,
    PIKALYTICS_META_PATH,
    ROOT_DIR,
    SHOWDOWN_DIR,
    SINGLES_BATTLE_FORMAT,
)

DUMP_DEX = ROOT_DIR / "tools" / "champions_engine" / "dump_champions_dex.js"
DUMP_REFERENCE = ROOT_DIR / "tools" / "champions_engine" / "dump_reference.js"
REFERENCE_BOARDS = ROOT_DIR / "tests" / "fixtures" / "battle_helper" / "reference_boards.json"
REFERENCE_EXPECTED = ROOT_DIR / "tests" / "fixtures" / "battle_helper" / "reference_expected.json"


def run_node(script: Path, args: list[str], *, node: str) -> tuple[bool, str]:
    command = [node, str(script), *args]
    try:
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError as exc:
        return False, f"cannot run {node}: {exc}"
    output = (completed.stderr or completed.stdout or "").strip()
    return completed.returncode == 0, output


def refresh_dex(*, node: str, showdown: Path, battle_format: str = "doubles") -> dict:
    format_id = SINGLES_BATTLE_FORMAT if battle_format == "singles" else BATTLE_FORMAT
    output_path = BATTLE_HELPER_SINGLES_DEX_PATH if battle_format == "singles" else BATTLE_HELPER_DEX_PATH
    ok, output = run_node(
        DUMP_DEX,
        ["--showdown", str(showdown), "--format", format_id, "--out", str(output_path)],
        node=node,
    )
    result = {"step": "dex", "ok": ok, "path": str(output_path), "detail": output}
    if ok and output_path.is_file():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        result["provenance"] = payload.get("provenance", {})
        result["format"] = payload.get("format", {})
    return result


def refresh_reference(*, node: str, showdown: Path) -> dict:
    ok, output = run_node(
        DUMP_REFERENCE,
        [
            "--showdown", str(showdown),
            "--format", BATTLE_FORMAT,
            "--boards", str(REFERENCE_BOARDS),
            "--out", str(REFERENCE_EXPECTED),
        ],
        node=node,
    )
    return {"step": "reference", "ok": ok, "path": str(REFERENCE_EXPECTED), "detail": output}


def refresh_index() -> dict:
    from src.battle_helper.dex import DexUnavailable, get_dex
    from src.battle_helper.providers.champions_battle_data import (
        cross_check_base_stats,
        load_champions_battle_data,
    )
    from src.battle_helper.providers.pikalytics import load_pikalytics
    from src.battle_helper.providers.vgcpastes import load_local_public_teams
    from src.battle_helper.team_index import build_team_index

    try:
        dex = get_dex()
    except DexUnavailable as exc:
        return {"step": "index", "ok": False, "detail": str(exc)}

    battle_data = load_champions_battle_data()
    in_game: dict | None = None
    if battle_data is not None:
        in_game = dict(battle_data.summary())
        # The API displays every species at zero investment, so agreement here is
        # an in-game check on the stat formula rather than a simulator one.
        in_game["base_stat_cross_check"] = {
            key: value
            for key, value in cross_check_base_stats(battle_data, dex).items()
            if key != "mismatches"
        }

    corpus = load_local_public_teams(dex)
    meta = load_pikalytics()
    index = build_team_index(dex, corpus=corpus, meta=meta)
    return {
        "step": "index",
        "ok": index.size > 0,
        "sources": {
            "public_teams": str(BATTLE_HELPER_PUBLIC_TEAMS_DIR),
            "vgcpastes_csv": str(OPPONENT_CSV_CACHE),
            "pikalytics": str(PIKALYTICS_META_PATH),
            "in_game_usage": str(BATTLE_HELPER_BATTLE_DATA_PATH),
        },
        "corpus": corpus.summary(),
        "index": index.summary(),
        "in_game_usage": in_game,
        "meta": None
        if meta is None
        else {
            "format_code": meta.format_code,
            "data_date": meta.data_date,
            "species": meta.species_count,
            "species_with_top_spread": sum(1 for entry in meta.usage_ranked() if entry.has_spread),
            "featured_rosters": len(meta.featured_rosters()),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dex", action="store_true", help="rebuild the pinned Champions dex bundle")
    parser.add_argument("--format", choices=("doubles", "singles"), default="doubles")
    parser.add_argument("--reference", action="store_true", help="regenerate the differential test fixture")
    parser.add_argument("--index", action="store_true", help="rebuild and summarize the public-team index")
    parser.add_argument("--all", action="store_true", help="run every step")
    parser.add_argument("--report", action="store_true", help="write a JSON summary next to the caches")
    parser.add_argument("--node", default="node")
    parser.add_argument("--showdown", type=Path, default=SHOWDOWN_DIR)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.format == "singles" and (args.all or args.reference or args.index):
        build_parser().error("singles currently supports --dex; reference boards and public-team index are doubles fixtures")
    steps = []
    if args.all or args.dex:
        steps.append(refresh_dex(node=args.node, showdown=args.showdown, battle_format=args.format))
    if args.all or args.reference:
        steps.append(refresh_reference(node=args.node, showdown=args.showdown))
    if args.all or args.index:
        steps.append(refresh_index())
    if not steps:
        build_parser().print_help()
        return 2

    summary = {"format_id": SINGLES_BATTLE_FORMAT if args.format == "singles" else BATTLE_FORMAT, "steps": steps}
    print(json.dumps(summary, indent=2))
    if args.report:
        BATTLE_HELPER_DIR.mkdir(parents=True, exist_ok=True)
        report_path = BATTLE_HELPER_DIR / "refresh_report.json"
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"wrote {report_path}", file=sys.stderr)
    return 0 if all(step["ok"] for step in steps) else 1


if __name__ == "__main__":
    raise SystemExit(main())
