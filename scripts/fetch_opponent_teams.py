#!/usr/bin/env python3
"""Download current-regulation opponent teams for training diversity."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.regulation import REGULATION
from config.settings import OPPONENT_CSV_CACHE, OPPONENT_POOL_DIR
from src.doubles.teams.fetch_sources import fetch_opponent_teams

DEFAULT_CSV_CACHE = OPPONENT_CSV_CACHE


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Fetch Regulation {REGULATION.display} Showdown teams from VGCPastes.",
    )
    parser.add_argument(
        "--target",
        type=int,
        default=50,
        help="Number of unique valid teams to save (default: 50)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OPPONENT_POOL_DIR,
        help=f"Output directory (default: {OPPONENT_POOL_DIR})",
    )
    parser.add_argument(
        "--csv-cache",
        type=Path,
        default=DEFAULT_CSV_CACHE,
        help=f"Cache VGCPastes CSV export (default: {DEFAULT_CSV_CACHE})",
    )
    args = parser.parse_args()

    manifest = fetch_opponent_teams(
        out_dir=args.out_dir,
        target=args.target,
        csv_cache=args.csv_cache,
    )

    print(f"Saved {manifest['saved']} teams to {args.out_dir.resolve()}")
    if "filter" in manifest:
        print("Filter:", manifest["filter"])
        print("Rows matching filter:", manifest.get("discovered_rows_matching_filter"))
    if manifest["saved"] < args.target:
        print(f"Warning: only {manifest['saved']}/{args.target} teams saved.")
    if manifest["errors"]:
        print(f"Skipped {len(manifest['errors'])} pastes (see manifest.json)")
    print(f"Manifest: {(args.out_dir / 'manifest.json').resolve()}")


if __name__ == "__main__":
    main()
