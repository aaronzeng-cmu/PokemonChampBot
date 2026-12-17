#!/usr/bin/env python
"""Cache in-game Champions usage, including stat-point spread distributions.

Source: the Pokémon Champions Battle Data API (``championsbattledata.com``),
which publishes real in-game ranked usage per species per format — moves, held
items, abilities, teammates, natures, and the spread distribution the helper needs
to weight candidate sets by something defensible.

This command fetches a batch outside a battle. The shared upstream client lives
in ``src.battle_helper.upstream_data``; analysis reads local data only.

Safety properties the plan asks for, implemented here:

* throttled sequential requests with retry and exponential backoff
* a per-response size limit
* a malformed or empty run leaves the previous good cache in place
* an atomic write, so a crash cannot truncate the cache
* the season and generation timestamp are recorded, and the season-to-regulation
  correspondence is stored as unconfirmed until a human verifies it

Examples::

    conda activate PokemonChampBot
    python scripts/fetch_champions_battle_data.py --limit 60
    python scripts/fetch_champions_battle_data.py --all
    python scripts/fetch_champions_battle_data.py --species rillaboom,sneasler --merge
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import _path_setup  # noqa: F401

from config.settings import (
    BATTLE_HELPER_BATTLE_DATA_PATH,
    BATTLE_HELPER_SINGLES_BATTLE_DATA_PATH,
    CHAMPIONS_BATTLE_DATA_BASE,
    PIKALYTICS_META_PATH,
    SINGLES_META_DATABASE_PATH,
)
from src.battle_helper.providers.champions_battle_data import (
    SCHEMA_VERSION,
    normalize_species_id,
)
from src.battle_helper.upstream_data import DEFAULT_DELAY_S, FetchError, UpstreamClient, normalize_battle


def pikalytics_priority(battle_format: str = "Doubles") -> list[str]:
    """Usage order from the local Pikalytics cache, to fetch what matters first."""
    path = Path(SINGLES_META_DATABASE_PATH if battle_format == "Singles" else PIKALYTICS_META_PATH)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    from config.regulation import REGULATION
    expected = REGULATION.singles_format if battle_format == "Singles" else REGULATION.doubles_format
    if (payload.get("format") or {}).get("format_code") != expected:
        return []
    entries = (payload.get("format") or {}).get("top_usage") or []
    return [normalize_species_id(entry.get("species")) for entry in entries if entry.get("species")]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--format", default="Doubles", choices=["Doubles", "Singles"])
    parser.add_argument("--limit", type=int, default=60, help="fetch the N highest-usage species (default: 60)")
    parser.add_argument("--all", action="store_true", help="fetch every species in the index")
    parser.add_argument("--species", default="", help="comma-separated Showdown ids to fetch")
    parser.add_argument("--merge", action="store_true", help="merge into the existing cache instead of replacing")
    parser.add_argument("--out", type=Path, default=None, help="default: separate singles/doubles cache")
    parser.add_argument("--base", default=CHAMPIONS_BATTLE_DATA_BASE)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_S)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--regulation-confirmed",
        default="",
        help="record that this season matches a regulation code, e.g. MC. M6 is M-C.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        client = UpstreamClient(base=args.base, timeout=args.timeout, delay=args.delay)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    base = client.base

    try:
        index = client.index()
    except (FetchError, ValueError) as exc:
        print(f"error: cannot read the API index: {exc}", file=sys.stderr)
        return 3

    entries = index.get("pokemon") or []
    if not entries:
        print("error: index contained no species; leaving the existing cache alone", file=sys.stderr)
        return 3

    indexed: dict[str, Mapping[str, Any]] = {}
    by_id: dict[str, Mapping[str, Any]] = {}
    unmapped: list[str] = []
    for entry in entries:
        resolved = normalize_species_id(entry.get("name"), showdown_id=entry.get("showdownId"))
        if not resolved:
            unmapped.append(str(entry.get("name") or "?"))
            continue
        indexed[resolved] = entry
        sources = entry.get("battleDataCsvs") or ()
        if any(
            isinstance(source, Mapping)
            and source.get("season") == "Current"
            and source.get("format") == args.format
            for source in sources
        ):
            by_id[resolved] = entry

    if args.species:
        wanted = [normalize_species_id(name) for name in args.species.split(",") if name.strip()]
    elif args.all:
        wanted = sorted(by_id)
    else:
        priority = [name for name in pikalytics_priority(args.format) if name in by_id]
        if args.format == "Singles" and not priority:
            print("error: no singles usage ranking cache; use --all or --species to avoid an alphabetically biased cache", file=sys.stderr)
            return 3
        remaining = [name for name in sorted(by_id) if name not in priority]
        wanted = (priority + remaining)[: max(1, args.limit)]

    missing = [name for name in wanted if name not in by_id]
    species: dict[str, Any] = {}
    problems: list[str] = [f"unmapped_index_name:{name}" for name in unmapped]
    problems.extend(
        f"not_in_current_{args.format.lower()}:{name}" if name in indexed else f"not_in_index:{name}"
        for name in missing
    )

    for position, showdown_id in enumerate([name for name in wanted if name in by_id], start=1):
        entry = by_id[showdown_id]
        # Forms the index cannot map to a Showdown id (Floette Form 5 and friends)
        # are only reachable by their own slug, so the route uses the index's name
        # while the cache stays keyed by the resolved Showdown id.
        try:
            route = None if entry.get("showdownId") else str(entry.get("slug") or entry.get("battleName") or "")
            payload = client.battle(args.format, showdown_id, route=route)
            species[showdown_id] = normalize_battle(payload, entry, args.format, showdown_id)
        except (FetchError, ValueError) as exc:
            problems.append(f"fetch_failed:{showdown_id}:{exc}")
            continue
        if not species[showdown_id]["spreads"]:
            problems.append(f"no_spreads:{showdown_id}")
        print(f"  [{position}/{len(wanted)}] {showdown_id}: {len(species[showdown_id]['spreads'])} spreads", file=sys.stderr)

    if not species:
        print("error: no species fetched; the existing cache is unchanged", file=sys.stderr)
        return 3

    out_path = Path(args.out or (
        BATTLE_HELPER_SINGLES_BATTLE_DATA_PATH if args.format == "Singles" else BATTLE_HELPER_BATTLE_DATA_PATH
    ))
    if args.merge and out_path.is_file():
        try:
            previous = json.loads(out_path.read_text(encoding="utf-8"))
            if (previous.get("provenance") or {}).get("format") != args.format:
                raise ValueError("existing cache belongs to a different battle format")
            merged = dict(previous.get("species") or {})
            merged.update(species)
            species = merged
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"merge_failed_using_new_data_only:{exc}")
        except ValueError as exc:
            print(f"error: {exc}; cache unchanged", file=sys.stderr)
            return 3

    season = str(index.get("defaultSeason") or "Current")
    seasons = index.get("seasons") or []
    current_season = next((name for name in seasons if name != "Current"), "")
    payload = {
        "schema_version": SCHEMA_VERSION,
        "provenance": {
            "source": "championsbattledata.com",
            "api_base": base,
            "format": args.format,
            "season": current_season or season,
            "seasons_available": list(seasons),
            "data_version": str(index.get("dataVersion") or ""),
            "generated_at": str(index.get("generatedAt") or ""),
            "fetched_at": datetime.now(timezone.utc).isoformat(),
            "population": "in-game Champions ranked battles",
            # Season M6 is Regulation M-C (verified 2026-09-14: the snapshot
            # includes Rillaboom and Baxcalibur, both newly legal in M-C).
            "regulation_confirmed": args.regulation_confirmed or None,
        },
        "species": species,
        "problems": problems,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(out_path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload), encoding="utf-8")
    temporary.replace(out_path)

    with_spreads = sum(1 for entry in species.values() if entry.get("spreads"))
    print(
        json.dumps(
            {
                "path": str(out_path),
                "format": args.format,
                "season": payload["provenance"]["season"],
                "species_cached": len(species),
                "species_with_spreads": with_spreads,
                "problems": problems[:20],
                "problem_count": len(problems),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
