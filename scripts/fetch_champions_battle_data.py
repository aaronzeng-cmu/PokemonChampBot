#!/usr/bin/env python
"""Cache in-game Champions usage, including stat-point spread distributions.

Source: the Pokémon Champions Battle Data API (``championsbattledata.com``),
which publishes real in-game ranked usage per species per format — moves, held
items, abilities, teammates, natures, and the spread distribution the helper needs
to weight candidate sets by something defensible.

This is the only battle-helper component that touches the network, and it must be
run outside a battle. The analysis path reads the cache only.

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
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

import _path_setup  # noqa: F401

from config.settings import (
    BATTLE_HELPER_BATTLE_DATA_PATH,
    CHAMPIONS_BATTLE_DATA_BASE,
    PIKALYTICS_META_PATH,
)
from src.battle_helper.providers.champions_battle_data import (
    SCHEMA_VERSION,
    normalize_species_id,
)
from src.battle_helper.stats import STAT_IDS

USER_AGENT = "PokemonChampBot-BattleHelper/1.0 (+local research)"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
DEFAULT_DELAY_S = 0.35
MAX_ATTEMPTS = 3

# Upstream category names -> our normalized buckets.
_CATEGORY_MOVES = {"move"}
_CATEGORY_ITEMS = {"held_item", "item"}
_CATEGORY_ABILITIES = {"ability"}
_CATEGORY_NATURES = {"stat_alignment", "nature"}
_CATEGORY_SPREADS = {"stat_points", "spread"}
_CATEGORY_TEAMMATES = {"teammate"}

_POINT_FIELDS: Mapping[str, str] = {
    "hp_points": "hp",
    "attack_points": "atk",
    "defense_points": "def",
    "sp_atk_points": "spa",
    "sp_def_points": "spd",
    "speed_points": "spe",
}


def ssl_context() -> ssl.SSLContext | None:
    """Prefer certifi: the Windows store can fail to load in this environment."""
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


class FetchError(RuntimeError):
    pass


def http_json(url: str, *, timeout: float, context: ssl.SSLContext | None) -> Any:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    kwargs: dict[str, Any] = {"timeout": timeout}
    if context is not None:
        kwargs["context"] = context
    last_error: Exception | None = None
    for attempt in range(MAX_ATTEMPTS):
        try:
            with urllib.request.urlopen(request, **kwargs) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise FetchError(f"response over {MAX_RESPONSE_BYTES} bytes: {url}")
            return json.loads(raw.decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, OSError) as exc:
            last_error = exc
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(DEFAULT_DELAY_S * (2 ** attempt))
    raise FetchError(f"{url}: {last_error}")


def parse_battle_rows(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Split the API's flat rows into our normalized categories."""
    moves: list[dict[str, Any]] = []
    items: list[dict[str, Any]] = []
    abilities: list[dict[str, Any]] = []
    natures: list[dict[str, Any]] = []
    spreads: list[dict[str, Any]] = []
    teammates: list[str] = []

    for row in rows:
        category = str(row.get("category") or "").strip().lower()
        name = str(row.get("name") or "").strip()
        percent = row.get("percentage_value")
        percent = float(percent) if isinstance(percent, (int, float)) else 0.0
        rank = int(row.get("rank") or 0)

        if category in _CATEGORY_MOVES and name:
            moves.append({"name": name, "percent": percent, "rank": rank})
        elif category in _CATEGORY_ITEMS and name:
            items.append({"name": name, "percent": percent, "rank": rank})
        elif category in _CATEGORY_ABILITIES and name:
            abilities.append({"name": name, "percent": percent, "rank": rank})
        elif category in _CATEGORY_NATURES and name:
            natures.append(
                {
                    "name": name,
                    "percent": percent,
                    "rank": rank,
                    "raises": str(row.get("stat_up") or "").strip(),
                    "lowers": str(row.get("stat_down") or "").strip(),
                }
            )
        elif category in _CATEGORY_SPREADS:
            points = {}
            for field, stat in _POINT_FIELDS.items():
                value = row.get(field)
                points[stat] = int(value) if isinstance(value, (int, float)) else 0
            if any(points.values()) or percent:
                spreads.append({"points": points, "percent": percent, "rank": rank})
        elif category in _CATEGORY_TEAMMATES and name:
            teammates.append(name)

    return {
        "moves": moves,
        "items": items,
        "abilities": abilities,
        "natures": natures,
        "spreads": spreads,
        "teammates": teammates,
    }


def pikalytics_priority() -> list[str]:
    """Usage order from the local Pikalytics cache, to fetch what matters first."""
    if not Path(PIKALYTICS_META_PATH).is_file():
        return []
    try:
        payload = json.loads(Path(PIKALYTICS_META_PATH).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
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
    parser.add_argument("--out", type=Path, default=BATTLE_HELPER_BATTLE_DATA_PATH)
    parser.add_argument("--base", default=CHAMPIONS_BATTLE_DATA_BASE)
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_S)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument(
        "--regulation-confirmed",
        default="",
        help="record that this season matches a regulation code, e.g. MC (only pass this after verifying it)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    context = ssl_context()
    base = args.base.rstrip("/")

    try:
        index = http_json(f"{base}/api/index", timeout=args.timeout, context=context)
    except FetchError as exc:
        print(f"error: cannot read the API index: {exc}", file=sys.stderr)
        return 3

    entries = index.get("pokemon") or []
    if not entries:
        print("error: index contained no species; leaving the existing cache alone", file=sys.stderr)
        return 3

    by_id: dict[str, Mapping[str, Any]] = {}
    unmapped: list[str] = []
    for entry in entries:
        resolved = normalize_species_id(entry.get("name"), showdown_id=entry.get("showdownId"))
        if not resolved:
            unmapped.append(str(entry.get("name") or "?"))
            continue
        by_id[resolved] = entry

    if args.species:
        wanted = [normalize_species_id(name) for name in args.species.split(",") if name.strip()]
    elif args.all:
        wanted = sorted(by_id)
    else:
        priority = [name for name in pikalytics_priority() if name in by_id]
        remaining = [name for name in sorted(by_id) if name not in priority]
        wanted = (priority + remaining)[: max(1, args.limit)]

    missing = [name for name in wanted if name not in by_id]
    species: dict[str, Any] = {}
    problems: list[str] = [f"unmapped_index_name:{name}" for name in unmapped]
    problems.extend(f"not_in_index:{name}" for name in missing)

    for position, showdown_id in enumerate([name for name in wanted if name in by_id], start=1):
        entry = by_id[showdown_id]
        # Forms the index cannot map to a Showdown id (Floette Form 5 and friends)
        # are only reachable by their own slug, so the route uses the index's name
        # while the cache stays keyed by the resolved Showdown id.
        route = showdown_id if entry.get("showdownId") else str(entry.get("slug") or entry.get("battleName") or "")
        url = f"{base}/api/battle/{args.format}/{urllib.parse.quote(route)}"
        try:
            payload = http_json(url, timeout=args.timeout, context=context)
        except FetchError as exc:
            problems.append(f"fetch_failed:{showdown_id}:{exc}")
            continue

        parsed = parse_battle_rows(payload.get("rows") or ())
        summary = entry.get("summary") or {}
        primary = summary.get("primary") or {}
        displayed = {
            "hp": primary.get("hp"),
            "atk": primary.get("attack"),
            "def": primary.get("defense"),
            "spa": primary.get("sp_attack"),
            "spd": primary.get("sp_defense"),
            "spe": primary.get("speed"),
        }
        species[showdown_id] = {
            "name": str(payload.get("pokemon") or entry.get("showdownName") or showdown_id),
            "showdown_id": showdown_id,
            "source_path": str(payload.get("source") or ""),
            "displayed_base_stats": {
                stat: int(displayed[stat]) for stat in STAT_IDS if isinstance(displayed.get(stat), (int, float))
            }
            or None,
            **parsed,
        }
        if not parsed["spreads"]:
            problems.append(f"no_spreads:{showdown_id}")
        print(f"  [{position}/{len(wanted)}] {showdown_id}: {len(parsed['spreads'])} spreads", file=sys.stderr)
        time.sleep(max(0.0, args.delay))

    if not species:
        print("error: no species fetched; the existing cache is unchanged", file=sys.stderr)
        return 3

    out_path = Path(args.out)
    if args.merge and out_path.is_file():
        try:
            previous = json.loads(out_path.read_text(encoding="utf-8"))
            merged = dict(previous.get("species") or {})
            merged.update(species)
            species = merged
        except (OSError, json.JSONDecodeError) as exc:
            problems.append(f"merge_failed_using_new_data_only:{exc}")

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
            # The season code (M4/M5/M6) is not the regulation code (M-A/M-B/M-C).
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
