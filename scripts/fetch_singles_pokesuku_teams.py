"""Fetch player Champions Singles teams from Pokebato (www.pokesuku.com) for training.

Pokebato (ポケバト) lists ranked Japanese Pokémon Champions Singles teams (Season M-1..M-3 Top-300
builds) embedded as structured JSON in ``https://www.pokesuku.com/champions/teams/singles``, so all
Singles builds can be retrieved in a single HTTP request and cached locally in ``build/pokesuku_cache/``.

For each team:
  - maps PokeAPI English slugs and Japanese names/items/abilities/moves to Showdown format;
  - keeps exact published Champions Stat Points (``points`` + ``natureName``) whenever
    ``isPointsUnknown`` is false and points are valid;
  - completes OTS/unknown spreads (``isPointsUnknown: true``) using live Season M-9
    ``championsbattledata.com`` Singles spreads (falling back to heuristic Champions SP) and tags
    them in the separate ``pokesuku_ots_human`` cohort vs ``pokesuku_exact_human``;
  - strictly validates every team on pinned Showdown ``TeamValidator(REGULATION.singles_format)``
    and ``pikapro.validate``.

Permission check (Dec 9, 2026): ``https://www.pokesuku.com/robots.txt`` has ``Allow: /`` (disallowing
only ``/api/``, ``/my-pokemon``, ``/login``, ``/register``, ``/admin``); no terms against automated
access or reuse were found; each team cites its original player X/Reddit post (``sourceUrl``).

Outputs:
  - ``teams/<slug>_singles_pokesuku/*.txt``
  - ``data/<slug>/<compact>_singles_pokesuku_teams.json``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.fetch_md_competitive_teams import (  # noqa: E402
    _ssl_ctx,
    family_hash,
    infer_champions_sp,
    load_dex_lookup,
    to_id,
    validate_batch_showdown,
)
from scripts.fetch_md_singles_gcxx_teams import (  # noqa: E402
    MEGA_STONE_RE,
    _item,
    _mega_stone_table,
    _species_name,
)
from scripts.fetch_md_singles_human_panel import (  # noqa: E402
    NATURES_JA,
    _ability_name,
    _lookup_tables,
    _norm,
    to_export,
)
from scripts.fetch_md_singles_teams import lookup_cbd_singles_spread  # noqa: E402
from src.doubles.selfplay.common import showdown_engine_root  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402

FORMAT_ID = REGULATION.singles_format
LISTING_URL = "https://www.pokesuku.com/champions/teams/singles"
USER_AGENT = "Mozilla/5.0 (PokemonChampBot Pokebato team fetcher)"
CACHE = ROOT / "build/pokesuku_cache"
DEFAULT_CBD_CACHE = ROOT / "build/cbd_m9_singles_expanded_cache.json"
DEFAULT_OUT_TEAMS = ROOT / f"teams/{REGULATION.slug}_singles_pokesuku"
DEFAULT_OUT_JSON = ROOT / f"data/{REGULATION.slug}/{REGULATION.compact}_singles_pokesuku_teams.json"

POKEAPI_SLUG_MAP: dict[str, str] = {
    "aegislash-shield": "Aegislash",
    "aegislash-blade": "Aegislash",
    "mimikyu-disguised": "Mimikyu",
    "mimikyu-busted": "Mimikyu",
    "basculegion-male": "Basculegion",
    "basculegion-female": "Basculegion-F",
    "indeedee-male": "Indeedee",
    "indeedee-female": "Indeedee-F",
    "meowstic-male": "Meowstic",
    "meowstic-female": "Meowstic-F",
    "oinkologne-male": "Oinkologne",
    "oinkologne-female": "Oinkologne-F",
    "floette": "Floette-Eternal",
    "floette-eternal": "Floette-Eternal",
    "palafin-zero": "Palafin",
    "palafin-hero": "Palafin",
    "tatsugiri-curly": "Tatsugiri",
    "tatsugiri-droopy": "Tatsugiri-Droopy",
    "tatsugiri-stretchy": "Tatsugiri-Stretchy",
    "maushold-family-of-four": "Maushold",
    "maushold-family-of-three": "Maushold-Three",
    "dudunsparce-two-segment": "Dudunsparce",
    "dudunsparce-three-segment": "Dudunsparce-Three-Segment",
    "toxtricity-amped": "Toxtricity",
    "toxtricity-low-key": "Toxtricity-Low-Key",
    "lycanroc-midday": "Lycanroc",
    "lycanroc-midnight": "Lycanroc-Midnight",
    "lycanroc-dusk": "Lycanroc-Dusk",
    "urshifu-single-strike": "Urshifu",
    "urshifu-rapid-strike": "Urshifu-Rapid-Strike",
    "tauros-paldea-combat-breed": "Tauros-Paldea-Combat",
    "tauros-paldea-blaze-breed": "Tauros-Paldea-Blaze",
    "tauros-paldea-aqua-breed": "Tauros-Paldea-Aqua",
    "eiscue-ice": "Eiscue",
    "morpeko-full-belly": "Morpeko",
    "darmanitan-standard": "Darmanitan",
    "squawkabilly-green-plumage": "Squawkabilly",
    "gourgeist-average": "Gourgeist",
    "pumpkaboo-average": "Pumpkaboo",
    "greninja-battle-bond": "Greninja-Bond",
}

STAT_KEY_MAP = (
    ("hp", "HP"),
    ("attack", "Atk"),
    ("defense", "Def"),
    ("specialAttack", "SpA"),
    ("specialDefense", "SpD"),
    ("speed", "Spe"),
)


def _fetch_listing(refresh: bool) -> str:
    path = CACHE / "singles_list.html"
    if path.is_file() and not refresh:
        return path.read_text(encoding="utf-8")
    req = urllib.request.Request(LISTING_URL, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, context=_ssl_ctx(), timeout=30) as resp:
        html = resp.read().decode(resp.headers.get_content_charset() or "utf-8", errors="replace")
    CACHE.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")
    return html


def extract_rsc_teams(html: str) -> list[dict[str, Any]]:
    """Extract the embedded Next.js RSC team list from Pokebato's Singles listing HTML."""
    decoder = json.JSONDecoder()
    # Collect decoded __next_f payload strings
    chunks = re.findall(r'self\.__next_f\.push\(\[1,"((?:\\.|[^"\\])*)"\]\)', html)
    teams: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for raw in chunks:
        try:
            decoded = json.loads(f'"{raw}"')
        except json.JSONDecodeError:
            continue
        if '"members"' not in decoded:
            continue
        # Search for JSON arrays whose elements have "members" and "id"
        for m in re.finditer(r'\[\s*\{\s*"id"\s*:', decoded):
            try:
                obj, _ = decoder.raw_decode(decoded, m.start())
            except json.JSONDecodeError:
                continue
            if isinstance(obj, list):
                for item in obj:
                    if isinstance(item, dict) and isinstance(item.get("members"), list) and item.get("id"):
                        if item["id"] not in seen_ids:
                            seen_ids.add(item["id"])
                            teams.append(item)
    return teams


def _resolve_species(member: dict[str, Any], tables: dict[str, dict[str, str]], dex: dict[str, dict[str, Any]]) -> str:
    slug = str(member.get("name") or "").strip().lower()
    if slug in POKEAPI_SLUG_MAP:
        mapped = POKEAPI_SLUG_MAP[slug]
        if to_id(mapped) in dex:
            return dex[to_id(mapped)].get("name") or mapped
        return mapped
    # Strip -mega / -mega-x / -mega-y / -mega-z from PokeAPI slug (team sheet uses base species)
    base_slug = re.sub(r"-mega(?:-[xyz])?$", "", slug)
    if base_slug in POKEAPI_SLUG_MAP:
        mapped = POKEAPI_SLUG_MAP[base_slug]
        return dex.get(to_id(mapped), {}).get("name") or mapped
    if base_slug and to_id(base_slug) in dex:
        name = dex[to_id(base_slug)].get("name") or base_slug
        return "Floette-Eternal" if name == "Floette" else name
    name_ja = str(member.get("nameJa") or "").strip()
    if name_ja:
        return _species_name(name_ja, tables, dex)
    raise KeyError(f"species {slug!r} / {name_ja!r}")


def _resolve_mega_stone_for_species(
    item_ja: str,
    species_en: str,
    stone_table: dict[str, dict[str, str]],
) -> str | None:
    """Resolve shortened Japanese Champions Mega Stone names (e.g. カイリュナイト) using the known species."""
    m = re.fullmatch(r".+?ナイト([XYZ]?)", _norm(item_ja))
    if not m:
        return None
    letter = m.group(1).lower()
    sid = to_id(species_en)
    # Strip cosmetic/special suffixes like Eternal so Floette-Eternal -> floette -> floettite
    stem = re.sub(r"(?:eternal|alola|galar|hisui|paldea|male|female)$", "", sid) or sid
    best_name, best_score = None, 0
    for iid, name in stone_table.get("_stones", {}).items():
        if letter and not iid.endswith(letter):
            continue
        if not letter and iid[-1] in "xyz" and not iid.endswith("ite"):
            continue
        k = next((i for i, (a, b) in enumerate(zip(stem, iid)) if a != b), min(len(stem), len(iid)))
        if k > best_score:
            best_name, best_score = name, k
    return best_name if best_score >= 4 else None


def _resolve_item(
    held_item: Any,
    species_en: str,
    tables: dict[str, dict[str, str]],
    stone_table: dict[str, dict[str, str]],
) -> tuple[str | None, str | None]:
    """Return ``(item_en, unmapped_error)``."""
    if not isinstance(held_item, dict):
        return None, None
    item_ja = str(held_item.get("nameJa") or "").strip()
    if not item_ja or item_ja in ("なし", "-", "$undefined"):
        return None, None
    parsed = _item(item_ja, tables, stone_table)
    if parsed:
        return parsed, None
    if species_en:
        by_sp = _resolve_mega_stone_for_species(item_ja, species_en, stone_table)
        if by_sp:
            return by_sp, None
    return None, f"item {item_ja!r}"


def parse_pokesuku_team(
    raw_team: dict[str, Any],
    tables: dict[str, dict[str, str]],
    dex: dict[str, dict[str, Any]],
    stone_table: dict[str, dict[str, str]],
    cbd_species: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Convert one embedded Pokebato JSON team dict into six English Showdown sets + provenance."""
    cbd_species = cbd_species or {}
    sets: list[dict[str, Any]] = []
    unmapped: list[str] = []
    exact_mons = 0
    cbd_filled_mons = 0
    heuristic_filled_mons = 0

    for mem in raw_team.get("members") or []:
        if not isinstance(mem, dict):
            continue
        mon: dict[str, Any] = {"name_ja": str(mem.get("nameJa") or "")}
        try:
            mon["species"] = _resolve_species(mem, tables, dex)
        except KeyError as exc:
            unmapped.append(str(exc))
            mon["species"] = ""

        item_en, item_err = _resolve_item(mem.get("heldItem"), mon["species"], tables, stone_table)
        if item_en:
            mon["item"] = item_en
        elif item_err:
            unmapped.append(item_err)

        ab_obj = mem.get("ability")
        ab_ja = str(ab_obj.get("nameJa") or "").strip() if isinstance(ab_obj, dict) else ""
        if ab_ja and ab_ja != "$undefined":
            if _norm(ab_ja) in tables["abilities"]:
                mon["ability"] = tables["abilities"][_norm(ab_ja)]
            else:
                unmapped.append(f"ability {ab_ja!r}")

        # Swap listed Mega ability for the base species's first legal ability
        legal_abs = dex.get(to_id(mon.get("species", "")), {}).get("abilities") or []
        if (
            mon.get("ability")
            and legal_abs
            and to_id(mon["ability"]) not in [to_id(a) for a in legal_abs]
            and MEGA_STONE_RE.search(mon.get("item", ""))
        ):
            mon["mega_ability_listed"] = mon["ability"]
            mon["ability"] = _ability_name(to_id(legal_abs[0]), tables)

        mon["moves"] = []
        for mv in mem.get("moves") or []:
            mv_ja = str(mv.get("nameJa") or "").strip() if isinstance(mv, dict) else ""
            if not mv_ja:
                continue
            if _norm(mv_ja) in tables["moves"]:
                mon["moves"].append(tables["moves"][_norm(mv_ja)])
            else:
                unmapped.append(f"move {mv_ja!r}")

        nat_raw = str(mem.get("natureName") or "").strip()
        nat_en = NATURES_JA.get(_norm(nat_raw)) if nat_raw and nat_raw != "$undefined" else None
        pts_unknown = bool(mem.get("isPointsUnknown"))
        raw_pts = mem.get("points") if isinstance(mem.get("points"), dict) else {}
        evs: dict[str, int] = {}
        if not pts_unknown:
            for src_k, dst_k in STAT_KEY_MAP:
                val = int(raw_pts.get(src_k) or 0)
                if val > 0:
                    evs[dst_k] = val

        valid_exact = (
            not pts_unknown
            and nat_en is not None
            and bool(evs)
            and sum(evs.values()) <= 66
            and max(evs.values()) <= 32
        )
        if valid_exact:
            mon["nature"] = nat_en
            mon["evs"] = evs
            exact_mons += 1
        else:
            # Complete OTS / partial set from live CBD M-9 Singles spreads, falling back to heuristic SP
            cbd_hit = lookup_cbd_singles_spread(mon["species"], nat_en, cbd_species) if mon["species"] else None
            if cbd_hit is not None:
                sp_map, chosen_nat = cbd_hit
                mon["nature"] = nat_en or chosen_nat
                if not pts_unknown and evs and sum(evs.values()) <= 66 and max(evs.values()) <= 32:
                    mon["evs"] = evs
                else:
                    mon["evs"] = {dst_k: int(sp_map.get(k, 0)) for k, dst_k in (("hp", "HP"), ("atk", "Atk"), ("def", "Def"), ("spa", "SpA"), ("spd", "SpD"), ("spe", "Spe")) if int(sp_map.get(k, 0)) > 0}
                cbd_filled_mons += 1
            else:
                chosen_nat = nat_en or "Serious"
                mon["nature"] = chosen_nat
                sp_map = infer_champions_sp(mon["species"], chosen_nat, mon["moves"], dex)
                mon["evs"] = {dst_k: int(sp_map.get(k, 0)) for k, dst_k in (("hp", "HP"), ("atk", "Atk"), ("def", "Def"), ("spa", "SpA"), ("spd", "SpD"), ("spe", "Spe")) if int(sp_map.get(k, 0)) > 0}
                heuristic_filled_mons += 1
        sets.append(mon)

    reg_raw = str(raw_team.get("regulation") or "").strip().lower()
    reg_tag = reg_raw.replace("regulation-", "").upper() if reg_raw.startswith("regulation-") else reg_raw.upper()
    pub_raw = str(raw_team.get("publishedAt") or "").strip()
    date_m = re.search(r"(\d{4}-\d{2}-\d{2})", pub_raw)
    ach = raw_team.get("achievement") if isinstance(raw_team.get("achievement"), dict) else {}
    return {
        "id": str(raw_team.get("id") or ""),
        "format": str(raw_team.get("format") or ""),
        "regulation_tag": reg_tag,
        "season_tag": str(ach.get("seasonId") or ach.get("tournamentId") or ""),
        "rank": ach.get("rank") or ach.get("peakRank") or ach.get("tournamentPlace"),
        "author": str(raw_team.get("author") or raw_team.get("authorDisplayName") or ""),
        "based_on": str(raw_team.get("sourceUrl") or ""),
        "date": date_m.group(1) if date_m else "",
        "exact_ev_mons": exact_mons,
        "cbd_filled_mons": cbd_filled_mons,
        "heuristic_filled_mons": heuristic_filled_mons,
        "sets": sets,
        "unmapped": unmapped,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="re-download Pokebato Singles listing")
    ap.add_argument("--cbd-cache", type=Path, default=DEFAULT_CBD_CACHE)
    ap.add_argument("--out-teams", type=Path, default=DEFAULT_OUT_TEAMS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    tables = _lookup_tables()
    dex = load_dex_lookup()
    stone_table = _mega_stone_table(tables)

    cbd_species: dict[str, dict[str, Any]] = {}
    if args.cbd_cache.is_file():
        cbd_species = json.loads(args.cbd_cache.read_text(encoding="utf-8")).get("species") or {}
        print(f"[pokesuku] Loaded {len(cbd_species)} CBD M-9 Singles species for OTS spread completion", flush=True)

    html = _fetch_listing(args.refresh)
    raw_teams = extract_rsc_teams(html)
    print(f"[pokesuku] Extracted {len(raw_teams)} embedded teams from {LISTING_URL}", flush=True)

    parsed_teams: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for raw in raw_teams:
        parsed = parse_pokesuku_team(raw, tables, dex, stone_table, cbd_species)
        parsed["source_url"] = f"https://www.pokesuku.com/champions/teams/{parsed['id']}"
        parsed_teams.append(parsed)
        if parsed["format"] == "singles" and len(parsed["sets"]) == 6 and not parsed["unmapped"]:
            inputs.append({"idx": len(parsed_teams) - 1, "export": to_export(parsed["sets"])})

    results = {r["idx"]: r for r in validate_batch_showdown(inputs, showdown_engine_root(), FORMAT_ID)} if inputs else {}
    exports = {x["idx"]: x["export"] for x in inputs}
    pk = load_pikapro()

    teams: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_packed: set[str] = set()
    args.out_teams.mkdir(parents=True, exist_ok=True)
    for stale in args.out_teams.glob("pokesuku_*.txt"):
        stale.unlink()

    for i, parsed in enumerate(parsed_teams):
        res = results.get(i)
        reason = None
        if parsed["format"] != "singles":
            reason = [f"format {parsed['format']!r}"]
        elif len(parsed["sets"]) != 6:
            reason = [f"parsed {len(parsed['sets'])} sets"]
        elif parsed["unmapped"]:
            reason = [f"unmapped {u}" for u in parsed["unmapped"]]
        elif res is None or not res["ok"]:
            reason = res["problems"] if res else ["not validated"]
        else:
            pk_errs = pk.validate(res["packed_team"], FORMAT_ID)
            if pk_errs:
                reason = [f"pikapro: {e}" for e in pk_errs]
        if reason is None and res["packed_team"] in seen_packed:
            reason = ["exact duplicate"]
        if reason is not None:
            rejected.append({
                "id": parsed["id"],
                "source_url": parsed["source_url"],
                "regulation_tag": parsed["regulation_tag"],
                "problems": reason,
            })
            continue

        seen_packed.add(res["packed_team"])
        exact_n = parsed["exact_ev_mons"]
        if exact_n == 6:
            cohort = "pokesuku_exact_human"
            spread_prov = "published_exact_6of6"
        elif exact_n > 0:
            cohort = "pokesuku_exact_human"
            spread_prov = f"published_partial_{exact_n}of6"
        else:
            cohort = "pokesuku_ots_human"
            spread_prov = "cbd_m9_spread_for_ots" if parsed["cbd_filled_mons"] >= 4 else "ots_nature_sp"

        slug = re.sub(r"[^a-z0-9]+", "", parsed["id"].lower())[:20]
        team_id = f"pokesuku_{len(teams) + 1:03d}_{slug}"
        fname = f"{team_id}.txt"
        (args.out_teams / fname).write_text(exports[i], encoding="utf-8", newline="\n")
        teams.append({
            "team_id": team_id,
            "family_id": family_hash(res["species_ids_sorted"]),
            "set_sha256": hashlib.sha256(res["packed_team"].encode("utf-8")).hexdigest(),
            "cohort": cohort,
            "source": "pokesuku_champions_singles",
            "source_url": parsed["source_url"],
            "based_on": parsed["based_on"],
            "author": parsed["author"],
            "regulation_tag": parsed["regulation_tag"],
            "season_tag": parsed["season_tag"],
            "rank": parsed["rank"],
            "date": parsed["date"],
            "spread_provenance": spread_prov,
            "exact_ev_mons": exact_n,
            "cbd_filled_mons": parsed["cbd_filled_mons"],
            "species": res["species"],
            "species_ids_sorted": res["species_ids_sorted"],
            "packed_team": res["packed_team"],
            "file": f"teams/{args.out_teams.name}/{fname}",
        })

    payload = {
        "schema": "md-singles-pokesuku-teams-v1",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "source": LISTING_URL,
        "permission_check": (
            "2026-12-09: robots.txt has Allow: / (disallowing only /api/, /my-pokemon, /login, /register, "
            "/admin); no anti-scraping terms found; fetched via 1 GET to listing page; each build cites "
            "its original player post (based_on)."
        ),
        "usage": "training (family-disjoint from evaluation panels via scripts/build_singles_roster_v3.py)",
        "teams_seen": len(raw_teams),
        "team_count": len(teams),
        "unique_families": len({t["family_id"] for t in teams}),
        "by_cohort": dict(Counter(t["cohort"] for t in teams)),
        "by_regulation_tag": dict(Counter(t["regulation_tag"] for t in teams)),
        "by_spread_provenance": dict(Counter(t["spread_provenance"] for t in teams)),
        "rejected_count": len(rejected),
        "rejection_reasons_top": Counter(r["problems"][0] for r in rejected).most_common(10),
        "rejected": rejected,
        "teams": teams,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[pokesuku] {len(teams)} valid teams ({payload['unique_families']} families) "
        f"{payload['by_cohort']} -> {args.out_json.relative_to(ROOT)}; {len(rejected)} rejected",
        flush=True,
    )
    for reason, n in payload["rejection_reasons_top"]:
        print(f"  {n:3d} x {reason}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
