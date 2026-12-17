"""Fetch player Champions Singles (BSS) OTS teams from the Limitless TCG public API.

Uses the same public ``play.limitlesstcg.com/api`` endpoints Doubles already uses in
``scripts/fetch_md_competitive_teams.py`` (under ``game=VGC``, since ``game=BSS`` on Limitless is
the Battle Spirits Saga TCG).

Filtering & normalization:
  - Matches explicit Champions Singles tournaments since ``--since-date`` (default ``2026-04-01``,
    Pokémon Champions launch), excluding Monotype Doubles (``Single Type``), single-elimination
    bracket tags, Scarlet/Violet formats (``SV*``), and 3-player VGC Doubles team tours (``3v3``).
  - Applies a per-team Doubles-moveset guard: drops any individual decklist containing Doubles-only
    moves (Follow Me, Rage Powder, Wide Guard, Helping Hand, Quick Guard, Ally Switch, After You,
    Instruct, Decorate, Spotlight, Coaching, Heal Pulse, Floral Healing) or >= 3 Pokémon carrying
    Protect/Detect.
  - Completes OTS Stat Points (and missing natures on early-season tournaments) from live Season M-9
    ``championsbattledata.com`` Singles spreads when available, falling back to ``infer_champions_sp``.
  - Validates every team on BOTH pinned Showdown ``TeamValidator(REGULATION.singles_format)`` and
    ``pikapro.validate``.

Outputs:
  - ``teams/<slug>_singles_limitless/*.txt``
  - ``data/<slug>/<compact>_singles_limitless_teams.json``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.fetch_md_competitive_teams import (  # noqa: E402
    _limitless_mon_to_export,
    clean_and_enrich_export,
    family_hash,
    format_ev_line,
    http_get_json,
    infer_champions_sp,
    load_dex_lookup,
    to_id,
    validate_batch_showdown,
)
from scripts.fetch_md_singles_teams import lookup_cbd_singles_spread  # noqa: E402
from src.doubles.selfplay.common import showdown_engine_root  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402

FORMAT_ID = REGULATION.singles_format
CACHE_DIR = ROOT / "build/limitless_singles_cache"
DEFAULT_CBD_CACHE = ROOT / "build/cbd_m9_singles_expanded_cache.json"
DEFAULT_OUT_TEAMS = ROOT / f"teams/{REGULATION.slug}_singles_limitless"
DEFAULT_OUT_JSON = ROOT / f"data/{REGULATION.slug}/{REGULATION.compact}_singles_limitless_teams.json"

SINGLES_TOUR_INCLUDE_RE = re.compile(
    r"(?:\bsingles\b|\bsingle\s+battle\b|\bbss\b|battle\s+stadium\s+singles|シングル)",
    re.IGNORECASE,
)
SINGLES_TOUR_EXCLUDE_RE = re.compile(
    r"(?:single\s+type|single\s+elim|scarlet|violet|doubles|vgc\s*doubles)",
    re.IGNORECASE,
)
EXCLUDED_FORMATS = frozenset({"SVA", "SVB", "SVC", "SVD", "SVE", "SVF", "SVG", "SVH", "SVI", "VGC22", "VGC23", "23S1", "23S2", "23S3"})

DOUBLES_ONLY_MOVES = frozenset({
    "followme", "ragepowder", "wideguard", "helpinghand", "quickguard",
    "allyswitch", "afteryou", "instruct", "decorate", "spotlight",
    "coaching", "healpulse", "floralhealing", "matblock",
})
PROTECT_LIKE_MOVES = frozenset({"protect", "detect"})

# Occasional localized item names / typos seen on early Limitless Champions Singles sheets
EXTRA_ITEM_FIXES: dict[str, str] = {
    "baccacedro": "Sitrus Berry",
    "focalnastro": "Focus Sash",
    "stolascelta": "Choice Scarf",
    "rapidartiglio": "Quick Claw",
    "avanzi": "Leftovers",
    "assorbisfera": "Life Orb",
    "baccaprugna": "Lum Berry",
    "lucarite": "Lucarionite",
    "glimmorite": "Glimmoranite",
}


def is_champions_singles_tournament(tour: dict[str, Any]) -> bool:
    """True when a Limitless VGC-category tournament is explicitly a Champions Singles event."""
    name = str(tour.get("name") or "")
    fmt = str(tour.get("format") or "").strip().upper()
    if fmt in EXCLUDED_FORMATS:
        return False
    if not SINGLES_TOUR_INCLUDE_RE.search(name):
        return False
    if SINGLES_TOUR_EXCLUDE_RE.search(name):
        return False
    return True


def is_doubles_style_decklist(decklist: list[dict[str, Any]]) -> tuple[bool, str | None]:
    """Detect VGC Doubles submissions accidentally entered into a Singles bracket."""
    protect_mons = 0
    for mon in decklist:
        moves = [to_id(a) for a in (mon.get("attacks") or mon.get("moves") or []) if a]
        doubles_hit = sorted(set(moves) & DOUBLES_ONLY_MOVES)
        if doubles_hit:
            return True, f"doubles_only_move:{doubles_hit[0]}"
        if set(moves) & PROTECT_LIKE_MOVES:
            protect_mons += 1
    if protect_mons >= 3:
        return True, f"too_many_protect_mons:{protect_mons}"
    return False, None


def limitless_decklist_to_singles_export(
    decklist: list[dict[str, Any]],
    dex: dict[str, dict[str, Any]],
    cbd_species: dict[str, dict[str, Any]],
) -> tuple[str, int, int]:
    """Convert a 6-mon Limitless OTS decklist into Showdown export with CBD M-9 Singles spreads."""
    blocks: list[str] = []
    cbd_used = 0
    heur_used = 0
    for raw_mon in decklist:
        mon = dict(raw_mon)
        # Fix localized item names before delegating to the shared normalizer
        raw_item = str(mon.get("item") or "").strip()
        fixed_item = EXTRA_ITEM_FIXES.get(to_id(raw_item))
        if fixed_item:
            mon["item"] = fixed_item
        raw_nature = str(mon.get("nature") or "").strip()
        has_nature = bool(raw_nature and raw_nature.lower() not in ("none", "null", "unknown"))
        if not has_nature:
            mon["nature"] = "Serious"

        base_block = _limitless_mon_to_export(mon)
        lines = base_block.splitlines()
        header = lines[0]
        sp_name = header.split("@", 1)[0].strip()
        moves = [ln[2:].strip() for ln in lines if ln.startswith("- ")]
        pref_nat = raw_nature if has_nature else None
        cbd_hit = lookup_cbd_singles_spread(sp_name, pref_nat, cbd_species)
        if cbd_hit is not None:
            sp_map, nat = cbd_hit
            cbd_used += 1
        else:
            nat = pref_nat or "Serious"
            sp_map = infer_champions_sp(sp_name, nat, moves, dex)
            heur_used += 1

        # Rewrite nature line and insert EVs line cleanly before nature
        out_lines: list[str] = []
        inserted_ev = False
        for ln in lines:
            if ln.endswith(" Nature"):
                out_lines.append(format_ev_line(sp_map))
                out_lines.append(f"{nat} Nature")
                inserted_ev = True
            else:
                out_lines.append(ln)
        if not inserted_ev:
            out_lines.insert(min(3, len(out_lines)), format_ev_line(sp_map))
        blocks.append("\n".join(out_lines))
    return "\n\n".join(blocks) + "\n", cbd_used, heur_used


def _cached_json(url: str, cache_path: Path, *, refresh: bool, delay_s: float) -> Any:
    if cache_path.is_file() and not refresh:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    if delay_s > 0:
        time.sleep(delay_s)
    data = http_get_json(url, timeout=30.0)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--since-date", default="2026-04-01", help="earliest tournament date (YYYY-MM-DD)")
    ap.add_argument("--max-pages", type=int, default=50)
    ap.add_argument("--delay", type=float, default=0.15)
    ap.add_argument("--refresh", action="store_true", help="re-download tournament listings and standings")
    ap.add_argument("--cbd-cache", type=Path, default=DEFAULT_CBD_CACHE)
    ap.add_argument("--out-teams", type=Path, default=DEFAULT_OUT_TEAMS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    args = ap.parse_args()

    dex = load_dex_lookup()
    cbd_species: dict[str, dict[str, Any]] = {}
    if args.cbd_cache.is_file():
        cbd_species = json.loads(args.cbd_cache.read_text(encoding="utf-8")).get("species") or {}
        print(f"[limitless-singles] Loaded {len(cbd_species)} CBD M-9 Singles species for OTS spreads", flush=True)

    matched_tours: list[dict[str, Any]] = []
    seen_tids: set[str] = set()
    for page in range(1, args.max_pages + 1):
        url = f"https://play.limitlesstcg.com/api/tournaments?game=VGC&limit=100&page={page}"
        # Always refresh page 1..2 unless cached and not --refresh; cache older historical pages
        tours = _cached_json(url, CACHE_DIR / f"vgc_list_p{page:02d}.json", refresh=args.refresh or page <= 2, delay_s=args.delay)
        if not isinstance(tours, list) or not tours:
            break
        for t in tours:
            tid = str(t.get("id") or "")
            if not tid or tid in seen_tids:
                continue
            seen_tids.add(tid)
            if is_champions_singles_tournament(t):
                matched_tours.append(t)
        oldest = str(tours[-1].get("date") or "")[:10]
        if oldest and oldest < args.since_date:
            break

    print(f"[limitless-singles] Matched {len(matched_tours)} Champions Singles tournaments since {args.since_date}", flush=True)

    raw_cands: list[dict[str, Any]] = []
    tour_summaries: list[dict[str, Any]] = []
    doubles_filtered: list[dict[str, Any]] = []

    for t in matched_tours:
        tid = str(t["id"])
        st_url = f"https://play.limitlesstcg.com/api/tournaments/{tid}/standings"
        standings = _cached_json(st_url, CACHE_DIR / f"standings_{tid}.json", refresh=args.refresh, delay_s=args.delay)
        extracted = 0
        filtered_out = 0
        if isinstance(standings, list):
            for rank_idx, row in enumerate(standings, start=1):
                dl = row.get("decklist")
                if not isinstance(dl, list) or len(dl) != 6:
                    continue
                is_doub, reason = is_doubles_style_decklist(dl)
                if is_doub:
                    filtered_out += 1
                    doubles_filtered.append({
                        "tournament_id": tid,
                        "tournament": t.get("name"),
                        "player": row.get("name"),
                        "reason": reason,
                    })
                    continue
                export_raw, cbd_n, heur_n = limitless_decklist_to_singles_export(dl, dex, cbd_species)
                norm_export, _, _ = clean_and_enrich_export(export_raw, dex)
                player = str(row.get("name") or f"player_{rank_idx}")
                placing = row.get("placing", rank_idx)
                raw_cands.append({
                    "tournament_id": tid,
                    "tournament": str(t.get("name") or tid),
                    "format_tag": str(t.get("format") or ""),
                    "date": str(t.get("date") or "")[:10],
                    "player": player,
                    "placing": placing,
                    "source_url": f"https://play.limitlesstcg.com/tournament/{tid}/standings",
                    "cbd_filled_mons": cbd_n,
                    "heuristic_filled_mons": heur_n,
                    "export": norm_export,
                })
                extracted += 1
        tour_summaries.append({
            "id": tid,
            "name": t.get("name"),
            "format": t.get("format"),
            "date": str(t.get("date") or "")[:10],
            "players": t.get("players"),
            "singles_kept": extracted,
            "doubles_filtered": filtered_out,
        })

    print(
        f"[limitless-singles] Validating {len(raw_cands)} candidates "
        f"(filtered {len(doubles_filtered)} Doubles-style submissions) on Showdown ({FORMAT_ID}) + pikapro...",
        flush=True,
    )
    batch_inputs = [{"idx": i, "export": c["export"]} for i, c in enumerate(raw_cands)]
    results = {r["idx"]: r for r in validate_batch_showdown(batch_inputs, showdown_engine_root(), FORMAT_ID)} if batch_inputs else {}
    pk = load_pikapro()

    teams: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_packed: set[str] = set()
    args.out_teams.mkdir(parents=True, exist_ok=True)
    for stale in args.out_teams.glob("lim_bss_*.txt"):
        stale.unlink()

    for i, cand in enumerate(raw_cands):
        res = results.get(i)
        problems = None
        if not res or not res.get("ok"):
            problems = res["problems"] if res else ["not validated"]
        else:
            pk_errs = pk.validate(res["packed_team"], FORMAT_ID)
            if pk_errs:
                problems = [f"pikapro: {e}" for e in pk_errs]
        if problems is None and res["packed_team"] in seen_packed:
            problems = ["exact duplicate"]
        if problems is not None:
            rejected.append({
                "tournament_id": cand["tournament_id"],
                "player": cand["player"],
                "problems": problems,
            })
            continue
        seen_packed.add(res["packed_team"])
        is_current = bool(re.search(rf"\b{re.escape(REGULATION.display)}\b|\b{re.escape(REGULATION.code)}\b", f"{cand['tournament']} {cand['format_tag']}", re.I))
        cohort = "limitless_md_singles_ots" if is_current else "limitless_singles_ots"
        safe_player = re.sub(r"[^a-z0-9]+", "_", cand["player"].lower()).strip("_")[:20] or "player"
        team_id = f"lim_bss_{len(teams) + 1:04d}_{cand['tournament_id'][:8]}_{safe_player}"
        fname = f"{team_id}.txt"
        (args.out_teams / fname).write_text(cand["export"], encoding="utf-8", newline="\n")
        teams.append({
            "team_id": team_id,
            "family_id": family_hash(res["species_ids_sorted"]),
            "set_sha256": hashlib.sha256(res["packed_team"].encode("utf-8")).hexdigest(),
            "cohort": cohort,
            "source": "limitless_singles_api",
            "source_url": cand["source_url"],
            "tournament_id": cand["tournament_id"],
            "tournament": cand["tournament"],
            "regulation_tag": cand["format_tag"],
            "player": cand["player"],
            "placing": cand["placing"],
            "date": cand["date"],
            "spread_provenance": "cbd_m9_spread_for_ots" if cand["cbd_filled_mons"] >= 4 else "ots_nature_sp",
            "cbd_filled_mons": cand["cbd_filled_mons"],
            "species": res["species"],
            "species_ids_sorted": res["species_ids_sorted"],
            "packed_team": res["packed_team"],
            "file": f"teams/{args.out_teams.name}/{fname}",
        })

    payload = {
        "schema": "md-singles-limitless-teams-v1",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "source": "https://play.limitlesstcg.com/api/tournaments?game=VGC",
        "permission_check": "Public Limitless TCG tournament API (same source already used by Doubles fetch_md_competitive_teams.py).",
        "tournaments_matched": tour_summaries,
        "doubles_filtered_count": len(doubles_filtered),
        "doubles_filtered_reasons": Counter(d["reason"] for d in doubles_filtered).most_common(10),
        "team_count": len(teams),
        "unique_families": len({t["family_id"] for t in teams}),
        "by_cohort": dict(Counter(t["cohort"] for t in teams)),
        "by_spread_provenance": dict(Counter(t["spread_provenance"] for t in teams)),
        "rejected_count": len(rejected),
        "rejection_reasons_top": Counter(r["problems"][0] for r in rejected).most_common(12),
        "rejected": rejected[:50],
        "teams": teams,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[limitless-singles] {len(teams)} valid teams ({payload['unique_families']} families) "
        f"{payload['by_cohort']} -> {args.out_json.relative_to(ROOT)}; {len(rejected)} rejected",
        flush=True,
    )
    for reason, n in payload["rejection_reasons_top"]:
        print(f"  {n:3d} x {reason}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
