"""Fetch live Champions Battle Data Singles sets across all available species and synthesize M-D teams.

Unlike the v1 builder (``scripts/fetch_md_singles_teams.py``), which hardcoded 60 species (capped at 56)
and missed much of the live Season M-9 Singles Top-50 plus uncovered human-panel species (Gliscor,
Sharpedo, Regice), this script fetches every legal Current/Singles species from ``championsbattledata.com``
(288 species as of Dec 9, 2026), caches them in ``build/cbd_m9_singles_expanded_cache.json`` (also reused
to complete OTS spreads for Pokebato and Limitless Singles teams), and synthesizes a high-coverage
teammate-graph pool strictly validated on pinned Showdown and ``pikapro``.

Leaves all v1/v2 corpus and split files untouched. Outputs:
  - ``build/cbd_m9_singles_expanded_cache.json``
  - ``teams/<slug>_singles_cbd_expanded/*.txt``
  - ``data/<slug>/<compact>_singles_cbd_expanded_teams.json``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.fetch_md_competitive_teams import (  # noqa: E402
    MD_NEWCOMER_ITEMS,
    MD_NEWCOMER_MOVES,
    MD_NEWCOMER_SPECIES,
    clean_and_enrich_export,
    family_hash,
    format_ev_line,
    load_dex_lookup,
    to_id,
    validate_batch_showdown,
)
from scripts.fetch_md_singles_teams import (  # noqa: E402
    M9_SINGLES_CORE_SPECIES,
    fetch_cbd_m9_singles_sets,
)
from src.doubles.selfplay.common import showdown_engine_root  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402

FORMAT_ID = REGULATION.singles_format
DEFAULT_CACHE = ROOT / "build/cbd_m9_singles_expanded_cache.json"
DEFAULT_OUT_TEAMS = ROOT / f"teams/{REGULATION.slug}_singles_cbd_expanded"
DEFAULT_OUT_JSON = ROOT / f"data/{REGULATION.slug}/{REGULATION.compact}_singles_cbd_expanded_teams.json"

# Species specifically noted as missing/rare in roster v2 vs held-out human M-D panel.
COVERAGE_PRIORITY_SPECIES = (
    "gliscor", "sharpedo", "regice", "meowscarada", "basculegion", "zangoose",
    "metagross", "rotomheat", "ninetalesalola", "goodrahisui", "umbreon", "porygonz",
    "indeedee", "slowkinggalar", "staraptor", "ceruledge", "froslass", "sneasler",
    "vivillon", "meganium", "floetteeternal", "toxapex", "cinderace", "regidrago",
)


def _base_dex_entry(sid: str, dex: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    info = dex.get(to_id(sid))
    if not info:
        return None
    sp_name = str(info.get("name") or sid)
    if info.get("baseSpecies") and "-Mega" in sp_name:
        base_id = to_id(info["baseSpecies"])
        if base_id in dex:
            return dex[base_id]
    return info


def _build_mon_block(
    sid: str,
    entry: dict[str, Any],
    dex: dict[str, dict[str, Any]],
    used_items: set[str],
    variant_idx: int,
) -> tuple[str, str] | None:
    """Build one legal Singles mon block from real Season M-9 in-game spread/item/move data."""
    dex_info = _base_dex_entry(sid, dex)
    if not dex_info:
        return None
    sp_name = str(dex_info.get("name") or sid)
    base_id = to_id(sp_name)
    if base_id == "floette":
        sp_name = "Floette-Eternal"
        dex_info = dex.get("floetteeternal", dex_info)
        base_id = "floetteeternal"

    spreads = [
        s for s in (entry.get("spreads") or [])
        if isinstance(s, dict) and isinstance(s.get("points"), dict)
    ]
    legal_spreads: list[tuple[dict[str, int], str]] = []
    raw_natures = [
        str(n.get("name")).strip()
        for n in (entry.get("natures") or [])
        if isinstance(n, dict) and n.get("name")
    ]
    for s in spreads:
        pts = {k: int(v) for k, v in s["points"].items() if int(v) > 0}
        if not pts or sum(pts.values()) > 66 or any(v > 32 for v in pts.values()):
            continue
        nat = str(s.get("nature") or "").strip() or (raw_natures[variant_idx % min(len(raw_natures), 3)] if raw_natures else "")
        if nat:
            legal_spreads.append((pts, nat))
    if not legal_spreads:
        return None
    pts, nature = legal_spreads[variant_idx % min(len(legal_spreads), 4)]

    # Pick an unused item from real in-game M-9 Singles items
    raw_items = [str(x.get("name")).strip() for x in (entry.get("items") or []) if isinstance(x, dict) and x.get("name")]
    item_order = list(raw_items)
    if variant_idx > 0 and len(item_order) > 1:
        rot = variant_idx % min(len(item_order), 4)
        item_order = item_order[rot:] + item_order[:rot]
    chosen_item = ""
    for it in item_order:
        it_id = to_id(it)
        if not it_id or it_id in ("none", "noitem"):
            continue
        if it_id not in used_items:
            chosen_item = it
            used_items.add(it_id)
            break

    # Legal base ability
    raw_abs = dex_info.get("abilities")
    legal_abs = list(raw_abs.values()) if isinstance(raw_abs, dict) else (list(raw_abs) if isinstance(raw_abs, list) else [])
    legal_ab_ids = {to_id(a): a for a in legal_abs if a}
    cbd_abs = [str(x.get("name")).strip() for x in (entry.get("abilities") or []) if isinstance(x, dict) and x.get("name")]
    chosen_ab = next((legal_ab_ids[to_id(a)] for a in cbd_abs if to_id(a) in legal_ab_ids), legal_abs[0] if legal_abs else "")

    raw_moves = [str(x.get("name")).strip() for x in (entry.get("moves") or []) if isinstance(x, dict) and x.get("name")]
    uniq_moves: list[str] = []
    seen_mv: set[str] = set()
    for mv in raw_moves:
        mid = to_id(mv)
        if mid and mid not in seen_mv:
            uniq_moves.append(mv)
            seen_mv.add(mid)
    if len(uniq_moves) < 4:
        return None
    if variant_idx == 0 or len(uniq_moves) <= 4:
        chosen_moves = uniq_moves[:4]
    else:
        pool = uniq_moves[: min(len(uniq_moves), 8)]
        chosen_moves = list(pool[:3]) + [pool[3 + (variant_idx % (len(pool) - 3))]]

    header = f"{sp_name} @ {chosen_item}" if chosen_item else sp_name
    lines = [header]
    if chosen_ab:
        lines.append(f"Ability: {chosen_ab}")
    lines.append("Level: 50")
    lines.append(format_ev_line(pts))
    lines.append(f"{nature} Nature")
    for mv in chosen_moves[:4]:
        lines.append(f"- {mv}")
    return "\n".join(lines), base_id


def synthesize_expanded_singles_teams(
    cbd_species: dict[str, dict[str, Any]],
    dex: dict[str, dict[str, Any]],
    *,
    count: int = 360,
    seed: int = 2026120901,
) -> list[dict[str, Any]]:
    """Assemble diverse Singles teams covering every legal M-9 species via real teammate graphs."""
    rng = random.Random(seed)
    # Deduplicate CBD entries that collapse to the same base species (keep highest-data entry)
    by_base: dict[str, str] = {}
    for sid, d in cbd_species.items():
        if not d.get("spreads") or len(d.get("moves") or []) < 4:
            continue
        info = _base_dex_entry(sid, dex)
        if not info:
            continue
        base_id = to_id(info.get("name") or sid)
        if base_id == "floette":
            base_id = "floetteeternal"
        # Prefer exact base id entry over mega-keyed entry when both exist
        if base_id not in by_base or sid == base_id:
            by_base[base_id] = sid

    avail = list(by_base.values())
    if len(avail) < 6:
        return []

    # Priority anchor ordering: missing human-panel / top-50 newcomers -> core -> remaining legal species
    prio_rank: dict[str, int] = {}
    for i, sp in enumerate(COVERAGE_PRIORITY_SPECIES):
        prio_rank[sp] = i
    offset = len(COVERAGE_PRIORITY_SPECIES)
    for i, sp in enumerate(M9_SINGLES_CORE_SPECIES):
        prio_rank.setdefault(sp, offset + i)
    offset += len(M9_SINGLES_CORE_SPECIES)
    for i, sp in enumerate(sorted(avail)):
        prio_rank.setdefault(sp, offset + i)

    anchors = sorted(avail, key=lambda s: (prio_rank.get(s, 9999), s))
    # High-usage meta pool for realistic teammates when a niche species has sparse teammate links
    core_avail = [s for s in M9_SINGLES_CORE_SPECIES if s in cbd_species and s in set(avail)][:60] or avail

    avail_set = set(avail)
    out: list[dict[str, Any]] = []
    seen_fams: set[str] = set()
    attempts = 0
    max_attempts = max(count * 16, len(anchors) * 8)

    while len(out) < count and attempts < max_attempts:
        attempts += 1
        # Cycle through EVERY available species as anchor so long-tail species get covered too
        anchor = anchors[(attempts - 1) % len(anchors)]
        team_sids = [anchor]
        team_bases = {to_id((_base_dex_entry(anchor, dex) or {}).get("name") or anchor)}

        for _step in range(30):
            if len(team_sids) >= 6:
                break
            cur = cbd_species.get(rng.choice(team_sids), {})
            mates: list[str] = []
            for tm in (cur.get("teammates") or []):
                if isinstance(tm, str) and tm.strip():
                    mates.append(to_id(tm))
                elif isinstance(tm, dict):
                    mates.append(to_id(tm.get("showdown_id") or tm.get("name") or ""))
            norm_mates: list[str] = []
            for m in mates:
                cand_sid = None
                if m in avail_set:
                    cand_sid = m
                else:
                    base_m = re.sub(r"mega[xyz]?$", "", m)
                    if base_m in by_base:
                        cand_sid = by_base[base_m]
                    elif base_m in avail_set:
                        cand_sid = base_m
                if not cand_sid:
                    continue
                b_id = to_id((_base_dex_entry(cand_sid, dex) or {}).get("name") or cand_sid)
                if b_id not in team_bases and cand_sid not in team_sids:
                    norm_mates.append(cand_sid)
            if norm_mates:
                pick = rng.choice(norm_mates[: min(len(norm_mates), 10)])
            else:
                # 75% draw from realistic meta core, 25% draw from full available pool
                pool = core_avail if rng.random() < 0.75 else avail
                rem = [
                    s for s in pool
                    if s not in team_sids
                    and to_id((_base_dex_entry(s, dex) or {}).get("name") or s) not in team_bases
                ]
                if not rem:
                    rem = [
                        s for s in avail
                        if s not in team_sids
                        and to_id((_base_dex_entry(s, dex) or {}).get("name") or s) not in team_bases
                    ]
                if not rem:
                    break
                pick = rng.choice(rem)
            team_sids.append(pick)
            team_bases.add(to_id((_base_dex_entry(pick, dex) or {}).get("name") or pick))

        if len(team_sids) != 6:
            continue

        used_items: set[str] = set()
        blocks: list[str] = []
        base_ids: list[str] = []
        ok = True
        for slot_i, sid in enumerate(team_sids):
            built = _build_mon_block(sid, cbd_species[sid], dex, used_items, (attempts + slot_i) % 4)
            if built is None:
                ok = False
                break
            blk, bsp = built
            if bsp in base_ids:
                ok = False
                break
            blocks.append(blk)
            base_ids.append(bsp)
        if not ok or len(blocks) != 6:
            continue
        fam = family_hash(base_ids)
        if fam in seen_fams:
            continue
        seen_fams.add(fam)
        out.append({
            "source": "cbd_m9_singles_expanded",
            "source_id": f"cbd_m9x_{len(out) + 1:04d}_{anchor}",
            "source_url": "https://championsbattledata.com",
            "title": f"Season M9 Expanded Singles Teammate Core ({anchor})",
            "raw_export": "\n\n".join(blocks) + "\n",
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--out-teams", type=Path, default=DEFAULT_OUT_TEAMS)
    ap.add_argument("--out-json", type=Path, default=DEFAULT_OUT_JSON)
    ap.add_argument("--max-species", type=int, default=0, help="0 = fetch all available Current/Singles species")
    ap.add_argument("--count", type=int, default=360, help="number of expanded teammate-graph teams to synthesize")
    ap.add_argument("--delay", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=2026120901)
    ap.add_argument("--refresh", action="store_true", help="re-download all species from championsbattledata.com")
    ap.add_argument("--cache-only", action="store_true", help="only fetch/refresh the species cache, skip team synthesis")
    args = ap.parse_args()

    dex = load_dex_lookup()
    print("[cbd-expanded] Fetching live Season M-9 Singles sets across all available species...", flush=True)
    cbd_species, prov = fetch_cbd_m9_singles_sets(
        args.cache,
        dex,
        max_species=args.max_species,
        include_all_species=True,
        delay_s=args.delay,
        refresh=args.refresh,
    )
    usable_species = [sid for sid, d in cbd_species.items() if d.get("spreads") and len(d.get("moves") or []) >= 4]
    print(f"[cbd-expanded] Cached {len(cbd_species)} species ({len(usable_species)} with spreads+4 moves)", flush=True)
    if args.cache_only:
        return 0

    raw_cands = synthesize_expanded_singles_teams(cbd_species, dex, count=args.count, seed=args.seed)
    print(f"[cbd-expanded] Synthesized {len(raw_cands)} candidates; validating on Showdown ({FORMAT_ID}) + pikapro...", flush=True)

    batch_inputs = []
    exports: list[str] = []
    for idx, cand in enumerate(raw_cands):
        norm_export, _, _ = clean_and_enrich_export(cand["raw_export"], dex)
        exports.append(norm_export)
        batch_inputs.append({"idx": idx, "export": norm_export})

    val_results = {r["idx"]: r for r in validate_batch_showdown(batch_inputs, showdown_engine_root(), FORMAT_ID)}
    pk = load_pikapro()

    teams: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    seen_packed: set[str] = set()
    args.out_teams.mkdir(parents=True, exist_ok=True)
    for stale in args.out_teams.glob("cbd_m9x_*.txt"):
        stale.unlink()

    date_str = str(prov.get("fetched_at") or datetime.now(timezone.utc).isoformat())[:10]
    for i, cand in enumerate(raw_cands):
        res = val_results.get(i)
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
            rejected.append({"source_id": cand["source_id"], "problems": problems})
            continue
        seen_packed.add(res["packed_team"])
        team_id = f"cbd_m9x_{len(teams) + 1:04d}_{cand['source_id'].split('_', 3)[-1][:24]}"
        fname = f"{team_id}.txt"
        (args.out_teams / fname).write_text(exports[i], encoding="utf-8", newline="\n")
        highlights_species = sorted(set(res["species_ids_sorted"]) & MD_NEWCOMER_SPECIES)
        highlights_items = sorted(set(res["item_ids"]) & MD_NEWCOMER_ITEMS)
        highlights_moves = sorted(set(res["move_ids"]) & MD_NEWCOMER_MOVES)
        teams.append({
            "team_id": team_id,
            "family_id": family_hash(res["species_ids_sorted"]),
            "set_sha256": hashlib.sha256(res["packed_team"].encode("utf-8")).hexdigest(),
            "cohort": "cbd_m9_expanded_synthetic",
            "source": "cbd_m9_singles_expanded",
            "source_url": "https://championsbattledata.com",
            "date": date_str,
            "title": cand["title"],
            "spread_provenance": "cbd_m9_in_game_spreads",
            "moves_provenance": "cbd_m9_top_usage",
            "species": res["species"],
            "species_ids_sorted": res["species_ids_sorted"],
            "has_md_newcomer": bool(highlights_species or highlights_items or highlights_moves),
            "packed_team": res["packed_team"],
            "file": f"teams/{args.out_teams.name}/{fname}",
        })

    distinct_species = sorted({sp for t in teams for sp in t["species_ids_sorted"]})
    payload = {
        "schema": "md-singles-cbd-expanded-v1",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "pikapro_version": pk.__version__,
        "cbd_provenance": prov,
        "team_count": len(teams),
        "unique_families": len({t["family_id"] for t in teams}),
        "distinct_species_count": len(distinct_species),
        "distinct_species": distinct_species,
        "rejected_count": len(rejected),
        "rejection_reasons_top": Counter(r["problems"][0] for r in rejected).most_common(10),
        "rejected": rejected[:50],
        "teams": teams,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[cbd-expanded] {len(teams)} valid teams ({payload['unique_families']} families, "
        f"{len(distinct_species)} species) -> {args.out_json.relative_to(ROOT)}; {len(rejected)} rejected",
        flush=True,
    )
    for reason, n in payload["rejection_reasons_top"]:
        print(f"  {n:3d} x {reason}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
