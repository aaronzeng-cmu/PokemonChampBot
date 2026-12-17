"""Build the sealed 60-family Reg M-D final panel v2 and spread-prioritized M-D v3 training roster.

Spread fidelity priority:
  - ``exact_6of6``: 6/6 mons with genuine published Pokepaste EVs/SPs (highest priority)
  - ``published_majority``: 4-5/6 mons with genuine published Pokepaste EVs/SPs
  - ``published_partial``: 1-3/6 mons with genuine published Pokepaste EVs/SPs
  - ``inferred_ots``: 0/6 published EVs (Limitless OTS nature-inferred fallback; lowest priority)

Strict disjointness guarantees (enforced by family_id = SHA-256 of sorted 6 species IDs):
  - ``config/selfplay/md_final_panel_v2.json``: 60 strictly untouched real competitive M-D families,
    prioritizing published-spread teams first, disjoint from:
      * ``data/reg_md/md_dev_pool_v1.json`` (24 dev teams)
      * ``config/selfplay/md_final_panel_v1.json`` (60 spent v1/v2 confirmation families)
      * ``data/reg_md/md_train_roster_v1.json`` (carryover + v1 real M-D)
      * ``data/reg_md/md_train_roster_v2.json`` (carryover + v2 real M-D)
  - ``data/reg_md/md_train_roster_v3.json``: all remaining validated real competitive M-D teams plus
    carryover teams, strictly disjoint from ``md_dev_pool_v1``, ``md_final_panel_v1``, and
    ``md_final_panel_v2``, with explicit spread-tier index pools (``md_exact_indices``,
    ``md_published_indices``, ``md_inferred_indices``, ``md_indices``, ``carryover_indices``).

Every packed team is strictly validated by native ``pikapro==0.3.0``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402

DATA_DIR = ROOT / "data" / REGULATION.slug
DEV_POOL_PATH = DATA_DIR / "md_dev_pool_v1.json"
FINAL_PANEL_V1_PATH = ROOT / "config/selfplay/md_final_panel_v1.json"
ROSTER_V1_PATH = DATA_DIR / "md_train_roster_v1.json"
ROSTER_V2_PATH = DATA_DIR / "md_train_roster_v2.json"
COMP_TEAMS_PATH = DATA_DIR / "md_competitive_teams.json"

FINAL_PANEL_V2_OUT = ROOT / "config/selfplay/md_final_panel_v2.json"
ROSTER_V3_OUT = DATA_DIR / "md_train_roster_v3.json"


def to_id(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def packed_species(packed: str) -> list[str]:
    out = []
    for raw in packed.split("]"):
        parts = raw.split("|")
        if len(parts) >= 2:
            out.append(parts[1] or parts[0])
    return out


def packed_family_hash(packed: str) -> str:
    sp = sorted(to_id(s) for s in packed_species(packed))
    return hashlib.sha256("|".join(sp).encode("utf-8")).hexdigest()


def packed_set_hash(packed: str) -> str:
    return hashlib.sha256(packed.strip().encode("utf-8")).hexdigest()


def classify_spread_tier(ev_source: str, exact_ev_mons: int) -> str:
    if ev_source == "exact_pokepaste" or exact_ev_mons >= 6:
        return "exact_6of6"
    if exact_ev_mons >= 4:
        return "published_majority"
    if exact_ev_mons >= 1:
        return "published_partial"
    return "inferred_ots"


def spread_priority_rank(ev_source: str, exact_ev_mons: int) -> tuple[int, int]:
    """Higher tuple = better spread fidelity."""
    tier = classify_spread_tier(ev_source, exact_ev_mons)
    tier_score = {
        "exact_6of6": 3,
        "published_majority": 2,
        "published_partial": 1,
        "inferred_ots": 0,
    }[tier]
    return (tier_score, int(exact_ev_mons))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--keep-panel", action="store_true",
                    help="read the sealed md_final_panel_v2.json instead of selecting and rewriting it")
    ap.add_argument("--comp", type=Path, default=COMP_TEAMS_PATH, help="competitive team corpus JSON")
    ap.add_argument("--roster-out", type=Path, default=ROSTER_V3_OUT)
    ap.add_argument("--preserve-from", type=Path, nargs="*", default=[],
                    help="older rosters whose real M-D teams are kept when missing from --comp")
    args = ap.parse_args(argv)
    if not args.keep_panel and FINAL_PANEL_V2_OUT.is_file():
        raise SystemExit(f"{FINAL_PANEL_V2_OUT} is sealed; rerun with --keep-panel (re-sealing would change the panel)")
    roster_out = args.roster_out.resolve()
    pk = load_pikapro()
    print(
        f"[build_md_v3] reg={REGULATION.code} format={REGULATION.doubles_format} "
        f"pikapro={pk.__version__} native={FORMAT}",
        flush=True,
    )

    dev_pool = json.loads(DEV_POOL_PATH.read_text(encoding="utf-8"))
    final_v1 = json.loads(FINAL_PANEL_V1_PATH.read_text(encoding="utf-8"))
    roster_v1 = json.loads(ROSTER_V1_PATH.read_text(encoding="utf-8"))
    roster_v2 = json.loads(ROSTER_V2_PATH.read_text(encoding="utf-8"))
    comp = json.loads(args.comp.read_text(encoding="utf-8"))

    dev_fams = {packed_family_hash(t["packed_team"]) for t in dev_pool["teams"]}
    final_v1_fams = {packed_family_hash(t["packed_team"]) for t in final_v1["teams"]}
    v1_carryover_packed = [roster_v1["packed_teams"][i] for i in roster_v1["carryover_indices"]]
    v1_md_packed = [roster_v1["packed_teams"][i] for i in roster_v1["md_indices"]]
    v2_md_packed = [roster_v2["packed_teams"][i] for i in roster_v2["md_indices"]]
    v2_md_ids = list(roster_v2.get("md_team_ids") or [f"v2_md_{i}" for i in range(len(v2_md_packed))])

    carryover_fams = {packed_family_hash(p) for p in v1_carryover_packed}
    v1_md_fams = {packed_family_hash(p) for p in v1_md_packed}
    v2_md_fams = {packed_family_hash(p) for p in v2_md_packed}

    print(
        f"[build_md_v3] loaded dev={len(dev_fams)} fams, final_v1={len(final_v1_fams)} fams, "
        f"carryover={len(carryover_fams)} fams, v1_md={len(v1_md_fams)} fams, "
        f"v2_md={len(v2_md_fams)} fams, fresh_comp={len(comp['teams'])} teams",
        flush=True,
    )

    if args.keep_panel:
        # Refresh mode: the sealed panel is read, never re-selected or rewritten.
        panel_v2 = json.loads(FINAL_PANEL_V2_OUT.read_text(encoding="utf-8"))
        panel_v2_fams = {packed_family_hash(t["packed_team"]) for t in panel_v2["teams"]}
        panel_v2_sha = hashlib.sha256(FINAL_PANEL_V2_OUT.read_bytes()).hexdigest()
        assert len(panel_v2_fams) == 60, f"sealed panel v2 has {len(panel_v2_fams)} families"
        print(f"[build_md_v3] KEPT sealed {FINAL_PANEL_V2_OUT.name} (60 families, sha256={panel_v2_sha[:16]}...)", flush=True)
    else:
        # 1. Select 60 strictly untouched real competitive M-D families for FINAL CONFIRMATION PANEL v2,
        #    strictly preferring teams with actual published spread info (6/6, then 5/6, then 4/6...).
        forbidden_for_panel_v2 = dev_fams | final_v1_fams | carryover_fams | v1_md_fams | v2_md_fams
        panel_candidates_by_fam: dict[str, dict[str, Any]] = {}
        for t in comp["teams"]:
            packed = t["packed_team"]
            fam = packed_family_hash(packed)
            if fam in forbidden_for_panel_v2:
                continue
            if not t.get("has_md_newcomer", False):
                continue
            if pk.validate(packed, FORMAT):
                continue
            cur_rank = spread_priority_rank(str(t.get("ev_source", "")), int(t.get("exact_ev_mons", 0)))
            prev = panel_candidates_by_fam.get(fam)
            if prev is None:
                panel_candidates_by_fam[fam] = t
            else:
                prev_rank = spread_priority_rank(str(prev.get("ev_source", "")), int(prev.get("exact_ev_mons", 0)))
                if cur_rank > prev_rank:
                    panel_candidates_by_fam[fam] = t

        tier_avail = Counter(
            classify_spread_tier(str(t.get("ev_source", "")), int(t.get("exact_ev_mons", 0)))
            for t in panel_candidates_by_fam.values()
        )
        print(
            f"[build_md_v3] eligible untouched M-D families for final_panel_v2: "
            f"{len(panel_candidates_by_fam)} | by spread tier: {dict(tier_avail)}",
            flush=True,
        )
        assert len(panel_candidates_by_fam) >= 60, (
            f"Need >=60 untouched M-D families for final_panel_v2, found {len(panel_candidates_by_fam)}"
        )

        # Diversity-aware greedy selection strictly layered by spread fidelity tier
        # (fill from exact_6of6 first, then published_majority 5/6 -> 4/6, then published_partial, then inferred_ots).
        rng = random.Random(20261206)
        selected_fams: list[str] = []
        seen_species: Counter[str] = Counter()

        # Group candidates by exact_ev_mons descending so 6/6 comes before 5/6, 5/6 before 4/6, etc.
        buckets: dict[int, list[str]] = {}
        for fk, t in panel_candidates_by_fam.items():
            score = int(t.get("exact_ev_mons", 0))
            if str(t.get("ev_source", "")) == "exact_pokepaste":
                score = 6
            buckets.setdefault(score, []).append(fk)

        for score in sorted(buckets.keys(), reverse=True):
            if len(selected_fams) >= 60:
                break
            remaining = sorted(buckets[score])
            rng.shuffle(remaining)
            while len(selected_fams) < 60 and remaining:
                window = remaining[:16]
                best_fam = min(
                    window,
                    key=lambda fk: sum(seen_species[to_id(s)] for s in panel_candidates_by_fam[fk]["species"]),
                )
                selected_fams.append(best_fam)
                remaining.remove(best_fam)
                for s in panel_candidates_by_fam[best_fam]["species"]:
                    seen_species[to_id(s)] += 1

        panel_v2_fams = set(selected_fams)
        assert len(panel_v2_fams) == 60
        assert panel_v2_fams.isdisjoint(forbidden_for_panel_v2)

        panel_teams = []
        panel_tier_counts: Counter[str] = Counter()
        panel_ev_mons_counts: Counter[int] = Counter()
        for idx, fk in enumerate(selected_fams):
            t = panel_candidates_by_fam[fk]
            ev_mons = 6 if t.get("ev_source") == "exact_pokepaste" else int(t.get("exact_ev_mons", 0))
            tier = classify_spread_tier(str(t.get("ev_source", "")), ev_mons)
            panel_tier_counts[tier] += 1
            panel_ev_mons_counts[ev_mons] += 1
            panel_teams.append({
                "panel_index": idx,
                "team_id": t["team_id"],
                "family_id": fk,
                "set_sha256": packed_set_hash(t["packed_team"]),
                "source": t["source"],
                "source_url": t.get("source_url", ""),
                "pokepaste_url": t.get("pokepaste_url", ""),
                "tournament": t.get("tournament", ""),
                "player": t.get("player", ""),
                "ev_source": t.get("ev_source", ""),
                "exact_ev_mons": ev_mons,
                "spread_tier": tier,
                "species": t["species"],
                "md_newcomer_highlights": t.get("md_newcomer_highlights", {}),
                "packed_team": t["packed_team"],
                "runtime_team": t["runtime_team"],
            })

        panel_v2_payload = {
            "schema": "md-final-panel-v2",
            "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
            "regulation": REGULATION.code,
            "format_id": REGULATION.doubles_format,
            "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
            "pikapro_version": pk.__version__,
            "seed": 20261206,
            "sealed_policy": "NEVER_TRAIN_ON_THESE_FAMILIES_FINAL_CONFIRMATION_V2_ONLY",
            "spread_priority_policy": "Published spreads prioritized strictly (exact 6/6 -> 5/6 -> 4/6 -> partial -> inferred OTS)",
            "team_count": len(panel_teams),
            "unique_families": len(panel_v2_fams),
            "unique_species_covered": len(seen_species),
            "by_spread_tier": dict(panel_tier_counts),
            "by_exact_ev_mons": {str(k): v for k, v in sorted(panel_ev_mons_counts.items(), reverse=True)},
            "top_species": seen_species.most_common(20),
            "disjoint_from": {
                "md_dev_pool_v1": True,
                "md_final_panel_v1": True,
                "md_train_roster_v1_md_teams": True,
                "md_train_roster_v2_md_teams": True,
                "carryover_921": True,
            },
            "teams": panel_teams,
        }
        FINAL_PANEL_V2_OUT.parent.mkdir(parents=True, exist_ok=True)
        FINAL_PANEL_V2_OUT.write_text(json.dumps(panel_v2_payload, indent=2) + "\n", encoding="utf-8")
        panel_v2_sha = hashlib.sha256(FINAL_PANEL_V2_OUT.read_bytes()).hexdigest()
        print(
            f"[build_md_v3] SEALED {FINAL_PANEL_V2_OUT} | 60 untouched families / {len(seen_species)} species | "
            f"tiers={dict(panel_tier_counts)} exact_ev_mons={dict(sorted(panel_ev_mons_counts.items(), reverse=True))} | "
            f"sha256={panel_v2_sha[:16]}...",
            flush=True,
        )

    # 2. Build spread-prioritized md_train_roster_v3.json
    #    Strictly exclude dev_fams, final_v1_fams, and final_v2_fams!
    reserved_eval_fams = dev_fams | final_v1_fams | panel_v2_fams
    seen_packed: set[str] = set()
    clean_carryover: list[str] = []
    carryover_meta: list[dict[str, Any]] = []
    skipped_pikapro_invalid = 0

    for idx, packed in enumerate(v1_carryover_packed):
        fam = packed_family_hash(packed)
        if fam in reserved_eval_fams or packed in seen_packed:
            continue
        if pk.validate(packed, FORMAT):
            skipped_pikapro_invalid += 1
            continue
        seen_packed.add(packed)
        clean_carryover.append(packed)
        carryover_meta.append({
            "team_id": f"carryover_{idx:04d}",
            "family_id": fam,
            "set_sha256": packed_set_hash(packed),
            "source": "carryover_mc",
            "ev_source": "carryover",
            "exact_ev_mons": 6,
            "spread_tier": "carryover",
        })

    # Sort fresh competitive teams by spread fidelity descending so higher-fidelity spreads win any exact-packed tie
    sorted_comp = sorted(
        comp["teams"],
        key=lambda t: (
            spread_priority_rank(str(t.get("ev_source", "")), int(t.get("exact_ev_mons", 0))),
            t.get("team_id", ""),
        ),
        reverse=True,
    )

    md_train_packed: list[str] = []
    md_train_ids: list[str] = []
    md_train_meta: list[dict[str, Any]] = []
    md_train_fams: set[str] = set()
    skipped_eval_overlap = 0

    for t in sorted_comp:
        packed = t["packed_team"]
        fam = packed_family_hash(packed)
        if fam in reserved_eval_fams:
            skipped_eval_overlap += 1
            continue
        if packed in seen_packed:
            continue
        if pk.validate(packed, FORMAT):
            skipped_pikapro_invalid += 1
            continue
        ev_mons = 6 if t.get("ev_source") == "exact_pokepaste" else int(t.get("exact_ev_mons", 0))
        tier = classify_spread_tier(str(t.get("ev_source", "")), ev_mons)
        seen_packed.add(packed)
        md_train_packed.append(packed)
        md_train_ids.append(t["team_id"])
        md_train_fams.add(fam)
        md_train_meta.append({
            "team_id": t["team_id"],
            "family_id": fam,
            "set_sha256": packed_set_hash(packed),
            "source": t.get("source", ""),
            "ev_source": t.get("ev_source", ""),
            "exact_ev_mons": ev_mons,
            "spread_tier": tier,
            "pokepaste_url": t.get("pokepaste_url", ""),
        })

    # Preserve any v2 M-D teams not present in the refreshed scrape (conservative: label as inferred_ots unless known)
    v2_recovered = 0
    for tid, packed in zip(v2_md_ids, v2_md_packed):
        fam = packed_family_hash(packed)
        if fam in reserved_eval_fams or packed in seen_packed:
            continue
        if pk.validate(packed, FORMAT):
            skipped_pikapro_invalid += 1
            continue
        seen_packed.add(packed)
        is_exact = ("metavgc" in tid.lower() or "pokepaste" in tid.lower())
        ev_mons = 6 if is_exact else 0
        tier = "exact_6of6" if is_exact else "inferred_ots"
        md_train_packed.append(packed)
        md_train_ids.append(f"v2_carry_{tid}")
        md_train_fams.add(fam)
        md_train_meta.append({
            "team_id": f"v2_carry_{tid}",
            "family_id": fam,
            "set_sha256": packed_set_hash(packed),
            "source": "v2_roster_preserved",
            "ev_source": "exact_pokepaste" if is_exact else "ots_nature_sp",
            "exact_ev_mons": ev_mons,
            "spread_tier": tier,
            "pokepaste_url": "",
        })
        v2_recovered += 1

    # Keep real M-D teams of older rosters that the refreshed scrape no longer returns, with their own labels.
    preserved_older = 0
    for older_path in args.preserve_from:
        older = json.loads(older_path.read_text(encoding="utf-8"))
        meta_rows = older.get("team_metadata") or []
        for i in older.get("md_indices") or []:
            packed = older["packed_teams"][i]
            fam = packed_family_hash(packed)
            if fam in reserved_eval_fams or packed in seen_packed:
                continue
            if pk.validate(packed, FORMAT):
                skipped_pikapro_invalid += 1
                continue
            m = dict(meta_rows[i]) if i < len(meta_rows) else {}
            ev_mons = int(m.get("exact_ev_mons", 0))
            tier = m.get("spread_tier") or classify_spread_tier(str(m.get("ev_source", "")), ev_mons)
            tid = f"{older_path.stem}_{m.get('team_id', i)}"
            seen_packed.add(packed)
            md_train_packed.append(packed)
            md_train_ids.append(tid)
            md_train_fams.add(fam)
            md_train_meta.append({**m, "team_id": tid, "family_id": fam, "set_sha256": packed_set_hash(packed),
                                  "source": f"{older_path.stem}_preserved", "exact_ev_mons": ev_mons,
                                  "spread_tier": tier})
            preserved_older += 1
    print(f"[build_md_v3] preserved {preserved_older} real M-D teams from {[q.name for q in args.preserve_from]}",
          flush=True)

    combined_packed = clean_carryover + md_train_packed
    combined_meta = carryover_meta + md_train_meta
    carryover_indices = list(range(len(clean_carryover)))
    md_offset = len(clean_carryover)
    md_indices = list(range(md_offset, len(combined_packed)))
    md_exact_indices = [
        md_offset + i for i, m in enumerate(md_train_meta) if m["spread_tier"] == "exact_6of6"
    ]
    md_published_indices = [
        md_offset + i
        for i, m in enumerate(md_train_meta)
        if m["spread_tier"] in ("exact_6of6", "published_majority")
    ]
    md_inferred_indices = [
        md_offset + i
        for i, m in enumerate(md_train_meta)
        if m["spread_tier"] not in ("exact_6of6", "published_majority")
    ]

    all_train_fams = {packed_family_hash(p) for p in combined_packed}
    assert all_train_fams.isdisjoint(dev_fams), "LEAK: roster_v3 overlaps md_dev_pool_v1!"
    assert all_train_fams.isdisjoint(final_v1_fams), "LEAK: roster_v3 overlaps md_final_panel_v1!"
    assert all_train_fams.isdisjoint(panel_v2_fams), "LEAK: roster_v3 overlaps md_final_panel_v2!"
    assert skipped_pikapro_invalid == 0, f"Unexpected pikapro failures: {skipped_pikapro_invalid}"

    # Final exhaustive validation check
    for idx, p in enumerate(combined_packed):
        errs = pk.validate(p, FORMAT)
        assert not errs, f"Team {idx} failed pikapro validate: {errs}"

    md_tier_counts = Counter(m["spread_tier"] for m in md_train_meta)
    md_published_fams = {
        m["family_id"] for m in md_train_meta if m["spread_tier"] in ("exact_6of6", "published_majority")
    }
    md_species_counts = Counter(to_id(s) for p in md_train_packed for s in packed_species(p))

    roster_v3 = {
        "schema": "md-train-roster-" + roster_out.stem.rsplit("_", 1)[-1],
        "source_corpus": args.comp.resolve().relative_to(ROOT).as_posix()
        if args.comp.resolve().is_relative_to(ROOT) else str(args.comp),
        "regulation": REGULATION.code,
        "format_id": REGULATION.doubles_format,
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "pikapro_version": pk.__version__,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "teams": len(combined_packed),
        "families": len(all_train_fams),
        "carryover_count": len(clean_carryover),
        "real_md_count": len(md_train_packed),
        "real_md_families": len(md_train_fams),
        "real_md_published_count": len(md_published_indices),
        "real_md_published_families": len(md_published_fams),
        "real_md_exact_6of6_count": len(md_exact_indices),
        "real_md_inferred_count": len(md_inferred_indices),
        "real_md_by_spread_tier": dict(md_tier_counts),
        "real_md_unique_species": len(md_species_counts),
        "v2_preserved": v2_recovered,
        "older_rosters_preserved": preserved_older,
        "eval_overlap_excluded": skipped_eval_overlap,
        "sealed_final_panel_v2_sha256": panel_v2_sha,
        "carryover_indices": carryover_indices,
        "md_indices": md_indices,
        "md_exact_indices": md_exact_indices,
        "md_published_indices": md_published_indices,
        "md_inferred_indices": md_inferred_indices,
        "md_team_ids": md_train_ids,
        "top_md_species": md_species_counts.most_common(25),
        "team_metadata": combined_meta,
        "packed_teams": combined_packed,
    }
    roster_out.write_text(json.dumps(roster_v3, indent=2) + "\n", encoding="utf-8")
    v3_sha = hashlib.sha256(roster_out.read_bytes()).hexdigest()
    print(
        f"[build_md_v3] BUILT {roster_out} | total={len(combined_packed)} teams "
        f"(carryover={len(clean_carryover)} + real_md={len(md_train_packed)} across {len(md_train_fams)} families | "
        f"published_4to6={len(md_published_indices)} [{len(md_published_fams)} fams, exact_6of6={len(md_exact_indices)}] | "
        f"inferred_other={len(md_inferred_indices)} | species={len(md_species_counts)}) | "
        f"ZERO overlap with dev24, final_v1, final_v2 | sha256={v3_sha[:16]}...",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
