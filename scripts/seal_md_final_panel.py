"""Seal a fresh 60-family Reg M-D final panel from a corpus, disjoint from every roster and earlier panel.

A family (SHA-256 of the sorted 6 species IDs) is eligible only if it appears in none of the
``--exclude`` files (training rosters, including carryover teams, dev pool and spent panels).
Selection matches ``build_md_v3_datasets.py``: published spreads first, then a seeded,
species-diversity greedy pick. The output file is never overwritten.

  python scripts/seal_md_final_panel.py --corpus build/md_corpus_refresh_dec9/md_competitive_teams.json \\
      --out config/selfplay/md_final_panel_v3.json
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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.build_md_v3_datasets import (  # noqa: E402
    classify_spread_tier,
    packed_family_hash,
    packed_set_hash,
    spread_priority_rank,
    to_id,
)
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402

DATA = ROOT / "data" / REGULATION.slug
DEFAULT_EXCLUDE = [
    DATA / "md_dev_pool_v1.json",
    ROOT / "config/selfplay/md_final_panel_v1.json",
    ROOT / "config/selfplay/md_final_panel_v2.json",
    *sorted(DATA.glob("md_train_roster_v*.json")),
]


def families_in(path: Path) -> set[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    packed = list(data.get("packed_teams") or [])
    teams = data.get("teams")
    if isinstance(teams, list):
        packed += [t["packed_team"] for t in teams if isinstance(t, dict) and t.get("packed_team")]
    if not packed:
        raise SystemExit(f"{path}: no packed teams found")
    return {packed_family_hash(p) for p in packed}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus", type=Path, required=True, help="competitive team manifest JSON")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, nargs="*", default=DEFAULT_EXCLUDE)
    ap.add_argument("--size", type=int, default=60)
    ap.add_argument("--seed", type=int, default=20261209)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"{args.out} is sealed; refusing to overwrite")

    pk = load_pikapro()
    forbidden: set[str] = set()
    excluded = {}
    for path in args.exclude:
        fams = families_in(path)
        excluded[path.relative_to(ROOT).as_posix()] = len(fams)
        forbidden |= fams
    corpus = json.loads(args.corpus.read_text(encoding="utf-8"))

    candidates: dict[str, dict] = {}
    for t in corpus["teams"]:
        fam = packed_family_hash(t["packed_team"])
        if fam in forbidden or not t.get("has_md_newcomer", False) or pk.validate(t["packed_team"], FORMAT):
            continue
        rank = spread_priority_rank(str(t.get("ev_source", "")), int(t.get("exact_ev_mons", 0)))
        prev = candidates.get(fam)
        if prev is None or rank > spread_priority_rank(str(prev.get("ev_source", "")), int(prev.get("exact_ev_mons", 0))):
            candidates[fam] = t
    tiers = Counter(classify_spread_tier(str(t.get("ev_source", "")), int(t.get("exact_ev_mons", 0)))
                    for t in candidates.values())
    print(f"excluded {len(forbidden)} families from {len(args.exclude)} files; eligible {len(candidates)} {dict(tiers)}")
    if len(candidates) < args.size:
        raise SystemExit(f"only {len(candidates)} eligible families, need {args.size}")

    rng = random.Random(args.seed)
    buckets: dict[int, list[str]] = {}
    for fam, t in candidates.items():
        score = 6 if t.get("ev_source") == "exact_pokepaste" else int(t.get("exact_ev_mons", 0))
        buckets.setdefault(score, []).append(fam)
    selected: list[str] = []
    seen_species: Counter[str] = Counter()
    for score in sorted(buckets, reverse=True):
        remaining = sorted(buckets[score])
        rng.shuffle(remaining)
        while len(selected) < args.size and remaining:
            best = min(remaining[:16], key=lambda f: sum(seen_species[to_id(s)] for s in candidates[f]["species"]))
            selected.append(best)
            remaining.remove(best)
            seen_species.update(to_id(s) for s in candidates[best]["species"])
    assert len(set(selected)) == args.size and not set(selected) & forbidden

    teams = []
    for idx, fam in enumerate(selected):
        t = candidates[fam]
        ev_mons = 6 if t.get("ev_source") == "exact_pokepaste" else int(t.get("exact_ev_mons", 0))
        teams.append({
            "panel_index": idx, "team_id": t["team_id"], "family_id": fam,
            "set_sha256": packed_set_hash(t["packed_team"]), "source": t["source"],
            "source_url": t.get("source_url", ""), "pokepaste_url": t.get("pokepaste_url", ""),
            "tournament": t.get("tournament", ""), "player": t.get("player", ""), "date": t.get("date", ""),
            "ev_source": t.get("ev_source", ""), "exact_ev_mons": ev_mons,
            "spread_tier": classify_spread_tier(str(t.get("ev_source", "")), ev_mons),
            "species": t["species"], "md_newcomer_highlights": t.get("md_newcomer_highlights", {}),
            "packed_team": t["packed_team"], "runtime_team": t["runtime_team"],
        })
    payload = {
        "schema": f"md-final-panel-{args.out.stem.rsplit('_', 1)[-1]}",
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": REGULATION.doubles_format,
        "pikapro_version": pk.__version__,
        "seed": args.seed,
        "sealed_policy": "NEVER_TRAIN_ON_THESE_FAMILIES_FINAL_CONFIRMATION_ONLY",
        "source_corpus": args.corpus.as_posix(),
        "source_corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "source_corpus_fetched_at_utc": corpus.get("fetched_at_utc"),
        "team_count": len(teams),
        "unique_families": len(selected),
        "unique_species_covered": len(seen_species),
        "by_spread_tier": dict(Counter(t["spread_tier"] for t in teams)),
        "top_species": seen_species.most_common(20),
        "disjoint_from_families_in": excluded,
        "teams": teams,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"sealed {args.out} ({len(teams)} families, {len(seen_species)} species, "
          f"{payload['by_spread_tier']}, sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()[:16]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
