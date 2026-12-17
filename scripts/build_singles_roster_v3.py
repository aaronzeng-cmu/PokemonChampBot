"""Assemble the v3 Champions Singles training roster (v1 and v2 files stay completely unchanged).

v3 = the v2 training roster (220 families, unchanged)
   + Pokebato ranked Japanese Champions Singles builds (``scripts/fetch_singles_pokesuku_teams.py``):
     exact published Stat Points first, then OTS builds completed with live Season M-9 CBD spreads
   + Limitless TCG Champions Singles tournament OTS builds (``scripts/fetch_singles_limitless_teams.py``):
     Doubles-filtered player decklists completed with live Season M-9 CBD spreads
   + Expanded live Season M-9 CBD Singles teammate-graph teams (``scripts/fetch_singles_cbd_expanded.py``):
     covering all 288 available Season M-9 Singles species (including Gliscor, Sharpedo, Regice, and the
     full live M-9 Top-50).

Evaluation stays strictly clean:
  - Every newly added v3 team is dropped if its species family matches OR shares ``NEAR_DUPLICATE_SPECIES``
    (5+) of 6 species with ANY team in:
      * ``dev`` (``config/selfplay/<compact>_singles_dev_pool_v1.json``)
      * ``sealed_final`` (derived as ``all v1 families - v1 train - v1 dev``; the sealed file is NEVER opened)
      * ``human_md_panel_v1`` (evaluation only)
      * ``human_md_panel_v2`` (evaluation only, when present)
    or if its family matches the reserved fixed owner team (``teams/singles_bss_team.txt``).
  - One team per unique species family; families already in v2 keep their v2 team unchanged.
  - Every team is verified legal on ``pikapro.validate(packed, REGULATION.singles_format)``.

Trainer sampling pools stay 100% backward-compatible with ``scripts/selfplay_singles_train.py``:
  - ``carryover_exact_indices``: all human-authored teams (v2 player teams + Pokebato + Limitless Singles)
  - ``cbd_m9_synthetic_indices``: all CBD M-9 synthetic teams (v1/v2 synthetic + expanded CBD M-9)
  - ``human_exact_spread_indices`` & ``human_ots_spread_indices``: finer spread-provenance breakdown
  - ``cohort_indices``: exact per-cohort index breakdown

Outputs:
  - ``data/<slug>/<compact>_singles_train_roster_v3.json``
  - ``data/<slug>/<compact>_singles_split_manifest_v3.json``
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.build_md_singles_roster_v2 import (  # noqa: E402
    NEAR_DUPLICATE_SPECIES,
    packed_species_ids,
    species_coverage,
)
from src.doubles.selfplay.common import require  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402

FORMAT_ID = REGULATION.singles_format
COMPACT = REGULATION.compact
DATA = ROOT / "data" / REGULATION.slug

V1_ROSTER = DATA / f"{COMPACT}_singles_train_roster_v1.json"
V1_SPLIT = DATA / f"{COMPACT}_singles_split_manifest_v1.json"
V1_TEAMS = DATA / f"{COMPACT}_singles_teams.json"
V2_ROSTER = DATA / f"{COMPACT}_singles_train_roster_v2.json"
V2_SPLIT = DATA / f"{COMPACT}_singles_split_manifest_v2.json"

DEV_POOL = ROOT / f"config/selfplay/{COMPACT}_singles_dev_pool_v1.json"
HUMAN_PANEL_V1 = ROOT / f"config/selfplay/{COMPACT}_singles_human_panel_v1.json"
HUMAN_PANEL_V2 = ROOT / f"config/selfplay/{COMPACT}_singles_human_panel_v2.json"

POKESUKU_JSON = DATA / f"{COMPACT}_singles_pokesuku_teams.json"
LIMITLESS_JSON = DATA / f"{COMPACT}_singles_limitless_teams.json"
CBD_EXPANDED_JSON = DATA / f"{COMPACT}_singles_cbd_expanded_teams.json"

OUT_ROSTER = DATA / f"{COMPACT}_singles_train_roster_v3.json"
OUT_SPLIT = DATA / f"{COMPACT}_singles_split_manifest_v3.json"

SYNTHETIC_COHORTS = frozenset({"cbd_m9_synthetic", "cbd_m9_expanded_synthetic"})
EXACT_HUMAN_COHORTS = frozenset({"carryover_legacy_bss", "gcxx_md_human", "gcxx_legacy_human", "pokesuku_exact_human"})
OTS_HUMAN_COHORTS = frozenset({"pokesuku_ots_human", "limitless_md_singles_ots", "limitless_singles_ots"})


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pokesuku", type=Path, default=POKESUKU_JSON)
    ap.add_argument("--limitless", type=Path, default=LIMITLESS_JSON)
    ap.add_argument("--cbd-expanded", type=Path, default=CBD_EXPANDED_JSON)
    ap.add_argument("--human-panel-v2", type=Path, default=HUMAN_PANEL_V2)
    ap.add_argument("--out-roster", type=Path, default=OUT_ROSTER)
    ap.add_argument("--out-split", type=Path, default=OUT_SPLIT)
    args = ap.parse_args()

    pk = load_pikapro()
    v1 = _load(V1_ROSTER)
    v1_split = _load(V1_SPLIT)
    v1_teams = _load(V1_TEAMS)
    v2 = _load(V2_ROSTER)
    v2_split = _load(V2_SPLIT)
    dev = _load(DEV_POOL)
    human_v1 = _load(HUMAN_PANEL_V1)
    human_v2 = _load(args.human_panel_v2) if args.human_panel_v2.is_file() else None

    # Verify parent artifacts were not tampered with
    require(_sha(V1_ROSTER) == v1_split["splits"]["train"]["sha256"], "v1 roster hash mismatch")
    require(_sha(V2_ROSTER) == v2_split["splits"]["train"]["sha256"], "v2 roster hash mismatch")
    require(_sha(DEV_POOL) == v1_split["splits"]["dev"]["sha256"], "v1 dev pool hash mismatch")
    require(_sha(HUMAN_PANEL_V1) == v2_split["splits"]["human_md_panel"]["sha256"], "human panel v1 hash mismatch")

    # Derive sealed-final families and species sets WITHOUT opening the sealed panel file
    v1_train_fams = {m["family_id"] for m in v1["team_metadata"]}
    v2_train_fams = {m["family_id"] for m in v2["team_metadata"]}
    dev_fams = {t["family_id"] for t in dev["teams"]}
    all_v1_fams = {t["family_id"] for t in v1_teams["teams"]}
    final_fams = all_v1_fams - v1_train_fams - dev_fams
    require(
        len(final_fams) == v1_split["splits"]["sealed_final"]["families"],
        f"derived {len(final_fams)} sealed-final families, manifest says {v1_split['splits']['sealed_final']['families']}",
    )

    owner_fam = (v1_split.get("fixed_owner_team_reserved") or {}).get("family_id")
    human_v1_fams = {t["family_id"] for t in human_v1["teams"]}
    reserved: dict[str, set[str]] = {
        "dev": dev_fams,
        "sealed_final": final_fams,
        "human_md_panel_v1": human_v1_fams,
    }
    held_out_species: dict[str, list[set[str]]] = {
        "dev": [set(packed_species_ids(t["packed_team"])) for t in dev["teams"]],
        "sealed_final": [set(t["species_ids_sorted"]) for t in v1_teams["teams"] if t["family_id"] in final_fams],
        "human_md_panel_v1": [set(packed_species_ids(t["packed_team"])) for t in human_v1["teams"]],
    }
    if human_v2 is not None:
        human_v2_fams = {t["family_id"] for t in human_v2["teams"]}
        reserved["human_md_panel_v2"] = human_v2_fams
        held_out_species["human_md_panel_v2"] = [set(packed_species_ids(t["packed_team"])) for t in human_v2["teams"]]
    if owner_fam:
        reserved["fixed_owner_team"] = {owner_fam}

    for name, fams in reserved.items():
        require(v2_train_fams.isdisjoint(fams), f"v2 training already overlaps {name}")

    # Load new candidate pools in strict provenance priority order
    candidates: list[dict[str, Any]] = []
    source_meta: dict[str, Any] = {}

    if args.pokesuku.is_file():
        ps = _load(args.pokesuku)
        source_meta["pokesuku"] = {
            "path": args.pokesuku.relative_to(ROOT).as_posix(),
            "sha256": _sha(args.pokesuku),
            "permission_check": ps.get("permission_check"),
        }
        ps_sorted = sorted(
            ps.get("teams") or [],
            key=lambda t: (t["cohort"] != "pokesuku_exact_human", -int(t.get("exact_ev_mons") or 0), t["team_id"]),
        )
        for t in ps_sorted:
            candidates.append({
                k: t[k] for k in (
                    "team_id", "family_id", "set_sha256", "cohort", "source", "source_url",
                    "based_on", "regulation_tag", "date", "spread_provenance", "packed_team",
                ) if k in t
            })

    if args.limitless.is_file():
        lm = _load(args.limitless)
        source_meta["limitless_singles"] = {
            "path": args.limitless.relative_to(ROOT).as_posix(),
            "sha256": _sha(args.limitless),
            "permission_check": lm.get("permission_check"),
        }
        lm_sorted = sorted(
            lm.get("teams") or [],
            key=lambda t: (t["cohort"] != "limitless_md_singles_ots", -int(t.get("cbd_filled_mons") or 0), t["team_id"]),
        )
        for t in lm_sorted:
            candidates.append({
                k: t[k] for k in (
                    "team_id", "family_id", "set_sha256", "cohort", "source", "source_url",
                    "tournament", "regulation_tag", "date", "spread_provenance", "packed_team",
                ) if k in t
            })

    if args.cbd_expanded.is_file():
        cbd = _load(args.cbd_expanded)
        source_meta["cbd_m9_expanded"] = {
            "path": args.cbd_expanded.relative_to(ROOT).as_posix(),
            "sha256": _sha(args.cbd_expanded),
            "cbd_provenance": cbd.get("cbd_provenance"),
        }
        for t in cbd.get("teams") or []:
            candidates.append({
                k: t[k] for k in (
                    "team_id", "family_id", "set_sha256", "cohort", "source", "source_url",
                    "date", "spread_provenance", "moves_provenance", "packed_team",
                ) if k in t
            })

    chosen_fams = set(v2_train_fams)
    chosen_packed = set(v2["packed_teams"])
    added: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for c in candidates:
        packed_team = c["packed_team"]
        pk_errs = pk.validate(packed_team, FORMAT_ID)
        if pk_errs:
            excluded.append({"team_id": c["team_id"], "cohort": c["cohort"], "reason": f"pikapro invalid: {pk_errs[0]}"})
            continue
        hit = next((name for name, fams in reserved.items() if c["family_id"] in fams), None)
        species = set(packed_species_ids(packed_team))
        near = next(
            (
                name
                for name, sets in held_out_species.items()
                if any(len(species & other) >= NEAR_DUPLICATE_SPECIES for other in sets)
            ),
            None,
        )
        if hit:
            excluded.append({"team_id": c["team_id"], "cohort": c["cohort"], "reason": f"family in {hit}"})
        elif near:
            excluded.append({"team_id": c["team_id"], "cohort": c["cohort"], "reason": f"shares {NEAR_DUPLICATE_SPECIES}+ species with a {near} team"})
        elif packed_team in chosen_packed:
            excluded.append({"team_id": c["team_id"], "cohort": c["cohort"], "reason": "exact duplicate"})
        elif c["family_id"] in chosen_fams:
            excluded.append({"team_id": c["team_id"], "cohort": c["cohort"], "reason": "family already in the roster"})
        else:
            chosen_fams.add(c["family_id"])
            chosen_packed.add(packed_team)
            added.append(c)

    # Assemble packed_teams, team_ids, team_metadata: human teams first (v2 human + added human), then synthetic (v2 synth + added synth)
    v2_human_idx = [int(i) for i in v2["carryover_exact_indices"]]
    v2_synth_idx = [int(i) for i in v2["cbd_m9_synthetic_indices"]]
    added_human = [c for c in added if c["cohort"] not in SYNTHETIC_COHORTS]
    added_synth = [c for c in added if c["cohort"] in SYNTHETIC_COHORTS]

    def _meta(c: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in c.items() if k != "packed_team"}

    packed = (
        [v2["packed_teams"][i] for i in v2_human_idx]
        + [c["packed_team"] for c in added_human]
        + [v2["packed_teams"][i] for i in v2_synth_idx]
        + [c["packed_team"] for c in added_synth]
    )
    team_ids = (
        [v2["team_ids"][i] for i in v2_human_idx]
        + [c["team_id"] for c in added_human]
        + [v2["team_ids"][i] for i in v2_synth_idx]
        + [c["team_id"] for c in added_synth]
    )
    meta = (
        [v2["team_metadata"][i] for i in v2_human_idx]
        + [_meta(c) for c in added_human]
        + [v2["team_metadata"][i] for i in v2_synth_idx]
        + [_meta(c) for c in added_synth]
    )

    cohort_indices: dict[str, list[int]] = {}
    for idx, m in enumerate(meta):
        cohort_indices.setdefault(m["cohort"], []).append(idx)

    synthetic_indices = [i for i, m in enumerate(meta) if m["cohort"] in SYNTHETIC_COHORTS]
    player_indices = [i for i, m in enumerate(meta) if m["cohort"] not in SYNTHETIC_COHORTS]
    human_exact_indices = [i for i, m in enumerate(meta) if m["cohort"] in EXACT_HUMAN_COHORTS]
    human_ots_indices = [i for i, m in enumerate(meta) if m["cohort"] in OTS_HUMAN_COHORTS]

    train_fams = {m["family_id"] for m in meta}
    require(len(train_fams) == len(meta), "v3 roster has two teams in one family")
    require(sorted(player_indices + synthetic_indices) == list(range(len(meta))), "v3 pool indices do not partition roster")
    for name, fams in reserved.items():
        require(train_fams.isdisjoint(fams), f"LEAK: v3 training overlaps {name}")

    roster: dict[str, Any] = {
        "schema": f"{COMPACT}-singles-train-roster-v3",
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "showdown_commit": v2["showdown_commit"],
        "pikapro_version": pk.__version__,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "parent_roster": {"path": V2_ROSTER.relative_to(ROOT).as_posix(), "sha256": _sha(V2_ROSTER)},
        "teams": len(packed),
        "families": len(train_fams),
        "by_cohort": {k: len(v) for k, v in cohort_indices.items()},
        "human_team_count": len(player_indices),
        "human_exact_spread_count": len(human_exact_indices),
        "human_ots_spread_count": len(human_ots_indices),
        "synthetic_team_count": len(synthetic_indices),
        "dev_pool_sha256": _sha(DEV_POOL),
        "sealed_final_panel_sha256": v1_split["splits"]["sealed_final"]["sha256"],
        "human_md_panel_v1_sha256": _sha(HUMAN_PANEL_V1),
        "human_md_panel_v2_sha256": _sha(args.human_panel_v2) if human_v2 is not None else None,
        "carryover_exact_indices": player_indices,
        "cbd_m9_synthetic_indices": synthetic_indices,
        "human_exact_spread_indices": human_exact_indices,
        "human_ots_spread_indices": human_ots_indices,
        "cohort_indices": cohort_indices,
        "team_ids": team_ids,
        "team_metadata": meta,
        "packed_teams": packed,
    }
    args.out_roster.parent.mkdir(parents=True, exist_ok=True)
    args.out_roster.write_text(json.dumps(roster, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    v1_species = Counter(s for p in v1["packed_teams"] for s in packed_species_ids(p))
    v2_species = Counter(s for p in v2["packed_teams"] for s in packed_species_ids(p))
    v3_species = Counter(s for p in packed for s in packed_species_ids(p))

    coverage: dict[str, Any] = {
        "distinct_species": {"v1": len(v1_species), "v2": len(v2_species), "v3": len(v3_species)},
        "species_slots": {"v1": sum(v1_species.values()), "v2": sum(v2_species.values()), "v3": sum(v3_species.values())},
        "new_species_in_v3": sorted(set(v3_species) - set(v2_species)),
        "human_md_panel_v1_held_out": {
            "v1": species_coverage(v1_species, human_v1["teams"]),
            "v2": species_coverage(v2_species, human_v1["teams"]),
            "v3": species_coverage(v3_species, human_v1["teams"]),
        },
    }
    if human_v2 is not None:
        coverage["human_md_panel_v2_held_out"] = {
            "v2": species_coverage(v2_species, human_v2["teams"]),
            "v3": species_coverage(v3_species, human_v2["teams"]),
        }

    splits_summary: dict[str, Any] = {
        "train": {
            "path": args.out_roster.relative_to(ROOT).as_posix(),
            "sha256": _sha(args.out_roster),
            "teams": len(packed),
            "families": len(train_fams),
            "human_teams": len(player_indices),
            "synthetic_teams": len(synthetic_indices),
            "by_cohort": roster["by_cohort"],
        },
        "dev": v1_split["splits"]["dev"],
        "sealed_final": v1_split["splits"]["sealed_final"],
        "human_md_panel_v1": v2_split["splits"]["human_md_panel"],
    }
    if human_v2 is not None:
        splits_summary["human_md_panel_v2"] = {
            "path": args.human_panel_v2.relative_to(ROOT).as_posix(),
            "sha256": _sha(args.human_panel_v2),
            "families": len({t["family_id"] for t in human_v2["teams"]}),
            "usage": "evaluation only",
        }

    split_doc = {
        "schema": f"{COMPACT}-singles-split-manifest-v3",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "parent_manifest": {"path": V2_SPLIT.relative_to(ROOT).as_posix(), "sha256": _sha(V2_SPLIT)},
        "sources": {
            **source_meta,
            "excluded_sources": (
                "yakkun.com (ai-train=no; evaluation only), crob.at (ai-train=no), op.gg, gamewith.jp, "
                "game8.jp, champs.pokedb.tokyo, pokesol.app, poke-folio.com, pokefeed.app (terms forbid "
                "scraping or bulk collection), pokechamps.com / pokechamdb.com (robots disallow AI crawlers)"
            ),
        },
        "splits": splits_summary,
        "sealed_final_handling": "families derived as all v1 families - v1 train - v1 dev; the sealed panel file is never opened",
        "disjointness_verified": {f"train_vs_{name}": True for name in reserved},
        "near_duplicate_rule": (
            f"added teams sharing {NEAR_DUPLICATE_SPECIES}+ of 6 species with any dev, sealed-final, "
            "human_md_panel_v1 or human_md_panel_v2 team are excluded; v2 teams are kept unchanged"
        ),
        "added": {"count": len(added), "by_cohort": dict(Counter(c["cohort"] for c in added))},
        "excluded": {
            "count": len(excluded),
            "by_reason": dict(Counter(e["reason"] for e in excluded)),
            "teams": excluded,
        },
        "coverage": coverage,
    }
    args.out_split.parent.mkdir(parents=True, exist_ok=True)
    args.out_split.write_text(json.dumps(split_doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "train": split_doc["splits"]["train"],
                "added": split_doc["added"],
                "excluded_by_reason": split_doc["excluded"]["by_reason"],
                "distinct_species": coverage["distinct_species"],
                "human_v1_missing_v2_vs_v3": {
                    "v2": coverage["human_md_panel_v1_held_out"]["v2"]["missing_species"],
                    "v3": coverage["human_md_panel_v1_held_out"]["v3"]["missing_species"],
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
