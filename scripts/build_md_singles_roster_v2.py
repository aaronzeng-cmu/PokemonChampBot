"""Assemble the v2 Champions Singles training roster for the current regulation (v1 files stay unchanged).

v2 = the v1 training roster
   + v1 candidates that were rejected only because Mega Floette was pasted as ``Floette-Mega``
     (Showdown's Champions dex knows only ``Floette-Eternal``; the base ability replaces Fairy Aura)
   + player teams from champions.gcxxblog.com (``scripts/fetch_md_singles_gcxx_teams.py``): current-regulation
     builds and older-regulation builds that still validate.

Evaluation stays clean: a new team is dropped when its species family (sorted species set) matches the v1 dev
pool, the v1 sealed final panel or the human M-D panel (evaluation only), or when it shares
``NEAR_DUPLICATE_SPECIES`` or more species with one of their teams (a variant of a held-out team). The sealed final
panel file is never opened: its families are derived as (all v1 families) - (v1 train) - (v1 dev), which is how
the v1 builder formed it, the count is checked against the v1 split manifest, and its species sets come from the
v1 corpus. v1's own teams are kept unchanged. One team per family, as in v1; a family already in v1 training keeps
its v1 team.

The trainer still sees two sampling pools: ``carryover_exact_indices`` (all published player teams: v1 carryover,
recovered Floette teams, gcxxblog) and ``cbd_m9_synthetic_indices`` (the v1 synthetic teams);
``cohort_indices`` breaks the first pool down by cohort.

Outputs: ``data/<slug>/md_singles_train_roster_v2.json``, ``data/<slug>/md_singles_split_manifest_v2.json``
(with a species coverage report) and ``teams/<slug>_singles_floette_recovered/*.txt``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from scripts.fetch_md_competitive_teams import (  # noqa: E402
    clean_and_enrich_export,
    family_hash,
    load_dex_lookup,
    to_id,
    validate_batch_showdown,
)
from src.doubles.selfplay.common import require, showdown_engine_root  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402

FORMAT_ID = REGULATION.singles_format
DATA = ROOT / "data" / REGULATION.slug
V1_ROSTER = DATA / "md_singles_train_roster_v1.json"
V1_SPLIT = DATA / "md_singles_split_manifest_v1.json"
V1_TEAMS = DATA / "md_singles_teams.json"
DEV_POOL = ROOT / "config/selfplay/md_singles_dev_pool_v1.json"
HUMAN_PANEL = ROOT / "config/selfplay/md_singles_human_panel_v1.json"
GCXX = DATA / "md_singles_gcxx_teams.json"
PASTE_CACHE = ROOT / "build/md_singles_pokepaste_cache"
LOCAL_POOL = ROOT / "teams/singles_opponents"
OUT_ROSTER = DATA / "md_singles_train_roster_v2.json"
OUT_SPLIT = DATA / "md_singles_split_manifest_v2.json"
OUT_RECOVERED = ROOT / f"teams/{REGULATION.slug}_singles_floette_recovered"
FLOETTE_PROBLEM = "Floette does not exist in Gen 9."
NEAR_DUPLICATE_SPECIES = 5


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def fix_floette(raw_export: str) -> str:
    """'Floette-Mega (F) @ Floettite' -> 'Floette-Eternal (F) @ Floettite'; the cleaner then swaps Fairy Aura
    for Floette-Eternal's base ability."""
    return re.sub(r"(?m)^(\s*(?:[^\n(]*\()?)Floette-Mega\b", r"\1Floette-Eternal", raw_export)


def packed_species_ids(packed: str) -> list[str]:
    return sorted(to_id(seg.split("|")[1] or seg.split("|")[0]) for seg in packed.split("]"))


def recover_floette_candidates(v1_teams: dict) -> list[dict]:
    out = []
    for r in v1_teams["rejected"]:
        if FLOETTE_PROBLEM not in r.get("problems", []):
            continue
        sid = r["source_id"]
        if sid.startswith("tox_"):
            path = PASTE_CACHE / f"{sid[4:]}.txt"
            url = f"https://pokepast.es/{sid[4:]}"
        else:
            path = LOCAL_POOL / f"{sid}.txt"
            url = path.relative_to(ROOT).as_posix()
        if not path.is_file():
            continue
        out.append({"source": r["source"], "source_id": sid, "source_url": url,
                    "raw": path.read_text(encoding="utf-8", errors="replace")})
    return out


def species_coverage(train_species: Counter, teams: list[dict]) -> dict:
    slots = [to_id(sp) for t in teams for sp in t["species"]]
    missing = Counter(s for s in slots if train_species.get(s, 0) == 0)
    rare = {s: train_species[s] for s in set(slots) if 0 < train_species.get(s, 0) < 5}
    return {"slots": len(slots), "covered_slots": len(slots) - sum(missing.values()),
            "missing_species": dict(missing.most_common()), "rare_species_train_slots": dict(sorted(rare.items()))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.parse_args()
    pk = load_pikapro()
    dex = load_dex_lookup()
    v1 = _load(V1_ROSTER)
    v1_split = _load(V1_SPLIT)
    v1_teams = _load(V1_TEAMS)
    dev = _load(DEV_POOL)
    human = _load(HUMAN_PANEL)
    gcxx = _load(GCXX)
    require(_sha(V1_ROSTER) == v1_split["splits"]["train"]["sha256"], "v1 roster changed since its split manifest")
    require(_sha(DEV_POOL) == v1_split["splits"]["dev"]["sha256"], "v1 dev pool changed since its split manifest")

    v1_train_fams = {m["family_id"] for m in v1["team_metadata"]}
    dev_fams = {t["family_id"] for t in dev["teams"]}
    all_v1_fams = {t["family_id"] for t in v1_teams["teams"]}
    final_fams = all_v1_fams - v1_train_fams - dev_fams
    require(len(final_fams) == v1_split["splits"]["sealed_final"]["families"],
            f"derived {len(final_fams)} sealed-final families, manifest says {v1_split['splits']['sealed_final']['families']}")
    human_fams = {t["family_id"] for t in human["teams"]}
    reserved = {"dev": dev_fams, "sealed_final": final_fams, "human_md_panel": human_fams}
    held_out_species = {
        "dev": [set(packed_species_ids(t["packed_team"])) for t in dev["teams"]],
        "sealed_final": [set(t["species_ids_sorted"]) for t in v1_teams["teams"] if t["family_id"] in final_fams],
        "human_md_panel": [set(packed_species_ids(t["packed_team"])) for t in human["teams"]],
    }
    for name, fams in reserved.items():
        require(v1_train_fams.isdisjoint(fams), f"v1 training already overlaps {name}")

    # Recover the Floette-Mega rejections through the same cleaner and validators v1 used.
    recovered_raw = recover_floette_candidates(v1_teams)
    inputs, cleaned = [], {}
    for i, cand in enumerate(recovered_raw):
        export, ev_source, exact = clean_and_enrich_export(fix_floette(cand["raw"]), dex)
        cleaned[i] = (export, ev_source, exact)
        inputs.append({"idx": i, "export": export})
    results = {r["idx"]: r for r in validate_batch_showdown(inputs, showdown_engine_root(), FORMAT_ID)} if inputs else {}

    candidates: list[dict] = []
    recovery_rejected = []
    for i, cand in enumerate(recovered_raw):
        res = results[i]
        problems = res["problems"] if not res["ok"] else [f"pikapro: {e}" for e in pk.validate(res["packed_team"], FORMAT_ID)]
        if problems:
            recovery_rejected.append({"source_id": cand["source_id"], "problems": problems})
            continue
        export, ev_source, exact = cleaned[i]
        candidates.append({
            "team_id": f"bss_floette_{re.sub(r'[^a-z0-9_]+', '_', cand['source_id'].lower())[:40]}",
            "family_id": family_hash(res["species_ids_sorted"]),
            "set_sha256": hashlib.sha256(res["packed_team"].encode("utf-8")).hexdigest(),
            "cohort": "carryover_legacy_bss",
            "source": cand["source"],
            "source_url": cand["source_url"],
            "spread_provenance": "published_exact_6of6" if ev_source == "exact_pokepaste" else f"published_partial_{exact}of6",
            "exact_ev_mons": exact,
            "note": "v1 candidate rejected only for Floette-Mega; recovered as Floette-Eternal",
            "packed_team": res["packed_team"],
            "export": export,
        })
    # gcxxblog: current-regulation builds first, then the newest older-regulation builds.
    gcxx_teams = sorted(gcxx["teams"], key=lambda t: (t["cohort"] != "gcxx_md_human", -int(t["date"].replace("-", "") or 0)))
    for t in gcxx_teams:
        candidates.append({k: t[k] for k in ("team_id", "family_id", "set_sha256", "cohort", "source", "source_url",
                                             "based_on", "regulation_tag", "team_code", "date", "spread_provenance",
                                             "packed_team")})

    chosen_fams = set(v1_train_fams)
    chosen_packed = set(v1["packed_teams"])
    added, excluded = [], []
    for c in candidates:
        hit = next((name for name, fams in reserved.items() if c["family_id"] in fams), None)
        species = set(packed_species_ids(c["packed_team"]))
        near = next((name for name, sets in held_out_species.items()
                     if any(len(species & other) >= NEAR_DUPLICATE_SPECIES for other in sets)), None)
        if hit:
            excluded.append({"team_id": c["team_id"], "reason": f"family in {hit}"})
        elif near:
            excluded.append({"team_id": c["team_id"], "reason": f"shares {NEAR_DUPLICATE_SPECIES}+ species with a {near} team"})
        elif c["packed_team"] in chosen_packed:
            excluded.append({"team_id": c["team_id"], "reason": "exact duplicate"})
        elif c["family_id"] in chosen_fams:
            excluded.append({"team_id": c["team_id"], "reason": "family already in the roster"})
        else:
            chosen_fams.add(c["family_id"])
            chosen_packed.add(c["packed_team"])
            added.append(c)

    OUT_RECOVERED.mkdir(parents=True, exist_ok=True)
    for stale in OUT_RECOVERED.glob("*.txt"):
        stale.unlink()
    for c in added:
        if "export" in c:
            (OUT_RECOVERED / f"{c['team_id']}.txt").write_text(c["export"], encoding="utf-8", newline="\n")

    # Player teams (v1 carryover + additions) form the first sampling pool, v1 synthetic the second.
    v1_carry = [int(i) for i in v1["carryover_exact_indices"]]
    v1_cbd = [int(i) for i in v1["cbd_m9_synthetic_indices"]]
    def _meta(c: dict) -> dict:
        return {k: v for k, v in c.items() if k not in ("packed_team", "export")}

    packed = [v1["packed_teams"][i] for i in v1_carry] + [c["packed_team"] for c in added] + [v1["packed_teams"][i] for i in v1_cbd]
    team_ids = [v1["team_ids"][i] for i in v1_carry] + [c["team_id"] for c in added] + [v1["team_ids"][i] for i in v1_cbd]
    meta = [v1["team_metadata"][i] for i in v1_carry] + [_meta(c) for c in added] + [v1["team_metadata"][i] for i in v1_cbd]
    cohort_indices: dict[str, list[int]] = {}
    for idx, m in enumerate(meta):
        cohort_indices.setdefault(m["cohort"], []).append(idx)
    synthetic = cohort_indices.get("cbd_m9_synthetic", [])
    player = [i for i in range(len(meta)) if i not in set(synthetic)]
    train_fams = {m["family_id"] for m in meta}
    require(len(train_fams) == len(meta), "v2 roster has two teams in one family")
    for name, fams in reserved.items():
        require(train_fams.isdisjoint(fams), f"LEAK: v2 training overlaps {name}")

    roster = {
        "schema": "md-singles-train-roster-v2",
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "showdown_commit": v1["showdown_commit"],
        "pikapro_version": pk.__version__,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "parent_roster": {"path": V1_ROSTER.relative_to(ROOT).as_posix(), "sha256": _sha(V1_ROSTER)},
        "teams": len(packed),
        "families": len(train_fams),
        "by_cohort": {k: len(v) for k, v in cohort_indices.items()},
        "dev_pool_sha256": _sha(DEV_POOL),
        "sealed_final_panel_sha256": v1_split["splits"]["sealed_final"]["sha256"],
        "human_md_panel_sha256": _sha(HUMAN_PANEL),
        "carryover_exact_indices": player,
        "cbd_m9_synthetic_indices": synthetic,
        "cohort_indices": cohort_indices,
        "team_ids": team_ids,
        "team_metadata": meta,
        "packed_teams": packed,
    }
    OUT_ROSTER.write_text(json.dumps(roster, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    v1_species = Counter(s for p in v1["packed_teams"] for s in packed_species_ids(p))
    v2_species = Counter(s for p in packed for s in packed_species_ids(p))
    gcxx_md = [t for t in gcxx["teams"] if t["cohort"] == "gcxx_md_human"]
    coverage = {
        "distinct_species": {"v1": len(v1_species), "v2": len(v2_species)},
        "species_slots": {"v1": sum(v1_species.values()), "v2": sum(v2_species.values())},
        "new_species_in_v2": sorted(set(v2_species) - set(v1_species)),
        "human_md_panel_held_out": {"v1": species_coverage(v1_species, human["teams"]),
                                    "v2": species_coverage(v2_species, human["teams"])},
        "gcxx_md_builds_in_training": {"v1": species_coverage(v1_species, gcxx_md)},
    }
    split = {
        "schema": "md-singles-split-manifest-v2",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "format_id": FORMAT_ID,
        "parent_manifest": {"path": V1_SPLIT.relative_to(ROOT).as_posix(), "sha256": _sha(V1_SPLIT)},
        "sources": {
            "gcxx": {"path": GCXX.relative_to(ROOT).as_posix(), "sha256": _sha(GCXX),
                     "permission_check": gcxx.get("permission_check")},
            "floette_recovery": "v1 candidates rejected only for 'Floette-Mega'; pastes from build/md_singles_pokepaste_cache and teams/singles_opponents",
            "excluded_sources": "yakkun.com (ai-train=no; evaluation only), op.gg, gamewith.jp, champs.pokedb.tokyo (terms forbid scraping or bulk collection)",
        },
        "splits": {
            "train": {"path": OUT_ROSTER.relative_to(ROOT).as_posix(), "sha256": _sha(OUT_ROSTER),
                      "teams": len(packed), "families": len(train_fams), "by_cohort": roster["by_cohort"]},
            "dev": v1_split["splits"]["dev"],
            "sealed_final": v1_split["splits"]["sealed_final"],
            "human_md_panel": {"path": HUMAN_PANEL.relative_to(ROOT).as_posix(), "sha256": _sha(HUMAN_PANEL),
                               "families": len(human_fams), "usage": "evaluation only"},
        },
        "sealed_final_handling": "families derived as all v1 families - v1 train - v1 dev; the panel file is not opened",
        "disjointness_verified": {"train_vs_dev": True, "train_vs_sealed_final": True, "train_vs_human_md_panel": True},
        "near_duplicate_rule": (f"added teams sharing {NEAR_DUPLICATE_SPECIES}+ of 6 species with a dev, sealed-final or human-panel "
                                "team are excluded; v1 teams are kept unchanged"),
        "added": {"count": len(added), "by_cohort": dict(Counter(c["cohort"] for c in added))},
        "excluded": {"count": len(excluded), "by_reason": dict(Counter(e["reason"] for e in excluded)), "teams": excluded},
        "floette_recovery_rejected": recovery_rejected,
        "coverage": coverage,
    }
    OUT_SPLIT.write_text(json.dumps(split, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: split[k] for k in ("added", "excluded")} | {"train": split["splits"]["train"]},
                     ensure_ascii=False, default=str)[:1500])
    print(json.dumps({k: v for k, v in coverage.items() if k != "gcxx_md_builds_in_training"}, ensure_ascii=False)[:2500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
