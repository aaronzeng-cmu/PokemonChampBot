"""Build the sealed 60-family Reg M-D final confirmation panel and expanded M-D v2 training roster.

Strict disjointness guarantees (enforced by family_id = SHA-256 of sorted 6 species IDs):
  - data/reg_md/md_dev_pool_v1.json (24 dev teams)
  - config/selfplay/md_final_panel_v1.json (60 strictly untouched real competitive M-D families;
    disjoint from dev_pool_v1, disjoint from Day-1 md_train_roster_v1, and disjoint from carryover_921)
  - data/reg_md/md_train_roster_v2.json (all remaining validated real competitive M-D teams,
    including Day-1 MetaVGC exact-EV teams + today's Limitless/MetaVGC refresh, PLUS carryover_921
    for optional mixed or pure-100%-M-D sampling via --md-team-sample-prob).

Every packed team is strictly validated by native pikapro==0.3.0 (`pk.validate(packed, 'championsvgc') == []`).
"""
from __future__ import annotations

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

from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro

DEV_POOL_PATH = ROOT / "data/reg_md/md_dev_pool_v1.json"
ROSTER_V1_PATH = ROOT / "data/reg_md/md_train_roster_v1.json"
COMP_TEAMS_PATH = ROOT / "data/reg_md/md_competitive_teams.json"
FINAL_PANEL_OUT = ROOT / "config/selfplay/md_final_panel_v1.json"
ROSTER_V2_OUT = ROOT / "data/reg_md/md_train_roster_v2.json"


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


def main() -> int:
    pk = load_pikapro()
    print(f"[build_md_v2] pikapro={pk.__version__} format={FORMAT}", flush=True)

    dev_pool = json.loads(DEV_POOL_PATH.read_text(encoding="utf-8"))
    roster_v1 = json.loads(ROSTER_V1_PATH.read_text(encoding="utf-8"))
    comp = json.loads(COMP_TEAMS_PATH.read_text(encoding="utf-8"))

    dev_fams = {packed_family_hash(t["packed_team"]) for t in dev_pool["teams"]}
    v1_carryover_packed = [roster_v1["packed_teams"][i] for i in roster_v1["carryover_indices"]]
    v1_md_packed = [roster_v1["packed_teams"][i] for i in roster_v1["md_indices"]]
    v1_md_ids = list(roster_v1.get("md_team_ids") or [f"v1_md_{i}" for i in range(len(v1_md_packed))])
    carryover_fams = {packed_family_hash(p) for p in v1_carryover_packed}
    v1_md_fams = {packed_family_hash(p) for p in v1_md_packed}

    print(
        f"[build_md_v2] loaded dev={len(dev_pool['teams'])} ({len(dev_fams)} fams), "
        f"carryover={len(v1_carryover_packed)} ({len(carryover_fams)} fams), "
        f"v1_md={len(v1_md_packed)} ({len(v1_md_fams)} fams), "
        f"fresh_comp={len(comp['teams'])}",
        flush=True,
    )

    # 1. Select 60 strictly untouched real competitive M-D families for FINAL CONFIRMATION PANEL
    # Disjoint from dev_pool_v1, disjoint from Day-1 v1_md (already trained on in md_tranche_5m_seed0),
    # and disjoint from carryover_921!
    forbidden_for_panel = dev_fams | v1_md_fams | carryover_fams
    panel_candidates_by_fam: dict[str, dict[str, Any]] = {}
    for t in comp["teams"]:
        packed = t["packed_team"]
        fam = packed_family_hash(packed)
        if fam in forbidden_for_panel:
            continue
        if not t.get("has_md_newcomer", False):
            continue
        if pk.validate(packed, FORMAT):
            continue
        # Keep 1 representative per family (prefer higher-fidelity EV source)
        if fam not in panel_candidates_by_fam:
            panel_candidates_by_fam[fam] = t

    print(f"[build_md_v2] eligible untouched newcomer M-D families for final panel: {len(panel_candidates_by_fam)}", flush=True)
    assert len(panel_candidates_by_fam) >= 60, f"Need >=60 untouched M-D families, found {len(panel_candidates_by_fam)}"

    # Deterministic diversity-aware selection: sort families by species rarity + newcomer diversity,
    # then sample 60 with fixed seed so the sealed panel represents the real M-D metagame broadly.
    rng = random.Random(20261203)
    fam_keys = sorted(panel_candidates_by_fam.keys())
    rng.shuffle(fam_keys)
    # Greedy diversity pass over shuffled order: prefer teams adding under-represented newcomer species
    selected_fams: list[str] = []
    seen_species: Counter[str] = Counter()
    remaining = list(fam_keys)
    while len(selected_fams) < 60 and remaining:
        # Pick from next 12 shuffled candidates the one maximizing new/rare species coverage
        window = remaining[:12]
        best_fam = min(
            window,
            key=lambda fk: sum(seen_species[to_id(s)] for s in panel_candidates_by_fam[fk]["species"]),
        )
        selected_fams.append(best_fam)
        remaining.remove(best_fam)
        for s in panel_candidates_by_fam[best_fam]["species"]:
            seen_species[to_id(s)] += 1

    panel_fams = set(selected_fams)
    assert len(panel_fams) == 60
    assert panel_fams.isdisjoint(dev_fams)
    assert panel_fams.isdisjoint(v1_md_fams)
    assert panel_fams.isdisjoint(carryover_fams)

    panel_teams = []
    for idx, fk in enumerate(selected_fams):
        t = panel_candidates_by_fam[fk]
        panel_teams.append({
            "panel_index": idx,
            "team_id": t["team_id"],
            "family_id": fk,
            "source": t["source"],
            "tournament": t.get("tournament", ""),
            "player": t.get("player", ""),
            "ev_source": t.get("ev_source", ""),
            "species": t["species"],
            "md_newcomer_highlights": t.get("md_newcomer_highlights", {}),
            "packed_team": t["packed_team"],
            "runtime_team": t["runtime_team"],
        })

    panel_payload = {
        "schema": "md-final-panel-v1",
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "format_id": "gen9championsvgc2026regmd",
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "pikapro_version": pk.__version__,
        "seed": 20261203,
        "sealed_policy": "NEVER_TRAIN_ON_THESE_FAMILIES_FINAL_CONFIRMATION_ONLY",
        "team_count": len(panel_teams),
        "unique_families": len(panel_fams),
        "unique_species_covered": len(seen_species),
        "top_species": seen_species.most_common(20),
        "disjoint_from": {
            "md_dev_pool_v1": True,
            "md_train_roster_v1_md_teams": True,
            "carryover_921": True,
        },
        "teams": panel_teams,
    }
    FINAL_PANEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    panel_text = json.dumps(panel_payload, indent=2) + "\n"
    FINAL_PANEL_OUT.write_text(panel_text, encoding="utf-8")
    panel_sha = hashlib.sha256(FINAL_PANEL_OUT.read_bytes()).hexdigest()
    print(f"[build_md_v2] SEALED {FINAL_PANEL_OUT} | 60 teams / 60 families / {len(seen_species)} unique species | sha256={panel_sha[:16]}...", flush=True)

    # 2. Build expanded md_train_roster_v2.json
    # Merge Day-1 validated M-D teams (preserving exact-EV MetaVGC teams!) + today's fresh 528 teams,
    # strictly excluding dev_fams AND sealed panel_fams!
    reserved_eval_fams = dev_fams | panel_fams
    md_train_packed: list[str] = []
    md_train_ids: list[str] = []
    seen_packed: set[str] = set(v1_carryover_packed)
    md_train_fams: set[str] = set()
    skipped_eval_overlap = 0
    skipped_pikapro_invalid = 0

    # First add fresh comp teams (deduplicated by exact packed, highest-EV first)
    for t in comp["teams"]:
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
        seen_packed.add(packed)
        md_train_packed.append(packed)
        md_train_ids.append(t["team_id"])
        md_train_fams.add(fam)

    # Also merge any Day-1 v1 M-D teams (e.g. earlier MetaVGC exact-EV teams) not already present
    v1_recovered = 0
    for tid, packed in zip(v1_md_ids, v1_md_packed):
        fam = packed_family_hash(packed)
        if fam in reserved_eval_fams:
            continue
        if packed in seen_packed:
            continue
        if pk.validate(packed, FORMAT):
            skipped_pikapro_invalid += 1
            continue
        seen_packed.add(packed)
        md_train_packed.append(packed)
        md_train_ids.append(f"v1_carry_{tid}")
        md_train_fams.add(fam)
        v1_recovered += 1

    # Validate carryover teams under pikapro 0.3.0 too (exclude any that overlap sealed eval fams!)
    clean_carryover: list[str] = []
    for packed in v1_carryover_packed:
        fam = packed_family_hash(packed)
        if fam in reserved_eval_fams:
            continue
        if pk.validate(packed, FORMAT):
            skipped_pikapro_invalid += 1
            continue
        clean_carryover.append(packed)

    combined_packed = clean_carryover + md_train_packed
    carryover_indices = list(range(len(clean_carryover)))
    md_indices = list(range(len(clean_carryover), len(combined_packed)))
    all_train_fams = {packed_family_hash(p) for p in combined_packed}

    # Final airtight disjointness assertions!
    assert all_train_fams.isdisjoint(dev_fams), "LEAK: train_v2 overlaps md_dev_pool_v1!"
    assert all_train_fams.isdisjoint(panel_fams), "LEAK: train_v2 overlaps md_final_panel_v1!"
    assert skipped_pikapro_invalid == 0, f"Unexpected pikapro validation failures: {skipped_pikapro_invalid}"

    # Verify every team in combined_packed passes pikapro==0.3.0
    for idx, p in enumerate(combined_packed):
        errs = pk.validate(p, FORMAT)
        assert not errs, f"Team {idx} failed pikapro 0.3.0 validate: {errs}"

    md_species_counts = Counter(to_id(s) for p in md_train_packed for s in packed_species(p))
    roster_v2 = {
        "schema": "md-train-roster-v2",
        "format_id": "gen9championsvgc2026regmd",
        "showdown_commit": "fa76963dc18f29769c412915476caec2864aff5a",
        "pikapro_version": pk.__version__,
        "built_at_utc": datetime.now(timezone.utc).isoformat(),
        "teams": len(combined_packed),
        "families": len(all_train_fams),
        "carryover_count": len(clean_carryover),
        "real_md_count": len(md_train_packed),
        "real_md_families": len(md_train_fams),
        "real_md_unique_species": len(md_species_counts),
        "v1_metavgc_recovered": v1_recovered,
        "eval_overlap_excluded": skipped_eval_overlap,
        "sealed_final_panel_sha256": panel_sha,
        "carryover_indices": carryover_indices,
        "md_indices": md_indices,
        "md_team_ids": md_train_ids,
        "top_md_species": md_species_counts.most_common(25),
        "packed_teams": combined_packed,
    }
    ROSTER_V2_OUT.write_text(json.dumps(roster_v2, indent=2) + "\n", encoding="utf-8")
    v2_sha = hashlib.sha256(ROSTER_V2_OUT.read_bytes()).hexdigest()
    print(
        f"[build_md_v2] BUILT {ROSTER_V2_OUT} | total={len(combined_packed)} teams "
        f"(carryover={len(clean_carryover)} + real_md={len(md_train_packed)} across {len(md_train_fams)} unique real M-D families, "
        f"{len(md_species_counts)} unique species, +{v1_recovered} Day-1 MetaVGC preserved) | "
        f"100% pikapro {pk.__version__} validated | ZERO overlap with dev24 & sealed final60 | sha256={v2_sha[:16]}...",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
