"""Bind P3 exclusions to the P1b training arm and transitive mechanics inventory."""
import argparse
import collections
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.provenance import digest,file_hash,write_json
from config.regulation import REGULATION


def coverage(out):
    if out.exists():raise ValueError("Preserve existing coverage evidence")
    recipe=json.loads((ROOT/"config/selfplay/p3.json").read_text(encoding="utf-8"))
    release_path=ROOT/"tmp/selfplay-p1b-build-05/run-manifest.json"
    release=json.loads(release_path.read_text(encoding="utf-8"))
    if digest({k:v for k,v in release.items() if k!="manifest_sha256"})!=release["manifest_sha256"]:raise ValueError("P1b envelope changed")
    for row in release["artifacts"].values():
        if file_hash(Path(row["path"]))!=row["sha256"]:raise ValueError("P1b artifact changed")
    train_path=Path(release["artifacts"]["corpus-train.json"]["path"])
    train=json.loads(train_path.read_text(encoding="utf-8"))
    if train["split"]!="train" or train["sealed"] or train["format_id"]!=REGULATION.doubles_format:raise ValueError("Wrong training arm")
    inventory_path=ROOT/recipe["mechanics_inventory"];delta_path=ROOT/recipe["mechanics_delta"]
    inventory=json.loads(inventory_path.read_text(encoding="utf-8"));delta=json.loads(delta_path.read_text(encoding="utf-8"))
    norm=lambda x:"".join(c for c in str(x).lower() if c.isalnum())
    domain={norm(s["species"]):norm(s["ability"]) for s in recipe["domain"]}
    rows=[];reasons=collections.Counter()
    for team in train["teams"]:
        excluded=set()
        for s in team["sets"]:
            species=norm(s["species"])
            if species not in domain:excluded.add("species_outside_slice")
            elif norm(s["ability"])!=domain[species]:excluded.add("ability_outside_fixed_set")
            if [norm(m) for m in s.get("move_order",s["moves"])]!=recipe["moves"]:excluded.add("moves_outside_exact_two_move_domain")
            if s["item"]:excluded.add("held_item")
            if any(s["points"].values()) or s["nature"].lower()!="hardy" or s["gender"].lower()!="m":excluded.add("allocation_nature_or_gender_outside_fixed_set")
        reasons.update(excluded);rows.append({"semantic_team_id":team["semantic_team_id"],"admitted":not excluded,"reasons":sorted(excluded)})
    payload={"schema":"p3-coverage-v1","format_id":REGULATION.doubles_format,"p1b_manifest_sha256":release["manifest_sha256"],
        "training_sha256":file_hash(train_path),"training_teams":len(rows),"admitted_training_teams":sum(r["admitted"] for r in rows),
        "excluded_training_teams":sum(not r["admitted"] for r in rows),"exclusion_counts":dict(reasons),"teams":rows,
        "inventory_sha256":file_hash(inventory_path),"delta_sha256":file_hash(delta_path),
        "transitive_counts":{k:len(v) for k,v in inventory["corpus_transitive"].items()},
        "unadmitted_broad_callbacks":inventory["unresolved_callbacks_and_references"],"delta":delta,
        "narrowly_tested_mechanics":["preview bring-four and ordered leads","priority, speed and named ties","explicit ally/foe targets and retargeting","fixed Night Shade damage","Protect chains and block/failure events","voluntary switching","single/double replacement and waits","faints and terminal all-brought-fainted","PP decrement and transactional Struggle exit","public HP bounds, identities, revealed moves, CTS/OTS, complete event history"],
        "required_broad_interactions":inventory["required_interactions"],"off_corpus_closure":inventory["off_corpus"],
        "next_ordered_mechanics":["targeting/spread/redirection","general damage/stat modifiers","status/volatile lifecycle","entry/end-turn effects","weather/terrain/screens","items/abilities","Mega transitions","pivots/replacements","multi-turn/conditional moves","PP/Struggle","Perish/trapping"],
        "status":"Restricted synthetic legal matchup only. Broad P3 and training admission fail closed; no replication or playing strength achieved."}
    write_json(out,payload|{"manifest_sha256":digest(payload)});return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();print(coverage(a.out))
