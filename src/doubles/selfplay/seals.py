"""Append-only split history and explicit training exposure, independent of family hashes."""
from __future__ import annotations

import copy
import itertools
import json
from collections import defaultdict
from pathlib import Path

from .corpus import SPLITS, group_and_split, load_corpus_manifest
from .provenance import digest, file_hash


def seal_keys(team: dict) -> list[str]:
    keys = [("team", team["semantic_team_id"]),
            ("roster", sorted(s["species"] for s in team["sets"]))]
    keys.extend(("five_core", list(c)) for c in itertools.combinations(sorted(s["core_id"] for s in team["sets"]),5))
    keys.extend(("source", s["source_url"]) for s in team["sources"])
    keys.extend(("parent_family", s["parent_family_id"]) for s in team["sources"] if s.get("parent_family_id"))
    # Explicit primary/aggregator lineage, where a published event/player pair exists.
    keys.extend(("lineage", s["lineage_id"]) for s in team["sources"] if s.get("lineage_id"))
    return sorted({digest(k) for k in keys})


def registry_envelope(payload: dict) -> dict:
    return {**payload, "registry_sha256": digest(payload)}


def quarantined_keys(registry: dict) -> set[str]:
    return {k for record in registry.get("quarantined_histories", []) for k in record["keys"]}


def empty_registry() -> dict:
    return registry_envelope({"schema_version":1, "generations":[], "assignments":[],
        "training_exposures":[], "historical_baseline_exposure":"unknown"})


def validate_registry(registry: dict, expected: str) -> None:
    payload={k:v for k,v in registry.items() if k != "registry_sha256"}
    if registry.get("schema_version") != 1 or digest(payload) != expected or registry.get("registry_sha256") != expected:
        raise ValueError("Seal registry hash/schema mismatch")
    for a in registry["assignments"]:
        if a["split"] not in SPLITS or not a["keys"]:
            raise ValueError("Invalid seal assignment")
    keyed=defaultdict(set)
    for a in registry["assignments"]:
        for key in a["keys"]: keyed[key].add(a["split"])
    retired=quarantined_keys(registry)
    if any(len(v)>1 and k not in retired for k,v in keyed.items()):
        raise ValueError("Seal history contains conflicting restrictions")
    if any(not r.get("reason") or not r.get("inputs") or not r["keys"] for r in registry.get("quarantined_histories", [])):
        raise ValueError("Historical quarantine requires explicit evidence and reason")
    exposed={k for e in registry["training_exposures"] for k in e["keys"]}
    if any(exposed.intersection(a["keys"]) for a in registry["assignments"] if a["split"] != "train"):
        raise ValueError("Actual training exposure contaminates a sealed family")


def merge_diagnostic_histories(registry: dict, references: list[dict], root: Path) -> dict:
    """Retain branch histories verbatim; retire conflicting components from every arm.

    Diagnostic builds never trained or opened outcomes. Conflicting *nominal*
    assignments still cannot be reused as clean data by choosing one history.
    """
    validate_registry(registry,registry["registry_sha256"])
    payload=copy.deepcopy({k:v for k,v in registry.items() if k!="registry_sha256"})
    inputs=[]
    for ref in references:
        path=root/ref["path"]; run=json.loads(path.read_text(encoding="utf-8"))
        if digest({k:v for k,v in run.items() if k!="manifest_sha256"})!=ref["manifest_sha256"] or run["manifest_sha256"]!=ref["manifest_sha256"]:
            raise ValueError("Historical run envelope mismatch")
        binding=run["resolved_config"]["seal_registry"]; rp=Path(binding["path"])
        if file_hash(rp)!=binding["sha256"]: raise ValueError("Historical registry bytes changed")
        history=json.loads(rp.read_text(encoding="utf-8"));validate_registry(history,binding["registry_sha256"])
        for field in ("generations","assignments","training_exposures","quarantined_histories"):
            existing={digest(x) for x in payload.get(field,[])}
            for entry in history.get(field,[]):
                if digest(entry) not in existing:
                    payload.setdefault(field,[]).append(copy.deepcopy(entry));existing.add(digest(entry))
        inputs.append({**ref,"run_file_sha256":file_hash(path),"registry":binding})
    if not inputs: return registry
    keyed=defaultdict(set)
    for a in payload["assignments"]:
        for key in a["keys"]: keyed[key].add(a["split"])
    conflicts={k for k,splits in keyed.items() if len(splits)>1}
    retired=conflicts|quarantined_keys(payload)
    # Retire the entire transitive family, including alternate keys and spreads.
    while True:
        expanded=retired|{k for a in payload["assignments"] if retired.intersection(a["keys"]) for k in a["keys"]}
        if expanded==retired: break
        retired=expanded
    if conflicts:
        payload.setdefault("quarantined_histories",[]).append({"keys":sorted(retired),"conflicting_keys":sorted(conflicts),
            "reason":"Conflicting provisional diagnostic splits; all connected lineages excluded from every active arm without rewriting history",
            "inputs":inputs,"exposure":"No training or outcome evaluation occurred in these diagnostic builds"})
    payload["generations"].append({"kind":"merge_diagnostic_histories","inputs":inputs,
        "parent_registry_sha256":registry["registry_sha256"],"generation_id":digest([registry["registry_sha256"],inputs])})
    result=registry_envelope(payload);validate_registry(result,result["registry_sha256"])
    return result


def append_generation(registry: dict, teams: list[dict], generation: dict) -> dict:
    validate_registry(registry, registry["registry_sha256"])
    payload=copy.deepcopy({k:v for k,v in registry.items() if k != "registry_sha256"})
    generation={**generation,"parent_registry_sha256":registry["registry_sha256"]}
    generation_id=digest(generation)
    if any(g["generation_id"] == generation_id for g in payload["generations"]):
        raise ValueError("Generation already recorded")
    payload["generations"].append({**generation,"generation_id":generation_id})
    for t in sorted(teams,key=lambda t:t["semantic_team_id"]):
        payload["assignments"].append({"semantic_team_id":t["semantic_team_id"],"keys":seal_keys(t),
            "split":t["split"],"family_id":t["family_id"],"family_aliases":t.get("family_aliases",[]),"generation_id":generation_id})
    result=registry_envelope(payload)
    validate_registry(result,result["registry_sha256"])
    return result


def bootstrap_prior_run(path: Path, expected_envelope: str, engine_hash: str) -> tuple[list[dict], dict]:
    run=json.loads(path.read_text(encoding="utf-8"))
    if run.get("manifest_sha256") != expected_envelope or digest({k:v for k,v in run.items() if k!="manifest_sha256"}) != expected_envelope:
        raise ValueError("Prior run envelope mismatch")
    teams=[]
    for split in SPLITS:
        ref=run["resolved_config"]["corpus_hashes"][split]
        teams.extend(load_corpus_manifest(Path(ref["path"]),expected_sha256=ref["sha256"],
            engine_tree_sha256=engine_hash,required_split=split,allow_sealed=True)["teams"])
    if ref_registry := run["resolved_config"].get("seal_registry"):
        registry_path=Path(ref_registry["path"])
        if file_hash(registry_path) != ref_registry["sha256"]: raise ValueError("Prior registry bytes changed")
        registry=json.loads(registry_path.read_text(encoding="utf-8"))
        validate_registry(registry,ref_registry["registry_sha256"])
        return teams,registry
    registry=append_generation(empty_registry(),teams,{"kind":"bootstrap_prior_corpus", "run_path":str(path.resolve()),
        "run_file_sha256":file_hash(path),"run_envelope_sha256":expected_envelope,
        "exposure_note":"Nominal training assignment does not assert actual training. No new-pipeline training occurred in this run."})
    return teams,registry


def assign_with_seals(teams: list[dict], registry: dict, *, seed: int, fractions: dict) -> tuple[list[dict],dict,list[dict]]:
    """Quarantine new bridges; never promote trained or nominal train families into holdouts."""
    validate_registry(registry,registry["registry_sha256"])
    by_key=defaultdict(list)
    prior_ids={a["semantic_team_id"] for a in registry["assignments"]}
    for a in registry["assignments"]:
        for k in a["keys"]: by_key[k].append(a)
    rows=copy.deepcopy(teams)
    retired=quarantined_keys(registry)
    quarantined=[{"semantic_team_id":t["semantic_team_id"],"source_urls":[s["source_url"] for s in t["sources"]],
        "reason":"connected to conflicting diagnostic split history"} for t in rows if retired.intersection(seal_keys(t))]
    rows=[t for t in rows if not retired.intersection(seal_keys(t))]
    # Components before assignment, using the exact same conservative key policy.
    parents=list(range(len(rows))); seen={}
    def find(i):
        while parents[i]!=i: parents[i]=parents[parents[i]]; i=parents[i]
        return i
    for i,t in enumerate(rows):
        for k in seal_keys(t):
            if k in seen: parents[find(i)]=find(seen[k])
            seen[k]=i
    groups=defaultdict(list)
    for i,t in enumerate(rows): groups[find(i)].append(t)
    admitted=[]
    for component in groups.values():
        restrictions={a["split"] for t in component for k in seal_keys(t) for a in by_key[k]}
        restrictions.update(t["split"] for t in component if t.get("split") in SPLITS)
        if len(restrictions)>1:
            for t in component:
                if t["semantic_team_id"] in prior_ids:
                    admitted.append(t)
                else:
                    quarantined.append({"semantic_team_id":t["semantic_team_id"],"source_urls":[s["source_url"] for s in t["sources"]],
                        "reason":"new component bridges persistent split restrictions", "splits":sorted(restrictions)})
        else: admitted.extend(component)
    for t in admitted:
        matches={digest(a):a for k in seal_keys(t) for a in by_key[k]}.values()
        matches=list(matches)
        restrictions={a["split"] for a in matches}
        if len(restrictions)>1: raise ValueError("Existing team bridges incompatible seals; evaluation lineage requires explicit retirement")
        if restrictions: t["split"]=next(iter(restrictions))
        t["family_aliases"]=sorted({a["family_id"] for a in matches} | {f for a in matches for f in a.get("family_aliases",[])})
    admitted,summary=group_and_split(admitted,seed=seed,fractions=fractions)
    summary["bridge_quarantines"]=len(quarantined)
    return admitted,summary,quarantined
