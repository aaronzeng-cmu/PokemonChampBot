"""Validate and seal the captured P1b batch with explicit role-aware point assumptions."""
from __future__ import annotations
import argparse,copy,json,shutil,sys,time
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from src.doubles.selfplay.corpus import SPLITS,assert_no_leakage,corpus_manifest,load_corpus_manifest,verify_engine_manifest,merge_admitted_teams
from src.doubles.selfplay.provenance import command,digest,file_hash,git_inventory,run_manifest,write_json
from src.doubles.selfplay.sampling import event_groups,sample_training_batch,sampling_event_groups
from src.doubles.selfplay.seals import append_generation,assign_with_seals,bootstrap_prior_run,merge_diagnostic_histories,quarantined_keys,seal_keys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,default=ROOT/"config/selfplay/p1b.json")
    parser.add_argument("--sources",type=Path,required=True); parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--test-report",type=Path,action="append",default=[])
    args=parser.parse_args(); out=args.out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/"tmp"): parser.error("Use a fresh workspace tmp output")
    out.mkdir(parents=True); started=time.perf_counter(); recipe=json.loads(args.config.read_text(encoding="utf-8"))
    ep=ROOT/recipe["engine_manifest"]; e=json.loads(ep.read_text(encoding="utf-8")); engine_root=Path(e["runtime_tree"]["root"])
    engine=verify_engine_manifest(ep,engine_root)
    if engine["actual"]["format_id"]!=REGULATION.doubles_format: raise ValueError("Engine/current regulation mismatch")
    prior_ref=recipe["prior_run"]; prior_path=ROOT/prior_ref["path"]
    prior_manifest=json.loads(prior_path.read_text(encoding="utf-8"))
    prior_engine_hash=prior_manifest["resolved_config"]["engine_manifest"]["tree_sha256"]
    if prior_engine_hash not in (engine["tree_sha256"],e.get("origin",{}).get("tree_sha256")):
        raise ValueError("Prior corpus has no declared lineage to this engine")
    prior,registry=bootstrap_prior_run(prior_path,prior_ref["manifest_sha256"],prior_engine_hash)
    registry=merge_diagnostic_histories(registry,recipe.get("diagnostic_seal_histories",[]),ROOT)
    if any(quarantined_keys(registry).intersection(seal_keys(t)) for t in prior):
        raise ValueError("Diagnostic history conflicts with authoritative P1; explicit evaluation lineage resolution required")
    acquisition_manifest=json.loads((args.sources/"manifest.json").read_text(encoding="utf-8"))
    if file_hash(args.sources/"candidates.json")!=acquisition_manifest["candidates_sha256"] or file_hash(args.sources/"acquisition.json")!=acquisition_manifest["audit_sha256"]:
        raise ValueError("Acquisition artifact changed")
    candidates=json.loads((args.sources/"candidates.json").read_text(encoding="utf-8"))
    audit=json.loads((args.sources/"acquisition.json").read_text(encoding="utf-8"))
    originals={}
    def freeze_receipt(receipt):
        if not receipt.get("path"): return receipt
        src=Path(receipt["path"])
        if file_hash(src)!=receipt["sha256"]: raise ValueError("Original source bytes changed")
        dest=out/"originals"/(receipt["sha256"]+".body"); dest.parent.mkdir(exist_ok=True)
        if not dest.exists(): shutil.copyfile(src,dest)
        originals[digest([receipt["url"],receipt.get("request_body"),receipt["sha256"]])]=dict(receipt,path=str(dest))
        return dict(receipt,path=str(dest))
    audit["receipts"]=[freeze_receipt(r) for r in audit["receipts"]]
    for t in prior:
        t["base_team_id"]=digest(sorted(s["core_id"] for s in t["sets"]))
        for s in t["sources"]: s["original_paste"]=freeze_receipt(s["original_paste"])
    for c in candidates:
        c["raw_receipt"]=freeze_receipt(c["raw_receipt"])
        for s in c["sources"]:
            s["original_paste"]=freeze_receipt(s["original_paste"])
            if s["source"].get("structured_receipt"): s["source"]["structured_receipt"]=freeze_receipt(s["source"]["structured_receipt"])
            if s["source"].get("event_receipt"): s["source"]["event_receipt"]=freeze_receipt(s["source"]["event_receipt"])
    def node_phase(name,payload):
        input_path=out/f"{name}-input.json"; write_json(input_path,{"format_id":REGULATION.doubles_format,**payload})
        run=command(["node",str(ROOT/"scripts/selfplay_expand_validator.js"),str(engine_root),str(input_path)],timeout=recipe["limits"]["validator_timeout_seconds"])
        if run["exit_code"]!=0: write_json(out/f"{name}-failure.json",run); raise RuntimeError(f"{name} failed")
        data=json.loads(run["stdout"]); write_json(out/f"{name}.json",data); return data
    prior_candidates=[{"candidate_id":t["semantic_team_id"],"paste":t["normalized_paste"],
        "original_paste":Path(t["sources"][0]["original_paste"]["path"]).read_text(encoding="utf-8"),
        "stat_system":"champions_points","provenance":t["sources"],
        "secondary_records":[s["structured_record"] for s in t["sources"] if s.get("structured_record")],
        "source_identity_aliases":prior_manifest["resolved_config"].get("source_identity_aliases",{})} for t in prior]
    revalidated=node_phase("validate-prior",{"phase":"validate_prior","candidates":prior_candidates})
    if any(not r["passed"] or r["semantic_team_id"]!=r["candidate_id"] for r in revalidated["results"]):
        raise ValueError("Authoritative prior team failed independent revalidation against clean engine")
    print(f"Checking observed composition of {len(candidates)} captured teams...",flush=True)
    prepared=node_phase("prepare",{"phase":"prepare","candidates":candidates})
    accepted=[p for p in prepared["results"] if p["passed"]]
    combined,pre_summary,quarantine=assign_with_seals(prior+accepted,registry,seed=recipe["seed"],fractions=recipe["target_family_fractions"])
    # Freeze composition restrictions before reading donors or generating any allocation.
    registry=append_generation(registry,combined,{"kind":"composition_before_imputation","out":str(out),"input_sha256":file_hash(out/"prepare.json")})
    write_json(out/"composition-seals.json",registry)
    safe_ids={t["candidate_id"] for t in combined if t.get("candidate_id")}
    accepted=[p for p in accepted if p["candidate_id"] in safe_ids]
    by_candidate={c["candidate_id"]:c for c in candidates}
    # Only the original frozen training split fits this first donor generation.
    train_ref=prior_manifest["resolved_config"]["corpus_hashes"]["train"]
    train=load_corpus_manifest(Path(train_ref["path"]),expected_sha256=train_ref["sha256"],engine_tree_sha256=prior_engine_hash,required_split="train")
    donor_source=out/"donor-role-input.json";write_json(donor_source,train["teams"])
    script='const fs=require("fs"),v=require(process.argv[1]),S=require(process.argv[2]);const d=S.Dex.forFormat(process.argv[3]);const teams=JSON.parse(fs.readFileSync(process.argv[4],"utf8"));const pool=new Map();for(const t of teams)for(const s of t.sets)pool.set(s.semantic_set_id,{...s,split:"train",role:v.role(s,d,t.sets.some(x=>x.moves.includes("trickroom")))});process.stdout.write(JSON.stringify([...pool.values()].sort((a,b)=>a.semantic_set_id.localeCompare(b.semantic_set_id))));'
    run=command(["node","-e",script,str(ROOT/"scripts/selfplay_spreads.js"),str(engine_root/"dist/sim"),REGULATION.doubles_format,str(donor_source)],timeout=30)
    if run["exit_code"]!=0: raise RuntimeError(run)
    donors=json.loads(run["stdout"]);write_json(out/"donor-pool.json",donors)
    donor_binding={"path":str(out/"donor-pool.json"),"sha256":file_hash(out/"donor-pool.json")}
    imputation={**recipe["imputation"],"donor_pool_sha256":digest(donors)}
    print(f"Completing explicit stat assumptions for {len(accepted)} non-quarantined candidates...",flush=True)
    finished=node_phase("finish",{"phase":"finish","candidates":[by_candidate[p["candidate_id"]] for p in accepted],
        "prepared":accepted,"donors":donors,"imputation":imputation})
    teams=copy.deepcopy(prior)
    for r in finished["results"]:
        if not r["passed"]: continue
        c=by_candidate[r["candidate_id"]]
        sources=[{**s,"spread_provenance":r["spread_provenance"],"normalizations":r["normalizations"],
            "observed_members":r["observed_members"]} for s in c["sources"]]
        teams.append({**{k:r[k] for k in ("semantic_team_id","sets","normalized_paste","packed_team","tags","base_team_id")},"sources":sources})
    merged=merge_admitted_teams(teams);duplicates=len(teams)-len(merged)
    final,summary,late_quarantine=assign_with_seals(merged,registry,seed=recipe["seed"],fractions=recipe["target_family_fractions"])
    if late_quarantine: raise ValueError("Final semantic identities unexpectedly bridged composition seals")
    registry=append_generation(registry,final,{"kind":"validated_corpus","out":str(out),"imputation_sha256":digest(imputation)})
    write_json(out/"seal-registry.json",registry)
    binding={"path":str(out/"seal-registry.json"),"sha256":file_hash(out/"seal-registry.json"),"registry_sha256":registry["registry_sha256"]}
    corpus_files={}; smoke=[]; families=set()
    for t in final:
        if t["split"]=="train" and t["family_id"] not in families: smoke.append(t);families.add(t["family_id"])
        if len(smoke)==8: break
    for split in (*SPLITS,"smoke"):
        manifest=corpus_manifest(smoke if split=="smoke" else final,split=split,engine=engine,format_id=REGULATION.doubles_format,protocol=recipe["selection_protocol"])
        manifest.update(schema_version=2,seal_registry=binding,imputation=imputation,donor_pool=donor_binding)
        target=out/f"corpus-{split}.json";write_json(target,manifest)
        corpus_files[split]={"path":str(target),"sha256":file_hash(target),"teams":len(manifest["teams"]),"families":len({t["family_id"] for t in manifest["teams"]})}
        load_corpus_manifest(target,expected_sha256=file_hash(target),engine_tree_sha256=engine["tree_sha256"],required_split=split,allow_sealed=True)
    train_rows=[t for t in final if t["split"]=="train"]
    batch=sample_training_batch(train_rows,size=64,seed=recipe["seed"],max_event_fraction=recipe["sampling"]["max_event_fraction"])
    write_json(out/"sampling-smoke.json",{"semantic_ids":[t["semantic_team_id"] for t in batch],"events":dict(Counter(g for t in batch for g in sampling_event_groups(t))),"policy":recipe["sampling"]})
    inventory_input=out/"inventory-input.json";write_json(inventory_input,{"teams":[{"passed":True,**t} for t in final]})
    script='const fs=require("fs"),v=require(process.argv[1]),S=require(process.argv[2]);const x=JSON.parse(fs.readFileSync(process.argv[4],"utf8"));process.stdout.write(JSON.stringify(v.mechanicsInventory(x.teams,S,process.argv[3])));'
    run=command(["node","-e",script,str(ROOT/"scripts/selfplay_corpus_validator.js"),str(engine_root/"dist/sim"),REGULATION.doubles_format,str(inventory_input)],timeout=180)
    if run["exit_code"]!=0: raise RuntimeError("Mechanics inventory failed")
    mechanics=json.loads(run["stdout"]);write_json(out/"mechanics.json",mechanics)
    def diversity(rows):
        return {"teams":len(rows),"base_teams":len({t["base_team_id"] for t in rows}),"families":len({t["family_id"] for t in rows}),
            "rosters":len({tuple(sorted(s["species"] for s in t["sets"])) for t in rows}),
            "events_or_source_groups":dict(Counter(g for t in rows for g in event_groups(t))),
            "organizers":dict(Counter(s["source"]["organizer"] for t in rows for s in t["sources"] if s["source"].get("organizer"))),
            "rules_periods":dict(Counter(str(s["original_rules"]) for t in rows for s in t["sources"])),
            "archetypes":dict(Counter(tag for t in rows for tag in t["tags"])),
            "species":dict(Counter(s["species"] for t in rows for s in t["sets"])),"moves":len({m for t in rows for s in t["sets"] for m in s["moves"]}),
            "items":len({s["item"] for t in rows for s in t["sets"]}),
            "mega_items":dict(Counter(s["item"] for t in rows for s in t["sets"] if s["item"] in mechanics["corpus_mega_items"])),
            "spread_status":dict(Counter(p["status"] for t in rows for p in t["sources"][0]["spread_provenance"])),
            "source_collections":dict(Counter(collection for t in rows for collection in {s["source"].get("collection",s["source"].get("name",s["source"].get("source","unknown"))) for s in t["sources"]})),
            "assumption_methods":dict(Counter(p["imputation"]["method"] for t in rows for p in t["sources"][0]["spread_provenance"] if p["status"]=="imputed"))}
    tests=[]
    for i,p in enumerate(args.test_report):
        dest=out/f"tests-{i}.xml";shutil.copyfile(p,dest);x=ET.parse(dest).getroot()
        tests.append({"path":str(dest),"sha256":file_hash(dest),"tests":len(list(x.iter("testcase"))),"failures":len(list(x.iter("failure"))),"errors":len(list(x.iter("error"))),"skips":len(list(x.iter("skipped")))})
    report={"captured_candidates":len(candidates),"composition_admitted":len([p for p in prepared["results"] if p["passed"]]),
        "bridge_quarantines":len(quarantine),"validation_admitted_candidates":sum(r["passed"] for r in finished["results"]),"duplicates":duplicates,
        "diversity":{s:diversity([t for t in final if t["split"]==s]) for s in SPLITS},"split_summary":summary,
        "added_training_teams":len(train_rows)-len(train["teams"]),"training_donor_sets":len(donors),"donor_pool_sha256":digest(donors),
        "normalization_counts":dict(Counter(n["reason"] for r in finished["results"] if r["passed"] for n in r["normalizations"])),
        "prior_revalidation":{"teams":len(prior),"passed":sum(r["passed"] for r in revalidated["results"]),"elapsed_ms":revalidated["elapsed_ms"]},
        "acquisition_to_training_yield":{"new_unique_training_teams":len(train_rows)-len(train["teams"]),
            "captured_candidates":len(candidates),"fraction":(len(train_rows)-len(train["teams"]))/len(candidates)},
        "multisource_teams":sum(len({s["source_url"] for s in t["sources"]})>1 for t in final),
        "primary_and_aggregator_teams":sum(any(s.get("original_kind")=="public_ots_html" for s in t["sources"]) and
            any(s.get("original_kind")=="public_paste" for s in t["sources"]) for t in final),
        "quarantine_reasons":dict(Counter(q["reason"] for q in quarantine)),
        "rejection_reasons":dict(Counter(p for r in prepared["results"]+finished["results"] if not r["passed"] for p in r["problems"])),
        "prepare_ms":prepared["elapsed_ms"],"finish_ms":finished["elapsed_ms"],"build_seconds_before_envelope":time.perf_counter()-started,
        "strength":{"status":"not_measured"},"gameplay":{"status":"pending_P2_decision_contract"},"tests":tests}
    target=recipe["pilot_target"];d=report["diversity"]["train"]
    report["data_pilot_target_passed"]=d["base_teams"]>=target["training_base_teams"] and d["families"]>=target["training_families"] and len(d["events_or_source_groups"])>=target["events_or_source_groups"]
    write_json(out/"report.json",report);write_json(out/"original-receipts.json",list(originals.values()))
    write_json(out/"acquisition.json",audit);write_json(out/"bridge-quarantine.json",quarantine)
    write_json(out/"rejections.json",[r for r in prepared["results"]+finished["results"] if not r["passed"]])
    resolved={**recipe,"format_id":REGULATION.doubles_format,"regulation":REGULATION.code,"seeds":[recipe["seed"]],"output_dir":str(out),
        "invocation":[sys.executable,*sys.argv],"recipe_sha256":file_hash(args.config),"engine_manifest":engine,"corpus_hashes":corpus_files,
        "seal_registry":binding,"imputation":imputation,"source_manifest_sha256":file_hash(args.sources/"manifest.json"),
        "contracts":{"corpus":2,"splits":"append-only-v1","feature":"pending_P2","action":"pending_P2","reward":"pending_P5"},"optimizer":{"status":"no_training"}}
    artifacts={p.name:{"path":str(p),"sha256":file_hash(p)} for p in out.iterdir() if p.is_file()}
    manifest=run_manifest(config=resolved,code=git_inventory(ROOT),engine=engine,machine={"p0_hardware_path":str(ROOT/"tmp/selfplay-p0-audit-04/hardware.json"),
        "sha256":file_hash(ROOT/"tmp/selfplay-p0-audit-04/hardware.json")},baselines=[],schedule={"schedule_sha256":digest([])},artifacts=artifacts)
    write_json(out/"run-manifest.json",manifest)
    print(json.dumps({"train_teams":d["teams"],"train_base_teams":d["base_teams"],"train_families":d["families"],
        "added_training_teams":report["added_training_teams"],"bridge_quarantines":len(quarantine),"data_pilot_target_passed":report["data_pilot_target_passed"],"manifest_sha256":manifest["manifest_sha256"]},indent=2))
    return int(any(t["failures"] or t["errors"] for t in tests))


if __name__=="__main__": raise SystemExit(main())
