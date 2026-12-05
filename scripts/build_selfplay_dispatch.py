"""Build a native diagnostic turn executor; no training capability certificate."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json

SOURCES=("scripts/build_selfplay_dispatch.py","scripts/selfplay_dispatch_dex.js",
    "tools/selfplay_general/dispatch.rs","src/doubles/selfplay/dispatch.py","config/regulation.py","config/selfplay/p3b.json")


def build(out,prepared_path):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/"tmp"):
        raise ValueError("Fresh workspace tmp output required")
    prepared=verify_manifest(prepared_path)
    if prepared["schema"]!="prepared-mechanics-build-v1" or prepared["format_id"]!=REGULATION.doubles_format:
        raise ValueError("Prepared build/regulation mismatch")
    roster_path=Path(prepared["roster_build"]["path"])
    if file_hash(roster_path)!=prepared["roster_build"]["sha256"]:
        raise ValueError("Roster binding changed")
    roster=verify_manifest(roster_path)
    recipe=json.loads((ROOT/"config/selfplay/p3b.json").read_text())
    if recipe["training_steps"]!=0 or recipe["paid_compute_budget"] is not None:
        raise ValueError("Offline scope required")
    engine=verify_engine_manifest(ROOT/recipe["engine_manifest"],ROOT/recipe["engine_root"])
    if engine["tree_sha256"]!=prepared["engine"]["tree_sha256"] or roster["corpus_sha256"]!=recipe["corpus_sha256"]:
        raise ValueError("Engine/corpus binding changed")
    cohort=json.loads(Path(prepared["artifacts"]["cohort.json"]["path"]).read_text())
    if cohort["format_id"]!=REGULATION.doubles_format or [t["semantic_team_id"] for t in cohort["teams"]]!=recipe["candidate_team_ids"]:
        raise ValueError("Frozen cohort differs from the recipe")
    reference_path=Path(prepared["reference_release"]["path"])
    if file_hash(reference_path)!=prepared["reference_release"]["sha256"]:
        raise ValueError("Reference binding changed")
    verify_manifest(reference_path)
    for row in prepared["reference_release"]["runtime"]:
        if file_hash(ROOT/row["path"])!=row["sha256"]:
            raise ValueError("Current oracle differs from sealed reference")
    out.mkdir(parents=True)
    for name in ("mechanics_dex.rs","mechanics.rs","mechanics-data.json","dex.json","cohort.json"):
        shutil.copyfile(Path(prepared["artifacts"][name]["path"]),out/name)
    shutil.copyfile(Path(roster["artifacts"]["dex.rs"]["path"]),out/"dex.rs")
    # Compile the frozen implementations in one module so the dispatcher calls
    # the tested internals directly. Preserve originals and generated root.
    old=Path(roster["artifacts"]["lib.rs"]["path"]).read_text(encoding="utf-8")
    old="\n".join(s for s in old.splitlines() if not s.startswith("//!") and s!="use std::ptr;")
    old=old.replace("mod tests {","mod roster_tests {")
    primitive=(out/"mechanics.rs").read_text(encoding="utf-8")
    primitive="\n".join(s for s in primitive.splitlines() if not s.startswith("//!"))
    (out/"combined.rs").write_text(primitive+"\n"+old+'\ninclude!("dispatch.rs");\n',encoding="utf-8")
    shutil.copyfile(ROOT/"tools/selfplay_general/dispatch.rs",out/"dispatch.rs")
    command=["node",str(ROOT/"scripts/selfplay_dispatch_dex.js"),prepared["engine_root"],str(out/"cohort.json"),
        str(out/"mechanics-data.json"),str(out/"dispatch-data.json")]
    run=subprocess.run(command,capture_output=True,text=True,timeout=60)
    write_json(out/"export-command.json",{"args":command,"exit_code":run.returncode,"stdout":run.stdout,"stderr":run.stderr})
    if run.returncode: raise RuntimeError(run.stderr)
    data=json.loads((out/"dispatch-data.json").read_text())
    dex=json.loads((out/"dex.json").read_text());cohort=json.loads((out/"cohort.json").read_text())
    ids={k:{r["id"]:r["numeric_id"] for r in dex[k]} for k in ("moves","items","abilities","types","species","natures")}
    constants={"M_"+k.upper():ids["moves"][v] for k,v in {"grassy_glide":"grassyglide","scald":"scald","fake_out":"fakeout",
        "protect":"protect","parting_shot":"partingshot"}.items()}
    constants.update({"A_"+k.upper():ids["abilities"][v] for k,v in {"levitate":"levitate","competitive":"competitive","grassy_surge":"grassysurge",
        "intimidate":"intimidate","good_as_gold":"goodasgold","liquid_voice":"liquidvoice","no_guard":"noguard","static":"static","rock_head":"rockhead"}.items()})
    constants.update({"I_"+k.upper():ids["items"][v] for k,v in {"focus_sash":"focussash","sitrus_berry":"sitrusberry",
        "miracle_seed":"miracleseed","life_orb":"lifeorb","leftovers":"leftovers"}.items()})
    constants.update({"T_"+k.upper():ids["types"][k] for k in ("flying","fire","electric","ice","water","grass","ground")})
    header="\n".join(f"const {k}:u32={v};" for k,v in constants.items())+"\n"
    header+="const DISPATCH_WEIGHT:&[u32]=&"+str([0]+[r["weight_hg"] for r in dex["species"]])+";\n"
    targets={"normal":0,"any":2,"self":5,"allAdjacentFoes":6}
    header+="fn dispatch_move(id:u32)->Option<DispatchMove>{Some(match id {\n"
    for row in data["moves"]:
        values={k:row[k] for k in ("priority","status","contact","sound","protect","thaws","defrost")};values["target"]=targets[row["target"]]
        header+=f"{row['numeric_id']}=>DispatchMove{{"+",".join(f"{k}:{str(v).lower()}" for k,v in values.items())+"},\n"
    header+="_=>return None,})}\nconst DISPATCH_SETS:[SetInput;12]=[\n"
    stats=["hp","atk","def","spa","spd","spe"]
    for team in cohort["teams"]:
        for s in team["runtime"]:
            values={k:ids[kind][s[k]] if s[k] else 0 for k,kind in (("species","species"),("item","items"),("ability","abilities"),("nature","natures"))}
            values.update(gender={"":0,"M":1,"F":2,"N":3}[s["gender"]],level=s["level"],points=[s["points"][k] for k in stats],
                ivs=[s["ivs"][k] for k in stats],moves=[ids["moves"][m] for m in s["moves"]])
            header+="SetInput{"+",".join(f"{k}:{v}" for k,v in values.items())+"},\n"
    header+="];\n";(out/"dispatch_dex.rs").write_text(header,encoding="utf-8")
    tc=ROOT/recipe["toolchain"];compiler=tc/"bin/rustc.exe";linker=tc/"lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe"
    common=[str(compiler),str(out/"combined.rs"),"--edition","2021","-C","opt-level=3","-C","linker-flavor=ld.lld","-C","linker="+str(linker),"-C","link-self-contained=yes"]
    for name,args in [("compile",common+["--crate-type","cdylib","-C","panic=abort","-C","link-arg=--entry=DllMainCRTStartup","-o",str(out/"dispatch.dll")]),
        ("test-compile",common+["--test","-C","link-arg=--entry=mainCRTStartup","-o",str(out/"native-tests.exe")]),("native-test",[str(out/"native-tests.exe")])]:
        run=subprocess.run(args,capture_output=True,text=True,timeout=60)
        write_json(out/(name+"-command.json"),{"args":args,"exit_code":run.returncode,"stdout":run.stdout,"stderr":run.stderr})
        if run.returncode: raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out/"source"/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    contract={"schema":"diagnostic-dispatch-abi-v1","phase":{"ready":1,"replacement_stop":2},
        "choice":{"slot":"zero-based move slot","target":"pinned relative location; self/spread require zero","flags":"must be zero"},
        "chance":{"schema":"named-chance-v2","purpose":7,"source":0,"target":0,"occurrence":"sequential ordinal within the current turn",
            "origin":"Project diagnostic coupling default, not disclosed author RNG; not the eventual semantic event protocol"},
        "limits":["Unchanged frozen two-team roster only; diagnostic entry replay after legal preview",
            "No switching, Mega, Parting Shot, Struggle, replacement continuation or actor API",
            "Equal effective living active speeds reject atomically, including ties created within a turn",
            "Trusted patch supports HP, stages, PP, burn/paralysis/freeze, Fake Out actions and Protect stall only",
            "Projected diagnostic state and numeric history are not complete canonical future state or public actor observations",
            "Zero training admissions, no full-game throughput or strength evidence"]}
    write_json(out/"dispatch-contract.json",contract)
    payload={"schema":"diagnostic-dispatch-build-v1","format_id":REGULATION.doubles_format,"transition_backend":"diagnostic-native-turns",
        "engine":engine,"engine_root":prepared["engine_root"],"corpus_sha256":recipe["corpus_sha256"],
        "prepared_build":{"path":str(prepared_path.resolve()),"sha256":file_hash(prepared_path)},
        "roster_build":{"path":str(roster_path),"sha256":file_hash(roster_path)},"reference_release":prepared["reference_release"],
        "compiler_sha256":file_hash(compiler),"linker_sha256":file_hash(linker),"native_training_teams_admitted":0,
        "artifacts":{p.relative_to(out).as_posix():{"path":str(p),"sha256":file_hash(p)} for p in out.rglob("*") if p.is_file()}}
    write_json(out/"build-manifest.json",{**payload,"manifest_sha256":digest(payload)})
    print(json.dumps({"build":str(out/"build-manifest.json"),"native_training_teams_admitted":0}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--prepared-build",type=Path,default=ROOT/"tmp/selfplay-p3b-mechanics-build-05/build-manifest.json")
    a=p.parse_args();build(a.out,a.prepared_build)
