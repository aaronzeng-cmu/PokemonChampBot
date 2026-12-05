"""Freeze and compile prepared native rule kernels; never emit admissions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.regulation import REGULATION
from src.doubles.selfplay.admission import read_envelope
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest, file_hash, write_json

SOURCES = ("tools/selfplay_general/mechanics.rs", "scripts/selfplay_mechanics_dex.js",
    "scripts/build_selfplay_mechanics.py", "src/doubles/selfplay/mechanics.py", "config/regulation.py", "config/selfplay/p3b.json")
TARGETS = ["normal", "adjacentFoe", "any", "adjacentAlly", "adjacentAllyOrSelf", "self", "allAdjacentFoes",
    "allAdjacent", "all", "allies", "foeSide", "allySide", "allyTeam", "randomNormal"]


def build(out, roster_path, recipe_path):
    out = out.resolve()
    if out.exists() or not out.is_relative_to(ROOT / "tmp"):
        raise ValueError("Fresh workspace tmp output required")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if recipe["training_steps"] != 0 or recipe["paid_compute_budget"] is not None:
        raise ValueError("Offline scope required")
    engine = verify_engine_manifest(ROOT / recipe["engine_manifest"], ROOT / recipe["engine_root"])
    roster = read_envelope(roster_path, "general-roster-build-v1")
    if roster["engine"]["tree_sha256"] != engine["tree_sha256"] or roster["format_id"] != REGULATION.doubles_format:
        raise ValueError("Roster/engine/regulation mismatch")
    for row in roster["artifacts"].values():
        if file_hash(Path(row["path"])) != row["sha256"]:
            raise ValueError("Roster artifact changed")
    reference_path = ROOT / recipe["reference_release"]
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if digest({k:v for k,v in reference.items() if k != "manifest_sha256"}) != reference["manifest_sha256"]:
        raise ValueError("Reference envelope changed")
    for row in reference["artifacts"].values():
        if file_hash(Path(row["path"])) != row["sha256"]:
            raise ValueError("Reference artifact changed")
    runtime = json.loads((reference_path.parent / "runtime-files.json").read_text(encoding="utf-8"))
    if any(file_hash(ROOT / row["path"]) != row["sha256"] for row in runtime):
        raise ValueError("Current oracle differs from the pinned release")
    out.mkdir(parents=True)
    for name in ("cohort.json", "dex.json"):
        shutil.copyfile(Path(roster["artifacts"][name]["path"]), out / name)
    cohort = json.loads((out / "cohort.json").read_text(encoding="utf-8"))
    if [t["semantic_team_id"] for t in cohort["teams"]] != recipe["candidate_team_ids"] or cohort["corpus_sha256"] != recipe["corpus_sha256"]:
        raise ValueError("Frozen cohort changed")
    commands = [["node", str(ROOT / "scripts/selfplay_mechanics_dex.js"), str(ROOT / recipe["engine_root"]),
        str(out / "cohort.json"), str(out / "dex.json"), str(out / "mechanics-data.json")]]
    run = subprocess.run(commands[0], capture_output=True, text=True, timeout=60)
    write_json(out / "export-command.json", {"args":commands[0], "exit_code":run.returncode, "stdout":run.stdout, "stderr":run.stderr})
    if run.returncode:
        raise RuntimeError(run.stderr)
    data = json.loads((out / "mechanics-data.json").read_text(encoding="utf-8"))
    dex = json.loads((out / "dex.json").read_text(encoding="utf-8"))
    chart = [[0] * (len(dex["types"]) + 1)]
    for t in dex["types"]:
        taken = t["damage_taken"] or {}
        chart.append([0] + [taken.get(a["id"].capitalize(), 0) for a in dex["types"]])
    header = f"const TYPE_CHART:[[u32;{len(chart)}];{len(chart)}]={chart};\n"
    header += f"const TYPELESS_ID:usize={next((t['numeric_id'] for t in dex['types'] if t['id']=='typeless'), 0)};\n"
    header += "fn move_data(id:u32)->Option<Move>{Some(match id {\n"
    for m in data["moves"]:
        values = {k:m[k] for k in ("power", "physical", "ignore_defensive", "low_kick", "accuracy", "always", "ignore_evasion",
            "recoil", "heal", "primary", "self_boosts", "secondary_chance", "secondary_status", "secondary_flinch", "secondary_boosts")}
        values["move_type"] = m["type"]
        header += f"{m['numeric_id']}=>Move{{" + ",".join(f"{k}:{str(v).lower()}" for k,v in values.items()) + "},\n"
    header += "_=>return None,})}\n"
    (out / "mechanics_dex.rs").write_text(header, encoding="utf-8")
    shutil.copyfile(ROOT / "tools/selfplay_general/mechanics.rs", out / "mechanics.rs")
    tc = ROOT / recipe["toolchain"]
    compiler=tc / "bin/rustc.exe"; linker=tc / "lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe"
    common=[str(compiler),str(out / "mechanics.rs"),"--edition","2021","-C","opt-level=3","-C","linker-flavor=ld.lld",
        "-C","linker="+str(linker),"-C","link-self-contained=yes"]
    for name,args in [("compile",common+["--crate-type","cdylib","-C","panic=abort","-C","link-arg=--entry=DllMainCRTStartup","-o",str(out / "mechanics.dll")]),
        ("test-compile",common+["--test","-C","link-arg=--entry=mainCRTStartup","-o",str(out / "native-tests.exe")]),
        ("native-test",[str(out / "native-tests.exe")])]:
        commands.append(args); run=subprocess.run(args,capture_output=True,text=True,timeout=60)
        write_json(out / (name+"-command.json"),{"args":args,"exit_code":run.returncode,"stdout":run.stdout,"stderr":run.stderr})
        if run.returncode:
            raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out / "source" / name; target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT / name,target)
    contract={"schema":"prepared-mechanics-abi-v1", "targets":TARGETS,
        "chance":{"schema":"named-chance-v2", "key":["seed","turn","source_uid","target_uid","purpose","occurrence"],
            "purposes":{"ordering":1,"retarget":2,"accuracy":3,"critical":4,"damage_roll":5,"secondary":6},
            "origin":"Project default; not disclosed author RNG", "uniform":"floor(u32 * range / 2**32)"},
        "hooks":"Caller supplies resolved Q12 event modifiers, effect-block decisions and ordered eligible redirects. These inputs do not implement callbacks.",
        "limitations":["No native battle dispatcher, lifecycle, observations, choices, PP transitions, history or canonical future state",
            "No automatic ability/item/terrain/Mega hooks; status and flinch outputs are proposals only",
            "Target resolver excludes smartTarget/futuremove/triples/freeforall; spread flag covers damaging adjacent spread categories",
            "No real-team training admissions; no complete-game throughput or strength measurement"]}
    write_json(out / "mechanics-contract.json",contract)
    payload={"schema":"prepared-mechanics-build-v1", "format_id":REGULATION.doubles_format, "engine":engine,
        "engine_root":str((ROOT / recipe["engine_root"]).resolve()),
        "roster_build":{"path":str(roster_path.resolve()),"sha256":file_hash(roster_path)},
        "reference_release":{"path":str(reference_path),"sha256":file_hash(reference_path),"runtime":runtime},
        "corpus_sha256":recipe["corpus_sha256"], "compiler_sha256":file_hash(compiler),"linker_sha256":file_hash(linker),
        "transition_backend":"prepared-kernels-only", "native_training_teams_admitted":0,
        "artifacts":{p.relative_to(out).as_posix():{"path":str(p),"sha256":file_hash(p)} for p in out.rglob("*") if p.is_file()}}
    write_json(out / "build-manifest.json",{**payload,"manifest_sha256":digest(payload)})
    print(json.dumps({"build":str(out / "build-manifest.json"),"moves_with_primitive_metadata":len(data["moves"]),"native_training_teams_admitted":0}))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--roster-build",type=Path,default=ROOT / "tmp/selfplay-p3b-build-07/build-manifest.json")
    p.add_argument("--recipe",type=Path,default=ROOT / "config/selfplay/p3b.json")
    a=p.parse_args();build(a.out,a.roster_build,a.recipe)
