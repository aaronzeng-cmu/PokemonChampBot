"""Seal P3a evidence and verify preservation of the user's existing workspace."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json

MODIFIED={"docs/AGENT_HANDOFF.md","docs/selfplay/CONTINUATION.md"}
ADDED={"config/selfplay/p3.json","scripts/setup_selfplay_rust.py","scripts/build_selfplay_fast.py",
    "scripts/selfplay_fast_dex.js","tools/selfplay_fast/lib.rs","src/doubles/selfplay/fast_env.py",
    "src/doubles/selfplay/fast_batch.py","scripts/selfplay_fast_oracle.js","src/doubles/selfplay/fast_oracle.py",
    "scripts/run_selfplay_fast.py","scripts/minimize_selfplay_fast.py","tests/selfplay/test_fast_env.py",
    "tests/fixtures/selfplay_fast/dead_foe_target.json","tests/fixtures/selfplay_fast/dead_foe_slot_zero.json",
    "scripts/selfplay_fast_chance.js","scripts/check_selfplay_fast_chance.py","scripts/benchmark_selfplay_fast.py",
    "scripts/report_selfplay_fast_coverage.py","scripts/replay_selfplay_fast.py","scripts/audit_selfplay_fast.py",
    "docs/selfplay/FAST_ENV_V1.md","docs/selfplay/P3_RUST_SLICE_REPORT.md"}
RUNS={"build":"tmp/selfplay-p3-build-12/build-manifest.json","differential":"tmp/selfplay-p3-diff-10/run-manifest.json",
    "chance":"tmp/selfplay-p3-chance-01/run-manifest.json","benchmark":"tmp/selfplay-p3-benchmark-03/run-manifest.json",
    "replay":"tmp/selfplay-p3-replay-01/run-manifest.json","coverage":"tmp/selfplay-p3-coverage-01/coverage.json"}


def read(path):return json.loads(path.read_text(encoding="utf-8-sig"))
def envelope(value):
    if digest({k:v for k,v in value.items() if k!="manifest_sha256"})!=value["manifest_sha256"]:raise ValueError("Envelope changed")


def verify(path):
    manifest=read(path);envelope(manifest)
    for row in manifest["artifacts"].values():
        if file_hash(Path(row["path"]))!=row["sha256"]:raise ValueError("Frozen artifact changed: "+row["path"])
    return {"passed":True,"manifest_sha256":manifest["manifest_sha256"],"verified_artifacts":len(manifest["artifacts"])}


def audit(out):
    if out.exists() or not out.resolve().is_relative_to(ROOT/"tmp"):raise ValueError("Fresh workspace tmp output required")
    start=ROOT/"tmp/selfplay-p3-start-01";migration=read(start/"document-migration.json")
    migrated={r["original_path"]:r for r in migration["documents"]}
    prior_path=Path(migration["prior_review_path"])
    if file_hash(prior_path)!=migration["prior_review_sha256"]:raise ValueError("Prior review changed")
    prior=read(prior_path);envelope(prior)
    for row in prior["files"]:
        path=Path(migrated[row["path"]]["frozen_path"]) if row["path"] in migrated else Path(row["path"])
        if file_hash(path)!=row["sha256"]:raise ValueError("Prior review binding changed: "+str(path))
    for row in migrated.values():
        if file_hash(Path(row["frozen_path"]))!=row["sha256"]:raise ValueError("Migrated document changed")
    before={r["path"]:r["sha256"] for r in read(start/"source.json")["source_tree"]["files"]}
    code=git_inventory(ROOT);after={r["path"]:r["sha256"] for r in code["source_tree"]["files"]}
    changed={p for p,h in before.items() if after.get(p)!=h};added=set(after)-set(before)
    if changed!=MODIFIED or added!=ADDED:raise ValueError(f"Unexpected changes: modified={sorted(changed)}, added={sorted(added)}")
    original_releases=[]
    for directory in ("selfplay-p0-audit-04","selfplay-p1-build-04","selfplay-p1b-build-05","selfplay-p2-reference-03","selfplay-p2-reference-04"):
        path=ROOT/"tmp"/directory/"run-manifest.json";release=read(path);envelope(release)
        for row in release["artifacts"].values():
            if file_hash(Path(row["path"]))!=row["sha256"]:raise ValueError("Historical artifact changed")
        original_releases.append({"path":str(path),"sha256":file_hash(path),"envelope":release["manifest_sha256"],"artifacts":len(release["artifacts"])})
    clean=verify_engine_manifest(ROOT/"tmp/selfplay-p0-verification-06/engine.json",ROOT/"tmp/selfplay-p0-verification-06/engine")
    adjacent=verify_engine_manifest(ROOT/"tmp/selfplay-p0-audit-04/engine.json",SHOWDOWN_DIR)
    runtime=read(ROOT/"tmp/selfplay-p2-reference-04/runtime-files.json")
    for row in runtime:
        if file_hash(ROOT/row["path"])!=row["sha256"]:raise ValueError("Corrected P2 runtime changed")
    runs={k:read(ROOT/p) for k,p in RUNS.items()}
    for m in runs.values():envelope(m)
    build=runs["build"];build_sha=file_hash(ROOT/RUNS["build"])
    for row in build["artifacts"].values():
        if file_hash(Path(row["path"]))!=row["sha256"]:raise ValueError("Build artifact changed")
    if file_hash(ROOT/"tools/selfplay_fast/lib.rs")!=build["artifacts"]["lib.rs"]["sha256"]:raise ValueError("Current kernel differs from audited build")
    d=runs["differential"];c=d["counts"]
    if c["checked_boundaries"]<100000 or c["terminal_games"]<1000 or any(c[k] for k in ("mismatches","domain_exits","decision_cap_exits")):raise ValueError("Restricted stress gate failed")
    for name,sha in d["source"].items():
        if file_hash(ROOT/name)!=sha:raise ValueError("Differential runtime changed")
    for name in ("differential","chance","benchmark","replay"):
        if runs[name]["build_sha256"]!=build_sha:raise ValueError("Mixed native builds")
    if file_hash(Path(d["traces"]["path"]))!=d["traces"]["sha256"]:raise ValueError("Action tapes changed")
    for name in ("chance","benchmark"):
        m=runs[name]
        source=m.get("source",{"scripts/benchmark_selfplay_fast.py":m.get("source_sha256")})
        for p,h in source.items():
            if file_hash(ROOT/p)!=h:raise ValueError("Evidence harness changed")
    benchmark_root=(ROOT/RUNS["benchmark"]).parent
    for name,h in runs["benchmark"]["artifacts"].items():
        if file_hash(benchmark_root/name)!=h:raise ValueError("Benchmark child changed")
    if not all(r["passed"] for r in runs["chance"]["rows"]) or not all(r["target_10x_passed"] for r in runs["benchmark"]["rows"]):raise ValueError("Stochastic/performance gate failed")
    replay=runs["replay"]["results"]
    if len(replay)!=2 or replay[0]["state_sequence_sha256"]!=replay[1]["state_sequence_sha256"]:raise ValueError("Native replay failed")
    if runs["coverage"]["training_teams"]!=1250 or runs["coverage"]["admitted_training_teams"]!=0:raise ValueError("Unexpected training admission")
    xmls={"selfplay_original":start/"selfplay-tests-02.xml","native_python":start/"native-python-tests-04.xml","adjacent":start/"adjacent-tests.xml"}
    selected={};test_counts={}
    for kind,path in xmls.items():
        cases=ET.parse(path).getroot().findall(".//testcase")
        if any(case.find(tag) is not None for case in cases for tag in ("failure","error","skipped")):raise ValueError("Unsuccessful test report")
        kept=[case for case in cases if kind!="selfplay_original" or not case.attrib["classname"].endswith("test_fast_env")]
        test_counts[kind]=len(kept)
        for case in kept:selected[(case.attrib["classname"],case.attrib["name"])]=True
    if test_counts!={"selfplay_original":99,"native_python":32,"adjacent":83} or len(selected)!=214:raise ValueError(test_counts)
    native_tests=read(Path(build["artifacts"]["native-test-command.json"]["path"]))
    if native_tests["exit_code"] or "2 passed" not in native_tests["stdout"]:raise ValueError("Native tests failed")
    out.mkdir(parents=True)
    command=[sys.executable,str(ROOT/"scripts/check_selfplay_reference.py"),"--replay",str(ROOT/"tmp/selfplay-p2-reference-04")]
    result=subprocess.run(command,capture_output=True,text=True,timeout=120)
    write_json(out/"p2-replay-command.json",{"args":command,"exit_code":result.returncode,"stdout":result.stdout,"stderr":result.stderr})
    if result.returncode:raise RuntimeError(result.stderr)
    p2replay=json.loads(result.stdout)
    if p2replay["verified_transitions"]!=240 or p2replay["verified_final_states"]!=16:raise ValueError("P2 replay differs")
    test_commands=[]
    for name,args,base,xml in (
        ("selfplay_original",["tests/selfplay"],"tmp/pytest-p3-selfplay-02",xmls["selfplay_original"]),
        ("native_python",["tests/selfplay/test_fast_env.py"],"tmp/pytest-p3-fast-04",xmls["native_python"]),
        ("adjacent",["tests/test_team_corpus.py","tests/test_team_scheduler.py","tests/test_simultaneous_search.py","tests/test_joint_action_scorer.py","tests/test_joint_slot_mask.py","tests/test_state_fork_collector.py"],"tmp/pytest-p3-adjacent-01",xmls["adjacent"])):
        test_commands.append({"group":name,"args":[sys.executable,*( ["-u"] if name=="adjacent" else []),"-m","pytest",*args,"-q","-p","no:cacheprovider","--basetemp",base,"--junitxml",str(xml.relative_to(ROOT))],
            "environment":{"SELFPLAY_FAST_BUILD":"tmp/selfplay-p3-build-12/build-manifest.json"},"junit_sha256":file_hash(xml),
            "selected_passing_cases":test_counts[name],"execution":"Previously observed invocation; XML verified here. Adjacent used offline outside-sandbox route."})
    write_json(out/"test-invocations.json",test_commands)
    inputs=[start/"source.json",start/"document-migration.json",start/"hardware-detail.json",*xmls.values(),prior_path,
        *[Path(r["frozen_path"]) for r in migrated.values()],*[ROOT/p for p in RUNS.values()],Path(d["traces"]["path"]),
        *[Path(r["path"]) for r in build["artifacts"].values()],*[p for p in benchmark_root.iterdir() if p.is_file()],
        *[p for p in (ROOT/"tmp/selfplay-p3-chance-01").iterdir() if p.is_file()],
        ROOT/"tmp/selfplay-rust-toolchain-1.90.0/manifest.json",ROOT/"tmp/selfplay-rust-toolchain-1.90.0/channel.toml"]
    for fixture in ("dead_foe_target","dead_foe_slot_zero"):
        f=read(ROOT/f"tests/fixtures/selfplay_fast/{fixture}.json");historic=ROOT/f["historical_build"]
        if file_hash(historic)!=f["historical_build_sha256"]:raise ValueError("Historical bug build changed")
        old=read(historic);envelope(old)
        inputs.extend([historic,*[Path(r["path"]) for r in old["artifacts"].values()]])
    for path in (ROOT/"tmp/selfplay-p3-start-01").glob("mismatch-*.json"):inputs.append(path)
    for n in ("selfplay-p3-diff-02","selfplay-p3-diff-03","selfplay-p3-diff-04","selfplay-p3-diff-08","selfplay-p3-diff-09"):
        path=ROOT/"tmp"/n/"discrepancy.json"
        if path.is_file():inputs.append(path)
    artifacts={}
    for p in sorted(set(inputs)):
        target=out/"evidence"/p.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        artifacts[str(target.relative_to(out))]={"path":str(target),"sha256":file_hash(target),"origin":str(p)}
    for name in sorted(ADDED|MODIFIED|{r["path"] for r in runtime}|{"AGENTS.md","docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md","docs/SELF_PLAY_REPLICATION.md"}):
        source=ROOT/name;target=out/"source"/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        artifacts[str(target.relative_to(out))]={"path":str(target),"sha256":file_hash(target),"origin":str(source)}
    for name in ("p2-replay-command.json","test-invocations.json"):
        artifacts[name]={"path":str(out/name),"sha256":file_hash(out/name),"origin":"release audit evidence"}
    payload={"schema":"p3-restricted-release-v1","milestone":"P3a legal Rust vertical slice; broad P3 remains open","code":code,
        "preservation":{"preserved_starting_source_files":len(before)-len(changed),"modified":sorted(changed),"added":sorted(added),
            "prior_review_verified_bindings":len(prior["files"]),"prior_releases":original_releases,"p2_runtime_files":len(runtime),
            "clean_engine":clean,"adjacent_engine":adjacent,"p2_replay":p2replay},
        "evidence":{k:{"path":str(ROOT/p),"sha256":file_hash(ROOT/p),"envelope":runs[k]["manifest_sha256"]} for k,p in RUNS.items()},
        "tests":{"pytest_unique_passed":214,"junit_groups":test_counts,"rust_passed":2,"skipped":0},
        "hardware_detail":read(start/"hardware-detail.json"),"artifacts":artifacts,
        "runtime_versions":{"interpreter":sys.executable,"python":sys.version,"numpy":np.__version__,"psutil":psutil.__version__,
            "rust_toolchain":read(ROOT/"tmp/selfplay-rust-toolchain-1.90.0/manifest.json")["version"]},
        "completion_labels":{"restricted_vertical_slice":True,"broad_p3":False,"training_admitted":False,"method_replication":False,"budget_matched_replication":False,"performance_replication":False,"strength":"not_measured"},
        "authorization":"Offline P3 authorized by user; no P4, training, paid compute, public ladder, live deployment or emulator input.","argv":sys.argv}
    write_json(out/"run-manifest.json",payload|{"manifest_sha256":digest(payload)})
    print(json.dumps(verify(out/"run-manifest.json")),flush=True)
    return out/"run-manifest.json"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);g=p.add_mutually_exclusive_group(required=True);g.add_argument("--out",type=Path);g.add_argument("--verify",type=Path);a=p.parse_args()
    if a.verify:print(json.dumps(verify(a.verify)))
    else:print(audit(a.out.resolve()))
