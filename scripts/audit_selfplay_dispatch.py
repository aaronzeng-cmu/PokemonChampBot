"""Seal diagnostic native turns and preserved admission boundaries."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,git_inventory,write_json

START=ROOT/"tmp/selfplay-p3b-dispatch-start-01"
BUILD=ROOT/"tmp/selfplay-p3b-dispatch-build-07/build-manifest.json"
RUN=ROOT/"tmp/selfplay-p3b-dispatch-check-07/run-manifest.json"
MODIFIED={"docs/AGENT_HANDOFF.md","docs/selfplay/CONTINUATION.md"}
ADDED={"tools/selfplay_general/dispatch.rs","src/doubles/selfplay/dispatch.py","scripts/build_selfplay_dispatch.py",
    "scripts/selfplay_dispatch_dex.js","scripts/selfplay_dispatch_oracle.js","scripts/check_selfplay_dispatch.py",
    "scripts/audit_selfplay_dispatch.py","tests/selfplay/test_native_dispatch.py","docs/selfplay/P3B_NATIVE_TURNS.md"}


def read(path):return json.loads(path.read_text(encoding="utf-8"))


def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/"tmp"):raise ValueError("Fresh workspace tmp output required")
    before={r["path"]:r["sha256"] for r in read(START/"source.json")["source_tree"]["files"]}
    after={r["path"]:r["sha256"] for r in git_inventory(ROOT)["source_tree"]["files"]}
    changed={p for p in before if before[p]!=after.get(p)};added=set(after)-set(before)
    if changed!=MODIFIED or added!=ADDED:raise ValueError(f"Unexpected changes: {sorted(changed)}, added {sorted(added)}")
    documents=read(START/"prior-documents.json")
    for row in documents:
        if file_hash(Path(row["frozen_path"]))!=row["sha256"]:raise ValueError("Prior document copy changed")
    previous=[]
    for name in ("selfplay-p0-audit-04","selfplay-p1-build-04","selfplay-p1b-build-05","selfplay-p2-reference-04",
            "selfplay-p2-reference-08","selfplay-p3-release-02","selfplay-p3b-release-01","selfplay-p3b-mechanics-release-01"):
        path=ROOT/"tmp"/name/"run-manifest.json";m=verify_manifest(path)
        previous.append({"path":str(path),"sha256":file_hash(path),"manifest_sha256":m["manifest_sha256"],"artifacts":len(m["artifacts"])})
    old=read(START/"previous-release.json")
    if file_hash(Path(old["path"]))!=old["sha256"]:raise ValueError("Starting release binding changed")
    build=verify_manifest(BUILD);run=verify_manifest(RUN)
    for name,row in build["artifacts"].items():
        if name.startswith("source/") and file_hash(ROOT/name.removeprefix("source/"))!=row["sha256"]:
            raise ValueError("Current build source changed")
    for name,sha in run["source"].items():
        if file_hash(ROOT/name)!=sha:raise ValueError("Current diagnostic source changed")
    if run["build"]["sha256"]!=file_hash(BUILD):raise ValueError("Run build binding changed")
    for dependency in ("prepared_build","roster_build","reference_release"):
        row=build[dependency]
        if file_hash(Path(row["path"]))!=row["sha256"]:raise ValueError("Build dependency changed")
        verify_manifest(Path(row["path"]))
    runtime=build["reference_release"]["runtime"]
    for row in runtime:
        if file_hash(ROOT/row["path"])!=row["sha256"]:raise ValueError("Pinned reference runtime changed")
    report=read(RUN.parent/"report.json");coverage=read(RUN.parent/"coverage.json")
    if any(report[k]!=v for k,v in {"fixtures":3180,"scheduled_turns":3884,"turns":3810,"replacement_stops":187,
            "mismatches":0,"domain_exits":0,"native_training_teams_admitted":0,"admission_boundaries":0,"full_native_games":0,
            "successful_move_effect_kinds":26}.items()):raise ValueError("Diagnostic evidence differs")
    probes=report["status_probes"]
    if probes["samples"]!=400000 or probes["mismatches"] or not all(g["passed"] and g["samples"]==100000 for g in probes["gates"]):
        raise ValueError("Status stochastic checks failed")
    if file_hash(RUN.parent/"native-status-probes.bin")!=file_hash(RUN.parent/"reference.json.status.bin"):
        raise ValueError("Status outcome tapes differ")
    if coverage["blocked_recoil"]<=0 or coverage["modified_move_types"]<=0 or len(coverage["consumed_items"])!=2:
        raise ValueError("Combined mechanic witnesses absent")
    counts=[]
    for name in ("selfplay-tests-01.xml","adjacent-tests-01.xml"):
        cases=ET.parse(START/name).getroot().findall(".//testcase")
        if any(c.find(t) is not None for c in cases for t in ("failure","error","skipped")):raise ValueError("Tests did not pass")
        counts.append(len(cases))
    if counts!=[232,83]:raise ValueError(counts)
    regression=ROOT/"tmp/selfplay-p3b-dispatch-regression-01/permutations.json"
    if read(regression)!={"games":64,"boundaries":1906,"mismatches":0,"domain_exits":0,"prefixes":0}:raise ValueError("P3a regression differs")
    engines=[verify_engine_manifest(ROOT/"tmp/selfplay-p0-verification-06/engine.json",ROOT/"tmp/selfplay-p0-verification-06/engine"),
        verify_engine_manifest(ROOT/"tmp/selfplay-p0-audit-04/engine.json",SHOWDOWN_DIR)]
    out.mkdir(parents=True)
    p2=ROOT/"tmp/selfplay-p2-reference-08/run-manifest.json"
    args=[sys.executable,"-u",str(ROOT/"scripts/check_selfplay_reference.py"),"--replay",str(p2.parent)]
    p=subprocess.run(args,capture_output=True,text=True,timeout=120)
    write_json(out/"p2-replay-command.json",{"args":args,"exit_code":p.returncode,"stdout":p.stdout,"stderr":p.stderr})
    if p.returncode:raise RuntimeError(p.stderr)
    replay=json.loads(p.stdout)
    if replay!={"manifest_sha256":read(p2)["manifest_sha256"],"verified_transitions":240,"verified_final_states":16}:raise ValueError("P2 replay differs")
    rust=[]
    for label,exe,count in (("dispatcher plus frozen roster/kernels",BUILD.parent/"native-tests.exe",10),
            ("P3a unchanged restricted engine",ROOT/"tmp/selfplay-p3-build-12/native-tests.exe",2)):
        p=subprocess.run([str(exe)],capture_output=True,text=True,timeout=60)
        row={"label":label,"args":[str(exe)],"exit_code":p.returncode,"stdout":p.stdout,"stderr":p.stderr,"passed":count}
        if p.returncode or f"{count} passed" not in p.stdout:raise RuntimeError(p.stdout+p.stderr)
        rust.append(row)
    write_json(out/"rust-tests.json",rust)
    preservation={"starting_files":len(before),"unaffected_files_verified":len(before)-len(changed),"modified":sorted(changed),"added":sorted(added),
        "prior_releases":previous,"engines":engines,"runtime_files_preserved":len(runtime),"prior_documents":documents,
        "scope":"All unrelated starting nonignored source bytes and old releases preserved; P2/P3a/admission/roster/prepared sources, source teams, seals and donors unchanged"}
    write_json(out/"preservation.json",preservation)
    environment={"SELFPLAY_FAST_BUILD":"tmp/selfplay-p3-build-12/build-manifest.json","SELFPLAY_GENERAL_BUILD":"tmp/selfplay-p3b-build-07/build-manifest.json",
        "SELFPLAY_MECHANICS_BUILD":"tmp/selfplay-p3b-mechanics-build-05/build-manifest.json","SELFPLAY_DISPATCH_BUILD":str(BUILD.relative_to(ROOT))}
    invocations={"working_directory":str(ROOT),"python":sys.executable,"build":[sys.executable,"scripts/build_selfplay_dispatch.py","--out",str(BUILD.parent.relative_to(ROOT))],
        "verify":[sys.executable,"scripts/check_selfplay_dispatch.py","--build",str(BUILD.relative_to(ROOT)),"--out",str(RUN.parent.relative_to(ROOT)),"--scale","2"],
        "selfplay_tests":{"args":[sys.executable,"-u","-m","pytest","tests/selfplay","-q","-p","no:cacheprovider","--basetemp",str((START/"pytest-selfplay-01").relative_to(ROOT)),
            "--junitxml",str((START/"selfplay-tests-01.xml").relative_to(ROOT))],"environment":environment},
        "adjacent_tests":{"args":[sys.executable,"-u","-m","pytest","tests/test_team_corpus.py","tests/test_team_scheduler.py","tests/test_simultaneous_search.py",
            "tests/test_joint_action_scorer.py","tests/test_joint_slot_mask.py","tests/test_state_fork_collector.py","-q","-p","no:cacheprovider","--basetemp",str((START/"pytest-adjacent-01").relative_to(ROOT)),
            "--junitxml",str((START/"adjacent-tests-01.xml").relative_to(ROOT))],"execution":"Established offline outside-sandbox route"},
        "p3a_regression":[sys.executable,"-u",str((START/"p3a-regression.py").relative_to(ROOT))],"p2_replay":replay,
        "audit":[sys.executable,"-u","scripts/audit_selfplay_dispatch.py","--out",str(out.relative_to(ROOT))]}
    write_json(out/"invocations.json",invocations)
    artifacts={}
    def freeze(path,target):
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(path,target)
        artifacts[target.relative_to(out).as_posix()]={"path":str(target),"sha256":file_hash(target),"origin":str(path)}
    for name in ADDED|MODIFIED|{"AGENTS.md","config/regulation.py","config/selfplay/p3b.json","docs/SELF_PLAY_REPLICATION.md",
            "docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md","docs/selfplay/P3_TRAINING_ADMISSION_PLAN.md","docs/selfplay/P3B_PREPARED_RULES.md"}:
        freeze(ROOT/name,out/"source"/name)
    for directory,label in ((BUILD.parent,"build"),(RUN.parent,"turns"),(START,"start")):
        for p in directory.rglob("*"):
            if p.is_file() and not any(part.startswith("pytest-") for part in p.relative_to(directory).parts):
                freeze(p,out/label/p.relative_to(directory))
    freeze(regression,out/"regression/permutations.json")
    freeze(ROOT/"tmp/selfplay-p3-start-01/hardware-detail.json",out/"historical-host/hardware-detail.json")
    # Failed development schedules/outputs are retained as diagnostic history,
    # not a replay certificate: the development oracle was not source-sealed.
    for label,names in {"02":("schedule.json","reference.json","diagnostic-mismatches.json","oracle-command.json"),
            "04":("schedule.json","oracle-command.json")}.items():
        for name in names:freeze(ROOT/f"tmp/selfplay-p3b-dispatch-check-{label}"/name,out/"development"/label/name)
    for name in ("p2-replay-command.json","rust-tests.json","preservation.json","invocations.json"):
        p=out/name;artifacts[name]={"path":str(p),"sha256":file_hash(p)}
    payload={"schema":"diagnostic-dispatch-release-v1","build":{"path":str(BUILD),"sha256":file_hash(BUILD)},
        "turns":{"path":str(RUN),"sha256":file_hash(RUN)},"preservation":preservation,
        "verification":{"pytest":sum(counts),"selfplay_pytest":counts[0],"adjacent_pytest":counts[1],"skipped":0,
            "rust":rust,"p3a_regression":read(regression),"p2_replay":replay},"completion":report,
        "limitations":"Diagnostic native committed-turn milestone only; no actor/canonical future-state/full-game admission. Equal active speeds, switching, Mega, Parting Shot and Struggle remain excluded.",
        "artifacts":artifacts}
    write_json(out/"run-manifest.json",{**payload,"manifest_sha256":digest(payload)})
    print(json.dumps({"release":str(out/"run-manifest.json"),"manifest_sha256":digest(payload),"frozen_artifacts":len(artifacts),
        "unaffected_files_verified":preservation["unaffected_files_verified"],"pytest_passed":sum(counts),"rust_passed":sum(r["passed"] for r in rust)}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();audit(a.out)
