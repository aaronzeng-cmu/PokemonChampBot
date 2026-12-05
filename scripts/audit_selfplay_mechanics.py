"""Seal the prepared-rule milestone and preserve the prior dirty workspace."""
from __future__ import annotations
import argparse
import importlib.util
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config.settings import SHOWDOWN_DIR
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.mechanics import PreparedMechanics
from src.doubles.selfplay.provenance import digest, file_hash, git_inventory, write_json

START=ROOT / "tmp/selfplay-p3b-mechanics-start-01"
BUILD=ROOT / "tmp/selfplay-p3b-mechanics-build-05/build-manifest.json"
RUN=ROOT / "tmp/selfplay-p3b-mechanics-check-05/run-manifest.json"
MODIFIED={"docs/AGENT_HANDOFF.md","docs/selfplay/CONTINUATION.md"}
ADDED={"scripts/audit_selfplay_mechanics.py","scripts/build_selfplay_mechanics.py","scripts/check_selfplay_mechanics.py",
    "scripts/selfplay_mechanics_dex.js","scripts/selfplay_mechanics_oracle.js","src/doubles/selfplay/mechanics.py",
    "tests/selfplay/test_prepared_mechanics.py","tools/selfplay_general/mechanics.rs","docs/selfplay/P3B_PREPARED_RULES.md"}


def read(p):return json.loads(p.read_text(encoding="utf-8"))


def negative_targets(out):
    old_path=ROOT / "tmp/selfplay-p3b-mechanics-build-03/build-manifest.json"
    verify_manifest(old_path)
    wrapper=old_path.parent / "source/src/doubles/selfplay/mechanics.py"
    spec=importlib.util.spec_from_file_location("src.doubles.selfplay._frozen_old_mechanics",wrapper)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    old=module.PreparedMechanics(old_path);new=PreparedMechanics(BUILD)
    schedule=read(RUN.parent / "schedule.json")["rows"]
    reference={r["id"]:r["expected"] for r in read(RUN.parent / "oracle.json")["results"]}
    probes=[]
    predicates=[lambda i:i["source"]==0 and i["kind"]==8 and i["alive"]==[1,0,0,0],
        lambda i:i["source"]==0 and i["kind"]==6 and i["alive"]==[1,0,0,1],
        lambda i:i["source"]==0 and i["kind"]==0 and i["alive"]==[1,0,1,1] and
            i["tracks_target"]==1 and i["original_target"]==1 and i["target_loc"]==1]
    for predicate in predicates:
        row=next(r for r in schedule if r["kind"]=="targets" and predicate(r["input"]))
        expected=reference[row["id"]];before=old.evaluate("targets",row["input"]);after=new.evaluate("targets",row["input"])
        if all(before.get(k)==v for k,v in expected.items()) or any(after.get(k)!=v for k,v in expected.items()):
            raise ValueError("Target negative witness failed")
        probes.append({"row":row,"reference":expected,"old_native":before,"fixed_native":after})
    write_json(out / "negative-target-witnesses.json",{"old_build":{"path":str(old_path),"sha256":file_hash(old_path)},
        "old_wrapper":{"path":str(wrapper),"sha256":file_hash(wrapper)},
        "current_build":{"path":str(BUILD),"sha256":file_hash(BUILD)},
        "oracle":{"path":str(RUN.parent / "oracle.json"),"sha256":file_hash(RUN.parent / "oracle.json")},
        "cases":probes,"result":"Three frozen old-native failures corrected against the current pinned-method oracle"})


def audit(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT / "tmp"):raise ValueError("Fresh workspace tmp output required")
    before={r["path"]:r["sha256"] for r in read(START / "source.json")["source_tree"]["files"]}
    after={r["path"]:r["sha256"] for r in git_inventory(ROOT)["source_tree"]["files"]}
    changed={p for p in before if before[p]!=after.get(p)};added=set(after)-set(before)
    if changed!=MODIFIED or added!=ADDED:
        raise ValueError(f"Unexpected workspace changes: modified={sorted(changed)}, added={sorted(added)}")
    previous=[]
    for name in ("selfplay-p0-audit-04","selfplay-p1-build-04","selfplay-p1b-build-05","selfplay-p2-reference-04",
        "selfplay-p2-reference-08","selfplay-p3-release-02","selfplay-p3b-release-01"):
        path=ROOT / "tmp" / name / "run-manifest.json";m=verify_manifest(path)
        previous.append({"path":str(path),"sha256":file_hash(path),"manifest_sha256":m["manifest_sha256"],"artifacts":len(m["artifacts"])})
    if previous[-1]["sha256"]!=read(START / "previous-release.json")["sha256"]:raise ValueError("Starting release changed")
    build=verify_manifest(BUILD);run=verify_manifest(RUN)
    if run["build"]["sha256"]!=file_hash(BUILD):raise ValueError("Run/build binding changed")
    for name,row in build["artifacts"].items():
        if name.startswith("source/") and file_hash(ROOT / name[7:])!=row["sha256"]:
            raise ValueError("Current build source differs: "+name)
    for name,sha in run["source"].items():
        if file_hash(ROOT / name)!=sha:raise ValueError("Current verification source differs")
    runtime=read(ROOT / "tmp/selfplay-p2-reference-08/runtime-files.json")
    if any(file_hash(ROOT / r["path"])!=r["sha256"] for r in runtime):raise ValueError("P2 runtime changed")
    documents=read(START / "prior-documents.json")
    if any(file_hash(Path(r["frozen_path"]))!=r["sha256"] for r in documents):raise ValueError("Prior document changed")
    counts=[]
    for name in ("selfplay-tests-01.xml","adjacent-tests-01.xml"):
        cases=ET.parse(START / name).getroot().findall(".//testcase")
        if any(c.find(tag) is not None for c in cases for tag in ("failure","error","skipped")):raise ValueError("Tests not all passing")
        counts.append(len(cases))
    if counts!=[180,83]:raise ValueError(counts)
    rust=[]
    for path,expected in ((BUILD.parent / "native-test-command.json",5),(START / "roster-rust-command.json",3),(START / "p3a-rust-command.json",2)):
        r=read(path)
        if r["exit_code"] or f"{expected} passed" not in r["stdout"]:raise ValueError("Rust verification failed")
        rust.append({"path":str(path),"sha256":file_hash(path),"passed":expected})
    regression=ROOT / "tmp/selfplay-p3b-mechanics-regression-01/permutations.json"
    if read(regression)!={"games":64,"boundaries":1906,"mismatches":0,"domain_exits":0,"prefixes":0}:raise ValueError("P3a regression failed")
    report=read(RUN.parent / "report.json")
    if report["fixtures"]!=50228 or report["mismatches"] or report["chance_gates"]!=19 or report["native_training_teams_admitted"]:
        raise ValueError("Rule verification differs")
    engines=[verify_engine_manifest(ROOT / "tmp/selfplay-p0-verification-06/engine.json",ROOT / "tmp/selfplay-p0-verification-06/engine"),
        verify_engine_manifest(ROOT / "tmp/selfplay-p0-audit-04/engine.json",SHOWDOWN_DIR)]
    out.mkdir(parents=True);negative_targets(out)
    preservation={"starting_files":len(before),"unaffected_files_verified":len(before)-len(changed),
        "modified":sorted(changed),"added":sorted(added),"prior_releases":previous,"engines":engines,
        "runtime_files_preserved":len(runtime),"prior_documents":documents,
        "scope":"All unrelated starting nonignored source bytes preserved; P1b corpus/seals/donors and original roster/admission/P3a/P2 code unchanged"}
    write_json(out / "preservation.json",preservation)
    commands={"build":[sys.executable,"-u","scripts/build_selfplay_mechanics.py","--out",str(BUILD.parent.relative_to(ROOT))],
        "verify":[sys.executable,"-u","scripts/check_selfplay_mechanics.py","--build",str(BUILD.relative_to(ROOT)),"--out",str(RUN.parent.relative_to(ROOT))],
        "selfplay_tests":{"args":[sys.executable,"-u","-m","pytest","tests/selfplay","-q","-p","no:cacheprovider","--basetemp",
            "tmp/selfplay-p3b-mechanics-start-01/pytest-selfplay-01","--junitxml","tmp/selfplay-p3b-mechanics-start-01/selfplay-tests-01.xml"],
            "environment":{"SELFPLAY_FAST_BUILD":"tmp/selfplay-p3-build-12/build-manifest.json","SELFPLAY_GENERAL_BUILD":"tmp/selfplay-p3b-build-07/build-manifest.json",
                "SELFPLAY_MECHANICS_BUILD":str(BUILD.relative_to(ROOT))}},
        "adjacent_tests":{"args":[sys.executable,"-u","-m","pytest","tests/test_team_corpus.py","tests/test_team_scheduler.py","tests/test_simultaneous_search.py",
            "tests/test_joint_action_scorer.py","tests/test_joint_slot_mask.py","tests/test_state_fork_collector.py","-q","-p","no:cacheprovider","--basetemp",
            "tmp/selfplay-p3b-mechanics-start-01/pytest-adjacent-01","--junitxml","tmp/selfplay-p3b-mechanics-start-01/adjacent-tests-01.xml"],
            "execution":"Established offline outside-sandbox route"},
        "p3a_regression":[sys.executable,"-u",str((START / "p3a-regression.py").relative_to(ROOT))],
        "p2_replay":{"args":[sys.executable,"-u","scripts/check_selfplay_reference.py","--replay","tmp/selfplay-p2-reference-08"],
            "observed_result":{"manifest_sha256":"79e409be012eba17cecfa74320f1179387754d5a4a54fbef86907a2159e429fd","verified_transitions":240,"verified_final_states":16}},
        "audit":[sys.executable,"-u","scripts/audit_selfplay_mechanics.py","--out",str(out.relative_to(ROOT))]}
    write_json(out / "invocations.json",commands)
    artifacts={}
    def freeze(p,target):
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
        artifacts[str(target.relative_to(out))]={"path":str(target),"sha256":file_hash(target),"origin":str(p)}
    names=MODIFIED|ADDED|{"AGENTS.md","config/selfplay/p3b.json","config/regulation.py","docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md",
        "docs/SELF_PLAY_REPLICATION.md","docs/selfplay/P3_TRAINING_ADMISSION_PLAN.md","docs/selfplay/P3_REVIEW.md","docs/selfplay/P3B_ADMISSION_FOUNDATION.md"}
    for name in names:freeze(ROOT / name,out / "source" / name)
    for directory,label in ((BUILD.parent,"build"),(RUN.parent,"rules"),(START,"start")):
        for p in directory.rglob("*"):
            if p.is_file() and "pytest-" not in str(p):freeze(p,out / label / p.relative_to(directory))
    freeze(regression,out / "regression/permutations.json")
    # Preserve exact failed development inputs/outputs. These lacked sealed
    # oracle-source copies, so only the separate negative probes above serve as
    # replayable old-native failure witnesses against the final oracle.
    for name in ("schedule.json","oracle.json","native.json","discrepancies.json","oracle-command.json"):
        freeze(ROOT / "tmp/selfplay-p3b-mechanics-check-02" / name,out / "development-target-discrepancies" / name)
    freeze(ROOT / "tmp/selfplay-p3-start-01/hardware-detail.json",out / "historical-host/hardware-detail.json")
    for p in (out / "negative-target-witnesses.json",out / "preservation.json",out / "invocations.json"):
        artifacts[p.name]={"path":str(p),"sha256":file_hash(p)}
    payload={"schema":"prepared-mechanics-release-v1","build":{"path":str(BUILD),"sha256":file_hash(BUILD)},
        "rules":{"path":str(RUN),"sha256":file_hash(RUN)},"preservation":preservation,
        "verification":{"pytest":sum(counts),"selfplay_pytest":counts[0],"adjacent_pytest":counts[1],"skipped":0,"rust":rust,
            "p3a_regression":read(regression),"p2_replay":commands["p2_replay"]["observed_result"]},
        "completion":report,"document_migration":"Prior active documents frozen under start/prior-documents; previous release and oracle unchanged",
        "limitations":"Kernel milestone only. Work package 2 not integrated as a battle backend. Admission, canonical future-state comparison and real-team full-game gates remain open.",
        "artifacts":artifacts}
    write_json(out / "run-manifest.json",{**payload,"manifest_sha256":digest(payload)})
    print(json.dumps({"release":str(out / "run-manifest.json"),"manifest_sha256":digest(payload),"frozen_artifacts":len(artifacts),
        "unaffected_files_verified":preservation["unaffected_files_verified"],"pytest_passed":sum(counts),"rust_passed":sum(r["passed"] for r in rust)}))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);a=p.parse_args();audit(a.out)
