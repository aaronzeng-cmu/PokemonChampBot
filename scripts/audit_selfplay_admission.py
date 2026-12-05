"""Seal the Illusion repair and P3b admission foundation without revising history."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import SHOWDOWN_DIR
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest, file_hash, git_inventory, write_json

MODIFIED = {"docs/AGENT_HANDOFF.md", "docs/selfplay/CONTINUATION.md", "docs/selfplay/REFERENCE_ENV_V1.md",
    "scripts/check_selfplay_reference.py", "scripts/selfplay_knowledge.js", "scripts/selfplay_observation_checks.js",
    "scripts/selfplay_reference_env.js", "tests/selfplay/test_public_observation_regressions.py", "tests/selfplay/test_reference_env.py"}
ADDED = {"config/selfplay/p3b.json", "scripts/build_selfplay_general.py", "scripts/check_selfplay_admission.py",
    "scripts/selfplay_general_dex.js", "scripts/selfplay_general_observation.js", "scripts/selfplay_identity_checks.js",
    "scripts/audit_selfplay_admission.py", "src/doubles/selfplay/admission.py", "src/doubles/selfplay/general_observation.py",
    "src/doubles/selfplay/general_state.py", "tests/selfplay/test_training_admission.py", "tools/selfplay_general/lib.rs",
    "docs/selfplay/P3B_ADMISSION_FOUNDATION.md"}


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def verify_manifest(path):
    m = read(path)
    if digest({k: v for k, v in m.items() if k != "manifest_sha256"}) != m["manifest_sha256"]:
        raise ValueError("Envelope changed: " + str(path))
    for row in m.get("artifacts", {}).values():
        if file_hash(Path(row["path"])) != row["sha256"]:
            raise ValueError("Artifact changed: " + row["path"])
    return m


def audit(out):
    if out.exists() or not out.resolve().is_relative_to(ROOT / "tmp"):
        raise ValueError("Fresh workspace tmp output required")
    start = ROOT / "tmp/selfplay-p3b-start-01"
    before = {r["path"]: r["sha256"] for r in read(start / "source.json")["source_tree"]["files"]}
    after = {r["path"]: r["sha256"] for r in git_inventory(ROOT)["source_tree"]["files"]}
    changed = {p for p in before if before[p] != after.get(p)}; added = set(after) - set(before)
    if changed != MODIFIED or added != ADDED:
        raise ValueError(f"Unexpected changes: modified={sorted(changed)}, added={sorted(added)}")
    previous = []
    for name in ("selfplay-p0-audit-04", "selfplay-p1-build-04", "selfplay-p1b-build-05", "selfplay-p2-reference-04", "selfplay-p3-release-02"):
        p = ROOT / "tmp" / name / "run-manifest.json"; m = verify_manifest(p)
        previous.append({"path": str(p), "sha256": file_hash(p), "manifest_sha256": m["manifest_sha256"], "artifacts": len(m["artifacts"])})
    p2 = ROOT / "tmp/selfplay-p2-reference-08/run-manifest.json"
    build = ROOT / "tmp/selfplay-p3b-build-07/build-manifest.json"
    data = ROOT / "tmp/selfplay-p3b-data-04/run-manifest.json"
    for path in (p2, build, data):
        verify_manifest(path)
    for p, sha in read(data)["source"].items():
        if file_hash(ROOT / p) != sha:
            raise ValueError("Admission diagnostic source changed")
    runtime = read(p2.parent / "runtime-files.json")
    for row in runtime:
        if file_hash(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Current oracle differs from frozen release")
    old_runtime = read(ROOT / "tmp/selfplay-p2-reference-04/runtime-files.json")
    for row in old_runtime:
        if file_hash(Path(row["frozen_path"])) != row["sha256"]:
            raise ValueError("Historical oracle source changed")
    documents = read(start / "prior-source.json")
    for row in documents:
        if file_hash(start / "prior-source" / row["path"]) != row["sha256"]:
            raise ValueError("Frozen prior source/document changed")
    test_paths = [start / "selfplay-tests-04.xml", start / "adjacent-tests-01.xml"]
    test_counts = []
    for p in test_paths:
        cases = ET.parse(p).getroot().findall(".//testcase")
        if any(c.find(t) is not None for c in cases for t in ("failure", "error", "skipped")):
            raise ValueError("Tests did not pass")
        test_counts.append(len(cases))
    if test_counts != [150, 83]:
        raise ValueError(test_counts)
    native = read(build.parent / "native-test-command.json")
    if native["exit_code"] or "3 passed" not in native["stdout"]:
        raise ValueError("Roster Rust tests failed")
    regression = read(ROOT / "tmp/selfplay-p3b-regression-02/permutations.json")
    if regression != {"games": 64, "boundaries": 1906, "mismatches": 0, "domain_exits": 0, "prefixes": 0}:
        raise ValueError("P3a regression differs")
    report = read(data.parent / "report.json")
    if (report["roster"]["unique_source_sets_checked"] != 7500 or report["reference_only"]["terminal_games"] != 16
            or report["general_actor_views_independently_checked"] != 504 or report["native_training_teams_admitted"] != 0):
        raise ValueError("Admission development gate differs")
    clean = verify_engine_manifest(ROOT / "tmp/selfplay-p0-verification-06/engine.json", ROOT / "tmp/selfplay-p0-verification-06/engine")
    adjacent = verify_engine_manifest(ROOT / "tmp/selfplay-p0-audit-04/engine.json", SHOWDOWN_DIR)
    out.mkdir(parents=True)
    command = [sys.executable, str(ROOT / "scripts/check_selfplay_reference.py"), "--replay", str(p2.parent)]
    run = subprocess.run(command, capture_output=True, text=True, timeout=120)
    write_json(out / "p2-replay-command.json", {"args": command, "exit_code": run.returncode, "stdout": run.stdout, "stderr": run.stderr})
    if run.returncode:
        raise RuntimeError(run.stderr)
    replay = json.loads(run.stdout)
    if replay["verified_transitions"] != 240 or replay["verified_final_states"] != 16:
        raise ValueError("P2 replay failed")
    tc = ROOT / "tmp/selfplay-p3-build-12/native-tests.exe"
    rust_run = subprocess.run([str(tc)], capture_output=True, text=True, timeout=60)
    write_json(out / "p3a-rust-command.json", {"args": [str(tc)], "exit_code": rust_run.returncode, "stdout": rust_run.stdout, "stderr": rust_run.stderr})
    if rust_run.returncode or "2 passed" not in rust_run.stdout:
        raise ValueError("P3a Rust regression failed")
    migration = {"old_reference": previous[-2], "old_p3a_release": previous[-1],
        "new_reference": {"path": str(p2), "sha256": file_hash(p2)}, "old_runtime": old_runtime, "new_runtime": runtime,
        "prior_source_and_documents": documents, "prior_source_root": str(start / "prior-source"),
        "rule": "Old manifests and sources remain immutable. New P3 evidence binds the new oracle; current-source replay rejects historical source mismatches."}
    write_json(out / "oracle-migration.json", migration)
    test_commands = [{"args": [sys.executable, "-u", "-m", "pytest", "tests/selfplay", "-q", "-p", "no:cacheprovider",
        "--basetemp", "tmp/selfplay-p3b-start-01/pytest-selfplay-04", "--junitxml", str(test_paths[0].relative_to(ROOT))],
        "environment": {"SELFPLAY_FAST_BUILD": "tmp/selfplay-p3-build-12/build-manifest.json", "SELFPLAY_GENERAL_BUILD": str(build.relative_to(ROOT))},
        "passed": 150}, {"args": [sys.executable, "-u", "-m", "pytest", "tests/test_team_corpus.py", "tests/test_team_scheduler.py",
        "tests/test_simultaneous_search.py", "tests/test_joint_action_scorer.py", "tests/test_joint_slot_mask.py", "tests/test_state_fork_collector.py",
        "-q", "-p", "no:cacheprovider", "--basetemp", "tmp/selfplay-p3b-start-01/pytest-adjacent-01", "--junitxml", str(test_paths[1].relative_to(ROOT))],
        "execution": "Documented offline outside-sandbox route", "passed": 83}]
    write_json(out / "test-invocations.json", test_commands)
    write_json(out / "build-and-regression-invocations.json", {
        "build": [sys.executable, "-u", "scripts/build_selfplay_general.py", "--out", str(build.parent.relative_to(ROOT))],
        "p3a_regression": [sys.executable, "-u", "tmp/selfplay-p3b-start-01/p3a-permutations-02.py"],
        "provenance": "Observed commands; compile commands and cohort schedule are also frozen in the build/data manifests."})
    artifacts = {}
    def freeze(p, target):
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(p, target)
        artifacts[str(target.relative_to(out))] = {"path": str(target), "sha256": file_hash(target), "origin": str(p)}
    source_names = MODIFIED | ADDED | {r["path"] for r in runtime} | {"AGENTS.md", "docs/selfplay/P3_REVIEW.md",
        "docs/selfplay/P3_TRAINING_ADMISSION_PLAN.md", "docs/SELF_PLAY_REPLICATION_IMPLEMENTATION_PLAN.md", "docs/SELF_PLAY_REPLICATION.md",
        "tools/selfplay_fast/lib.rs", "scripts/selfplay_fast_oracle.js", "src/doubles/selfplay/fast_oracle.py", "src/doubles/selfplay/fast_env.py"}
    for p in source_names:
        freeze(ROOT / p, out / "source" / p)
    inputs = [p2, build, data, build.parent / "capability-manifest.json", *test_paths,
        start / "source.json", start / "prior-source.json", start / "old-oracle-negative-final-02.json", start / "old-oracle-negative-probe.js",
        start / "p3a-permutations-02.py", ROOT / "tmp/selfplay-p3b-regression-02/permutations.json",
        start / "identity-input.json", *list((start / "old-oracle").glob("*.js")),
        ROOT / "tmp/selfplay-p3-start-01/hardware-detail.json"]
    for row in documents:
        inputs.append(start / "prior-source" / row["path"])
    for path in (build, data):
        inputs.extend(Path(r["path"]) for r in read(path)["artifacts"].values())
    for p in set(inputs):
        freeze(p, out / "evidence" / p.relative_to(ROOT))
    for name in ("p2-replay-command.json", "p3a-rust-command.json", "oracle-migration.json", "test-invocations.json", "build-and-regression-invocations.json"):
        artifacts[name] = {"path": str(out / name), "sha256": file_hash(out / name), "origin": "audit"}
    payload = {"schema": "p3b-admission-foundation-release-v1", "argv": sys.argv, "interpreter": sys.executable,
        "preservation": {"preserved_starting_source_files": len(before) - len(changed), "modified": sorted(changed), "added": sorted(added),
            "previous_releases": previous, "clean_engine": clean, "adjacent_engine": adjacent},
        "tests": {"pytest_passed": sum(test_counts), "selfplay": 150, "adjacent": 83, "rust_passed": 5, "skipped": 0},
        "p2_replay": replay, "p3a_regression": regression, "admission_development": report,
        "completion": {"illusion_review_fix": True, "roster_and_admission_foundation": True, "native_training_teams_admitted": 0,
            "broad_p3": False, "training": False, "strength": "not_measured", "performance_replication": False},
        "artifacts": artifacts}
    write_json(out / "run-manifest.json", {**payload, "manifest_sha256": digest(payload)})
    print(json.dumps({"release": str(out / "run-manifest.json"), "manifest_sha256": digest(payload),
        "preserved_source_files": len(before) - len(changed), "tests": payload["tests"], "native_admissions": 0}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); audit(a.out.resolve())
