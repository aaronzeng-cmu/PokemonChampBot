"""Audit P2 review fixes against immutable earlier releases and starting bytes.

The old document bytes must already be frozen before edits. This audit never
rewrites an earlier manifest or uses an old run's replay with a changed runtime.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import SHOWDOWN_DIR
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest, file_hash, git_inventory, write_json

MODIFIED = {"scripts/selfplay_knowledge.js", "scripts/selfplay_reference_env.js", "scripts/selfplay_reference_checks.js",
            "scripts/check_selfplay_reference.py", "docs/AGENT_HANDOFF.md", "docs/selfplay/CONTINUATION.md",
            "docs/selfplay/REFERENCE_ENV_V1.md"}
ADDED = {"scripts/selfplay_observation_checks.js", "tests/selfplay/test_public_observation_regressions.py",
         "scripts/audit_selfplay_p2_fixes.py", "docs/selfplay/P2_REVIEW_FIXES.md"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def envelope(value):
    if digest({k: v for k, v in value.items() if k != "manifest_sha256"}) != value["manifest_sha256"]:
        raise ValueError("Manifest envelope changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    out, run = args.out.resolve(), args.run.resolve()
    if not out.is_relative_to(ROOT / "tmp") or not run.is_relative_to(ROOT / "tmp"):
        parser.error("Use workspace tmp evidence directories")
    migration = read(out / "document-migration.json")
    migrated = {r["original_path"]: r for r in migration["documents"]}
    prior_path = ROOT / "tmp/selfplay-p2-review-01/review-manifest.json"
    prior = read(prior_path); envelope(prior)
    for row in prior["files"]:
        historical = Path(migrated[row["path"]]["frozen_path"]) if row["path"] in migrated else Path(row["path"])
        if file_hash(historical) != row["sha256"]:
            raise ValueError("Prior review binding not preserved: " + row["path"])
    for row in migration["documents"]:
        if file_hash(Path(row["frozen_path"])) != row["sha256"]:
            raise ValueError("Migrated document changed")
    start = read(out / "start-source.json")
    before = {r["path"]: r["sha256"] for r in start["source_tree"]["files"]}
    after = {r["path"]: r["sha256"] for r in git_inventory(ROOT)["source_tree"]["files"]}
    modified = {name for name, sha in before.items() if after.get(name) != sha}
    added = set(after) - set(before)
    if modified != MODIFIED or added != ADDED:
        raise ValueError(f"Unexpected source changes: modified={sorted(modified)}, added={sorted(added)}")
    releases = []
    for directory in (ROOT / "tmp/selfplay-p0-audit-04", ROOT / "tmp/selfplay-p1-build-04",
                      ROOT / "tmp/selfplay-p1b-build-05", ROOT / "tmp/selfplay-p2-reference-03", run):
        path = directory / "run-manifest.json"
        manifest = read(path); envelope(manifest)
        for row in manifest["artifacts"].values():
            if file_hash(Path(row["path"])) != row["sha256"]:
                raise ValueError("Release artifact changed: " + row["path"])
        releases.append({"path": str(path), "file_sha256": file_hash(path), "manifest_sha256": manifest["manifest_sha256"],
                         "verified_artifacts": len(manifest["artifacts"])})
    clean = verify_engine_manifest(ROOT / "tmp/selfplay-p0-verification-06/engine.json", ROOT / "tmp/selfplay-p0-verification-06/engine")
    adjacent = verify_engine_manifest(ROOT / "tmp/selfplay-p0-audit-04/engine.json", SHOWDOWN_DIR)
    replay = read(out / "replay.json")
    if replay["manifest_sha256"] != releases[-1]["manifest_sha256"] or replay["verified_final_states"] != 16:
        raise ValueError("New replay binding missing")
    integrity = read(out / "p1b-integrity.json")
    if integrity["manifest_sha256"] != releases[2]["manifest_sha256"]:
        raise ValueError("P1b integrity binding missing")
    regressions = read(out / "prior-runtime-regressions.json")
    if len(regressions["cases"]) != 6 or not all(r["exit_code"] != 0 and "AssertionError" in r["stderr"] for r in regressions["cases"]):
        raise ValueError("Missing old-runtime rejection evidence")
    for row in regressions["runtime_files"]:
        if file_hash(Path(row["path"])) != row["sha256"]:
            raise ValueError("Historical regression harness changed")
        name = Path(row["path"]).name
        if name != "selfplay_observation_checks.js" and row["sha256"] != file_hash(ROOT / "tmp/selfplay-p2-reference-03/source/scripts" / name):
            raise ValueError("Historical runtime copy differs")
    acceptance = {"passed": True, "modified_paths": sorted(modified), "added_paths": sorted(added),
        "preserved_starting_source_files": len(before) - len(modified), "prior_review_bindings_verified": len(prior["files"]),
        "prior_review_path": str(prior_path), "prior_review_sha256": file_hash(prior_path), "releases": releases,
        "clean_engine": clean, "adjacent_engine": adjacent, "replay": replay, "p1b_integrity": integrity,
        "prior_runtime_acceptance_cases_rejected": len(regressions["cases"]),
        "strength": "not_measured", "old_runtime_replay": "Historical artifacts verified; superseded runtime not substituted."}
    write_json(out / "acceptance.json", acceptance)
    evidence = [out / "start-source.json", out / "document-migration.json", out / "acceptance.json", out / "replay.json",
        out / "p1b-integrity.json", out / "commands.json", out / "before/reference-cases.json", out / "replay-command.json", prior_path,
        ROOT / "tmp/review_p2_fix_before.js", ROOT / "tmp/review_p2_fix_integrity.py",
        ROOT / "tmp/review_p1b_integrity.py", ROOT / "tmp/review_p1b_p2_cases.js",
        ROOT / "tmp/p1b-p2-independent-review/reference-cases.json", ROOT / "tmp/p1b-p2-independent-review/p1b-integrity.json",
        ROOT / "docs/selfplay/P1B_P2_REVIEW.md", *[ROOT / n for n in sorted(MODIFIED | ADDED)],
        out / "prior-runtime-regressions.json", *[Path(row["path"]) for row in regressions["runtime_files"]],
        *[Path(row["frozen_path"]) for row in migration["documents"]]]
    payload = {"p2_release_envelope_sha256": replay["manifest_sha256"],
               "files": [{"path": str(path), "sha256": file_hash(path)} for path in evidence]}
    write_json(out / "review-manifest.json", {**payload, "manifest_sha256": digest(payload)})
    print(json.dumps({"passed": True, "preserved_source_files": acceptance["preserved_starting_source_files"],
        "verified_original_engine_files": adjacent["verified_files"], "review_manifest_sha256": digest(payload)}, indent=2))


if __name__ == "__main__":
    main()
