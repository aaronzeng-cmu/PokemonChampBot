"""Audit P2 preservation and migrate the two mutable P1b handoff bindings.

Run --before-doc-update first to freeze old bytes, then run without that flag
after writing the P2 report/handoff. No previous manifest is rewritten.
"""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.settings import SHOWDOWN_DIR
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest, file_hash, write_json

MUTABLE = ("docs/AGENT_HANDOFF.md", "docs/selfplay/CONTINUATION.md")
PRIOR_REVIEW = ROOT / "tmp/selfplay-p1b-review-01/review-manifest.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def envelope(value):
    if digest({k: v for k, v in value.items() if k != "manifest_sha256"}) != value["manifest_sha256"]:
        raise ValueError("Manifest envelope mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--start-source", type=Path, default=ROOT / "tmp/selfplay-p2-start-source.json")
    parser.add_argument("--before-doc-update", action="store_true")
    args = parser.parse_args()
    out, run = args.out.resolve(), args.run.resolve()
    if not out.is_relative_to(ROOT / "tmp") or not run.is_relative_to(ROOT / "tmp"):
        parser.error("Evidence must stay inside workspace tmp")
    prior = read(PRIOR_REVIEW); envelope(prior)
    if args.before_doc_update:
        if out.exists():
            parser.error("Use a fresh review directory")
        for row in prior["files"]:
            if file_hash(Path(row["path"])) != row["sha256"]:
                raise ValueError("P1b review binding already changed: " + row["path"])
        out.mkdir(parents=True)
        rows = []
        for name in MUTABLE:
            frozen = out / "prior-documents" / name
            frozen.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, frozen)
            rows.append({"original_path": str(ROOT / name), "sha256": file_hash(frozen), "frozen_path": str(frozen)})
        write_json(out / "document-migration.json", {"prior_review_path": str(PRIOR_REVIEW), "prior_review_sha256": file_hash(PRIOR_REVIEW),
            "reason": "P2 updates the active handoff/continuation; old bound bytes remain at frozen paths. Original P1b manifest is unchanged.",
            "documents": rows, "start_source_path": str(args.start_source.resolve()), "start_source_sha256": file_hash(args.start_source)})
        print(json.dumps({"frozen_documents": len(rows), "review": str(out)})); return
    migration = read(out / "document-migration.json")
    if file_hash(PRIOR_REVIEW) != migration["prior_review_sha256"] or file_hash(args.start_source) != migration["start_source_sha256"]:
        raise ValueError("Prior review or starting inventory changed")
    migrated = {r["original_path"]: r for r in migration["documents"]}
    for row in prior["files"]:
        path = Path(migrated[row["path"]]["frozen_path"]) if row["path"] in migrated else Path(row["path"])
        if file_hash(path) != row["sha256"]:
            raise ValueError("Prior review binding not preserved: " + row["path"])
    start = read(args.start_source)
    modified, preserved = [], 0
    for row in start["source_tree"]["files"]:
        path = ROOT / row["path"]
        if not path.is_file() or file_hash(path) != row["sha256"]:
            modified.append(row["path"])
        else:
            preserved += 1
    if set(modified) != set(MUTABLE):
        raise ValueError("Unexpected existing-source change: " + repr(modified))
    releases = []
    for release in (ROOT / "tmp/selfplay-p0-audit-04", ROOT / "tmp/selfplay-p1-build-04", ROOT / "tmp/selfplay-p1b-build-05", run):
        manifest = read(release / "run-manifest.json"); envelope(manifest)
        for row in manifest["artifacts"].values():
            if file_hash(Path(row["path"])) != row["sha256"]:
                raise ValueError("Release artifact changed: " + row["path"])
        releases.append({"path": str(release), "manifest_sha256": manifest["manifest_sha256"], "verified_artifacts": len(manifest["artifacts"])})
    engine = verify_engine_manifest(ROOT / "tmp/selfplay-p0-verification-06/engine.json", ROOT / "tmp/selfplay-p0-verification-06/engine")
    adjacent = verify_engine_manifest(ROOT / "tmp/selfplay-p0-audit-04/engine.json", SHOWDOWN_DIR)
    replay = read(out / "replay.json")
    if replay["manifest_sha256"] != releases[-1]["manifest_sha256"] or replay["verified_final_states"] != 16:
        raise ValueError("P2 replay binding missing")
    files = [out / "document-migration.json", out / "replay.json", args.start_source.resolve(), Path(__file__).resolve(),
             *[ROOT / n for n in MUTABLE], ROOT / "docs/selfplay/REFERENCE_ENV_V1.md", ROOT / "docs/selfplay/P2_REPORT.md",
             *[Path(row["frozen_path"]) for row in migration["documents"]]]
    acceptance = {"preserved_starting_source_files": preserved, "expected_modified_paths": modified,
        "prior_review_files_verified_with_explicit_document_migration": len(prior["files"]), "releases": releases,
        "clean_engine": engine, "adjacent_engine": adjacent, "replay": replay, "strength": "not_measured", "passed": True}
    write_json(out / "acceptance.json", acceptance); files.append(out / "acceptance.json")
    payload = {"p2_release_envelope_sha256": releases[-1]["manifest_sha256"],
               "files": [{"path": str(p), "sha256": file_hash(p)} for p in files]}
    write_json(out / "review-manifest.json", {**payload, "manifest_sha256": digest(payload)})
    print(json.dumps({"passed": True, "preserved_source_files": preserved, "verified_original_engine_files": adjacent["verified_files"],
                      "review_manifest_sha256": digest(payload)}, indent=2))


if __name__ == "__main__":
    main()
