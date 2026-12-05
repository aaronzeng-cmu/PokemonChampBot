#!/usr/bin/env python
"""Build an immutable current-format P1 corpus from explicit historical sources."""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.regulation import REGULATION
from config.settings import SHOWDOWN_DIR
from src.doubles.selfplay.corpus import (
    SPLITS, corpus_manifest, discover_candidates, fetch_originals, group_and_split,
    load_corpus_manifest, merge_validated, verify_engine_manifest,
)
from src.doubles.selfplay.provenance import command, digest, file_hash, git_inventory, run_manifest, write_json
from src.doubles.selfplay.seals import append_generation, assign_with_seals, bootstrap_prior_run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/selfplay/p1.json")
    parser.add_argument("--engine-manifest", type=Path, default=ROOT / "tmp/selfplay-p0-audit-04/engine.json")
    parser.add_argument("--baseline-schedule", type=Path, default=ROOT / "tmp/selfplay-p0-audit-04/baseline-schedule.json")
    parser.add_argument("--original-cache", type=Path, default=ROOT / "tmp/selfplay-p1-originals")
    parser.add_argument("--fetch-missing-originals", action="store_true")
    parser.add_argument("--test-report", action="append", type=Path, default=[])
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to(ROOT / "tmp"):
        parser.error("--out must be a new directory below this workspace's ignored tmp")
    cache = args.original_cache.resolve()
    if not cache.is_relative_to(ROOT / "tmp"):
        parser.error("--original-cache must remain below workspace tmp")
    out.mkdir(parents=True)
    started = time.perf_counter()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    print("Verifying P0 engine content and source manifests...", flush=True)
    engine = verify_engine_manifest(args.engine_manifest, SHOWDOWN_DIR.resolve())
    if engine["actual"]["format_id"] != REGULATION.doubles_format:
        raise ValueError("P0 format differs from the current regulation")
    candidates, audit = discover_candidates(ROOT, config)
    receipts = fetch_originals(candidates, cache, config["limits"], allow_fetch=args.fetch_missing_originals)
    for r in receipts:
        if r.get("path"):
            original = Path(r["path"])
            if file_hash(original) != r["sha256"]:
                raise ValueError("Original-paste input changed")
            target = out / "originals" / original.name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(original, target)
            if file_hash(target) != r["sha256"]:
                raise ValueError("Original-paste copy changed")
            r["path"] = str(target)
    receipt_by_url = {r["url"].removesuffix("/raw"): r for r in receipts}
    for c in candidates:
        receipt = receipt_by_url[c["public_url"]]
        c["original_paste"] = Path(receipt["path"]).read_text(encoding="utf-8") if receipt.get("path") else None
        c["secondary_records"] = [p["structured_record"] for p in c["provenance"] if p.get("structured_record")]
        c["source_identity_aliases"] = config.get("source_identity_aliases", {})
    frozen_schedule = json.loads(args.baseline_schedule.read_text(encoding="utf-8"))
    baseline_teams = {}
    for game in frozen_schedule["games"]:
        for player in game["players"]:
            binding = player["team_binding"]
            text = Path(binding["frozen_path"]).read_text(encoding="utf-8")
            if file_hash(Path(binding["frozen_path"])) != binding["sha256"]:
                raise ValueError("Frozen baseline team hash changed")
            key = binding["sha256"]
            baseline_teams[key] = {"candidate_id": f"baseline:{key}", "paste": text, "original_paste": text,
                "original_source_kind": "local_frozen_baseline_binding", "stat_system": "champions_points"}
    input_path = out / "validator-input.json"
    write_json(input_path, {"format_id": REGULATION.doubles_format, "candidates": candidates,
                            "baseline_teams": list(baseline_teams.values())})
    print(f"Validating {len(candidates)} candidates, stats and off-corpus witnesses in local Showdown...", flush=True)
    result = command(["node", str(ROOT / "scripts/selfplay_corpus_validator.js"), str(SHOWDOWN_DIR), str(input_path)],
                     timeout=config["limits"]["validator_timeout_seconds"])
    if result["exit_code"] != 0:
        write_json(out / "validator-failure.json", result)
        raise RuntimeError(f"Reference corpus validation failed; see {out / 'validator-failure.json'}")
    validation = json.loads(result["stdout"])
    teams, rejected = merge_validated(candidates, validation["results"], receipts)
    prior = config["prior_run"]
    _, registry = bootstrap_prior_run(ROOT / prior["path"], prior["manifest_sha256"], engine["tree_sha256"])
    teams, splits, quarantined = assign_with_seals(teams, registry, seed=config["seed"], fractions=config["target_family_fractions"])
    registry = append_generation(registry, teams, {"kind":"corpus_build", "output_dir":str(out), "recipe_sha256":file_hash(args.config)})
    write_json(out/"seal-registry.json", registry)
    write_json(out/"bridge-quarantine.json", quarantined)
    registry_binding = {"path":str(out/"seal-registry.json"), "sha256":file_hash(out/"seal-registry.json"), "registry_sha256":registry["registry_sha256"]}
    smoke = []
    seen_families = set()
    for team in sorted(teams, key=lambda t: digest([config["seed"], t["semantic_team_id"]])):
        if team["split"] == "train" and team["family_id"] not in seen_families:
            smoke.append(team); seen_families.add(team["family_id"])
        if len(smoke) >= config["smoke_team_limit"]:
            break
    corpus_files = {}
    for split in (*SPLITS, "smoke"):
        target = out / f"corpus-{split}.json"
        manifest = corpus_manifest(smoke if split == "smoke" else teams, split=split, engine=engine,
                                   format_id=REGULATION.doubles_format, protocol=config["selection_protocol"])
        manifest.update(schema_version=2, seal_registry=registry_binding)
        write_json(target, manifest)
        corpus_files[split] = {"path": str(target), "sha256": file_hash(target),
                               "teams": len(manifest["teams"]), "families": len({t["family_id"] for t in manifest["teams"]})}
        load_corpus_manifest(target, expected_sha256=corpus_files[split]["sha256"],
                             engine_tree_sha256=engine["tree_sha256"], required_split=split, allow_sealed=True)
    test_evidence = []
    for path in args.test_report:
        suites = ET.parse(path).getroot()
        destination = out / f"tests-{len(test_evidence)}.xml"
        destination.write_bytes(path.read_bytes())
        test_evidence.append({"path": str(destination), "source": str(path.resolve()), "sha256": file_hash(destination),
            "tests": len(list(suites.iter("testcase"))), "failures": len(list(suites.iter("failure"))),
            "errors": len(list(suites.iter("error"))), "skips": len(list(suites.iter("skipped")))})
    sources = Counter()
    for t in teams:
        for s in {p["source"].get("name", p["source"].get("source", "unknown")) for p in t["sources"]}:
            sources[s] += 1
    report = {"source_candidates": len(candidates), "admitted_candidates": sum(r["passed"] for r in validation["results"]),
        "unique_semantic_teams": len(teams), "duplicate_candidates": sum(r["passed"] for r in validation["results"]) - len(teams),
        "rejected_candidates": len(rejected), "split_summary": splits, "corpora": corpus_files,
        "source_team_counts": dict(sources), "spread_status_counts": dict(Counter(
            p["status"] for t in teams for p in t["sources"][0]["spread_provenance"])),
        "archetype_counts": {split: dict(Counter(tag for t in teams if t["split"] == split for tag in t["tags"])) for split in SPLITS},
        "source_capture_status": dict(Counter(r["status"] for r in receipts)), "validation_timing": validation["timing"],
        "wall_seconds": time.perf_counter() - started, "strength": {"status": "not_measured"},
        "tests": test_evidence, "baseline_teams": validation["baseline_results"],
        "baseline_schedule_status": "teams_validated_policy_adapters_pending_P2" if all(r["passed"] for r in validation["baseline_results"]) else "baseline_team_validation_failed"}
    write_json(out / "source-audit.json", audit)
    write_json(out / "original-receipts.json", receipts)
    write_json(out / "validation.json", {k: v for k,v in validation.items() if k != "mechanics"})
    write_json(out / "mechanics.json", validation["mechanics"])
    write_json(out / "rejections.json", rejected)
    write_json(out / "selection-protocol.json", config["selection_protocol"])
    write_json(out / "report.json", report)
    config.update({"format_id": REGULATION.doubles_format, "regulation": REGULATION.code, "seeds": [config["seed"]],
        "output_dir": str(out), "invocation": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
        "recipe_path": str(args.config.resolve()), "recipe_sha256": file_hash(args.config),
        "source_input_hashes": audit["inputs"], "corpus_hashes": corpus_files, "seal_registry":registry_binding,
        "engine_manifest": engine, "original_receipts_sha256": file_hash(out / "original-receipts.json"),
        "baseline_schedule_path": str(args.baseline_schedule.resolve()), "baseline_schedule_file_sha256": file_hash(args.baseline_schedule),
        "contracts": {"feature": "pending_P2", "action": "pending_P2", "reward": "pending_P5_terminal_only",
                      "corpus": {"version": 1, "manifests": corpus_files}, "splits": {"version": 1, "summary_sha256": digest(splits)}},
        "optimizer": {"status": "not_applicable_no_training", "settings": None}})
    artifacts = {p.name: {"path": str(p), "sha256": file_hash(p)} for p in out.iterdir() if p.is_file()}
    hardware_path = args.engine_manifest.parent / "hardware.json"
    manifest = run_manifest(config=config, code=git_inventory(ROOT), engine=engine,
                            machine={"p0_machine_manifest": str(hardware_path.resolve()), "sha256": file_hash(hardware_path)},
                            baselines=[], schedule=frozen_schedule, artifacts=artifacts)
    write_json(out / "run-manifest.json", manifest)
    print(json.dumps({k: report[k] for k in ("source_candidates", "admitted_candidates", "unique_semantic_teams", "rejected_candidates", "validation_timing")}, indent=2))
    print(json.dumps({"corpora": corpus_files, "manifest_sha256": manifest["manifest_sha256"]}, indent=2))
    if (any(not corpus_files[s]["teams"] for s in SPLITS)
            or any(r["failures"] or r["errors"] for r in test_evidence)
            or not validation["baseline_results"] or any(not r["passed"] for r in validation["baseline_results"])):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
