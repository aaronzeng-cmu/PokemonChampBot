#!/usr/bin/env python
"""Freeze local P0 provenance, baselines, schedule and bounded engine timings."""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION
from config.settings import SHOWDOWN_DIR
from src.doubles.selfplay.provenance import (
    command, digest, file_hash, freeze_baselines, git_inventory, hardware_report,
    paired_schedule, run_manifest, simulator_manifest, write_json,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/selfplay/p0.json")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-report", action="append", type=Path, default=[])
    args = parser.parse_args()
    out = args.out.resolve()
    # Never overwrite prior evidence or accidentally write into the simulator.
    if out.exists():
        parser.error("--out must be a new directory; prior run evidence is immutable")
    if not out.is_relative_to(ROOT / "tmp"):
        parser.error("P0 local artifacts must stay under this workspace's ignored tmp directory")
    out.mkdir(parents=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    config.update({"format_id": REGULATION.doubles_format, "regulation": REGULATION.code,
                   "simulator_root": str(SHOWDOWN_DIR.resolve()), "output_dir": str(out),
                   "recipe_path": str(args.config.resolve()), "recipe_sha256": file_hash(args.config),
                   "invocation": [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]],
                   "information_mode": "simulator_truth_for_diagnostic_only_no_actor",
                   "diagnostic_policy": "showdown_autoChoose_no_inference",
                   "diagnostic_team_paths": [str(ROOT / "teams" / REGULATION.team_filename),
                                             str(ROOT / "teams/champions_live_team.txt")]})
    teams = [{"id": f"diagnostic-{i}", "source_path": p, "source_sha256": file_hash(Path(p)),
              "paste": Path(p).read_text(encoding="utf-8")} for i, p in enumerate(config["diagnostic_team_paths"])]
    config["diagnostic_team_hashes"] = [t["source_sha256"] for t in teams]
    diagnostic = [{"block_id": i, "seed": seed, "orientation": orientation, "repetition": repetition,
                   "team_indices": [0, 1] if orientation == 0 else [1, 0]}
                  for repetition in range(config["limits"]["throughput_repetitions"])
                  for i, seed in enumerate(config["seeds"]) for orientation in (0, 1)]
    input_path = out / "probe-input.json"
    write_json(input_path, {**config, "teams": teams, "diagnostic_schedule": diagnostic})
    print("Running bounded offline engine probe and isolated rebuild...", flush=True)
    result = command(["node", str(ROOT / "scripts/selfplay_reference_probe.js"), str(SHOWDOWN_DIR),
                      str(input_path), str(out)], timeout=config["limits"]["probe_timeout_seconds"])
    if result["exit_code"] != 0:
        write_json(out / "probe-failure.json", result)
        raise RuntimeError(f"Reference diagnostic failed; inspect {out / 'probe-failure.json'}")
    probe = json.loads(result["stdout"])
    write_json(out / "reference-probe.json", probe)
    print("Hashing simulator, checkpoint objects and machine evidence...", flush=True)
    engine = simulator_manifest(SHOWDOWN_DIR.resolve(), probe, ROOT / "config/simulator/pokemon_showdown.json", REGULATION.doubles_format)
    baselines = freeze_baselines(ROOT, config, out / "objects")
    schedule = paired_schedule(baselines, config["seeds"])
    machine = hardware_report(ROOT)
    write_json(out / "engine.json", engine)
    write_json(out / "hardware.json", machine)
    write_json(out / "baselines.json", baselines)
    write_json(out / "baseline-schedule.json", schedule)
    test_evidence = []
    for path in args.test_report:
        suites = ET.parse(path).getroot()
        cases = list(suites.iter("testcase"))
        destination = out / f"tests-{len(test_evidence)}.xml"
        destination.write_bytes(path.read_bytes())
        test_evidence.append({"path": str(destination), "source": str(path.resolve()),
            "sha256": file_hash(destination), "tests": len(cases),
            "failures": len(list(suites.iter("failure"))), "errors": len(list(suites.iter("error"))),
            "skips": len(list(suites.iter("skipped")))})
    write_json(out / "tests.json", test_evidence)
    config["test_evidence"] = test_evidence
    a = probe["aggregate"]
    seconds = a["elapsed_ms"] / 1000
    metrics = {**a, "completed_games_per_second": a["completed_games"] / seconds,
               "decision_boundaries_per_second": a["boundaries"] / seconds,
               "actor_decisions_per_second": a["actor_decisions"] / seconds,
               "completed_turns_per_second": a["completed_turns"] / seconds,
               "workload": probe["workload"], "microbenchmarks": probe["microbenchmarks"],
               "sampling_note": "Repeated fixed seed/team blocks measure warm diagnostic throughput; repetitions are not independent strength samples.",
               "strength": probe["strength"],
               "unmeasured": ["Python IPC", "own-perspective encoding", "policy inference", "collection", "PPO learning"]}
    write_json(out / "metrics.json", metrics)
    code = git_inventory(ROOT)
    artifacts = {name: {"path": str((out / name).resolve()), "sha256": file_hash(out / name)}
                 for name in ("engine.json", "hardware.json", "baselines.json", "baseline-schedule.json", "metrics.json", "reference-probe.json", "probe-input.json", "tests.json")}
    manifest = run_manifest(config=config, code=code, engine={
        "tree_sha256": engine["runtime_tree"]["tree_sha256"], "pin_sha256": engine["pin_sha256"],
        "rules_sha256": probe["format"]["rule_table_sha256"], "format": probe["format"],
        "pin_discrepancies": engine["pin_discrepancies"],
        "rebuild_mismatch_count": len(engine["rebuild"]["mismatches"])},
        machine=machine, baselines=baselines, schedule=schedule, artifacts=artifacts)
    write_json(out / "run-manifest.json", manifest)
    print(json.dumps({"manifest": str(out / "run-manifest.json"), "config_sha256": digest(config),
                      "pin_discrepancies": engine["pin_discrepancies"],
                      "build_mismatches": len(engine["rebuild"]["mismatches"]),
                      "games": a["completed_games"], "censored": a["censored_games"],
                      "games_per_second": metrics["completed_games_per_second"]}, indent=2))
    bad_tests = any(t["failures"] or t["errors"] for t in test_evidence)
    return 1 if engine["pin_discrepancies"] or engine["rebuild"]["mismatches"] or bad_tests else 0


if __name__ == "__main__":
    raise SystemExit(main())
