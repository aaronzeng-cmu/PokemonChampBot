"""Bounded P2 contracts, full-game throughput and exact deterministic replay.

Use --out with a fresh workspace tmp directory, or --replay with a completed
P2 run. Everything is local and training-only; no server or checkpoint imports.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.regulation import REGULATION
from src.doubles.selfplay.contracts import ActorView
from src.doubles.selfplay.corpus import load_corpus_manifest
from src.doubles.selfplay.provenance import digest, file_hash, git_inventory, hardware_report, run_manifest, write_json
from src.doubles.selfplay.reference_env import ReferencePool
from src.doubles.selfplay.sampling import sample_training_batch


def state_digest(state):
    # Only engine timestamps are normalized; seeds/choices/knowledge are bound.
    state = json.loads(re.sub(r"\|t:\|\d+", "|t:|TIME", json.dumps(state)))
    return digest(state)


def bindings(config):
    limits = config["limits"]
    if (not 1 <= limits["game_decision_cap"] <= 1000 or not 1 <= limits["batch_width"] <= 64
            or limits["expanded_teams"] not in range(2, 33, 2) or not 1 <= limits["microbenchmark_samples"] <= 32
            or not config["seeds"] or limits["training_steps"] != 0 or limits["paid_compute_budget"] is not None
            or not config["information_modes"] or any(m not in ("cts", "ots") for m in config["information_modes"])):
        raise ValueError("Invalid bounded offline diagnostic recipe")
    if config.get("format_id", REGULATION.doubles_format) != REGULATION.doubles_format:
        raise ValueError("Run format differs from current single regulation switch")
    if file_hash(ROOT / config["engine_manifest"]) != config["engine_manifest_sha256"]:
        raise ValueError("Engine manifest bytes changed")
    corpora = {}
    for c in config["corpora"]:
        corpora[c["split"]] = load_corpus_manifest(ROOT / c["path"], expected_sha256=c["sha256"],
            engine_tree_sha256=config["engine_tree_sha256"], required_split=c["split"])
    return corpora


def prepare(config, corpora):
    smoke = corpora["smoke"]["teams"]
    smoke_ids = {t["semantic_team_id"] for t in smoke}
    expanded = sample_training_batch([t for t in corpora["train"]["teams"] if t["semantic_team_id"] not in smoke_ids],
        size=config["limits"]["expanded_teams"], seed=config["sampling_seed"], max_event_fraction=config["limits"]["max_event_fraction"])
    games = []
    for cohort, teams in (("smoke", smoke), ("expanded_train", expanded)):
        for i in range(0, len(teams), 2):
            for orientation in (0, 1):
                pair = teams[i:i + 2][::1 if orientation == 0 else -1]
                n = len(games)
                games.append({"id": f"game-{n:02d}", "cohort": cohort, "block": i // 2, "orientation": orientation,
                    "information_mode": config["information_modes"][(i // 2) % len(config["information_modes"])],
                    "seed": [config["seeds"][(n // 2) % len(config["seeds"])], 2, 3, 4],
                    "actor_seed": config["actor_seed"] + n,
                    "team_ids": [t["semantic_team_id"] for t in pair], "family_ids": [t["family_id"] for t in pair],
                    "teams": [t["sets"] for t in pair]})
    pivot = next(t for t in corpora["train"]["teams"] if any("uturn" in s["moves"] for s in t["sets"]))
    index = next(i for i, s in enumerate(pivot["sets"]) if "uturn" in s["moves"])
    pivot_sets = [pivot["sets"][index], *pivot["sets"][:index], *pivot["sets"][index + 1:]]
    fixture = {"format_id": REGULATION.doubles_format, "teams": [t["sets"] for t in smoke[:2]], "seed": [1, 2, 3, 4],
               "pivot_teams": [pivot_sets, smoke[1]["sets"]], "pivot_team_id": pivot["semantic_team_id"], "pivot_input_permutation": [index, *range(index), *range(index + 1, 6)]}
    witnesses = {}
    for name, predicate in (("tailwind", lambda s: "tailwind" in s["moves"]),
                            ("baton_pass", lambda s: {"batonpass", "curse"} <= set(s["moves"])),
                            ("illusion", lambda s: s["ability"] == "illusion")):
        team = next(t for t in corpora["train"]["teams"] if any(predicate(s) for s in t["sets"]))
        index = next(i for i, s in enumerate(team["sets"]) if predicate(s))
        order = [index, *range(index), *range(index + 1, 6)]
        witnesses[name] = {"team_id": team["semantic_team_id"], "family_id": team["family_id"],
                           "input_permutation": order, "sets": [team["sets"][i] for i in order]}
    fixture["observation_cases"] = witnesses
    identity = next(t for t in corpora["train"]["teams"] if t["semantic_team_id"] ==
                    "e17d9a54faa72f578916ae6a9d08d10133c06847c7ac4d4b0a15e1706cdf3984")
    fixture["observation_cases"]["illusion_identity"] = {
        "team_id": identity["semantic_team_id"], "family_id": identity["family_id"], "sets": identity["sets"]}
    fixture["training_move_inventory"] = sorted({m for t in corpora["train"]["teams"] for s in t["sets"] for m in s["moves"]})
    return games, fixture


def percentile(values, q):
    return sorted(values)[min(len(values) - 1, max(0, int(len(values) * q) - 1))]


def run(config, out):
    corpora = bindings(config)
    games, fixture = prepare(config, corpora)
    write_json(out / "fixture-input.json", fixture)
    write_json(out / "schedule.json", {"purpose": "training-only correctness/throughput diagnostics", "games": games})
    fixture_run = subprocess.run(["node", str(ROOT / "scripts/selfplay_reference_checks.js"), str(ROOT / config["engine_root"]),
                                 str(out / "fixture-input.json"), str(out / "fixtures.json")], capture_output=True, text=True,
                                 timeout=config["limits"]["subprocess_timeout_seconds"])
    write_json(out / "fixture-command.json", {"args": fixture_run.args, "exit_code": fixture_run.returncode,
        "stdout": fixture_run.stdout, "stderr": fixture_run.stderr})
    if fixture_run.returncode:
        raise RuntimeError("P2 fixture gate failed; see fixture-command.json")
    started = time.perf_counter()
    with ReferencePool(ROOT / config["engine_root"], ROOT / config["engine_manifest"], timeout=config["limits"]["subprocess_timeout_seconds"]) as pool:
        startup_s = time.perf_counter() - started
        if pool.engine["tree_sha256"] != config["engine_tree_sha256"]:
            raise ValueError("Wrong reference tree")
        engine = pool.engine
        views, rngs, attempts, phases, results = {}, {}, Counter(), {}, {}
        reset_started = time.perf_counter()
        width = config["limits"]["batch_width"]
        for i in range(0, len(games), width):
            chunk = games[i:i + width]
            resets = pool.batch([pool.reset_operation(g["id"], g["teams"], g["seed"], information_mode=g["information_mode"]) for g in chunk])
            for g, r in zip(chunk, resets):
                if not r["ok"]:
                    raise RuntimeError(r["error"])
                views[g["id"]] = r["result"]["views"]
                rngs[g["id"]] = random.Random(g["actor_seed"])
                phases[g["id"]] = Counter()
        reset_s = time.perf_counter() - reset_started
        game_start = time.perf_counter()
        latencies, trace_path = [], out / "transitions.jsonl"
        with trace_path.open("w", encoding="utf-8") as trace:
            active = [g["id"] for g in games]
            while active:
                for i in range(0, len(active), width):
                    ids = active[i:i + width]
                    ops, rows = [], []
                    for env_id in ids:
                        vs = views[env_id]
                        choices = [ActorView.from_json(v).request.choose(rngs[env_id]) for v in vs]
                        ops.append({"op": "step", "id": env_id, "choices": choices})
                        rows.append({"id": env_id, "index": attempts[env_id], "actor_view_sha256": [digest(v) for v in vs], "choices": choices})
                        phases[env_id].update(v["request"]["phase"] for v in vs)
                    before = time.perf_counter(); responses = pool.batch(ops); latencies.append((time.perf_counter() - before) * 1000)
                    for env_id, row, response in zip(ids, rows, responses):
                        if not response["ok"]:
                            write_json(out / "failure.json", {"operation": ops[ids.index(env_id)], "response": response})
                            raise RuntimeError("P2 full-game contract/reference disagreement")
                        r = response["result"]; views[env_id] = r["views"]; attempts[env_id] += 1
                        row.update({"accepted": r["accepted"], "rewards": r["rewards"], "completed_turns": r["completed_turns"],
                                    "events": r.get("events"), "rejection": r.get("rejection"), "next_view_sha256": [digest(v) for v in r["views"]]})
                        trace.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
                active = [env_id for env_id in active if views[env_id][0]["request"]["phase"] != "terminal" and attempts[env_id] < config["limits"]["game_decision_cap"]]
        game_s = time.perf_counter() - game_start
        memory = pool.call({"op": "metrics_trusted", "id": games[0]["id"]})
        for g in games:
            snap = pool.snapshot_trusted(g["id"])
            write_json(out / "final-states" / (g["id"] + ".json"), snap)
            results[g["id"]] = {k: g[k] for k in ("id", "cohort", "orientation", "information_mode", "seed", "actor_seed", "team_ids", "family_ids")}
            results[g["id"]].update({"counts": snap["counts"], "attempts": attempts[g["id"]], "phases": dict(phases[g["id"]]),
                "terminal": snap["battle"]["ended"], "truncated": not snap["battle"]["ended"], "winner": snap["battle"]["winner"] or None,
                "final_state_sha256": state_digest(snap)})
        transport = {"batch_calls": pool.batch_calls, "bytes_sent": pool.bytes_sent, "bytes_received": pool.bytes_received,
                     "note": "Includes reset and final-state transfer; game wall time excludes them."}
        # Snapshot/restore microbenchmarks include Python/JSON transport and
        # actor projection on restore. They are not native engine timings.
        micro = {"snapshot_transport_ms": [], "restore_and_projection_transport_ms": []}
        env_id = games[0]["id"]
        original = pool.snapshot_trusted(env_id)
        for _ in range(config["limits"]["microbenchmark_samples"]):
            t = time.perf_counter(); snap = pool.snapshot_trusted(env_id)
            micro["snapshot_transport_ms"].append((time.perf_counter() - t) * 1000)
            t = time.perf_counter(); pool.restore_trusted(env_id, snap)
            micro["restore_and_projection_transport_ms"].append((time.perf_counter() - t) * 1000)
            if state_digest(pool.snapshot_trusted(env_id)) != state_digest(original):
                raise ValueError("Final state changed through snapshot microbenchmark")
    complete = sum(r["terminal"] for r in results.values())
    total = {k: sum(r["counts"][k] for r in results.values()) for k in next(iter(results.values()))["counts"]}
    report = {"schema_version": 1, "workload": "single local Node process; Python uniform legal joint actors; full persistent history JSON transport; batches of four",
              "settings_origin": config["settings_origin"], "engine_startup_and_inventory_seconds": startup_s, "reset_validation_seconds": reset_s,
              "game_wall_seconds": game_s, "scheduled_games": len(games), "completed_games": complete, "truncated_games": len(games) - complete,
              "counts": total, "completed_games_per_second": complete / game_s, "actor_decisions_per_second": total["actor_decisions"] / game_s,
              "completed_turns_per_second": total["completed_turns"] / game_s, "batch_latency_ms": {"samples": len(latencies), "p50": percentile(latencies, .5), "p95": percentile(latencies, .95), "raw": latencies},
              "transport": transport, "microbenchmarks": micro, "memory_after_games": memory, "games": list(results.values()), "strength": config["strength"],
              "limits": "Bounded correctness diagnostics, no training/inference GPU work; not a fast-backend or playing-strength result."}
    write_json(out / "report.json", report)
    if complete != len(games):
        raise RuntimeError("P2 bounded complete-game gate failed (truncation is not a draw)")
    return report, engine


def replay(directory):
    manifest = json.loads((directory / "run-manifest.json").read_text(encoding="utf-8"))
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    if digest(payload) != manifest["manifest_sha256"]:
        raise ValueError("Run manifest envelope changed")
    for row in manifest["artifacts"].values():
        if file_hash(Path(row["path"])) != row["sha256"]:
            raise ValueError("P2 artifact changed: " + row["path"])
    config = manifest["resolved_config"]
    runtime = json.loads((directory / "runtime-files.json").read_text(encoding="utf-8"))
    for row in runtime:
        if file_hash(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Runtime source changed: " + row["path"])
    bindings(config)
    games = json.loads((directory / "schedule.json").read_text(encoding="utf-8"))["games"]
    verified = 0
    with ReferencePool(ROOT / config["engine_root"], ROOT / config["engine_manifest"]) as pool:
        for g in games:
            pool.reset(g["id"], g["teams"], g["seed"], information_mode=g["information_mode"])
        with (directory / "transitions.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                before = [pool.view(row["id"], side) for side in (0, 1)]
                if [digest({"observation": v.observation.data, "request": v.request.data}) for v in before] != row["actor_view_sha256"]:
                    raise ValueError(f"Replay actor input mismatch at {row['id']}:{row['index']}")
                r = pool.step(row["id"], row["choices"])
                if ([digest(v) for v in r["views"]] != row["next_view_sha256"] or r["rewards"] != row["rewards"]
                        or r.get("events") != row["events"] or r["accepted"] != row["accepted"]
                        or r["completed_turns"] != row["completed_turns"] or r.get("rejection") != row["rejection"]):
                    raise ValueError(f"Replay transition mismatch at {row['id']}:{row['index']}")
                verified += 1
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        for g in report["games"]:
            if state_digest(pool.snapshot_trusted(g["id"])) != g["final_state_sha256"]:
                raise ValueError("Replay final state mismatch: " + g["id"])
    return {"manifest_sha256": manifest["manifest_sha256"], "verified_transitions": verified, "verified_final_states": len(games)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, default=ROOT / "config/selfplay/p2.json")
    parser.add_argument("--test-report", type=Path, action="append", default=[], help="Freeze passing JUnit evidence from targeted checks")
    destination = parser.add_mutually_exclusive_group(required=True)
    destination.add_argument("--out", type=Path)
    destination.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        print(json.dumps(replay(args.replay.resolve()), indent=2)); return
    out = args.out.resolve()
    if out.exists() or not out.is_relative_to(ROOT / "tmp"):
        parser.error("Use a fresh workspace tmp output directory")
    config = json.loads(args.recipe.read_text(encoding="utf-8"))
    config.update({"format_id": REGULATION.doubles_format, "regulation": REGULATION.code, "output_dir": str(out)})
    out.mkdir(parents=True)
    for evidence in args.test_report:
        suites = ET.parse(evidence).getroot().iter("testsuite")
        totals = Counter()
        for suite in suites:
            totals.update({k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")})
        if not totals["tests"] or any(totals[k] for k in ("failures", "errors", "skipped")):
            raise ValueError("Targeted test evidence must pass without skips")
        target = out / "tests" / evidence.name
        if target.exists():
            raise ValueError("Duplicate test evidence filename")
        target.parent.mkdir(exist_ok=True)
        shutil.copyfile(evidence, target)
    runtime_names = ["scripts/check_selfplay_reference.py", "scripts/selfplay_actions.js", "scripts/selfplay_knowledge.js",
        "scripts/selfplay_reference_env.js", "scripts/selfplay_reference_bridge.js", "scripts/selfplay_reference_checks.js",
        "scripts/selfplay_observation_checks.js",
        "scripts/selfplay_identity_checks.js",
        "src/doubles/selfplay/actions.py", "src/doubles/selfplay/contracts.py", "src/doubles/selfplay/reference_env.py",
        "src/doubles/selfplay/provenance.py", "src/doubles/selfplay/corpus.py", "src/doubles/selfplay/seals.py", "src/doubles/selfplay/sampling.py",
        "config/regulation.py", "config/settings.py", "config/selfplay/p2.json"]
    runtime = []
    for name in runtime_names:
        frozen = out / "source" / name; frozen.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, frozen)
        runtime.append({"path": name, "sha256": file_hash(frozen), "frozen_path": str(frozen)})
    write_json(out / "runtime-files.json", runtime)
    write_json(out / "resolved-config.json", config)
    write_json(out / "invocation.json", {"args": [sys.executable, *sys.argv], "cwd": str(Path.cwd()), "recipe_sha256": file_hash(args.recipe)})
    report, engine = run(config, out)
    artifacts = {p.relative_to(out).as_posix(): {"path": str(p), "sha256": file_hash(p), "bytes": p.stat().st_size}
                 for p in out.rglob("*") if p.is_file()}
    manifest = run_manifest(config=config, code=git_inventory(ROOT), engine=engine, machine=hardware_report(ROOT),
        baselines=[], schedule={"schedule_sha256": file_hash(out / "schedule.json")}, artifacts=artifacts)
    write_json(out / "run-manifest.json", manifest)
    print(json.dumps({"manifest": str(out / "run-manifest.json"), "manifest_sha256": manifest["manifest_sha256"],
        "completed_games": report["completed_games"], "actor_decisions_per_second": report["actor_decisions_per_second"], "strength": report["strength"]}, indent=2))


if __name__ == "__main__":
    main()
