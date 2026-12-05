"""Measure exact native roster initialization and reference-only cohort diagnostics.

No battle stepping is implemented in the roster kernel. Reference games, actor
adapter checks, and roster checks cannot satisfy expanded native admission gates.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.doubles.selfplay.admission import STATS, CapabilityGate, TrainingCorpus
from src.doubles.selfplay.contracts import ActorView
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.general_state import GeneralRosterPool
from src.doubles.selfplay.provenance import canonical_bytes, digest, file_hash, write_json
from src.doubles.selfplay.reference_env import ReferencePool


def check(build: Path, out: Path):
    if out.exists() or not out.resolve().is_relative_to(ROOT / "tmp"):
        raise ValueError("Fresh workspace tmp output required")
    recipe = json.loads((ROOT / "config/selfplay/p3b.json").read_text(encoding="utf-8"))
    build_data = json.loads(build.read_text(encoding="utf-8"))
    corpus = TrainingCorpus(ROOT / recipe["corpus"], recipe["corpus_sha256"], build_data["engine"]["tree_sha256"])
    gate = CapabilityGate(build.parent / "capability-manifest.json", build, corpus)
    out.mkdir(parents=True)
    ids = recipe["candidate_team_ids"]
    admission = gate.inspect_pool(ids); write_json(out / "candidate-admission.json", admission)
    hashes = hashlib.sha256(); checked = 0
    with GeneralRosterPool(build, width=1) as pool:
        start = time.perf_counter()
        for team_id in corpus.team_ids:
            state = pool.initialize_diagnostic(0, corpus, [team_id, team_id])
            source = corpus.team(team_id)
            for side in (0, 1):
                for slot, s in enumerate(source["sets"]):
                    m = state["mons"][side * 6 + slot]
                    assert m["stats"] == [s["stats"][k] for k in STATS], (team_id, slot, m["stats"], s["stats"])
                    assert m["moves"] == [pool.ids["moves"][v] for v in s["move_order"]] + [0] * (4 - len(s["move_order"])), (team_id, slot)
                    assert m["points"] == [s["points"][k] for k in STATS]
                    assert m["ivs"] == [s["ivs"][k] for k in STATS]
            hashes.update(canonical_bytes(state)); checked += 6
        data_seconds = time.perf_counter() - start
        dex = pool.dex
    data_report = {"unique_source_teams_checked": len(corpus.team_ids), "unique_source_sets_checked": checked,
        "mirrored_native_initializations": len(corpus.team_ids), "seconds": data_seconds,
        "unique_sets_per_second": checked / data_seconds, "state_sequence_sha256": hashes.hexdigest(),
        "scope": "Rust initialization + Python validation, projection, source comparison and hashing. Not battle throughput.",
        "fresh_pinned_reference_sets": 12, "other_stat_expectations": "Sealed P1b reference/independent stat records; not 7,500 new reference validations"}
    write_json(out / "roster-report.json", data_report)
    # Freeze the bounded schedule before running any outcomes. Mirrors/crosses,
    # both orientations, both sheet modes and fresh input/bring permutations.
    schedule = []
    for a, b in ((0, 0), (1, 1), (0, 1), (1, 0)):
        for mode in ("cts", "ots"):
            for repeat in (0, 1):
                n = len(schedule); rng = random.Random(411000 + n)
                rosters = []; permutations = []; brings = []
                for team_id in (ids[a], ids[b]):
                    perm = list(range(6)); rng.shuffle(perm); permutations.append(perm)
                    rosters.append([corpus.runtime_team(team_id)[i] for i in perm])
                    brings.append(rng.sample(range(6), 4))
                schedule.append({"id": f"cohort-{n}", "team_ids": [ids[a], ids[b]], "mode": mode,
                    "roster_permutations": permutations, "ordered_bring_four": brings, "teams": rosters,
                    "seed": [411000 + n, 2, 3, 4], "actor_seed": 511000 + n})
    write_json(out / "reference-schedule.json", schedule)
    views_for_js = []; projected_hashes = []; counts = Counter(); observed = Counter()
    start = time.perf_counter()
    with ReferencePool(ROOT / recipe["engine_root"], ROOT / recipe["engine_manifest"]) as reference:
        with (out / "reference-traces.jsonl").open("w", encoding="utf-8") as trace:
            for game in schedule:
                views = reference.reset(game["id"], game["teams"], game["seed"], information_mode=game["mode"])
                rng = random.Random(game["actor_seed"])
                for boundary in range(256):
                    raw = [{"observation": v.observation.data, "request": v.request.data} for v in views]
                    views_for_js.extend(raw)
                    projected_hashes.extend(digest(project_actor(v, dex).as_json()) for v in raw)
                    counts["actor_views"] += 2
                    if views[0].request.data["phase"] == "terminal":
                        counts["terminal_games"] += 1
                        snap = reference.snapshot_trusted(game["id"])
                        for e in snap["knowledge"][0]["events"]:
                            if e["type"] in ("move", "-mega", "-item", "-enditem", "-ability", "-status"):
                                observed[e["type"] + ":" + str(e["fields"][1] if len(e["fields"]) > 1 else "")] += 1
                        write_json(out / "reference-final" / (game["id"] + ".json"), snap)
                        break
                    choices = [{"decision_id": v.request.data["decision_id"], "order": [f"r{i}" for i in game["ordered_bring_four"][side]]}
                        if v.request.data["phase"] == "preview" else v.request.choose(rng) for side, v in enumerate(views)]
                    result = reference.step(game["id"], choices)
                    if not result["accepted"]:
                        raise AssertionError("Unexpected reference correction in implementation cohort")
                    counts["reference_boundaries"] += 1
                    counts["completed_turns"] += result["completed_turns"]
                    trace.write(json.dumps({"id": game["id"], "boundary": boundary, "choices": choices,
                        "before_actor_sha256": [digest(v) for v in raw], "projected_sha256": projected_hashes[-2:],
                        "result_sha256": digest(result)}, ensure_ascii=False) + "\n")
                    views = [ActorView.from_json(v) for v in result["views"]]
                else:
                    raise AssertionError("Reference diagnostic cap; not a draw or native domain exit")
    reference_seconds = time.perf_counter() - start
    write_json(out / "actor-inputs.json", views_for_js)
    command = ["node", str(ROOT / "scripts/selfplay_general_observation.js"), str(build.parent / "dex.json"),
        str(out / "actor-inputs.json"), str(out / "actor-projections.json")]
    run = subprocess.run(command, capture_output=True, text=True, timeout=60)
    write_json(out / "actor-adapter-command.json", {"args": command, "exit_code": run.returncode, "stdout": run.stdout, "stderr": run.stderr})
    if run.returncode:
        raise RuntimeError(run.stderr)
    independent = json.loads((out / "actor-projections.json").read_text(encoding="utf-8"))
    if [digest(v) for v in independent] != projected_hashes:
        raise AssertionError("Independent generalized actor adapters disagree")
    report = {"schema": "training-admission-development-v1", "roster": data_report,
        "reference_only": {**counts, "wall_seconds": reference_seconds, "observed_protocol_effects": dict(observed),
            "scope": "Reference games with encoding, snapshots, reset, disk traces and inventory startup. No native battle comparisons or strength evaluation."},
        "general_actor_views_independently_checked": len(independent), "candidate_admission": admission,
        "native_training_teams_admitted": 0, "native_checked_boundaries": 0, "native_full_games": 0,
        "native_complete_game_throughput": "unavailable: transition engine unimplemented", "strength": "not_measured",
        "next_gate": "Priority/targeting/spread/redirection and general damage; then lifecycle/items/abilities, Mega/pivots/Struggle, expanded native evidence."}
    write_json(out / "report.json", report)
    all_teams = [corpus.team(t) for t in corpus.team_ids]
    coverage = {"schema": "native-admission-coverage-delta-v1", "corpus_sha256": corpus.sha256,
        "total": {"teams": len(all_teams), "bases": len({t["base_team_id"] for t in all_teams}), "families": len({t["family_id"] for t in all_teams})},
        "native_battle_before": {"teams": 0, "bases": 0, "families": 0}, "native_battle_after": {"teams": 0, "bases": 0, "families": 0},
        "roster_data_checked": {"teams": 1250, "sets": checked}, "implementation_cohort": [corpus.binding(i) for i in ids],
        "remaining_requirements": {i: gate.manifest["teams"][i]["requirements"] for i in ids},
        "all_team_requirements": {"path": str(build.parent / "capability-manifest.json"), "sha256": file_hash(build.parent / "capability-manifest.json")},
        "reason": "Initialization, reference outcomes and adapter agreement cannot certify an unimplemented native transition engine."}
    write_json(out / "coverage-delta.json", coverage)
    payload = {"schema": "training-admission-development-run-v1", "argv": sys.argv,
        "build": {"path": str(build), "sha256": file_hash(build)}, "reference_release": build_data["reference_release"],
        "corpus_sha256": corpus.sha256, "capability_sha256": file_hash(build.parent / "capability-manifest.json"),
        "source": {p: file_hash(ROOT / p) for p in ("scripts/check_selfplay_admission.py", "src/doubles/selfplay/admission.py",
            "src/doubles/selfplay/general_state.py", "src/doubles/selfplay/general_observation.py", "scripts/selfplay_general_observation.js")},
        "artifacts": {p.relative_to(out).as_posix(): {"path": str(p), "sha256": file_hash(p)} for p in out.rglob("*") if p.is_file()},
        "admission_status": "none; data and reference diagnostics only"}
    write_json(out / "run-manifest.json", {**payload, "manifest_sha256": digest(payload)})
    print(json.dumps({"manifest": str(out / "run-manifest.json"), "roster": data_report, "reference_counts": dict(counts),
        "actor_adapters_checked": len(independent), "native_training_teams_admitted": 0}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--build", type=Path, required=True); p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(); check(a.build.resolve(), a.out.resolve())
