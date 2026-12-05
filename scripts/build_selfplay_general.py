"""Build/freeze P3b exact roster initialization and an unapproved capability gate.

This is work package 1 infrastructure; it emits zero battle/training admissions.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.regulation import REGULATION
from src.doubles.selfplay.admission import STATS, TrainingCorpus, requirements
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest, file_hash, write_json


def build(out: Path, recipe_path: Path):
    out = out.resolve()
    if out.exists() or not out.is_relative_to(ROOT / "tmp"):
        raise ValueError("Use a fresh workspace tmp build directory")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if recipe["training_steps"] != 0 or recipe["paid_compute_budget"] is not None:
        raise ValueError("Recipe exceeds authorized offline scope")
    engine = verify_engine_manifest(ROOT / recipe["engine_manifest"], ROOT / recipe["engine_root"])
    corpus = TrainingCorpus(ROOT / recipe["corpus"], recipe["corpus_sha256"], engine["tree_sha256"])
    reference_path = ROOT / recipe["reference_release"]
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if digest({k: v for k, v in reference.items() if k != "manifest_sha256"}) != reference["manifest_sha256"]:
        raise ValueError("Reference release envelope changed")
    for row in reference["artifacts"].values():
        if file_hash(Path(row["path"])) != row["sha256"]:
            raise ValueError("Reference release artifact changed")
    reference_runtime = json.loads((reference_path.parent / "runtime-files.json").read_text(encoding="utf-8"))
    for row in reference_runtime:
        if file_hash(ROOT / row["path"]) != row["sha256"]:
            raise ValueError("Current oracle differs from the frozen reference release")
    out.mkdir(parents=True)
    # Freeze selection before calling the reference. Selection uses review
    # engineering requirements, never reference outcomes or holdout results.
    selected = {"schema": "implementation-cohort-v1", "format_id": REGULATION.doubles_format,
        "corpus_sha256": corpus.sha256, "settings_origin": recipe["settings_origin"],
        "teams": [{**corpus.binding(t), "runtime": corpus.runtime_team(t)} for t in recipe["candidate_team_ids"]]}
    write_json(out / "cohort.json", selected)
    args = ["node", str(ROOT / "scripts/selfplay_general_dex.js"), str(ROOT / recipe["engine_root"]),
        str(out / "cohort.json"), str(out / "dex.json")]
    run = subprocess.run(args, capture_output=True, text=True, timeout=60)
    write_json(out / "dex-command.json", {"args": args, "exit_code": run.returncode, "stdout": run.stdout, "stderr": run.stderr})
    if run.returncode:
        raise RuntimeError(run.stderr)
    dex = json.loads((out / "dex.json").read_text(encoding="utf-8"))
    type_ids = {r["id"]: r["numeric_id"] for r in dex["types"]}
    base = [[0] * 6] + [[r["base_stats"][k] for k in STATS] for r in dex["species"]]
    types = [[0, 0]] + [[type_ids[t.lower() if t != "???" else "typeless"] for t in r["types"]] + [0] * (2 - len(r["types"])) for r in dex["species"]]
    natures = [[-1, -1]] + [[STATS.index(r[k]) if r[k] else -1 for k in ("plus", "minus")] for r in dex["natures"]]
    pp = [0] + [int(r["max_pp"]) for r in dex["moves"]]
    header = f"pub const BASE:[[u32;6];{len(base)}]={base};\n"
    header += f"pub const TYPES:[[u32;2];{len(types)}]={types};\n"
    header += f"pub const NATURES:[[i32;2];{len(natures)}]={natures};\n"
    header += f"pub const PP:[u32;{len(pp)}]={pp};\n"
    header += f"pub const ITEM_COUNT:usize={len(dex['items']) + 1};\n"
    header += f"pub const ABILITY_COUNT:usize={len(dex['abilities']) + 1};\n"
    (out / "dex.rs").write_text(header, encoding="utf-8")
    shutil.copyfile(ROOT / "tools/selfplay_general/lib.rs", out / "lib.rs")
    tc = ROOT / recipe["toolchain"]
    compiler = tc / "bin/rustc.exe"; linker = tc / "lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe"
    common = [str(compiler), str(out / "lib.rs"), "--edition", "2021", "-C", "opt-level=3", "-C", "linker-flavor=ld.lld",
        "-C", "linker=" + str(linker), "-C", "link-self-contained=yes"]
    commands = [common + ["--crate-type", "cdylib", "-C", "panic=abort", "-C", "link-arg=--entry=DllMainCRTStartup", "-o", str(out / "roster_state.dll")],
        common + ["--test", "-C", "link-arg=--entry=mainCRTStartup", "-o", str(out / "native-tests.exe")], [str(out / "native-tests.exe")]]
    for name, args in zip(("compile", "test-compile", "native-test"), commands):
        run = subprocess.run(args, capture_output=True, text=True, timeout=60)
        write_json(out / (name + "-command.json"), {"args": args, "exit_code": run.returncode, "stdout": run.stdout, "stderr": run.stderr})
        if run.returncode:
            raise RuntimeError(run.stdout + run.stderr)
    source_paths = ("config/selfplay/p3b.json", "config/regulation.py", "scripts/build_selfplay_general.py", "scripts/selfplay_general_dex.js",
        "tools/selfplay_general/lib.rs", "src/doubles/selfplay/admission.py", "src/doubles/selfplay/general_state.py",
        "src/doubles/selfplay/general_observation.py", "scripts/selfplay_general_observation.js")
    for source in source_paths:
        target = out / "source" / source; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / source, target)
    payload = {"schema": "general-roster-build-v1", "format_id": REGULATION.doubles_format,
        "transition_backend": "roster-initialization-only", "corpus_sha256": corpus.sha256,
        "reference_release": {"path": str(reference_path), "sha256": file_hash(reference_path),
                              "runtime": reference_runtime},
        "engine": engine, "compiler_sha256": file_hash(compiler), "linker_sha256": file_hash(linker),
        "artifacts": {p.relative_to(out).as_posix(): {"path": str(p), "sha256": file_hash(p)} for p in out.rglob("*") if p.is_file()},
        "limits": "No native battle step, actor projection or training admission. Original sets preserved; P3a remains separate."}
    write_json(out / "build-manifest.json", {**payload, "manifest_sha256": digest(payload)})
    inventory_path = ROOT / recipe["mechanics_inventory"]
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    rows = {t: {"binding": corpus.binding(t), "requirements": requirements(corpus.team(t), dex, inventory)} for t in corpus.team_ids}
    cap = {"schema": "native-training-capability-v1", "format_id": REGULATION.doubles_format,
        "corpus_sha256": corpus.sha256, "build_sha256": file_hash(out / "build-manifest.json"), "teams": rows,
        "implemented_requirements": [], "approved_opponent_pools": {},
        "evidence": [{"path": str(inventory_path), "sha256": file_hash(inventory_path)}],
        "limitations": "Inventory is a conservative worklist, not semantic closure. Data tables/stat initialization do not implement battle mechanics."}
    write_json(out / "capability-manifest.json", {**cap, "manifest_sha256": digest(cap)})
    print(json.dumps({"build": str(out / "build-manifest.json"), "capability": str(out / "capability-manifest.json"),
        "candidate_teams": len(selected["teams"]), "native_training_teams_admitted": 0}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__); p.add_argument("--out", type=Path, required=True)
    p.add_argument("--recipe", type=Path, default=ROOT / "config/selfplay/p3b.json")
    a = p.parse_args(); build(a.out, a.recipe)
