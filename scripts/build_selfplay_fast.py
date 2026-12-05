"""Build the dependency-free restricted Rust engine and freeze its dex/ABI."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.regulation import REGULATION
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import file_hash, write_json, digest


def build(out):
    if out.exists() or not out.resolve().is_relative_to(ROOT / "tmp"):
        raise ValueError("Use a fresh workspace tmp build directory")
    recipe = json.loads((ROOT / "config/selfplay/p3.json").read_text())
    engine = verify_engine_manifest(ROOT / recipe["engine_manifest"], ROOT / recipe["engine_root"])
    recipe["format_id"] = REGULATION.doubles_format
    out.mkdir(parents=True)
    write_json(out / "resolved-config.json", recipe)
    run = subprocess.run(["node", str(ROOT / "scripts/selfplay_fast_dex.js"), str(ROOT / recipe["engine_root"]),
                          str(out / "resolved-config.json"), str(out / "dex.json")], capture_output=True, text=True, timeout=60)
    write_json(out / "dex-command.json", {"args": run.args, "exit_code": run.returncode, "stdout": run.stdout, "stderr": run.stderr})
    if run.returncode:
        raise RuntimeError(run.stderr)
    dex = json.loads((out / "dex.json").read_text())
    header = "pub const BASE: [[u32;6];6] = " + str([[p["base_stats"][s] for s in ("hp","atk","def","spa","spd","spe")] for p in dex["species"]]) + ";\n"
    header += "pub const PP: [u32;2] = " + str([m["reference_pp"] for m in dex["moves"]]) + ";\n"
    (out / "dex.rs").write_text(header)
    shutil.copyfile(ROOT / "tools/selfplay_fast/lib.rs", out / "lib.rs")
    toolchain = ROOT / recipe["toolchain"]
    compiler = toolchain / "bin/rustc.exe"
    linker = toolchain / "lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe"
    args = [str(compiler), str(out / "lib.rs"), "--edition", "2021", "--crate-type", "cdylib", "-C", "opt-level=3",
            "-C", "panic=abort", "-C", "linker-flavor=ld.lld", "-C", "linker=" + str(linker),
            "-C", "link-self-contained=yes", "-C", "link-arg=--entry=DllMainCRTStartup", "-o", str(out / "selfplay_fast.dll")]
    run = subprocess.run(args, capture_output=True, text=True, timeout=60)
    write_json(out / "compile-command.json", {"args": args, "exit_code": run.returncode, "stdout": run.stdout, "stderr": run.stderr})
    if run.returncode:
        raise RuntimeError(run.stderr)
    test_args=[str(compiler),str(out/"lib.rs"),"--edition","2021","--test","-C","opt-level=3",
        "-C","linker-flavor=ld.lld","-C","linker="+str(linker),"-C","link-self-contained=yes",
        "-C","link-arg=--entry=mainCRTStartup","-o",str(out/"native-tests.exe")]
    test_compile=subprocess.run(test_args,capture_output=True,text=True,timeout=60)
    write_json(out/"test-compile-command.json",{"args":test_args,"exit_code":test_compile.returncode,"stdout":test_compile.stdout,"stderr":test_compile.stderr})
    if test_compile.returncode:raise RuntimeError(test_compile.stderr)
    test_run=subprocess.run([str(out/"native-tests.exe")],capture_output=True,text=True,timeout=60)
    write_json(out/"native-test-command.json",{"args":test_run.args,"exit_code":test_run.returncode,"stdout":test_run.stdout,"stderr":test_run.stderr})
    if test_run.returncode:raise RuntimeError(test_run.stdout+test_run.stderr)
    payload = {"schema": "rust-slice-build-v1", "format_id": REGULATION.doubles_format, "engine": engine,
        "compiler_sha256": file_hash(compiler), "linker_sha256": file_hash(linker),
        "recipe_sha256": file_hash(ROOT / "config/selfplay/p3.json"),
        "artifacts": {p.name: {"path": str(p), "sha256": file_hash(p)} for p in out.iterdir() if p.is_file()},
        "limits": "Restricted prototype, not broad training-corpus coverage or performance replication"}
    write_json(out / "build-manifest.json", {**payload, "manifest_sha256": digest(payload)})
    return out / "build-manifest.json"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(); print(build(args.out.resolve()))
