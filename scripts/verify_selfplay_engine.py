"""Derive a clean isolated reference image without changing the adjacent checkout."""
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from config.settings import SHOWDOWN_DIR, TEAM_PATH
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import command,digest,engine_inventory,file_hash,git_inventory,write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-engine",type=Path,default=ROOT/"tmp/selfplay-p0-audit-04/engine.json")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args(); out=args.out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/"tmp"): parser.error("Use a fresh workspace tmp directory")
    origin=verify_engine_manifest(args.prior_engine,SHOWDOWN_DIR)
    prior=json.loads(args.prior_engine.read_text(encoding="utf-8")); out.mkdir(parents=True)
    input_path=out/"probe-input.json"
    write_json(input_path,{"format_id":REGULATION.doubles_format,"seeds":[1701],"limits":{"game_decision_cap":300,"microbenchmark_samples":3},
        "teams":[{"id":f"diagnostic-{i}","paste":TEAM_PATH.read_text(encoding="utf-8")} for i in range(2)],
        "diagnostic_schedule":[{"seed":1701,"block_id":0,"orientation":0,"team_indices":[0,0]}]})
    def probe(root,destination):
        destination.mkdir()
        r=command(["node",str(ROOT/"scripts/selfplay_reference_probe.js"),str(root),str(input_path),str(destination)],timeout=120)
        if r["exit_code"]!=0: write_json(destination/"failure.json",r); raise RuntimeError("Engine probe failed")
        data=json.loads(r["stdout"]); write_json(destination/"probe.json",data); return data
    original=probe(SHOWDOWN_DIR,out/"original-probe")
    if any(r["rebuilt_sha256"] is not None for r in original["rebuild"]["mismatches"]):
        raise ValueError("Changed/missing compiled source output requires investigation")
    clean=out/"engine"; clean.mkdir()
    for row in prior["runtime_tree"]["files"]:
        if row["path"].startswith("dist/"): continue
        src=SHOWDOWN_DIR/row["path"]; dest=clean/row["path"]; dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
    shutil.copytree(out/"original-probe/rebuilt-dist",clean/"dist")
    for src in (SHOWDOWN_DIR/"data").rglob("*.json"):
        dest=clean/"dist"/src.relative_to(SHOWDOWN_DIR); dest.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(src,dest)
    shutil.copyfile(clean/"config/config-example.js",clean/"dist/config/config-example.js")
    verified=probe(clean,out/"clean-probe")
    if verified["rebuild"]["mismatches"]: raise ValueError("Isolated clean engine has rebuild mismatches")
    if file_hash(clean/"dist/sim/index.js") != prior["actual"]["dist_sha256"]: raise ValueError("Entry pin changed")
    engine={**prior,"schema_version":2,"origin":origin,
        "origin_note":"Exact frozen source/dependency copy; clean rebuild removes orphan artifacts in this isolated image only. Git metadata describes source origin, not a checkout at the runtime path.",
        "original_rebuild":original["rebuild"],"loaded_modules":verified["loaded_modules"],
        "runtime_tree":engine_inventory(clean,verified["loaded_modules"]),"rebuild":verified["rebuild"],
        "source_code":git_inventory(ROOT),"invocation":[sys.executable,*sys.argv]}
    write_json(out/"engine.json",engine)
    check=verify_engine_manifest(out/"engine.json",clean)
    write_json(out/"verification.json",{**check,"origin":origin,"original_orphan_files":original["rebuild"]["mismatches"],
        "clean_rebuild_comparisons":len(verified["rebuild"]["comparisons"]),"strength":"not_measured"})
    print(json.dumps({"engine":str(out/"engine.json"),"tree_sha256":check["tree_sha256"],"files":check["verified_files"],
        "original_orphans":len(original["rebuild"]["mismatches"]),"clean_mismatches":len(verified["rebuild"]["mismatches"])},indent=2))


if __name__=="__main__": main()
