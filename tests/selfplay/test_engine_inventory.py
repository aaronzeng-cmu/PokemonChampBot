import json
import subprocess

import pytest

from config.settings import ROOT_DIR
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import engine_inventory, write_json


@pytest.mark.parametrize("mutation", ["add", "remove", "change", "dependency_add"])
def test_full_inventory_detects_path_and_byte_changes(tmp_path, mutation):
    (tmp_path/"dist").mkdir()
    entry = tmp_path/"dist/index.js"; entry.write_text("old")
    package = tmp_path/"node_modules/pkg"; package.mkdir(parents=True)
    loaded = package/"index.js"; loaded.write_text("module")
    tree = engine_inventory(tmp_path, [str(loaded)])
    manifest = tmp_path/"engine.json"
    write_json(manifest, {"runtime_tree":tree, "loaded_modules":[str(loaded)],
                         "pin_discrepancies":[], "rebuild":{"mismatches":[]}, "actual":{}})
    assert verify_engine_manifest(manifest,tmp_path)["verified_files"] == 2
    if mutation == "add": (tmp_path/"dist/new.js").write_text("new")
    if mutation == "remove": entry.unlink()
    if mutation == "change": entry.write_text("new")
    if mutation == "dependency_add": (package/"optional.js").write_text("new")
    with pytest.raises(ValueError, match="inventory changed|content changed"):
        verify_engine_manifest(manifest,tmp_path)


def test_symmetric_rebuild_rejects_orphan_executables(tmp_path):
    rebuilt=tmp_path/"rebuilt"; actual=tmp_path/"dist"; source=tmp_path/"source"
    for p in (rebuilt,actual,source): (p/"sim").mkdir(parents=True)
    for p in (rebuilt,actual): (p/"sim/index.js").write_text("same")
    (actual/"sim/orphan.js").write_text("stale")
    script = 'const c=require(process.argv[1]);const rows=c.compareBuild(process.argv[2],process.argv[3],process.argv[4],["sim","data","lib","config"]);process.stdout.write(JSON.stringify(rows));'
    run=subprocess.run(["node","-e",script,str(ROOT_DIR/"scripts/selfplay_build_inventory.js"),str(rebuilt),str(actual),str(source)],capture_output=True,text=True,timeout=20)
    assert run.returncode == 0, run.stderr
    rows=json.loads(run.stdout)
    assert [r["path"] for r in rows if not r["equal"]] == ["sim/orphan.js"]
