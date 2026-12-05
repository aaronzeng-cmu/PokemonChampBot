"""Real pinned-engine checks, separate from provenance-only unit tests."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from config.regulation import REGULATION
from config.settings import ROOT_DIR, SHOWDOWN_DIR, TEAM_PATH


def test_real_reference_probe_completes_and_rebuilds_without_source_mutation(tmp_path: Path):
    if not shutil.which("node") or not (SHOWDOWN_DIR / "dist/sim/index.js").is_file():
        pytest.skip("Node and built local Showdown required")
    if not (SHOWDOWN_DIR / "node_modules/esbuild").is_dir():
        pytest.skip("Local esbuild required for isolated rebuild")
    data = {"format_id": REGULATION.doubles_format, "seeds": [17],
            "limits": {"microbenchmark_samples": 3, "game_decision_cap": 300},
            "teams": [{"id": "test-a", "paste": TEAM_PATH.read_text()},
                      {"id": "test-b", "paste": TEAM_PATH.read_text()}],
            "diagnostic_schedule": [{"block_id": 0, "seed": 17, "orientation": 0, "team_indices": [0, 1]}]}
    input_path = tmp_path / "input.json"
    input_path.write_text(json.dumps(data))
    script = ROOT_DIR / "scripts/selfplay_reference_probe.js"
    result = subprocess.run(["node", str(script), str(SHOWDOWN_DIR), str(input_path), str(tmp_path)],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr + result.stdout
    report = json.loads(result.stdout)
    assert report["aggregate"]["completed_games"] == 1
    assert report["aggregate"]["censored_games"] == 0
    assert report["aggregate"]["actor_decisions"] >= report["aggregate"]["boundaries"]
    # A symmetric audit may expose existing orphan artifacts; never call them source-consistent.
    assert all(r["rebuilt_sha256"] is None and r["actual_sha256"] for r in report["rebuild"]["mismatches"])
    assert len(report["rebuild"]["comparisons"]) > 100
    assert any("champions" in name for name in report["loaded_modules"])
    assert report["strength"]["status"] == "not_measured"
    assert all(t["errors"] == [] for t in report["team_validation"])
    # Repeated restore+step microbenchmarks exercise independent JSON objects.
    assert len(report["microbenchmarks"]["restore_then_auto_boundary"]["raw_ms"]) == 3
