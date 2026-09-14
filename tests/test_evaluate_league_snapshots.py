import json
from pathlib import Path

from scripts.evaluate_league_snapshots import main


ROOT = Path(__file__).resolve().parents[1]


def test_snapshot_evaluator_materializes_one_schedule_in_dry_run(tmp_path, monkeypatch) -> None:
    checkpoint = tmp_path / "snapshot.zip"
    checkpoint.write_bytes(b"placeholder")
    out = tmp_path / "snapshots.json"
    argv = [
        "evaluate_league_snapshots.py",
        "--checkpoint",
        str(checkpoint),
        "--manifest",
        str(ROOT / "config/league/reg_mb_population_self_play_v1.json"),
        "--battles-per-member",
        "2",
        "--out",
        str(out),
        "--device",
        "cpu",
        "--dry-run",
    ]
    monkeypatch.setattr("sys.argv", argv)
    assert main() == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["status"] == "planned"
    assert len(result["records"]) == 1
    assert Path(result["schedule"]["path"]).is_file()
    command = " ".join(result["records"][0]["command"])
    assert "--typed-vocab" in command
    assert "--mechanics-encoding" in command
