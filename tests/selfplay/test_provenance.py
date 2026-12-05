from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.doubles.selfplay.provenance import (
    digest, file_hash, freeze_baselines, freeze_file, paired_schedule,
    run_manifest, safe_source_path, tree_manifest,
)


def test_tree_digest_covers_imported_data_and_is_order_independent(tmp_path: Path):
    index = tmp_path / "index.js"
    mechanics = tmp_path / "moves.json"
    index.write_text("require('./moves.json')")
    mechanics.write_text('{"power":100}')
    first = tree_manifest(tmp_path, [index, mechanics])
    assert first == tree_manifest(tmp_path, [mechanics, index])
    mechanics.write_text('{"power":101}')
    assert tree_manifest(tmp_path, [index, mechanics])["tree_sha256"] != first["tree_sha256"]


def test_frozen_checkpoint_survives_changed_alias_and_detects_corruption(tmp_path: Path):
    path = tmp_path / "latest.pt"
    path.write_bytes(b"first")
    frozen = freeze_file(path, tmp_path / "objects")
    path.write_bytes(b"second")
    target = Path(frozen["frozen_path"])
    assert target.read_bytes() == b"first"
    assert frozen["sha256"] != file_hash(path)
    path.write_bytes(b"first")
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="content mismatch"):
        freeze_file(path, tmp_path / "objects")


def test_missing_checkpoint_is_explicit_not_zero_strength(tmp_path: Path):
    row = freeze_file(tmp_path / "missing.pt", tmp_path / "objects")
    assert row["status"] == "missing"
    assert row["sha256"] is None
    assert paired_schedule([row], [1])["strength_status"] == "not_measured"
    assert paired_schedule([row], [1])["games"] == []


def test_schedule_mirrors_policies_and_keeps_seed_blocks():
    rows = [{"policy_id": name, "matches_declared": True, "sha256": digest(name),
             "frozen_path": name, "decoder_contract": "test",
             "team_binding": {"matches_declared": True, "sha256": digest(team)}}
            for name, team in (("bc_v3a_frozen", "team-a"), ("ppo_frozen", "team-b"))]
    schedule = paired_schedule(rows, [12, 13])
    assert len(schedule["games"]) == 4
    a, b = schedule["games"][:2]
    assert a["seed"] == b["seed"]
    assert a["block_id"] == b["block_id"]
    assert a["players"] == b["players"][::-1]
    rows[0]["matches_declared"] = False
    assert not paired_schedule(rows, [12])["games"]


def test_registry_mismatch_and_unbound_alias_cannot_become_verified_pair(tmp_path: Path):
    (tmp_path / "alias.pt").write_bytes(b"weights")
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"policies": [{"policy_id": "bc_v3a_wrong",
        "checkpoint": "alias.pt", "checkpoint_sha256": "0" * 64}]}))
    rows = freeze_baselines(tmp_path, {"baseline_paths": ["alias.pt"],
        "baseline_registries": ["registry.json"]}, tmp_path / "objects")
    assert rows[0]["binding_status"] == "unverified_current_alias"
    assert rows[1]["matches_declared"] is False
    assert not paired_schedule(rows, [1])["games"]


@pytest.mark.parametrize("name", [".env", ".env.local", ".aws/config", "teams/a.bak", "logs/a.txt"])
def test_provenance_excludes_secrets_and_large_outputs(name):
    assert not safe_source_path(name)


def test_manifest_hashes_resolved_config_and_rejects_unknown_required_fields():
    config = {"experiment": "test", "format_id": "derived-test", "regulation": "TEST",
              "contracts": {}, "optimizer": {"status": "no_training"},
              "limits": {"game_decision_cap": 20}, "seeds": [1], "output_dir": "/resolved"}
    kwargs = {"code": {}, "engine": {}, "machine": {}, "baselines": [],
              "schedule": {"schedule_sha256": "a" * 64}, "artifacts": {}}
    first = run_manifest(config=config, **kwargs)
    assert first["config_sha256"] == digest(config)
    assert not any(first["completion_labels"].values())
    config["limits"]["game_decision_cap"] = 21
    assert run_manifest(config=config, **kwargs)["config_sha256"] != first["config_sha256"]
    del config["regulation"]
    with pytest.raises(ValueError, match="Unresolved"):
        run_manifest(config=config, **kwargs)


def test_nonfinite_manifest_values_fail():
    with pytest.raises(ValueError):
        digest({"rate": float("nan")})
