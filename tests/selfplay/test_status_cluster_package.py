"""Check the portable resume contract without a cluster or a training run."""
import json
import tarfile

import pytest
import torch

from config.regulation import REGULATION
from scripts import cluster_status_runs as runtime
from scripts.selfplay_md_engaging_package_status import NAME, build
from scripts.train_doubles_status_ablation import ARMS
from src.doubles.selfplay.common import parameter_hash_from_state
from src.doubles.selfplay.provenance import digest, file_hash, write_json


def source_run(root):
    root.mkdir()
    roster = root / "roster.json"
    write_json(roster, {"packed_teams": []})
    parent = root / "parent.pt"
    weights = {"base": torch.tensor([2.0])}
    torch.save({"model": weights}, parent)
    protocol = {"roster_sha256": file_hash(roster), "parent_sha256": file_hash(parent), "arms": {}}
    for name, (version, fraction) in ARMS.items():
        folder = root / name
        latest = folder / "latest"
        latest.mkdir(parents=True)
        cfg = dict(regulation=REGULATION.code, device="cuda", status_version=version,
                   specialist_fraction=fraction, roster_path=str(roster), games_per_round=256,
                   snapshot_every=64, max_snapshots=32, ppo_rounds=4096)
        protocol["arms"][name] = cfg
        transfer = dict(checkpoint_path=str(parent), checkpoint_sha256=file_hash(parent),
                        parent_model_sha256=parameter_hash_from_state(weights))
        state = dict(config=dict(cfg, transfer_parent=transfer), model=weights, snapshots=[weights],
                     optimizer={"state": {0: torch.tensor([4])}}, scheduler={"last_epoch": 2},
                     np_rng_state={"seed": 5}, torch_rng={"cuda": [torch.tensor([6])]},
                     pinned_count=1, cursor={"games": 512, "rounds": 2})
        torch.save(state, latest / "state.pt")
        write_json(latest / "resume.json", dict(state_path=str(latest / "state.pt"), state_relpath="state.pt",
                   state_sha256=file_hash(latest / "state.pt"), model_sha256=parameter_hash_from_state(weights),
                   config_sha256=digest(state["config"]), round=2, cursor=state["cursor"]))
        (folder / "metrics.jsonl").write_text('{"round":1}\n{"round":2}\n{"round":3}\n')
    write_json(root / "protocol.json", protocol)


def test_migration_is_relocatable_and_preserves_trainer_state(tmp_path, monkeypatch):
    source = tmp_path / "local"
    source_run(source)
    archive = build(source, tmp_path / "out")
    with tarfile.open(archive) as tar:
        assert tar.getmember(NAME + "/submit.sh").mode == 0o755
        tar.extractall(tmp_path / "elsewhere", filter="data")
    stage = tmp_path / "elsewhere" / NAME
    monkeypatch.setattr(runtime, "ROOT", stage)
    protocol = runtime.verify_inputs()
    assert set(protocol["arms"]) == set(ARMS)
    for name, cfg in protocol["arms"].items():
        arm = stage / "inputs" / name
        before = torch.load(source / name / "latest/state.pt", weights_only=True)
        after = torch.load(arm / "latest/state.pt", weights_only=True)
        assert before.pop("config")["roster_path"] == str(source / "roster.json")
        assert after.pop("config")["roster_path"] == cfg["roster_path"] == "data/roster.json"
        assert before == after
        assert len((arm / "metrics.jsonl").read_text().splitlines()) == 2
        assert json.loads((arm / "latest/resume.json").read_text())["state_path"].startswith("inputs/")
    (stage / "data/roster.json").write_text("changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        runtime.verify_inputs()
