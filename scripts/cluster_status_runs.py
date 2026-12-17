"""Verify, resume and collect the doubles status experiments on Engaging."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION
from scripts.selfplay_slot_v2_train import train
from src.doubles.selfplay.common import parameter_hash_from_state, require
from src.doubles.selfplay.pikapro_env import load_pikapro
from src.doubles.selfplay.provenance import digest, file_hash


def read(path):
    return path.read_text(encoding="utf-8")


def checked_state(resume, expected, parent_hash):
    meta = json.loads(read(resume))
    path = resume.with_name("state.pt")
    require(meta["state_relpath"] == path.name and file_hash(path) == meta["state_sha256"],
            f"Checkpoint hash mismatch at {resume}")
    state = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(state["config"])
    parent = config.pop("transfer_parent")
    require(config == expected and digest(state["config"]) == meta["config_sha256"]
            and parent["checkpoint_sha256"] == parent_hash, f"Configuration mismatch at {resume}")
    cursor = state["cursor"]
    step = cursor["rounds"]
    require(cursor == meta["cursor"] and step == meta["round"] == state["scheduler"]["last_epoch"]
            and cursor["games"] == step * config["games_per_round"]
            and 0 < step <= config["ppo_rounds"], f"Invalid cursor at {resume}")
    require(parameter_hash_from_state(state["model"]) == meta["model_sha256"]
            and state["optimizer"]["state"] and state["np_rng_state"] and state["torch_rng"]["cuda"]
            and state["pinned_count"] == 1
            and len(state["snapshots"]) == min(config["max_snapshots"], 1 + step // config["snapshot_every"]),
            f"Incomplete trainer state at {resume}")
    return meta, state


def verify_inputs():
    checks = json.loads(read(ROOT / "CHECKSUMS.json"))
    for name, sha in checks.items():
        require(file_hash(ROOT / name) == sha, f"Checksum mismatch for {name}")
    protocol = json.loads(read(ROOT / "protocol.json"))
    require(checks["data/roster.json"] == protocol["roster_sha256"]
            and checks["data/parent.pt"] == protocol["parent_sha256"], "Protocol input mismatch")
    for name, cfg in protocol["arms"].items():
        require(cfg["regulation"] == REGULATION.code, "Regulation mismatch")
        resume = ROOT / "inputs" / name / "latest/resume.json"
        meta, _ = checked_state(resume, cfg, protocol["parent_sha256"])
        require(meta["model_sha256"] == protocol["source_checkpoints"][name]["model_sha256"],
                f"Policy changed during migration for {name}")
    print(f"Verified {len(checks)} files and all resume states", flush=True)
    return protocol


def gate(protocol):
    # Temporary outputs only. Each arm runs through one self-play and one league round.
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        for name, cfg in sorted(protocol["arms"].items()):
            start = ROOT / "inputs" / name / "latest/resume.json"
            before = json.loads(read(start))["round"]
            out = Path(tmp) / name
            result = json.loads(read(train(out, {}, resume_from=start, pause_after_rounds=2)))
            resume = out / "latest/resume.json"
            meta, _ = checked_state(resume, cfg, protocol["parent_sha256"])
            require(meta["round"] == before + 2 and result["peak_gpu_mb"] > 0,
                    f"{name} did not advance on CUDA")
            if cfg["specialist_fraction"]:
                require(any(r.get("specialists") for r in meta["recent_rounds"]), "Missing specialists")
            print(name, before, "->", meta["round"], result["model_sha256"], flush=True)
        # Compare the last arm (D) with a restart between the same two updates.
        split = Path(tmp) / "split"
        train(split, {}, resume_from=start, pause_after_rounds=1)
        again = train(split, {}, resume_from=split / "latest/resume.json", pause_after_rounds=1)
        repeated = json.loads(read(again))
        require(repeated["model_sha256"] == result["model_sha256"] and repeated["cursor"] == result["cursor"],
                "Split resume diverged")
        print("PASS: four CUDA continuations and deterministic split resume", flush=True)


def run_arm(protocol, name):
    import fcntl

    cfg = protocol["arms"][name]
    initial = ROOT / "inputs" / name
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume = out / "latest/resume.json"
        if not resume.exists():
            resume = initial / "latest/resume.json"
        meta, saved = checked_state(resume, cfg, protocol["parent_sha256"])
        del saved
        # Discard only uncheckpointed metrics from an interrupted job in this arm.
        metrics = out / "metrics.jsonl"
        source = metrics if metrics.exists() else initial / metrics.name
        lines = read(source).splitlines()[:meta["round"]]
        require([json.loads(row)["round"] for row in lines] == list(range(1, meta["round"] + 1)),
                "Metrics do not match the checkpoint")
        temp = out / "metrics.tmp"
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temp.replace(metrics)
        print(f"{name} resuming at {meta['round']} of {cfg['ppo_rounds']}", flush=True)
        result = json.loads(read(train(out, {}, resume_from=resume)))
        print(name, result["status"], result["cursor"], flush=True)
        if result["status"] in ("signal_stopped", "wall_stopped"):
            task = os.environ["SLURM_ARRAY_JOB_ID"] + "_" + os.environ["SLURM_ARRAY_TASK_ID"]
            subprocess.run(["scontrol", "requeue", task], check=True)
        else:
            require(result["status"] == "complete" and (out / "final.pt").is_file(), "Incomplete training")


def collect(protocol):
    files = [ROOT / "protocol.json"]
    for name, cfg in protocol["arms"].items():
        out = ROOT / "runs" / name
        summary = json.loads(read(out / "summary.json"))
        final = torch.load(out / "final.pt", weights_only=True, map_location="cpu")
        require(summary["status"] == "complete" and summary["cursor"] == final["cursor"]
                and final["cursor"]["rounds"] == cfg["ppo_rounds"]
                and final["cursor"]["games"] == cfg["ppo_rounds"] * cfg["games_per_round"]
                and parameter_hash_from_state(final["model"]) == summary["model_sha256"]
                and final["config"]["transfer_parent"]["checkpoint_sha256"] == protocol["parent_sha256"]
                and final["config"] == dict(cfg, transfer_parent=summary["config"]["transfer_parent"]),
                f"Incomplete or invalid result for {name}")
        files.extend(out / item for item in ("final.pt", "summary.json", "metrics.jsonl"))
    archive = ROOT / "status_results.tar.gz"
    with tarfile.open(archive, "x:gz") as tar:
        for path in files:
            tar.add(path, arcname="status_results/" + path.relative_to(ROOT).as_posix())
    print(file_hash(archive), archive.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "gate", "train", "collect"])
    action = parser.parse_args().action
    protocol = verify_inputs()
    if action == "collect":
        collect(protocol)
    elif action != "verify":
        require(load_pikapro().__version__ == "0.3.0" and torch.cuda.is_available(), "Need pikapro 0.3.0 and CUDA")
        print("torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)
        if action == "gate":
            gate(protocol)
        else:
            name = sorted(protocol["arms"])[int(os.environ["SLURM_ARRAY_TASK_ID"])]
            run_arm(protocol, name)


if __name__ == "__main__":
    main()
