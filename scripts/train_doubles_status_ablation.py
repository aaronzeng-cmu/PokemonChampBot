"""Run the matched doubles PPO experiments, resuming each arm at its last saved round."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION
from scripts.selfplay_slot_v2_train import DEFAULT_CONFIG, train
from src.cv_bridge.switch_live_advisor import DEFAULT_CHECKPOINT
from src.doubles.selfplay.provenance import file_hash, write_json


ARMS = {
    "A_control": (0, 0.0),
    "B_observations": (1, 0.0),
    "C_specialists": (0, 0.10),
    "D_combined": (1, 0.10),
}


def run(out: Path, parent: Path, rounds: int, seed: int):
    roster = ROOT / "data" / REGULATION.slug / f"{REGULATION.compact}_train_roster_v3.json"
    base = dict(DEFAULT_CONFIG, seed=seed, width=256, cond_dim=64, ppo_rounds=rounds,
                critic_warmup_rounds=0, games_per_round=256, ppo_lr=4e-5, ppo_lr_min=5e-6,
                entropy_coef_start=0.002, entropy_coef_end=0.0005, target_kl=0.025,
                snapshot_every=64, max_snapshots=32, checkpoint_every=64,
                roster_path=str(roster), md_team_sample_prob=0.9, md_published_sample_prob=0.7,
                md_exact_boost=2.0)
    configs = {name: dict(base, status_version=version, specialist_fraction=fraction)
               for name, (version, fraction) in ARMS.items()}
    manifest = {"parent_sha256": file_hash(parent), "roster_sha256": file_hash(roster), "arms": configs}
    protocol = out / "protocol.json"
    if protocol.exists():
        if json.loads(protocol.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Experiment inputs changed. Choose a new output directory.")
    elif any(path.name != "run.lock" for path in out.iterdir()):
        raise ValueError("Choose an empty output directory for a new experiment")
    else:
        write_json(protocol, manifest)

    # Check every arm early, then rotate on full checkpoint boundaries.
    milestones = sorted({2, 32, *range(128, rounds, 128), rounds})
    for target in milestones:
        if target > rounds:
            continue
        for name, config in configs.items():
            folder = out / name
            resume = folder / "latest/resume.json"
            current = json.loads(resume.read_text(encoding="utf-8"))["round"] if resume.exists() else 0
            if current >= target and (target < rounds or (folder / "final.pt").exists()):
                continue
            print(f"{name} rounds {current} -> {target} of {rounds}", flush=True)
            summary = train(folder, config, pause_after_rounds=target - current,
                            resume_from=resume if current else None,
                            transfer_from=None if current else parent)
            result = json.loads(summary.read_text(encoding="utf-8"))
            if result["cursor"]["rounds"] != target:
                raise RuntimeError(f"{name} stopped early, see {summary}")
            print(f"{name} {result['cursor']['games']:,} games, {result['games_per_hour']:,.0f} games/h", flush=True)

    evaluate(out)


def evaluate(out: Path):
    for name in ARMS:
        if not (out / name / "final.pt").is_file():
            raise FileNotFoundError(out / name / "final.pt")
    for name in ARMS:
        folder = out / name
        for script, output in (("eval_policy_casebook.py", "casebook.json"),
                               ("eval_doubles_status_matchups.py", "status_dev")):
            destination = folder / output
            report = destination / "report.json" if script.startswith("eval_doubles") else destination
            if report.exists():
                continue
            subprocess.run([sys.executable, "-X", "utf8", str(ROOT / "scripts" / script),
                            "--checkpoint", str(folder / "final.pt"), "--out", str(destination)],
                           cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--rounds", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=2026121110)
    parser.add_argument("--evaluate-only", action="store_true",
                        help="Evaluate the returned cluster runs without resuming local training")
    args = parser.parse_args()
    if args.evaluate_only:
        evaluate(args.out.resolve())
        return
    if args.rounds < 2 or args.rounds % 2:
        parser.error("Use an even number of rounds to balance self-play and league play.")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "run.lock").open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(out, args.parent.resolve(), args.rounds, args.seed)


if __name__ == "__main__":
    main()
