"""Verify native Singles PPO cold-restart determinism and measure end-to-end training throughput.

Produces ``docs/evidence/singles-native-train-receipt-v1.json`` for the Singles first
implementation handoff (``docs/SELFPLAY.md#regulation-m-d-singles-model-roadmap``):
  1. Uninterrupted 2-round control vs pause-after-1-round + cold ``--resume-from`` exact hash parity.
  2. ``preview_mode=fixed_top3`` smoke verification (battle-policy isolation arm).
  3. 4-round x 256-game (1,024 games incl. PPO optimization) sustained throughput measurement +
     projected wall-clock budget and copyable commands for the proposed 65,536-game pilot.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from config.regulation import REGULATION  # noqa: E402
from src.doubles.selfplay.common import require  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402


def _run(cmd: list[str]) -> str:
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
    return proc.stdout


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=ROOT / "docs/evidence/singles-native-train-receipt-v1.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--width", type=int, default=128)
    args = ap.parse_args()

    t0 = time.perf_counter()
    pk = load_pikapro()
    py = sys.executable
    train_py = "scripts/selfplay_singles_train.py"

    with tempfile.TemporaryDirectory(prefix="singles-receipt-") as tmpd:
        td = Path(tmpd)

        # 1. Exact cold-restart parity (2 rounds x 128 games = 256 games, critic_warmup=1)
        base_args = [
            py, "-u", train_py,
            "--rounds", "2",
            "--games-per-round", "128",
            "--critic-warmup-rounds", "1",
            "--width", str(args.width),
            "--threads", str(args.threads),
            "--device", args.device,
            "--seed", "2026120601",
            "--preview-mode", "learned",
        ]
        _run(base_args + ["--out", str(td / "ctrl")])
        _run(base_args + ["--out", str(td / "paused"), "--pause-after-rounds", "1"])
        _run([py, "-u", train_py, "--resume-from", str(td / "paused/latest/resume.json"), "--out", str(td / "resumed")])

        s_ctrl = json.loads((td / "ctrl/summary.json").read_text(encoding="utf-8"))
        s_res = json.loads((td / "resumed/summary.json").read_text(encoding="utf-8"))
        require(
            s_ctrl["model_sha256"] == s_res["model_sha256"],
            f"Singles cold-restart hash mismatch: {s_ctrl['model_sha256']} vs {s_res['model_sha256']}",
        )
        require(s_ctrl["cursor"] == s_res["cursor"], f"Singles cursor mismatch: {s_ctrl['cursor']} vs {s_res['cursor']}")

        # 2. Frozen-preview smoke arm (preview_mode=fixed_top3)
        _run([
            py, "-u", train_py,
            "--rounds", "1",
            "--games-per-round", "64",
            "--critic-warmup-rounds", "0",
            "--width", str(args.width),
            "--threads", str(args.threads),
            "--device", args.device,
            "--seed", "2026120602",
            "--preview-mode", "fixed_top3",
            "--out", str(td / "fixed_prev"),
        ])
        s_fixed = json.loads((td / "fixed_prev/summary.json").read_text(encoding="utf-8"))
        require(s_fixed["status"] == "complete" and s_fixed["cursor"]["games"] == 64, "fixed_top3 smoke failed")

        # 3. Sustained throughput benchmark (4 rounds x 256 games = 1,024 games incl. PPO updates)
        _run([
            py, "-u", train_py,
            "--rounds", "4",
            "--games-per-round", "256",
            "--critic-warmup-rounds", "0",
            "--width", str(args.width),
            "--threads", str(args.threads),
            "--device", args.device,
            "--seed", "2026120603",
            "--preview-mode", "learned",
            "--out", str(td / "bench"),
        ])
        s_bench = json.loads((td / "bench/summary.json").read_text(encoding="utf-8"))

    gph = float(s_bench["games_per_hour"])
    pilot_games = 65536
    pilot_minutes = (pilot_games / max(gph, 1.0)) * 60.0

    cmd_fixed = (
        f"python -u scripts/selfplay_singles_train.py --rounds 256 --games-per-round 256 "
        f"--critic-warmup-rounds 4 --width {args.width} --threads {args.threads} --device {args.device} "
        f"--preview-mode fixed_top3 --carryover-sample-prob 0.50 --seed 2026120610 "
        f"--out build/singles_pilot_65k_fixed_preview_seed0"
    )
    cmd_learned = (
        f"python -u scripts/selfplay_singles_train.py --rounds 256 --games-per-round 256 "
        f"--critic-warmup-rounds 4 --width {args.width} --threads {args.threads} --device {args.device} "
        f"--preview-mode learned --carryover-sample-prob 0.50 --seed 2026120620 "
        f"--out build/singles_pilot_65k_learned_preview_seed0"
    )

    receipt = {
        "schema": "singles-native-train-receipt-v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "regulation": REGULATION.code,
        "singles_format": REGULATION.singles_format,
        "pikapro_version": pk.__version__,
        "hardware": {
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() and args.device == "cuda" else "cpu",
            "threads": args.threads,
        },
        "model": {
            "architecture": "NativeSinglesPolicyV1",
            "width": args.width,
            "parameters": int(s_ctrl["parameters"]),
        },
        "cold_restart_check": {
            "passed": True,
            "games": int(s_ctrl["cursor"]["games"]),
            "samples": int(s_ctrl["cursor"]["samples"]),
            "ppo_steps": int(s_ctrl["cursor"]["steps"]),
            "control_model_sha256": s_ctrl["model_sha256"],
            "resumed_model_sha256": s_res["model_sha256"],
            "exact_hash_match": s_ctrl["model_sha256"] == s_res["model_sha256"],
            "exact_cursor_match": s_ctrl["cursor"] == s_res["cursor"],
        },
        "fixed_preview_arm_smoke": {
            "passed": True,
            "preview_mode": s_fixed["preview_mode"],
            "games": int(s_fixed["cursor"]["games"]),
            "model_sha256": s_fixed["model_sha256"],
        },
        "throughput_benchmark": {
            "games": int(s_bench["cursor"]["games"]),
            "samples": int(s_bench["cursor"]["samples"]),
            "ppo_steps": int(s_bench["cursor"]["steps"]),
            "session_seconds": s_bench["session_seconds"],
            "games_per_hour_incl_ppo": round(gph, 1),
            "peak_gpu_mb": round(float(s_bench["peak_gpu_mb"]), 1),
        },
        "pilot_65536_estimate": {
            "budget_games_per_init": pilot_games,
            "rounds": 256,
            "games_per_round": 256,
            "estimated_wall_minutes": round(pilot_minutes, 1),
            "copyable_cmd_fixed_preview": cmd_fixed,
            "copyable_cmd_learned_preview": cmd_learned,
        },
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    write_json(args.out, receipt)
    print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
