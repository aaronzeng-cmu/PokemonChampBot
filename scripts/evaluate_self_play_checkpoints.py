#!/usr/bin/env python3
"""Cross-evaluate self-play checkpoints on every materialized holdout schedule.

The prior self-play run created one schedule per training seed.  Evaluating a
checkpoint only on its own schedule confounds learner seed with team/order
sampling.  This runner evaluates the zero-update initializer, 10,240-step
snapshot, and final 20,480-step candidate from every seed on all schedules,
then scores each one on the full typed MB validation split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.league import LeagueManifest  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _run(command: list[str], *, log_path: Path | None = None) -> None:
    print("[checkpoint-eval]", " ".join(command), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True) if log_path else None
    handle = log_path.open("w", encoding="utf-8") if log_path else None
    process = subprocess.Popen(
        command,
        cwd=str(ROOT),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    assert process.stdout is not None
    try:
        for line in process.stdout:
            print(line, end="", flush=True)
            if handle:
                handle.write(line)
                handle.flush()
    finally:
        if handle:
            handle.close()
    code = process.wait()
    if code:
        raise RuntimeError(f"checkpoint evaluation failed with exit code {code}")


def _discover(run_dir: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for seed_dir in sorted(run_dir.glob("fixed_v3a_stabilized/seed_*")):
        seed_name = seed_dir.name.removeprefix("seed_")
        try:
            seed = int(seed_name)
        except ValueError:
            continue
        candidates: list[tuple[str, Path]] = []
        init = seed_dir / "candidate_init.zip"
        final = seed_dir / "candidate.zip"
        snapshots = sorted((seed_dir / "snapshots").glob("*_steps_10240.zip"))
        if init.is_file():
            candidates.append(("candidate_init", init))
        if snapshots:
            candidates.append(("steps_10240", snapshots[0]))
        if final.is_file():
            candidates.append(("candidate_final", final))
        for label, checkpoint in candidates:
            records.append(
                {
                    "seed": seed,
                    "label": label,
                    "checkpoint": checkpoint,
                    "checkpoint_sha256": _sha256(checkpoint),
                }
            )
    if not records:
        raise FileNotFoundError(f"No candidate_init/10240/final checkpoints under {run_dir}")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=ROOT / "models/experiments/population_self_play_fixed_v3a_stabilized_v1",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "config/league/reg_mb_population_self_play_v1.json",
    )
    parser.add_argument(
        "--team", type=Path, default=ROOT / "teams/champions_live_team.txt"
    )
    parser.add_argument(
        "--typed-vocab",
        type=Path,
        default=ROOT / "config/datasets/reg_mb_typed_vocab_v2.json",
    )
    parser.add_argument(
        "--measurement-manifest",
        type=Path,
        default=ROOT / "data/measurements/reg_mb_typed_v3/manifest.json",
    )
    parser.add_argument(
        "--raw-logs",
        type=Path,
        default=ROOT / "data/raw_logs/reg_mb",
    )
    parser.add_argument("--source", default="reg_mb_typed_v3")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--battles-per-member", type=int, default=20)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=ROOT / "models/experiments/population_self_play_fixed_v3a_stabilized_v1/cross_schedule_evaluation",
    )
    parser.add_argument("--skip-league", action="store_true")
    parser.add_argument("--skip-measurement", action="store_true")
    args = parser.parse_args()
    if args.battles_per_member <= 0:
        parser.error("--battles-per-member must be positive")
    run_dir = _resolve(args.run_dir)
    manifest_path = _resolve(args.manifest)
    team_path = _resolve(args.team)
    vocab_path = _resolve(args.typed_vocab)
    measurement_manifest = _resolve(args.measurement_manifest)
    raw_logs = _resolve(args.raw_logs)
    out_dir = _resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = LeagueManifest.load(manifest_path)
    checkpoints = _discover(run_dir)
    schedules = sorted((run_dir / "holdout_schedules").glob("seed_*.json"))
    if not schedules:
        raise FileNotFoundError(f"No materialized schedules under {run_dir / 'holdout_schedules'}")

    records: list[dict[str, Any]] = []
    for checkpoint_record in checkpoints:
        checkpoint = checkpoint_record["checkpoint"]
        for schedule in schedules:
            schedule_seed = schedule.stem.removeprefix("seed_")
            candidate_id = (
                f"cross_{checkpoint_record['label']}_s{checkpoint_record['seed']}_on_s{schedule_seed}"
            )
            safe_id = "".join(c if c.isalnum() or c in "_-" else "_" for c in candidate_id)
            payoffs = out_dir / f"{safe_id}_payoffs.json"
            report = payoffs.with_name(f"{candidate_id}_evaluation.json")
            league_command = [
                sys.executable,
                str(ROOT / "scripts/evaluate_league.py"),
                str(checkpoint),
                "--manifest", str(manifest_path),
                "--team", str(team_path),
                "--payoffs", str(payoffs),
                "--candidate-id", candidate_id,
                "--battles-per-member", str(args.battles_per_member),
                "--side-balanced",
                "--schedule", str(schedule),
                "--preview-mode", "coverage",
                "--max-battle-turns", "100",
                "--max-same-turn-decisions", "20",
                "--max-consecutive-state-cycles", "4",
                "--max-battle-seconds", "60",
                "--typed-vocab", str(vocab_path),
                "--mechanics-encoding",
                "--device", args.device,
            ]
            record: dict[str, Any] = {
                **checkpoint_record,
                "checkpoint": str(checkpoint),
                "schedule": str(schedule),
                "schedule_sha256": json.loads(schedule.read_text(encoding="utf-8")).get("sha256"),
                "candidate_id": candidate_id,
                "league_report": str(report),
                "league_payoffs": str(payoffs),
                "league_command": league_command,
                "status": "planned",
            }
            if not args.skip_league:
                _run(league_command, log_path=out_dir / f"{safe_id}.log")
                if not report.is_file():
                    raise RuntimeError(f"Evaluator did not write {report}")
                payload = json.loads(report.read_text(encoding="utf-8"))
                record["league_summary"] = {
                    "promotion": payload.get("promotion"),
                    "opponent_groups": payload.get("opponent_groups"),
                    "orientations": payload.get("orientations"),
                    "strata": payload.get("strata"),
                    "no_progress_violations": len(payload.get("no_progress_violations") or []),
                    "state_cycle_violations": len(payload.get("state_cycle_violations") or []),
                    "same_turn_violations": len(payload.get("same_turn_violations") or []),
                    "wall_timeout_violations": len(payload.get("wall_timeout_violations") or []),
                    "incomplete_evaluations": len(payload.get("incomplete_evaluations") or []),
                }
                record["status"] = "league_completed"
            if not args.skip_measurement:
                measurement_out = out_dir / f"{safe_id}_typed_mb.json"
                measurement_command = [
                    sys.executable,
                    str(ROOT / "scripts/evaluate_ppo_measurement.py"),
                    "--model", str(checkpoint),
                    "--manifest", str(measurement_manifest),
                    "--source", args.source,
                    "--split", "validation",
                    "--raw-logs", str(raw_logs),
                    "--typed-vocab", str(vocab_path),
                    "--mechanics-encoding",
                    "--device", args.device,
                    "--out", str(measurement_out),
                ]
                _run(measurement_command, log_path=out_dir / f"{safe_id}_typed_mb.log")
                record["typed_mb_report"] = str(measurement_out)
                record["typed_mb_metrics"] = json.loads(measurement_out.read_text(encoding="utf-8")).get("metrics")
            records.append(record)

    result = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "completed",
        "run_dir": str(run_dir),
        "manifest": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "team": str(team_path),
        "typed_vocab": str(vocab_path),
        "measurement_manifest": str(measurement_manifest),
        "raw_logs": str(raw_logs),
        "battles_per_member": args.battles_per_member,
        "schedules": [str(path) for path in schedules],
        "records": records,
        "measurement_note": (
            "Typed-MB accuracy uses exact replay-reconstructed base masks and "
            "the deployed deterministic joint decoder."
        ),
    }
    output = out_dir / "cross_schedule_evaluation.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(output), "records": len(records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
