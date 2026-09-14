#!/usr/bin/env python3
"""Evaluate multiple PPO snapshots on one materialized holdout schedule."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DEFAULT_TYPED_VOCAB = ROOT / "config" / "datasets" / "reg_mb_typed_vocab_v2.json"

from src.doubles.rl.evaluation_schedule import (  # noqa: E402
    build_evaluation_schedule,
    load_evaluation_schedule,
    save_evaluation_schedule,
    schedule_digest,
)
from src.doubles.rl.league import LeagueManifest  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (ROOT / value).resolve()


def _checkpoint_list(values: list[str], snapshot_dir: Path | None) -> list[Path]:
    paths = [_resolve(value) for value in values]
    if snapshot_dir is not None:
        paths.extend(sorted(_resolve(snapshot_dir).glob("*.zip")))
    unique: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path in seen:
            continue
        seen.add(path)
        if not path.is_file():
            raise FileNotFoundError(f"Snapshot checkpoint not found: {path}")
        unique.append(path)
    if not unique:
        raise ValueError("Provide at least one --checkpoint or --snapshot-dir")
    return unique


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", action="append", default=[])
    parser.add_argument("--snapshot-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--team", type=Path, default=None)
    parser.add_argument("--schedule", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--battles-per-member", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--preview-mode", choices=("model", "coverage", "fixed"), default="coverage")
    parser.add_argument(
        "--typed-vocab",
        type=Path,
        default=DEFAULT_TYPED_VOCAB,
        help="Typed vocabulary used by the candidate/league live observation encoder",
    )
    parser.add_argument("--mechanics-encoding", action="store_true")
    parser.add_argument("--no-mechanics-encoding", dest="mechanics_encoding", action="store_false")
    parser.set_defaults(mechanics_encoding=True)
    parser.add_argument("--max-battle-turns", type=int, default=100)
    parser.add_argument("--max-same-turn-decisions", type=int, default=20)
    parser.add_argument("--max-consecutive-state-cycles", type=int, default=4)
    parser.add_argument("--max-battle-seconds", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=20260824)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.battles_per_member <= 0:
        parser.error("--battles-per-member must be positive")

    manifest_path = _resolve(args.manifest)
    manifest = LeagueManifest.load(manifest_path)
    checkpoints = _checkpoint_list(args.checkpoint, args.snapshot_dir)
    out_path = _resolve(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    schedule_path = _resolve(args.schedule) if args.schedule is not None else out_path.with_name(
        out_path.stem + "_schedule.json"
    )
    if schedule_path.is_file():
        schedule = load_evaluation_schedule(
            schedule_path,
            manifest,
            battles_per_member=args.battles_per_member,
        )
    else:
        schedule = build_evaluation_schedule(
            manifest,
            battles_per_member=args.battles_per_member,
            seed=args.seed,
        )
        save_evaluation_schedule(schedule, schedule_path)

    records: list[dict] = []
    for checkpoint in checkpoints:
        candidate_id = f"snapshot_{checkpoint.stem}"
        report_path = out_path.with_name(f"{candidate_id}_evaluation.json")
        payoffs_path = out_path.with_name(f"{candidate_id}_payoffs.json")
        command = [
            sys.executable,
            str(ROOT / "scripts" / "evaluate_league.py"),
            str(checkpoint),
            "--manifest",
            str(manifest_path),
            "--payoffs",
            str(payoffs_path),
            "--candidate-id",
            candidate_id,
            "--battles-per-member",
            str(args.battles_per_member),
            "--side-balanced",
            "--schedule",
            str(schedule_path),
            "--preview-mode",
            args.preview_mode,
            "--max-battle-turns",
            str(args.max_battle_turns),
            "--max-same-turn-decisions",
            str(args.max_same_turn_decisions),
            "--max-consecutive-state-cycles",
            str(args.max_consecutive_state_cycles),
            "--max-battle-seconds",
            str(args.max_battle_seconds),
            "--device",
            args.device,
        ]
        if args.team is not None:
            command.extend(["--team", str(_resolve(args.team))])
        if args.typed_vocab is not None:
            command.extend(["--typed-vocab", str(_resolve(args.typed_vocab))])
        if args.mechanics_encoding:
            command.append("--mechanics-encoding")
        record = {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": _sha256(checkpoint),
            "candidate_id": candidate_id,
            "report": str(report_path),
            "payoffs": str(payoffs_path),
            "command": command,
            "status": "planned",
        }
        records.append(record)
        if args.dry_run:
            continue
        subprocess.run(command, cwd=str(ROOT), check=True)
        if not report_path.is_file():
            raise RuntimeError(f"Evaluator did not write {report_path}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        record["status"] = "completed"
        record["promotion"] = report.get("promotion")
        record["opponent_groups"] = report.get("opponent_groups")

    result = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "planned" if args.dry_run else "completed",
        "manifest": str(manifest_path),
        "schedule": {
            "path": str(schedule_path),
            "sha256": schedule.get("sha256") or schedule_digest(schedule),
            "battles_per_member": args.battles_per_member,
        },
        "records": records,
    }
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out_path), "status": result["status"], "count": len(records)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
