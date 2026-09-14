#!/usr/bin/env python3
"""Run the fixed-budget 7M flat-vs-semantic MB architecture ablation.

This is deliberately separate from the legacy-MA runner.  Both architectures
train on the same authoritative MB rows, with the same update budget, batch
order seed, optimizer settings, and validation split.  The flat control uses
the conditioned 107-logit head; the semantic arm adds the candidate-centric
mechanics/identity encoder.  Evaluation includes the deployed legal joint-MAP
decoder rather than relying on teacher-forced slot-B accuracy.

The command orchestrates training and the two existing measurement evaluators;
it does not start live or shadow play.  Tactical probe reports are optional
because they are inspection artifacts that must be built for the exact
measurement manifest (see ``--probe-report``).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]


def _csv(value: str, *, cast):
    values = [cast(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("comma-separated value cannot be empty")
    return values


def _optional_path(value: str) -> Path | None:
    if value.strip().casefold() in {"none", "off", "legacy"}:
        return None
    return Path(value)


def _run(command: list[str], *, dry_run: bool) -> float | None:
    print("Running:", " ".join(command), flush=True)
    if dry_run:
        return None
    started = time.perf_counter()
    subprocess.run(command, cwd=ROOT, check=True)
    return max(0.0, time.perf_counter() - started)


def _load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SystemExit(f"Expected evaluator artifact was not written: {path}") from exc


def _parameter_count(path: Path) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    return sum(int(value.numel()) for value in payload["state_dict"].values())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/measurements/reg_mb_typed_v3/manifest.json"),
    )
    parser.add_argument("--source", default="reg_mb_typed_v3")
    parser.add_argument(
        "--raw-logs", type=Path, default=Path("data/raw_logs/reg_mb")
    )
    parser.add_argument(
        "--typed-vocab",
        type=_optional_path,
        default=Path("config/datasets/reg_mb_typed_vocab_v2.json"),
    )
    parser.add_argument("--seeds", default="20260827,20260828")
    parser.add_argument(
        "--architectures",
        default="flat,semantic",
        help="Comma-separated arms (flat, semantic)",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-updates", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--illegal-mass-weight", type=float, default=1.5)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument(
        "--mechanics-encoding",
        dest="mechanics_encoding",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-mechanics-encoding",
        dest="mechanics_encoding",
        action="store_false",
    )
    parser.add_argument(
        "--probe-report",
        type=Path,
        default=None,
        help=(
            "Optional exact-manifest inspection report to score as tactical probes"
        ),
    )
    parser.add_argument("--probe-count", type=int, default=12)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("models/experiments/architecture_ablation_7m_v1"),
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    try:
        seeds = _csv(args.seeds, cast=int)
        architectures = _csv(args.architectures, cast=str)
    except ValueError as exc:
        parser.error(str(exc))
    allowed = {"flat", "semantic"}
    if any(arm not in allowed for arm in architectures):
        parser.error("--architectures values must be flat or semantic")
    if len(set(architectures)) != len(architectures):
        parser.error("--architectures must not repeat an arm")
    if "semantic" in architectures and args.typed_vocab is None:
        parser.error(
            "the semantic arm requires --typed-vocab so identity embeddings "
            "receive real species/move IDs"
        )
    if args.epochs <= 0 or args.max_updates <= 0 or args.batch_size <= 0:
        parser.error("--epochs, --max-updates, and --batch-size must be positive")
    if args.lr <= 0.0 or args.illegal_mass_weight < 0.0:
        parser.error("--lr must be positive and --illegal-mass-weight non-negative")
    if args.probe_count <= 0:
        parser.error("--probe-count must be positive")
    if args.patience is not None and args.patience <= 0:
        parser.error("--patience must be positive when supplied")

    manifest = args.manifest.resolve()
    raw_logs = args.raw_logs.resolve()
    typed_vocab = args.typed_vocab.resolve() if args.typed_vocab else None
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir = out_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    effective_patience = args.patience or (args.epochs + 1)

    results: list[dict] = []
    commands: list[dict] = []
    reference_contract_hash: str | None = None
    reference_dataset_hash: str | None = None

    for seed in seeds:
        for architecture in architectures:
            tag = f"{architecture}_7m_s{seed}"
            checkpoint = out_dir / f"{tag}.pt"
            log_dir = out_dir / "logs" / tag
            checkpoint_dir = out_dir / "checkpoints" / tag
            measurement_report = report_dir / f"{tag}_measurement.json"
            joint_report = report_dir / f"{tag}_joint_decoder.json"

            train_command = [
                sys.executable,
                "scripts/train_bc.py",
                "--measurement-manifest",
                str(manifest),
                "--measurement-source",
                args.source,
                "--d-model",
                "256",
                "--nhead",
                "8",
                "--num-layers",
                "6",
                "--dim-feedforward",
                "512",
                "--slot1-conditioned",
                "--illegal-mass-weight",
                str(args.illegal_mass_weight),
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--patience",
                str(effective_patience),
                "--max-updates",
                str(args.max_updates),
                "--batch-size",
                str(args.batch_size),
                "--lr",
                str(args.lr),
                "--out",
                str(checkpoint),
                "--checkpoint-dir",
                str(checkpoint_dir),
                "--training-log-dir",
                str(log_dir),
                "--device",
                args.device,
                "--skip-post-eval",
            ]
            if typed_vocab is not None:
                train_command.extend(["--typed-vocab", str(typed_vocab)])
            if args.mechanics_encoding:
                train_command.append("--mechanics-encoding")
            if architecture == "semantic":
                train_command.append("--semantic-actions")

            measurement_command = [
                sys.executable,
                "scripts/evaluate_bc_measurement.py",
                "--model",
                str(checkpoint),
                "--manifest",
                str(manifest),
                "--source",
                args.source,
                "--split",
                "validation",
                "--batch-size",
                str(args.batch_size),
                "--device",
                args.device,
                "--out",
                str(measurement_report),
            ]
            if typed_vocab is not None:
                measurement_command.extend(["--typed-vocab", str(typed_vocab)])
            if args.mechanics_encoding:
                measurement_command.append("--mechanics-encoding")

            joint_command = [
                sys.executable,
                "scripts/evaluate_joint_decoder.py",
                "--model",
                str(checkpoint),
                "--manifest",
                str(manifest),
                "--source",
                args.source,
                "--split",
                "validation",
                "--raw-logs",
                str(raw_logs),
                "--batch-size",
                str(args.batch_size),
                "--device",
                args.device,
                "--out",
                str(joint_report),
            ]
            if typed_vocab is not None:
                joint_command.extend(["--typed-vocab", str(typed_vocab)])
            if args.mechanics_encoding:
                joint_command.append("--mechanics-encoding")

            probe_command = None
            probe_report_path = None
            if args.probe_report is not None:
                probe_report_path = report_dir / f"{tag}_tactical_probes.json"
                probe_command = [
                    sys.executable,
                    "scripts/evaluate_bc_probes.py",
                    "--model",
                    str(checkpoint),
                    "--probe-report",
                    str(args.probe_report.resolve()),
                    "--manifest",
                    str(manifest),
                    "--raw-logs",
                    str(raw_logs),
                    "--probe-count",
                    str(args.probe_count),
                    "--device",
                    args.device,
                    "--out",
                    str(probe_report_path),
                ]
                if typed_vocab is not None:
                    probe_command.extend(["--typed-vocab", str(typed_vocab)])
                if args.mechanics_encoding:
                    probe_command.append("--mechanics-encoding")

            commands.append(
                {
                    "architecture": architecture,
                    "seed": seed,
                    "train": train_command,
                    "measurement": measurement_command,
                    "joint_decoder": joint_command,
                    "tactical_probes": probe_command,
                }
            )
            train_seconds = _run(train_command, dry_run=args.dry_run)
            if args.dry_run:
                _run(measurement_command, dry_run=True)
                _run(joint_command, dry_run=True)
                if probe_command is not None:
                    _run(probe_command, dry_run=True)
                continue
            measurement_seconds = _run(measurement_command, dry_run=False)
            joint_seconds = _run(joint_command, dry_run=False)
            probe_seconds = (
                _run(probe_command, dry_run=False)
                if probe_command is not None
                else None
            )

            summary = _load_json(log_dir / "train_summary_latest.json")
            measurement = _load_json(measurement_report)
            joint = _load_json(joint_report)
            probe_metrics = (
                _load_json(probe_report_path) if probe_report_path is not None else None
            )
            contract_hash = summary.get("feature_contract_sha256")
            dataset_hash = summary.get("dataset_fingerprint_sha256")
            if not contract_hash or not dataset_hash:
                raise SystemExit(f"Training summary for {tag} lacks lineage metadata")
            if reference_contract_hash is None:
                reference_contract_hash = contract_hash
                reference_dataset_hash = dataset_hash
            elif (
                contract_hash != reference_contract_hash
                or dataset_hash != reference_dataset_hash
            ):
                raise SystemExit(
                    f"Lineage changed during architecture ablation at {tag}: "
                    f"contract={contract_hash}, dataset={dataset_hash}"
                )

            joint_decoder = str(joint["joint_decoder"])
            deployed = joint["metrics"][joint_decoder]
            legal_metrics = measurement["metrics"]
            results.append(
                {
                    "architecture": architecture,
                    "seed": seed,
                    "parameters": _parameter_count(checkpoint),
                    "d_model": 256,
                    "nhead": 8,
                    "num_layers": 6,
                    "dim_feedforward": 512,
                    "max_updates": int(summary.get("optimizer_updates", args.max_updates)),
                    "batch_size": args.batch_size,
                    "learning_rate": args.lr,
                    "training_seconds": summary.get("training_seconds", train_seconds),
                    "measurement_seconds": measurement_seconds,
                    "joint_decoder_seconds": joint_seconds,
                    "tactical_probe_seconds": probe_seconds,
                    "examples_per_second": summary.get("examples_per_second"),
                    "peak_memory_allocated_bytes": summary.get(
                        "peak_memory_allocated_bytes"
                    ),
                    "peak_memory_reserved_bytes": summary.get(
                        "peak_memory_reserved_bytes"
                    ),
                    "legal_slot_nll": legal_metrics[
                        "teacher_conditioned_masked_slot_nll"
                    ],
                    "deployed_slot_top1": deployed["slot_top1"],
                    "deployed_joint_map_top1": deployed["joint_top1"],
                    "switch_only_slot_top1": deployed["switch_slot_top1"],
                    "switch_only_joint_top1": deployed["switch_joint_top1"],
                    "joint_decoder": joint_decoder,
                    "checkpoint": str(checkpoint),
                    "measurement_report": str(measurement_report),
                    "joint_report": str(joint_report),
                    "feature_contract_sha256": contract_hash,
                    "dataset_fingerprint_sha256": dataset_hash,
                    "tactical_probe_report": (
                        str(probe_report_path) if probe_report_path is not None else None
                    ),
                    "tactical_probe_metrics": (
                        probe_metrics.get("metrics") if probe_metrics else None
                    ),
                }
            )

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_manifest": str(manifest),
        "authoritative_source": args.source,
        "architectures": architectures,
        "seeds": seeds,
        "model_shape": {
            "d_model": 256,
            "nhead": 8,
            "num_layers": 6,
            "dim_feedforward": 512,
        },
        "matched_budget": {
            "epochs": args.epochs,
            "max_updates": args.max_updates,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "illegal_mass_weight": args.illegal_mass_weight,
            "patience": effective_patience,
        },
        "typed_vocab": str(typed_vocab) if typed_vocab else None,
        "mechanics_encoding": args.mechanics_encoding,
        "tactical_probe_report": (
            str(args.probe_report.resolve()) if args.probe_report else None
        ),
        "tactical_probe_note": (
            "Tactical probes are optional inspection-only metrics. When a "
            "probe report is supplied, it must be bound to this exact MB "
            "manifest; probes never become training rows or a sole promotion gate."
        ),
        "commands": commands,
        "results": results,
        "dry_run": args.dry_run,
    }
    output = out_dir / "architecture_ablation_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
