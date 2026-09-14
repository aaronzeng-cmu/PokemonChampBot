#!/usr/bin/env python3
"""Run a short flat-prior/semantic-residual screen.

The screen starts every residual arm from the same recovered typed-flat
checkpoint.  Alpha is initialized to zero by the model upgrade, so the arm is
an exact flat-policy control before its 250--500 update probe.  Illegal-mass
weights are explicit because deployment already applies legal masks and the
architecture ablation showed that a large legality penalty can hide semantic
quality behind an unneeded objective advantage.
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
sys.path.insert(0, str(ROOT))

from src.core.model.transformer_bot import load_model
from src.core.training.data_contract import build_feature_contract


def _csv(value: str, *, cast):
    values = [cast(item.strip()) for item in value.split(",") if item.strip()]
    if not values:
        raise ValueError("comma-separated value cannot be empty")
    return values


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


def _evaluation_commands(
    checkpoint: Path,
    *,
    manifest: Path,
    source: str,
    raw_logs: Path,
    typed_vocab: Path,
    mechanics_encoding: bool,
    batch_size: int,
    device: str,
    report_dir: Path,
    tag: str,
) -> tuple[list[str], list[str], Path, Path]:
    measurement_report = report_dir / f"{tag}_measurement.json"
    joint_report = report_dir / f"{tag}_joint_decoder.json"
    measurement = [
        sys.executable,
        "scripts/evaluate_bc_measurement.py",
        "--model",
        str(checkpoint),
        "--manifest",
        str(manifest),
        "--source",
        source,
        "--split",
        "validation",
        "--typed-vocab",
        str(typed_vocab),
        "--batch-size",
        str(batch_size),
        "--device",
        device,
        "--out",
        str(measurement_report),
    ]
    joint = [
        sys.executable,
        "scripts/evaluate_joint_decoder.py",
        "--model",
        str(checkpoint),
        "--manifest",
        str(manifest),
        "--source",
        source,
        "--split",
        "validation",
        "--raw-logs",
        str(raw_logs),
        "--typed-vocab",
        str(typed_vocab),
        "--batch-size",
        str(batch_size),
        "--device",
        device,
        "--out",
        str(joint_report),
    ]
    if mechanics_encoding:
        measurement.append("--mechanics-encoding")
        joint.append("--mechanics-encoding")
    return measurement, joint, measurement_report, joint_report


def _metrics(
    checkpoint: Path,
    *,
    measurement: dict,
    joint: dict,
    tag: str,
    train_summary: dict | None = None,
) -> dict:
    decoder = str(joint["joint_decoder"])
    deployed = joint["metrics"][decoder]
    payload = {
        "tag": tag,
        "checkpoint": str(checkpoint),
        "joint_decoder": decoder,
        "legal_slot_nll": measurement["metrics"][
            "teacher_conditioned_masked_slot_nll"
        ],
        "deployed_slot_top1": deployed["slot_top1"],
        "deployed_joint_map_top1": deployed["joint_top1"],
        "switch_only_slot_top1": deployed["switch_slot_top1"],
        "switch_only_joint_top1": deployed["switch_joint_top1"],
    }
    if train_summary is not None:
        payload.update(
            {
                "max_updates": train_summary.get("optimizer_updates"),
                "training_seconds": train_summary.get("training_seconds"),
                "examples_per_second": train_summary.get("examples_per_second"),
                "peak_memory_allocated_bytes": train_summary.get(
                    "peak_memory_allocated_bytes"
                ),
                "semantic_residual_alpha": train_summary.get(
                    "semantic_residual_alpha"
                ),
                "feature_contract_sha256": train_summary.get(
                    "feature_contract_sha256"
                ),
                "dataset_fingerprint_sha256": train_summary.get(
                    "dataset_fingerprint_sha256"
                ),
            }
        )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--flat-init",
        type=Path,
        required=True,
        help="Recovered typed-flat checkpoint used for every residual arm",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/measurements/reg_mb_typed_v3/manifest.json"),
    )
    parser.add_argument("--source", default="reg_mb_typed_v3")
    parser.add_argument("--raw-logs", type=Path, default=Path("data/raw_logs/reg_mb"))
    parser.add_argument(
        "--typed-vocab",
        type=Path,
        default=Path("config/datasets/reg_mb_typed_vocab_v2.json"),
    )
    parser.add_argument("--seeds", default="20260827,20260828")
    parser.add_argument(
        "--illegal-mass-weights",
        default="0.0,0.5,1.5",
        help="Comma-separated objective weights to screen",
    )
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max-updates", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=2e-5)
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
        "--out-dir",
        type=Path,
        default=Path("models/experiments/semantic_residual_screen_7m_v1"),
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        seeds = _csv(args.seeds, cast=int)
        weights = _csv(args.illegal_mass_weights, cast=float)
    except ValueError as exc:
        parser.error(str(exc))
    if not seeds or any(weight < 0 for weight in weights):
        parser.error("--seeds must be non-empty and weights must be non-negative")
    if args.epochs <= 0 or args.max_updates <= 0 or args.batch_size <= 0 or args.lr <= 0:
        parser.error("epochs/max-updates/batch-size/lr must be positive")

    flat_init = args.flat_init.resolve()
    manifest = args.manifest.resolve()
    raw_logs = args.raw_logs.resolve()
    typed_vocab = args.typed_vocab.resolve()
    out_dir = args.out_dir.resolve()
    report_dir = out_dir / "reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    if not args.dry_run:
        for label, path in (
            ("flat checkpoint", flat_init),
            ("measurement manifest", manifest),
            ("typed vocabulary", typed_vocab),
        ):
            if not path.is_file():
                raise SystemExit(f"Missing {label}: {path}")
        if not raw_logs.is_dir():
            raise SystemExit(f"Missing raw-log directory: {raw_logs}")
        # Validate the control before any subprocess starts. This prevents a
        # legacy-ID checkpoint from being mistaken for the recovered typed
        # baseline and makes failures deterministic instead of surfacing
        # halfway through a six-arm screen.
        control = load_model(
            flat_init,
            device="cpu",
            expected_contract=build_feature_contract(
                typed_vocab_path=typed_vocab,
                mechanics_encoding=args.mechanics_encoding,
            ),
        )
        if control.action_space != "doubles":
            raise SystemExit("--flat-init must be a doubles checkpoint")
        if control.config.semantic_actions:
            raise SystemExit(
                "--flat-init must be the recovered flat checkpoint; semantic "
                "arms are created by this runner"
            )

    all_results: list[dict] = []
    commands: list[dict] = []
    baseline_measurement_cmd, baseline_joint_cmd, baseline_measurement_path, baseline_joint_path = (
        _evaluation_commands(
            flat_init,
            manifest=manifest,
            source=args.source,
            raw_logs=raw_logs,
            typed_vocab=typed_vocab,
            mechanics_encoding=args.mechanics_encoding,
            batch_size=args.batch_size,
            device=args.device,
            report_dir=report_dir,
            tag="flat_baseline",
        )
    )
    commands.append(
        {
            "arm": "flat_baseline",
            "checkpoint": str(flat_init),
            "measurement": baseline_measurement_cmd,
            "joint_decoder": baseline_joint_cmd,
        }
    )
    _run(baseline_measurement_cmd, dry_run=args.dry_run)
    _run(baseline_joint_cmd, dry_run=args.dry_run)
    if not args.dry_run:
        all_results.append(
            _metrics(
                flat_init,
                measurement=_load_json(baseline_measurement_path),
                joint=_load_json(baseline_joint_path),
                tag="flat_baseline",
            )
        )

    for seed in seeds:
        for weight in weights:
            label = f"residual_w{weight:g}_s{seed}"
            checkpoint = out_dir / f"{label}.pt"
            log_dir = out_dir / "logs" / label
            checkpoint_dir = out_dir / "checkpoints" / label
            train = [
                sys.executable,
                "scripts/train_bc.py",
                "--measurement-manifest",
                str(manifest),
                "--measurement-source",
                args.source,
                "--typed-vocab",
                str(typed_vocab),
                "--semantic-actions",
                "--semantic-residual",
                "--slot1-conditioned",
                "--mechanics-encoding" if args.mechanics_encoding else "--no-mechanics-encoding",
                "--init-model",
                str(flat_init),
                "--illegal-mass-weight",
                str(weight),
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--patience",
                str(args.epochs + 1),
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
            measurement_cmd, joint_cmd, measurement_path, joint_path = _evaluation_commands(
                checkpoint,
                manifest=manifest,
                source=args.source,
                raw_logs=raw_logs,
                typed_vocab=typed_vocab,
                mechanics_encoding=args.mechanics_encoding,
                batch_size=args.batch_size,
                device=args.device,
                report_dir=report_dir,
                tag=label,
            )
            commands.append(
                {
                    "arm": "semantic_residual",
                    "seed": seed,
                    "illegal_mass_weight": weight,
                    "train": train,
                    "measurement": measurement_cmd,
                    "joint_decoder": joint_cmd,
                }
            )
            train_seconds = _run(train, dry_run=args.dry_run)
            _run(measurement_cmd, dry_run=args.dry_run)
            _run(joint_cmd, dry_run=args.dry_run)
            if args.dry_run:
                continue
            summary = _load_json(log_dir / "train_summary_latest.json")
            metrics = _metrics(
                checkpoint,
                measurement=_load_json(measurement_path),
                joint=_load_json(joint_path),
                tag=label,
                train_summary=summary,
            )
            metrics.update(
                {
                    "seed": seed,
                    "illegal_mass_weight": weight,
                    "train_wall_seconds": train_seconds,
                    "init_model": str(flat_init),
                }
            )
            all_results.append(metrics)

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "measurement_manifest": str(manifest),
        "authoritative_source": args.source,
        "flat_init": str(flat_init),
        "seeds": seeds,
        "illegal_mass_weights": weights,
        "matched_budget": {
            "epochs": args.epochs,
            "max_updates": args.max_updates,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
        },
        "typed_vocab": str(typed_vocab),
        "mechanics_encoding": args.mechanics_encoding,
        "residual_definition": "final_logits = flat_logits + alpha * semantic_logits",
        "alpha_initialization": 0.0,
        "candidate_tensor_cache": "semantic_candidate_feature_tensors",
        "commands": commands,
        "results": all_results,
        "dry_run": args.dry_run,
    }
    output = out_dir / "semantic_residual_screen_report.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
