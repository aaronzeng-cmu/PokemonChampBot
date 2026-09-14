#!/usr/bin/env python3
"""Compare sequential legacy-MA transfer with an equal-compute staged MB control.

The existing MA study uses joint sampling at a fixed total update budget, so
optional-source rows necessarily displace authoritative MB rows.  This runner
answers a different question: does an MA warmup improve the initialization
when both arms subsequently receive the same full MB fine-tuning budget?

For each seed:

* control: MB warmup -> optimizer reset -> MB fine-tune
* transfer: replay-grouped MA warmup -> optimizer reset -> MB fine-tune

The warmup stages use the same number of optimizer updates.  The MA warmup is
implemented through train_bc's existing warmup path; one final MB batch is
needed to run authoritative validation and serialize the exact warmup state.
The report records this explicitly.  MB remains the only validation source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_ma_ablation import _aggregate, _paired_bootstrap, _score_replays  # noqa: E402
from src.core.training.replay_splits import (  # noqa: E402
    fraction_indices_by_replay,
    load_split_indices,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], *, dry_run: bool) -> None:
    print("[ma-sequential]", " ".join(command), flush=True)
    if not dry_run:
        subprocess.run(command, cwd=ROOT, check=True)


def _base_train_command(
    *,
    manifest: Path,
    source: str,
    seed: int,
    epochs: int,
    max_updates: int,
    batch_size: int,
    learning_rate: float,
    init_model: Path,
    out: Path,
    checkpoint_dir: Path,
    log_dir: Path,
    typed_vocab: Path,
    device: str,
) -> list[str]:
    return [
        sys.executable,
        "scripts/train_bc.py",
        "--measurement-manifest",
        str(manifest),
        "--measurement-source",
        source,
        "--init-model",
        str(init_model),
        "--slot1-conditioned",
        "--typed-vocab",
        str(typed_vocab),
        "--mechanics-encoding",
        "--epochs",
        str(epochs),
        "--patience",
        str(epochs + 1),
        "--max-updates",
        str(max_updates),
        "--batch-size",
        str(batch_size),
        "--lr",
        str(learning_rate),
        "--illegal-mass-weight",
        "0",
        "--illegal-rank-weight",
        "0",
        "--seed",
        str(seed),
        "--out",
        str(out),
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--training-log-dir",
        str(log_dir),
        "--device",
        device,
        "--skip-post-eval",
    ]


def _latest_summary(log_dir: Path) -> dict[str, Any]:
    path = log_dir / "train_summary_latest.json"
    if not path.is_file():
        raise FileNotFoundError(f"training summary missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _warmup_schedule(
    *,
    manifest: Path,
    source: str,
    ma_source: str,
    ma_fraction: float,
    seed: int,
    batch_size: int,
) -> dict[str, int]:
    _, mb_idx, _ = load_split_indices(manifest, source, "train")
    ma_dir, ma_idx, _ = load_split_indices(manifest, ma_source, "pretrain")
    selected = fraction_indices_by_replay(
        ma_dir,
        ma_idx,
        ma_fraction,
        seed=seed,
        salt=f"pretrain:{ma_source}",
    )
    ma_batches = math.ceil(len(selected) / batch_size)
    if ma_batches < 1:
        raise ValueError("MA warmup fraction selected no batches")
    # train_bc serializes checkpoints after an authoritative training epoch.
    # Leave exactly one MB update after consuming the MA warmup loader.
    stage_updates = ma_batches + 1
    mb_steps_per_epoch = math.ceil(len(mb_idx) / batch_size)
    return {
        "mb_train_rows": len(mb_idx),
        "ma_selected_rows": len(selected),
        "ma_batches": ma_batches,
        "stage_updates": stage_updates,
        "control_epochs": math.ceil(stage_updates / mb_steps_per_epoch),
        "mb_steps_per_epoch": mb_steps_per_epoch,
    }


def _evaluate(
    model: Path,
    *,
    manifest: Path,
    source: str,
    batch_size: int,
    device: str,
    typed_vocab: Path,
) -> dict[str, Any]:
    mmap_dir, validation_idx, _ = load_split_indices(manifest, source, "validation")
    replay_rows = _score_replays(
        model,
        mmap_dir,
        validation_idx,
        batch_size=batch_size,
        device=device,
        typed_vocab=typed_vocab,
        mechanics_encoding=True,
    )
    return {
        "replay_rows": replay_rows,
        "validation_replays": len(replay_rows),
        "slot_top1": _aggregate(replay_rows, "slot_hits"),
        "joint_top1": _aggregate(replay_rows, "joint_hits"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/measurements/reg_mb_typed_ma_v1/manifest.json"),
    )
    parser.add_argument("--source", default="reg_mb_typed_v3")
    parser.add_argument("--ma-source", default="reg_ma_typed_v1")
    parser.add_argument("--ma-fraction", type=float, default=0.1)
    parser.add_argument("--mb-finetune-updates", type=int, default=500)
    parser.add_argument("--mb-finetune-epochs", type=int, default=4)
    parser.add_argument("--seeds", default="20260827,20260828")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument(
        "--init-model",
        type=Path,
        default=Path("models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt"),
    )
    parser.add_argument(
        "--typed-vocab",
        type=Path,
        default=Path("config/datasets/reg_mb_typed_vocab_v2.json"),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("models/experiments/ma_sequential_ablation_v1"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    seeds = [int(value) for value in args.seeds.split(",") if value.strip()]
    if not seeds:
        parser.error("--seeds cannot be empty")
    if not 0.0 < args.ma_fraction <= 1.0:
        parser.error("--ma-fraction must be in (0, 1]")
    if args.mb_finetune_updates <= 0 or args.mb_finetune_epochs <= 0:
        parser.error("fine-tune updates/epochs must be positive")

    manifest = args.manifest.resolve()
    init_model = args.init_model.resolve()
    typed_vocab = args.typed_vocab.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    schedules: dict[str, dict[str, int]] = {}

    temp_context = tempfile.TemporaryDirectory(prefix="_stages_", dir=out_dir)
    with temp_context as temp_name:
        temp_root = Path(temp_name)
        for seed in seeds:
            schedule = _warmup_schedule(
                manifest=manifest,
                source=args.source,
                ma_source=args.ma_source,
                ma_fraction=args.ma_fraction,
                seed=seed,
                batch_size=args.batch_size,
            )
            schedules[str(seed)] = schedule
            stage_paths: dict[str, Path] = {}
            stage_summaries: dict[str, dict[str, Any]] = {}

            for arm in ("mb_staged_control", "ma_warmup_then_mb"):
                arm_root = temp_root / f"{arm}_s{seed}"
                stage1_out = arm_root / "stage1_best.pt"
                stage1_checkpoints = arm_root / "stage1_checkpoints"
                stage1_logs = arm_root / "stage1_logs"
                stage1_epochs = schedule["control_epochs"] if arm == "mb_staged_control" else 1
                command = _base_train_command(
                    manifest=manifest,
                    source=args.source,
                    seed=seed,
                    epochs=stage1_epochs,
                    max_updates=schedule["stage_updates"],
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    init_model=init_model,
                    out=stage1_out,
                    checkpoint_dir=stage1_checkpoints,
                    log_dir=stage1_logs,
                    typed_vocab=typed_vocab,
                    device=args.device,
                )
                if arm == "ma_warmup_then_mb":
                    command.extend(
                        [
                            "--pretrain-source",
                            args.ma_source,
                            "--pretrain-mode",
                            "warmup",
                            "--pretrain-fraction",
                            str(args.ma_fraction),
                            "--pretrain-epochs",
                            "1",
                        ]
                    )
                _run(command, dry_run=args.dry_run)
                if args.dry_run:
                    continue

                exact_stage1 = stage1_checkpoints / f"bc_epoch_{stage1_epochs:02d}.pt"
                if not exact_stage1.is_file():
                    raise FileNotFoundError(f"exact warmup checkpoint missing: {exact_stage1}")
                stage_paths[arm] = exact_stage1
                stage_summaries[arm] = _latest_summary(stage1_logs)

            if args.dry_run:
                continue

            evaluated: dict[str, dict[str, Any]] = {}
            for arm in ("mb_staged_control", "ma_warmup_then_mb"):
                final_model = out_dir / f"{arm}_s{seed}.pt"
                stage2_root = temp_root / f"{arm}_s{seed}" / "stage2"
                command = _base_train_command(
                    manifest=manifest,
                    source=args.source,
                    seed=seed,
                    epochs=args.mb_finetune_epochs,
                    max_updates=args.mb_finetune_updates,
                    batch_size=args.batch_size,
                    learning_rate=args.learning_rate,
                    init_model=stage_paths[arm],
                    out=final_model,
                    checkpoint_dir=stage2_root / "checkpoints",
                    log_dir=stage2_root / "logs",
                    typed_vocab=typed_vocab,
                    device=args.device,
                )
                _run(command, dry_run=False)
                stage2_summary = _latest_summary(stage2_root / "logs")
                evaluation = _evaluate(
                    final_model,
                    manifest=manifest,
                    source=args.source,
                    batch_size=args.batch_size,
                    device=args.device,
                    typed_vocab=typed_vocab,
                )
                evaluated[arm] = evaluation
                results.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "checkpoint": str(final_model),
                        "checkpoint_sha256": _sha256(final_model),
                        "validation_replays": evaluation["validation_replays"],
                        "validation_slot_top1": evaluation["slot_top1"],
                        "validation_joint_top1": evaluation["joint_top1"],
                        "warmup_optimizer_updates": stage_summaries[arm]["optimizer_updates"],
                        "mb_finetune_optimizer_updates": stage2_summary["optimizer_updates"],
                        "warmup_source": "MB" if arm == "mb_staged_control" else "legacy MA + one MB serialization batch",
                        "warmup_checkpoint_sha256": _sha256(stage_paths[arm]),
                    }
                )

            control = evaluated["mb_staged_control"]["replay_rows"]
            transfer = evaluated["ma_warmup_then_mb"]["replay_rows"]
            transfer_result = results[-1]
            transfer_result["paired_bootstrap_vs_mb_staged_control"] = {
                "slot_top1": _paired_bootstrap(
                    control,
                    transfer,
                    metric="slot_hits",
                    seed=seed + 11,
                    samples=args.bootstrap_samples,
                ),
                "joint_top1": _paired_bootstrap(
                    control,
                    transfer,
                    metric="joint_hits",
                    seed=seed + 29,
                    samples=args.bootstrap_samples,
                ),
            }

            report = {
                "schema_version": 1,
                "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "status": "complete" if len(results) == 2 * len(seeds) else "running",
                "authoritative_source": args.source,
                "legacy_source": args.ma_source,
                "measurement_manifest": str(manifest),
                "init_model": str(init_model),
                "init_model_sha256": _sha256(init_model),
                "typed_vocab": str(typed_vocab),
                "ma_fraction_replay_grouped": args.ma_fraction,
                "mb_finetune_updates": args.mb_finetune_updates,
                "batch_size": args.batch_size,
                "learning_rate": args.learning_rate,
                "seeds": seeds,
                "schedules": schedules,
                "comparison": "equal warmup updates and optimizer reset; both arms then receive identical MB fine-tuning",
                "results": results,
            }
            (out_dir / "ma_sequential_ablation_report.json").write_text(
                json.dumps(report, indent=2), encoding="utf-8"
            )

    if args.dry_run:
        print(json.dumps({"status": "planned", "schedules": schedules}, indent=2))
        return
    report_path = out_dir / "ma_sequential_ablation_report.json"
    print(json.dumps({"status": "complete", "report": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
