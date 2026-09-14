#!/usr/bin/env python3
"""Run a reproducible MB model-size/data-fraction sweep."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _optional_path(value: str) -> Path | None:
    """Parse a path while keeping an explicit escape hatch for legacy IDs."""
    if value.strip().casefold() in {"none", "legacy", "off"}:
        return None
    return Path(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/measurements/reg_mb_typed_v3/manifest.json"),
    )
    parser.add_argument("--source", default="reg_mb_typed_v3")
    parser.add_argument(
        "--epochs",
        type=int,
        default=12,
        help="Matched optimizer epochs per candidate (screening runs may override)",
    )
    parser.add_argument("--fractions", default="1.0", help="Comma-separated train fractions")
    parser.add_argument(
        "--seeds",
        default="20260827,20260828",
        help="Comma-separated seeds; every size/fraction is trained for each seed",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Backward-compatible single-seed alias for --seeds",
    )
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help=(
            "Optional early-stopping patience. By default the sweep runs the "
            "full matched epoch budget."
        ),
    )
    parser.add_argument(
        "--typed-vocab",
        type=_optional_path,
        default=Path("config/datasets/reg_mb_typed_vocab_v2.json"),
        help=(
            "Clean typed vocabulary for the default mechanics-aware sweep; "
            "pass 'none' for a legacy-ID ablation"
        ),
    )
    parser.add_argument(
        "--mechanics-encoding",
        dest="mechanics_encoding",
        action="store_true",
        default=True,
        help="Use compact mechanics flags in the observation contract (default)",
    )
    parser.add_argument(
        "--no-mechanics-encoding",
        dest="mechanics_encoding",
        action="store_false",
        help="Disable the compact mechanics flags for a legacy ablation",
    )
    parser.add_argument(
        "--lr-scaling",
        choices=("sqrt_width", "none"),
        default="sqrt_width",
        help=(
            "Scale the base learning rate by sqrt(256 / d_model) so larger "
            "models receive a conservative, reproducible step size"
        ),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/size_sweep_v1"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument(
        "--semantic-actions",
        action="store_true",
        help="Include the opt-in semantic candidate head in every capacity candidate",
    )
    parser.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help="Matched optimizer-update budget forwarded to train_bc.py",
    )
    args = parser.parse_args()
    candidates = {
        "control_6p85m": (256, 8, 6, 512),
        "medium_~15m": (384, 8, 6, 768),
        "large_~30m": (512, 8, 12, 1024),
    }
    fractions = [float(x) for x in args.fractions.split(",") if x.strip()]
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    if args.epochs <= 0:
        raise SystemExit("--epochs must be positive")
    if not fractions or any(not 0.0 < fraction <= 1.0 for fraction in fractions):
        raise SystemExit("--fractions must contain values in (0, 1]")
    if args.seed is not None:
        seeds = [args.seed]
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")
    if args.patience is not None and args.patience <= 0:
        raise SystemExit("--patience must be positive when supplied")
    effective_patience = (
        args.patience if args.patience is not None else args.epochs + 1
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict] = []
    reference_contract: dict | None = None
    reference_contract_hash: str | None = None
    reference_dataset_fingerprint: str | None = None
    for name, (d_model, nhead, layers, ff) in candidates.items():
        for fraction in fractions:
            for seed in seeds:
                tag = f"{name}_f{fraction:g}_s{seed}"
                out = args.out_dir / f"{tag}.pt"
                log_dir = args.out_dir / "logs" / tag
                ckpt_dir = args.out_dir / "checkpoints" / tag
                effective_lr = (
                    args.lr * sqrt(256.0 / d_model)
                    if args.lr_scaling == "sqrt_width"
                    else args.lr
                )
                command = [
                    sys.executable, "scripts/train_bc.py",
                    "--measurement-manifest", str(args.manifest), "--measurement-source", args.source,
                    "--d-model", str(d_model), "--nhead", str(nhead), "--num-layers", str(layers),
                    "--dim-feedforward", str(ff), "--slot1-conditioned", "--illegal-mass-weight", "1.5",
                    "--seed", str(seed), "--epochs", str(args.epochs),
                    "--patience", str(effective_patience),
                    "--batch-size", str(args.batch_size), "--lr", str(effective_lr), "--train-fraction", str(fraction),
                    "--out", str(out), "--checkpoint-dir", str(ckpt_dir), "--training-log-dir", str(log_dir),
                    "--device", args.device, "--skip-post-eval",
                ]
                if args.semantic_actions:
                    command.append("--semantic-actions")
                if args.max_updates is not None:
                    command.extend(["--max-updates", str(args.max_updates)])
                if args.typed_vocab is not None:
                    command.extend(["--typed-vocab", str(args.typed_vocab)])
                if args.mechanics_encoding:
                    command.append("--mechanics-encoding")
                print("Running:", " ".join(command), flush=True)
                completed = subprocess.run(command, cwd=ROOT, text=True)
                if completed.returncode:
                    raise SystemExit(completed.returncode)
                summary_path = log_dir / "train_summary_latest.json"
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                contract = summary.get("feature_contract")
                contract_hash = summary.get("feature_contract_sha256")
                dataset_fingerprint = summary.get("dataset_fingerprint_sha256")
                if not contract or not contract_hash or not dataset_fingerprint:
                    raise SystemExit(
                        f"Training summary for {tag} is missing lineage metadata: "
                        "feature_contract, feature_contract_sha256, or "
                        "dataset_fingerprint_sha256"
                    )
                if reference_contract is None:
                    reference_contract = contract
                    reference_contract_hash = contract_hash
                    reference_dataset_fingerprint = dataset_fingerprint
                elif (
                    contract_hash != reference_contract_hash
                    or dataset_fingerprint != reference_dataset_fingerprint
                ):
                    raise SystemExit(
                        f"Lineage changed during sweep at {tag}; expected "
                        f"contract={reference_contract_hash}, "
                        f"dataset={reference_dataset_fingerprint}, got "
                        f"contract={contract_hash}, dataset={dataset_fingerprint}"
                    )
                best = min(summary["history"], key=lambda row: row["val_loss"])
                results.append({
                    "candidate": name, "fraction": fraction, "seed": seed, "d_model": d_model,
                    "nhead": nhead, "num_layers": layers, "dim_feedforward": ff,
                    "learning_rate": effective_lr,
                    "parameters": sum(int(x.numel()) for x in __import__("torch").load(out, map_location="cpu", weights_only=False)["state_dict"].values()),
                    "best_epoch": best["epoch"], "epochs_run": summary.get("epochs_run"),
                    "val_slot_top1": best["val_slot_top1"],
                    "val_joint_top1": best["val_joint_top1"], "checkpoint": str(out),
                    "feature_contract_sha256": contract_hash,
                    "dataset_fingerprint_sha256": dataset_fingerprint,
                    "semantic_actions": bool(args.semantic_actions),
                })
    report = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "matched_budget": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.lr,
            "lr_scaling": args.lr_scaling,
            "patience": effective_patience,
            "fixed_epoch_budget": args.patience is None,
            "seeds": seeds,
            "max_updates": args.max_updates,
            "semantic_actions": bool(args.semantic_actions),
        },
        "measurement_manifest": str(args.manifest.resolve()),
        "measurement_source": args.source,
        "feature_contract": reference_contract,
        "feature_contract_sha256": reference_contract_hash,
        "dataset_fingerprint_sha256": reference_dataset_fingerprint,
        "results": results,
    }
    path = args.out_dir / "sweep_report.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
