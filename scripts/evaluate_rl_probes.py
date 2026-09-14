#!/usr/bin/env python3
"""Inspect a PPO checkpoint on fixed, human-readable MB validation decisions."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from config.settings import MODELS_DIR, ROOT_DIR
from src.doubles.rl.league_opponents import resolve_checkpoint
from src.doubles.rl.ppo_compat import load_maskable_ppo
from src.doubles.rl.validation_probe import (
    evaluate_validation_probes,
    load_validation_probes,
)

DEFAULT_MEASUREMENT = (
    ROOT_DIR / "data" / "measurements" / "reg_mb_typed_v3" / "manifest.json"
)
DEFAULT_PROBE_REPORT = (
    ROOT_DIR
    / "data"
    / "measurements"
    / "reg_mb_typed_v3"
    / "reports"
    / "v3a_validation_probes.json"
)
DEFAULT_PROBE_SOURCE = "reg_mb_typed_v3"
DEFAULT_RAW_LOGS = ROOT_DIR / "data" / "raw_logs" / "reg_mb"
DEFAULT_TYPED_VOCAB = ROOT_DIR / "config" / "datasets" / "reg_mb_typed_vocab_v2.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--candidate-id", default=None)
    parser.add_argument("--probe-count", type=int, default=12)
    parser.add_argument("--probe-manifest", type=Path, default=DEFAULT_MEASUREMENT)
    parser.add_argument("--probe-source", default=DEFAULT_PROBE_SOURCE)
    parser.add_argument("--probe-report", type=Path, default=DEFAULT_PROBE_REPORT)
    parser.add_argument("--probe-raw-logs", type=Path, default=DEFAULT_RAW_LOGS)
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_TYPED_VOCAB)
    parser.add_argument(
        "--mechanics-encoding",
        dest="mechanics_encoding",
        action="store_true",
        default=True,
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.probe_count <= 0:
        parser.error("--probe-count must be positive")
    args.typed_vocab = args.typed_vocab.resolve()
    if not args.typed_vocab.is_file():
        parser.error(f"--typed-vocab does not exist: {args.typed_vocab}")
    os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab)
    if args.mechanics_encoding:
        os.environ["POKEMON_MECHANICS_ENCODING"] = "1"

    checkpoint = resolve_checkpoint(str(args.checkpoint))
    candidate_id = args.candidate_id or checkpoint.stem
    output = args.out or (
        MODELS_DIR / "league" / "probes" / candidate_id / "manual_evaluation.json"
    )
    probes = load_validation_probes(
        report_path=args.probe_report.resolve(),
        measurement_manifest=args.probe_manifest.resolve(),
        raw_logs=args.probe_raw_logs.resolve(),
        source_name=args.probe_source,
        count=args.probe_count,
    )
    model = load_maskable_ppo(checkpoint, device=args.device)
    report = evaluate_validation_probes(
        model,
        probes,
        step=int(model.num_timesteps),
        candidate_id=candidate_id,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    metrics = report["metrics"]
    print(
        f"{candidate_id} at {model.num_timesteps:,} steps: "
        f"slot={metrics['slot_top1']:.1%}, joint={metrics['joint_top1']:.1%}, "
        f"legal={metrics['legal_rate']:.1%}, "
        f"mean selected p={metrics['mean_selected_probability']:.1%}"
    )
    for number, example in enumerate(report["examples"], start=1):
        marker = "MATCH" if example["joint_correct"] else "DIFF"
        print(
            f"\n[{number}] {example['category']} | {example['replay_id']} "
            f"turn {example['turn']} ({marker})\n"
            f"{example['state']}\n"
            f"Logged:    {example['logged_action_label']}\n"
            f"Candidate: {example['candidate_action_label']} "
            f"(p={example['candidate_probability']:.1%})"
        )
    print(f"\nJSON report: {output.resolve()}")


if __name__ == "__main__":
    main()
