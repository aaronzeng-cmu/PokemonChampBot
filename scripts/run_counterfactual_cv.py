#!/usr/bin/env python3
"""Run battle-grouped cross-validation for fork-supervised counterfactual Q.

The pilot contains sibling action rows from multiple source states in the same
battle.  This runner assigns complete battles to folds, trains frozen-encoder
and jointly-trained Q arms from the same base checkpoint, and evaluates every
fold with the untouched policy baseline.  It is intentionally a subprocess
orchestrator so each fit releases GPU memory before the next fit starts.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.evaluate_counterfactual_ranking import (  # noqa: E402
    _battle_macro_mean,
    _bootstrap_ci,
    _mean,
    _paired_bootstrap_ci,
)
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    battle_group_kfold,
    load_jsonl,
    write_jsonl,
)


def _parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if len(seeds) < 2:
        raise argparse.ArgumentTypeError("--seeds must contain at least two comma-separated seeds")
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError("--seeds must be unique")
    return seeds


def _run(command: list[str], *, cwd: Path, dry_run: bool) -> None:
    print("[cv]", " ".join(command), flush=True)
    if dry_run:
        return
    result = subprocess.run(
        command,
        cwd=str(cwd),
        text=True,
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        stdout = result.stdout[-4000:]
        stderr = result.stderr[-4000:]
        raise RuntimeError(
            "counterfactual CV command failed with exit code "
            f"{result.returncode}:\n{stdout}\n{stderr}"
        )


def _summary(details: list[dict[str, Any]], *, bootstrap: int, seed: int) -> dict[str, Any]:
    rankable = [row for row in details if row.get("rankable")]
    switch_selection = [
        row for row in rankable if row.get("switch_selection_accuracy") is not None
    ]
    switch_only = [
        row
        for row in rankable
        if float(row.get("q_switch_action_count", 0.0)) >= 2
    ]
    q_metrics = {
        "within_state_spearman": _mean(rankable, "q_spearman"),
        "best_action_accuracy": _mean(rankable, "q_best_action_accuracy"),
        "best_action_regret": _mean(rankable, "q_best_action_regret"),
        "rank_calibration_mae": _mean(rankable, "q_rank_calibration_mae"),
    }
    policy_metrics = {
        "within_state_spearman": _mean(rankable, "policy_spearman"),
        "best_action_accuracy": _mean(rankable, "policy_best_action_accuracy"),
        "best_action_regret": _mean(rankable, "policy_best_action_regret"),
        "rank_calibration_mae": _mean(rankable, "policy_rank_calibration_mae"),
    }
    random_metrics = {
        "within_state_spearman": _mean(rankable, "random_spearman"),
        "best_action_accuracy": _mean(rankable, "random_best_action_accuracy"),
        "best_action_regret": _mean(rankable, "random_best_action_regret"),
        "rank_calibration_mae": _mean(rankable, "random_rank_calibration_mae"),
    }
    empirical_random_metrics = {
        "within_state_spearman": _mean(rankable, "random_empirical_spearman"),
        "best_action_accuracy": _mean(
            rankable, "random_empirical_best_action_accuracy"
        ),
        "best_action_regret": _mean(
            rankable, "random_empirical_best_action_regret"
        ),
        "rank_calibration_mae": _mean(
            rankable, "random_empirical_rank_calibration_mae"
        ),
    }
    paired_keys = ("spearman", "best_action_accuracy", "best_action_regret")
    paired_means: dict[str, float | None] = {}
    paired_battle_macro_means: dict[str, float | None] = {}
    paired_ci: dict[str, list[float] | None] = {}
    for offset, key in enumerate(paired_keys):
        q_key = f"q_{key}"
        policy_key = f"policy_{key}"
        deltas = [
            float(row[q_key]) - float(row[policy_key])
            for row in rankable
            if row.get(q_key) is not None and row.get(policy_key) is not None
        ]
        paired_means[key] = float(np.mean(deltas)) if deltas else None
        delta_rows = [
            {
                "source_battle_id": row.get("source_battle_id"),
                "delta": float(row[q_key]) - float(row[policy_key]),
            }
            for row in rankable
            if row.get(q_key) is not None and row.get(policy_key) is not None
        ]
        paired_battle_macro_means[key] = _battle_macro_mean(delta_rows, "delta")
        paired_ci[key] = _paired_bootstrap_ci(
            rankable,
            q_key,
            policy_key,
            seed=seed + 40 + offset,
            n_bootstrap=bootstrap,
        )
    return {
        "groups": len(details),
        "rankable_groups": len(rankable),
        "source_battles": sorted(
            {str(row.get("source_battle_id")) for row in details if row.get("source_battle_id")}
        ),
        "q": q_metrics,
        "policy": policy_metrics,
        "random_expected": random_metrics,
        "random_empirical": empirical_random_metrics,
        "battle_macro": {
            "q": {
                "within_state_spearman": _battle_macro_mean(rankable, "q_spearman"),
                "best_action_accuracy": _battle_macro_mean(
                    rankable, "q_best_action_accuracy"
                ),
                "best_action_regret": _battle_macro_mean(
                    rankable, "q_best_action_regret"
                ),
                "rank_calibration_mae": _battle_macro_mean(
                    rankable, "q_rank_calibration_mae"
                ),
            },
            "policy": {
                "within_state_spearman": _battle_macro_mean(
                    rankable, "policy_spearman"
                ),
                "best_action_accuracy": _battle_macro_mean(
                    rankable, "policy_best_action_accuracy"
                ),
                "best_action_regret": _battle_macro_mean(
                    rankable, "policy_best_action_regret"
                ),
                "rank_calibration_mae": _battle_macro_mean(
                    rankable, "policy_rank_calibration_mae"
                ),
            },
            "random_expected": {
                "within_state_spearman": _battle_macro_mean(
                    rankable, "random_spearman"
                ),
                "best_action_accuracy": _battle_macro_mean(
                    rankable, "random_best_action_accuracy"
                ),
                "best_action_regret": _battle_macro_mean(
                    rankable, "random_best_action_regret"
                ),
                "rank_calibration_mae": _battle_macro_mean(
                    rankable, "random_rank_calibration_mae"
                ),
            },
            "random_empirical": {
                "within_state_spearman": _battle_macro_mean(
                    rankable, "random_empirical_spearman"
                ),
                "best_action_accuracy": _battle_macro_mean(
                    rankable, "random_empirical_best_action_accuracy"
                ),
                "best_action_regret": _battle_macro_mean(
                    rankable, "random_empirical_best_action_regret"
                ),
                "rank_calibration_mae": _battle_macro_mean(
                    rankable, "random_empirical_rank_calibration_mae"
                ),
            },
        },
        "point_estimate_weighting": "state_weighted_over_rankable_source_states",
        "battle_macro_point_estimates": "equal_weight_per_source_battle",
        "confidence_interval_weighting": "source_battle_bootstrap",
        "surface_scope": "collected_candidate_surface_only_not_entire_legal_action_space",
        "q_bootstrap_ci": {
            key: _bootstrap_ci(
                rankable,
                f"q_{key}",
                seed=seed + offset,
                n_bootstrap=bootstrap,
            )
            for offset, key in enumerate(paired_keys)
        },
        "policy_bootstrap_ci": {
            key: _bootstrap_ci(
                rankable,
                f"policy_{key}",
                seed=seed + 10 + offset,
                n_bootstrap=bootstrap,
            )
            for offset, key in enumerate(paired_keys)
        },
        "random_expected_bootstrap_ci": {
            key: _bootstrap_ci(
                rankable,
                f"random_{key}",
                seed=seed + 20 + offset,
                n_bootstrap=bootstrap,
            )
            for offset, key in enumerate(paired_keys)
        },
        "paired_q_minus_policy": {
            "means": paired_means,
            "battle_macro_means": paired_battle_macro_means,
            "bootstrap_ci": paired_ci,
        },
        "switch_selection_groups": len(switch_selection),
        "switch_selection": {
            "best_action_accuracy": _mean(
                switch_selection, "switch_selection_accuracy"
            ),
            "best_action_regret": _mean(
                switch_selection, "switch_selection_regret"
            ),
        },
        "switch_only_groups": len(switch_only),
        "switch_only": {
            "within_state_spearman": _mean(
                switch_only, "q_switch_only_spearman"
            ),
            "best_action_accuracy": _mean(
                switch_only, "q_switch_only_best_action_accuracy"
            ),
            "best_action_regret": _mean(
                switch_only, "q_switch_only_best_action_regret"
            ),
        },
    }


def _paired_mode_comparison(
    frozen_reports: list[dict[str, Any]],
    joint_reports: list[dict[str, Any]],
    *,
    bootstrap: int,
    seed: int,
) -> dict[str, Any]:
    """Compare joint and frozen Q on exactly the same held-out states."""
    frozen_by_state = {
        str(row.get("source_state_hash")): row
        for report in frozen_reports
        for row in report.get("group_details", [])
        if row.get("rankable")
    }
    joint_by_state = {
        str(row.get("source_state_hash")): row
        for report in joint_reports
        for row in report.get("group_details", [])
        if row.get("rankable")
    }
    paired: list[dict[str, Any]] = []
    for state_hash in sorted(set(frozen_by_state) & set(joint_by_state)):
        frozen = frozen_by_state[state_hash]
        joint = joint_by_state[state_hash]
        row: dict[str, Any] = {
            "source_state_hash": state_hash,
            "source_battle_id": joint.get("source_battle_id")
            or frozen.get("source_battle_id")
            or state_hash,
        }
        for key in ("spearman", "best_action_accuracy", "best_action_regret"):
            frozen_value = frozen.get(f"q_{key}")
            joint_value = joint.get(f"q_{key}")
            if frozen_value is None or joint_value is None:
                continue
            row[f"joint_minus_frozen_{key}"] = float(joint_value) - float(frozen_value)
        paired.append(row)
    metrics: dict[str, Any] = {}
    for offset, key in enumerate(("spearman", "best_action_accuracy", "best_action_regret")):
        delta_key = f"joint_minus_frozen_{key}"
        metrics[key] = {
            "state_weighted_mean_delta": _mean(paired, delta_key),
            "battle_macro_mean_delta": _battle_macro_mean(paired, delta_key),
            "battle_bootstrap_ci": _bootstrap_ci(
                paired,
                delta_key,
                seed=seed + 60 + offset,
                n_bootstrap=bootstrap,
            ),
        }
    return {
        "paired_groups": len(paired),
        "metrics": metrics,
        "interpretation": "joint_minus_frozen; positive accuracy/Spearman and negative regret favor joint training",
    }


def _mode_comparison(
    all_results: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    seeds: list[int],
    bootstrap: int,
) -> dict[str, Any]:
    per_seed: dict[str, Any] = {}
    for seed in seeds:
        seed_key = str(seed)
        per_seed[seed_key] = _paired_mode_comparison(
            all_results.get("frozen", {}).get(seed_key, []),
            all_results.get("joint", {}).get(seed_key, []),
            bootstrap=bootstrap,
            seed=seed,
        )
    return {
        "comparison": "joint_minus_frozen",
        "per_seed": per_seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--simulator-pin", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--split-seed", type=int, default=20260828)
    parser.add_argument("--seeds", type=_parse_seeds, default=[20260828, 20260829])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-updates", type=int, default=500)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--ranking-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.folds < 2:
        raise SystemExit("--folds must be at least 2")
    if args.epochs <= 0 or args.max_updates <= 0 or args.bootstrap <= 0:
        raise SystemExit("epochs, max-updates, and bootstrap must be positive")

    model = args.model.resolve()
    forks = args.forks.resolve()
    typed_vocab = args.typed_vocab.resolve()
    simulator_pin = args.simulator_pin.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = load_jsonl(forks)
    folds = battle_group_kfold(samples, n_splits=args.folds, seed=args.split_seed)
    fold_manifest: list[dict[str, Any]] = []
    for fold in folds:
        fold_manifest.append(
            {
                "fold": fold["fold"],
                "train_rows": len(fold["train"]),
                "validation_rows": len(fold["validation"]),
                "train_battles": fold["train_battles"],
                "validation_battles": fold["validation_battles"],
            }
        )
    (out_dir / "cv_fold_manifest.json").write_text(
        json.dumps(fold_manifest, indent=2), encoding="utf-8"
    )
    all_results: dict[str, dict[str, list[dict[str, Any]]]] = {
        "frozen": {},
        "joint": {},
    }
    scripts_dir = ROOT / "scripts"
    for fold in folds:
        fold_dir = out_dir / f"fold_{fold['fold']:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        train_forks = fold_dir / "train.jsonl"
        validation_forks = fold_dir / "validation.jsonl"
        if not args.dry_run:
            write_jsonl(train_forks, fold["train"])
            write_jsonl(validation_forks, fold["validation"])
        for mode in ("frozen", "joint"):
            for seed in args.seeds:
                run_dir = fold_dir / mode / f"seed_{seed}"
                run_dir.mkdir(parents=True, exist_ok=True)
                heads = run_dir / "heads.pt"
                train_report = run_dir / "train_report.json"
                ranking_report = run_dir / "ranking_report.json"
                train_command = [
                    sys.executable,
                    str(scripts_dir / "train_counterfactual_q.py"),
                    "--model",
                    str(model),
                    "--forks",
                    str(train_forks),
                    "--typed-vocab",
                    str(typed_vocab),
                    "--simulator-pin",
                    str(simulator_pin),
                    "--heads-out",
                    str(heads),
                    "--out",
                    str(train_report),
                    "--epochs",
                    str(args.epochs),
                    "--max-updates",
                    str(args.max_updates),
                    "--lr",
                    str(args.lr),
                    "--ranking-weight",
                    str(args.ranking_weight),
                    "--ranking-margin",
                    str(args.ranking_margin),
                    "--seed",
                    str(seed),
                    "--device",
                    args.device,
                ]
                if mode == "joint":
                    train_command.append("--train-encoder")
                _run(train_command, cwd=ROOT, dry_run=args.dry_run)
                evaluate_command = [
                    sys.executable,
                    str(scripts_dir / "evaluate_counterfactual_ranking.py"),
                    "--model",
                    str(model),
                    "--heads",
                    str(heads),
                    "--forks",
                    str(validation_forks),
                    "--typed-vocab",
                    str(typed_vocab),
                    "--simulator-pin",
                    str(simulator_pin),
                    "--device",
                    args.device,
                    "--bootstrap",
                    str(args.bootstrap),
                    "--seed",
                    str(seed + fold["fold"]),
                    "--out",
                    str(ranking_report),
                ]
                _run(evaluate_command, cwd=ROOT, dry_run=args.dry_run)
                if not args.dry_run:
                    report = json.loads(ranking_report.read_text(encoding="utf-8"))
                    all_results[mode].setdefault(str(seed), []).append(
                        {
                            "fold": fold["fold"],
                            "train_report": str(train_report),
                            "ranking_report": str(ranking_report),
                            "metrics": report.get("metrics"),
                            "group_details": report.get("group_details", []),
                            "validation_battles": fold["validation_battles"],
                        }
                    )

    summary: dict[str, Any] = {}
    mode_comparison: dict[str, Any] | None = None
    if not args.dry_run:
        for mode, seed_results in all_results.items():
            summary[mode] = {}
            for seed, reports in seed_results.items():
                details = [
                    row
                    for report in reports
                    for row in report.get("group_details", [])
                ]
                summary[mode][seed] = _summary(
                    details,
                    bootstrap=args.bootstrap,
                    seed=int(seed),
                )
        mode_comparison = _mode_comparison(
            all_results,
            seeds=args.seeds,
            bootstrap=args.bootstrap,
        )
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(model),
        "forks": str(forks),
        "typed_vocab": str(typed_vocab),
        "simulator_pin": str(simulator_pin),
        "folds": args.folds,
        "split_seed": args.split_seed,
        "seeds": args.seeds,
        "modes": ["frozen", "joint"],
        "primary_mode": "frozen",
        "ablation_mode": "joint",
        "training": {
            "epochs": args.epochs,
            "max_updates": args.max_updates,
            "lr": args.lr,
            "ranking_weight": args.ranking_weight,
            "ranking_margin": args.ranking_margin,
            "device": args.device,
        },
        "fold_manifest": str(out_dir / "cv_fold_manifest.json"),
        "results": all_results if not args.dry_run else None,
        "summary": summary if not args.dry_run else None,
        "mode_comparison": mode_comparison,
        "surface_scope": "collected_candidate_surface_only_not_entire_legal_action_space",
        "point_estimate_weighting": "state_weighted_over_rankable_source_states",
        "battle_macro_point_estimates": "equal_weight_per_source_battle",
        "confidence_interval_weighting": "source_battle_bootstrap",
        "status": "planned" if args.dry_run else "completed",
    }
    report_path = out_dir / "counterfactual_cv_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"report": str(report_path), "status": report["status"]}, indent=2))


if __name__ == "__main__":
    main()
