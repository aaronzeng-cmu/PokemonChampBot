#!/usr/bin/env python3
"""Run independent-battle Q scaling under matched and convergence regimes.

This driver is intentionally separate from the original scaling report.  It
keeps the x-axis at *independent source battles*, selects each available scale
with several independent selection seeds, and records two training regimes:

``compute_matched``
    Every arm receives the same fixed optimizer-update budget.

``converged``
    Every arm receives a larger ceiling and the Q trainer's epoch-loss early
    stop.  The actual update count and stop reason are retained in each arm
    report, so a curve cannot silently be interpreted as compute matched.

The script never duplicates battles to manufacture 2x/4x data.  It is an
offline descriptive experiment; outputs remain disconnected from simulator
reranking and live play.
"""

from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_counterfactual_q_scaling import (  # noqa: E402
    DEFAULT_MODEL,
    DEFAULT_PIN,
    DEFAULT_REGISTRY,
    DEFAULT_TRAIN,
    DEFAULT_VALIDATION,
    DEFAULT_VOCAB,
    _family_id,
    _train_and_evaluate,
    battle_groups,
    parse_scales,
    select_battles,
)
from src.doubles.rl.state_fork_collector import battle_group_id, load_jsonl, write_jsonl  # noqa: E402


def _ints(spec: str) -> list[int]:
    values = []
    for token in str(spec).split(","):
        token = token.strip()
        if token:
            values.append(int(token))
    if not values:
        raise ValueError("at least one integer is required")
    return list(dict.fromkeys(values))


def _regimes(spec: str) -> list[str]:
    values = [token.strip().lower() for token in str(spec).split(",") if token.strip()]
    values = list(dict.fromkeys(values))
    allowed = {"compute_matched", "converged"}
    if not values or any(value not in allowed for value in values):
        raise ValueError("regimes must be a subset of compute_matched,converged")
    return values


def _modes(spec: str) -> list[str]:
    values = [token.strip().lower() for token in str(spec).split(",") if token.strip()]
    values = list(dict.fromkeys(values))
    allowed = {"frozen", "partial", "joint"}
    if not values or any(value not in allowed for value in values):
        raise ValueError("modes must be a subset of frozen,partial,joint")
    return values


def _namespace_for_regime(args: Namespace, regime: str) -> Namespace:
    values = vars(args).copy()
    if regime == "compute_matched":
        values["epochs"] = int(args.epochs)
        values["max_updates"] = int(args.max_updates)
        values["early_stop_patience"] = 0
    else:
        values["epochs"] = int(args.convergence_epochs)
        values["max_updates"] = int(args.convergence_max_updates)
        values["early_stop_patience"] = int(args.early_stop_patience)
        values["early_stop_min_delta"] = float(args.early_stop_min_delta)
    return Namespace(**values)


def _scale_directory_label(label: str) -> str:
    return str(label).replace("%", "pct").replace(".", "_")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--train-forks", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation-forks", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--policy-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--simulator-pin", type=Path, default=DEFAULT_PIN)
    parser.add_argument("--scales", default="25%,50%,100%,2x,4x")
    parser.add_argument(
        "--modes",
        default="frozen,partial,joint",
        help="Comma-separated representation arms: frozen, partial, joint",
    )
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--selection-seeds", default="0,1,2")
    parser.add_argument("--regimes", default="compute_matched,converged")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-updates", type=int, default=1000)
    parser.add_argument("--convergence-epochs", type=int, default=24)
    parser.add_argument("--convergence-max-updates", type=int, default=10000)
    parser.add_argument("--early-stop-patience", type=int, default=2)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--ranking-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    args.model = args.model.resolve()
    args.train_forks = args.train_forks.resolve()
    args.validation_forks = args.validation_forks.resolve()
    args.typed_vocab = args.typed_vocab.resolve()
    args.policy_registry = args.policy_registry.resolve() if args.policy_registry else None
    args.simulator_pin = args.simulator_pin.resolve() if args.simulator_pin else None
    args.out_dir = args.out_dir.resolve()
    required = [args.model, args.train_forks, args.validation_forks, args.typed_vocab]
    if args.policy_registry:
        required.append(args.policy_registry)
    if args.simulator_pin:
        required.append(args.simulator_pin)
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise SystemExit("required artifact(s) not found: " + ", ".join(missing))
    if min(args.epochs, args.max_updates, args.convergence_epochs, args.convergence_max_updates) <= 0:
        raise SystemExit("all epoch/update ceilings must be positive")
    if args.early_stop_patience < 0 or args.early_stop_min_delta < 0:
        raise SystemExit("early-stop settings must be non-negative")
    scales = parse_scales(args.scales)
    try:
        model_seeds = _ints(args.seeds)
        selection_seeds = _ints(args.selection_seeds)
        regimes = _regimes(args.regimes)
        modes = _modes(args.modes)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    train_samples = load_jsonl(args.train_forks)
    validation_samples = load_jsonl(args.validation_forks)
    total_battles = len(battle_groups(train_samples))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arms: list[dict[str, Any]] = []
    scales_report: list[dict[str, Any]] = []
    for selection_seed in selection_seeds:
        for scale in scales:
            requested = max(1, int(round(total_battles * float(scale["factor"]))))
            selected, selection = select_battles(train_samples, requested, seed=selection_seed)
            scale_root = args.out_dir / f"selection_{selection_seed}" / f"scale_{_scale_directory_label(scale['label'])}"
            scale_root.mkdir(parents=True, exist_ok=True)
            record: dict[str, Any] = {
                "selection_seed": int(selection_seed),
                "label": scale["label"],
                "factor": scale["factor"],
                "requested_battles": requested,
                "available_battles": total_battles,
                "selection": selection,
                "independent_battle_unit": True,
                "validation_forks": str(args.validation_forks),
                "regimes": list(regimes),
            }
            if selection.get("status") != "available":
                record["status"] = "unavailable_requires_new_independent_battles"
                record["reason"] = selection.get("reason")
                scales_report.append(record)
                continue
            subset_path = scale_root / "train_forks.jsonl"
            write_jsonl(subset_path, selected)
            record.update(
                {
                    "status": "available",
                    "train_forks": str(subset_path),
                    "train_rows": len(selected),
                    "train_battles": len({battle_group_id(row) for row in selected}),
                    "train_families": len({_family_id(row) for row in selected}),
                }
            )
            if args.dry_run:
                record["dry_run"] = True
                for regime in regimes:
                    for mode in modes:
                        for seed in model_seeds:
                            arms.append(
                                {
                                    "selection_seed": selection_seed,
                                    "scale": scale["label"],
                                    "regime": regime,
                                    "mode": mode,
                                    "seed": seed,
                                    "status": "not_run_dry_run",
                                }
                            )
            else:
                for regime in regimes:
                    regime_args = _namespace_for_regime(args, regime)
                    for mode in modes:
                        for seed in model_seeds:
                            arm_dir = scale_root / regime / mode / f"seed_{seed}"
                            print(
                                f"[scaling-v2] selection {selection_seed} {scale['label']} {regime} {mode} seed {seed}",
                                flush=True,
                            )
                            try:
                                arm = _train_and_evaluate(
                                    args=regime_args,
                                    scale_label=scale["label"],
                                    mode=mode,
                                    seed=seed,
                                    train_forks=subset_path,
                                    validation_forks=args.validation_forks,
                                    arm_dir=arm_dir,
                                )
                                arm.update(
                                    {
                                        "selection_seed": int(selection_seed),
                                        "regime": regime,
                                        "training_budget": {
                                            "epochs": regime_args.epochs,
                                            "max_updates": regime_args.max_updates,
                                            "early_stop_patience": regime_args.early_stop_patience,
                                            "early_stop_min_delta": getattr(regime_args, "early_stop_min_delta", 1e-4),
                                        },
                                    }
                                )
                                arms.append(arm)
                            except Exception as exc:  # pragma: no cover - subprocess failure path
                                arms.append(
                                    {
                                        "selection_seed": int(selection_seed),
                                        "scale": scale["label"],
                                        "regime": regime,
                                        "mode": mode,
                                        "seed": int(seed),
                                        "status": "failed",
                                        "error": repr(exc),
                                        "arm_dir": str(arm_dir),
                                    }
                                )
                                print(f"[scaling-v2] failed: {exc}", file=sys.stderr, flush=True)
            scales_report.append(record)

    completed = [arm for arm in arms if arm.get("status") == "completed"]
    report = {
        "schema_version": 2,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model),
        "train_forks": str(args.train_forks),
        "validation_forks": str(args.validation_forks),
        "typed_vocab": str(args.typed_vocab),
        "policy_registry": str(args.policy_registry) if args.policy_registry else None,
        "simulator_pin": str(args.simulator_pin) if args.simulator_pin else None,
        "modes": modes,
        "model_seeds": model_seeds,
        "selection_seeds": selection_seeds,
        "regimes": regimes,
        "compute_matched_budget": {"epochs": args.epochs, "max_updates": args.max_updates},
        "converged_budget": {
            "epochs": args.convergence_epochs,
            "max_updates": args.convergence_max_updates,
            "early_stop_patience": args.early_stop_patience,
            "early_stop_min_delta": args.early_stop_min_delta,
        },
        "available_independent_battles": total_battles,
        "available_validation_battles": len(battle_groups(validation_samples)),
        "scales": scales_report,
        "arms": arms,
        "completed_arms": len(completed),
        "status": "dry_run" if args.dry_run else ("completed" if arms and len(completed) == len([arm for arm in arms if arm.get("status") != "not_run_dry_run"]) else "incomplete"),
        "interpretation": (
            "Battle-count x-axis uses independent source battles. Selection seeds define independent subsets; "
            "compute_matched fixes optimizer updates, while converged records early-stop outcomes. "
            "Unavailable 2x/4x scales are not duplicated. Outputs are descriptive and disconnected from reranking/live play."
        ),
    }
    out = args.out_dir / "scaling_curve_v2_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "status": report["status"], "completed_arms": len(completed)}, indent=2))
    if report["status"] == "incomplete" and not args.dry_run:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
