#!/usr/bin/env python3
"""Train and evaluate three frozen-encoder counterfactual-Q seeds.

The driver deliberately reuses one immutable train/validation fork artifact
for every seed.  It does not connect Q to a policy decoder, reranker, league,
shadow play, or live play; it only produces per-seed ranking reports and a
small aggregate gate report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], *, cwd: Path, log_path: Path) -> None:
    result = subprocess.run(command, cwd=str(cwd), text=True, capture_output=True, check=False)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        (result.stdout or "") + ("\n[stderr]\n" + result.stderr if result.stderr else ""),
        encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}); see {log_path}\n"
            f"{(result.stdout or '')[-2000:]}\n{(result.stderr or '')[-2000:]}"
        )


def _metric_delta(metrics: Mapping[str, Any], surface: str) -> dict[str, float | None]:
    """Return Q-minus-policy regret/accuracy deltas for a reported surface."""

    value = (
        metrics.get("stratified", {})
        .get("request_surface", {})
        .get(surface, {})
    )
    if not isinstance(value, Mapping):
        return {"regret": None, "accuracy": None}
    q_bundle = value.get("q_battle_macro")
    policy_bundle = value.get("policy_battle_macro")
    if not isinstance(q_bundle, Mapping) or not isinstance(policy_bundle, Mapping):
        return {"regret": None, "accuracy": None}
    q_regret = q_bundle.get("best_action_regret")
    policy_regret = policy_bundle.get("best_action_regret")
    q_accuracy = q_bundle.get("best_action_accuracy")
    policy_accuracy = policy_bundle.get("best_action_accuracy")
    return {
        "regret": (
            float(q_regret) - float(policy_regret)
            if q_regret is not None and policy_regret is not None
            else None
        ),
        "accuracy": (
            float(q_accuracy) - float(policy_accuracy)
            if q_accuracy is not None and policy_accuracy is not None
            else None
        ),
    }


def _confirmation_gate(
    seed_reports: list[Mapping[str, Any]],
    validation_collection: Mapping[str, Any] | None,
    *,
    censor_threshold: float = 0.05,
    orientation_gap_threshold: float = 0.10,
) -> dict[str, Any]:
    """Evaluate the medium confirmation criteria without promoting Q."""

    per_seed: list[dict[str, Any]] = []
    regret_deltas: list[float] = []
    ordinary_ok: list[bool] = []
    switch_ok: list[bool] = []
    opponent_ok: list[bool] = []
    orientation_gaps: list[float] = []
    regret_ci_upper: list[float] = []
    for item in seed_reports:
        metrics = item.get("metrics") if isinstance(item, Mapping) else None
        if not isinstance(metrics, Mapping):
            metrics = {}
        paired = metrics.get("paired_q_minus_policy", {})
        if not isinstance(paired, Mapping):
            paired = {}
        battle_means = paired.get("battle_macro_means", {})
        if not isinstance(battle_means, Mapping):
            battle_means = {}
        regret_delta = battle_means.get("best_action_regret")
        regret_delta = float(regret_delta) if regret_delta is not None else None
        if regret_delta is not None:
            regret_deltas.append(regret_delta)
        battle_ci = paired.get("battle_bootstrap_ci", {})
        regret_ci = battle_ci.get("best_action_regret") if isinstance(battle_ci, Mapping) else None
        ci_upper = None
        if isinstance(regret_ci, (list, tuple)) and len(regret_ci) == 2:
            ci_upper = float(regret_ci[1])
            regret_ci_upper.append(ci_upper)

        ordinary = _metric_delta(metrics, "ordinary")
        forced = _metric_delta(metrics, "forced_switch")
        ordinary_pass = ordinary["regret"] is not None and ordinary["regret"] <= 0.0
        # A switch improvement must not trade away regret for a nominal
        # accuracy gain; require both metrics to move in the desired direction.
        switch_pass = (
            forced["regret"] is not None
            and forced["accuracy"] is not None
            and forced["regret"] <= 0.0
            and forced["accuracy"] >= 0.0
        )
        ordinary_ok.append(ordinary_pass)
        switch_ok.append(switch_pass)

        orientation = (
            metrics.get("stratified", {}).get("orientation", {})
            if isinstance(metrics.get("stratified", {}), Mapping)
            else {}
        )
        orientation_deltas: dict[str, float] = {}
        if isinstance(orientation, Mapping):
            for label in ("p1", "p2"):
                value = orientation.get(label)
                if not isinstance(value, Mapping):
                    continue
                delta = value.get("q_minus_policy_regret_battle_macro")
                if delta is not None:
                    orientation_deltas[label] = float(delta)
        orientation_gap = None
        if len(orientation_deltas) == 2:
            orientation_gap = abs(orientation_deltas["p1"] - orientation_deltas["p2"])
            orientation_gaps.append(orientation_gap)

        opponent = (
            metrics.get("opponent_policy_stratified", {}).get("opponent_policy", {})
            if isinstance(metrics.get("opponent_policy_stratified", {}), Mapping)
            else {}
        )
        opponent_deltas: dict[str, float] = {}
        if isinstance(opponent, Mapping):
            for policy_id, value in opponent.items():
                if not isinstance(value, Mapping):
                    continue
                delta = value.get("q_minus_policy_regret_battle_macro")
                if delta is not None:
                    opponent_deltas[str(policy_id)] = float(delta)
        opponent_pass = bool(opponent_deltas) and all(value <= 0.0 for value in opponent_deltas.values())
        opponent_ok.append(opponent_pass)
        per_seed.append(
            {
                "seed": item.get("seed"),
                "regret_delta": regret_delta,
                "regret_battle_ci": regret_ci,
                "ordinary": ordinary,
                "forced_switch": forced,
                "orientation_regret_deltas": orientation_deltas,
                "orientation_gap": orientation_gap,
                "opponent_regret_deltas": opponent_deltas,
                "criteria": {
                    "regret_ci_upper_below_zero": ci_upper is not None and ci_upper < 0.0,
                    "ordinary_no_regression": ordinary_pass,
                    "switch_advantage": switch_pass,
                    "opponent_policy_no_collapse": opponent_pass,
                    "orientation_balanced": (
                        orientation_gap is not None and orientation_gap <= orientation_gap_threshold
                    ),
                },
            }
        )

    validation_censor_rate = None
    validation_censor_rates_by_policy: dict[str, float] = {}
    if isinstance(validation_collection, Mapping):
        rows = validation_collection.get("rows_written")
        censored = validation_collection.get("censored_rows")
        if rows is not None and censored is not None and float(rows) > 0:
            validation_censor_rate = float(censored) / float(rows)
        # A pooled rate can hide a bad continuation stratum.  New collection
        # reports expose either the scheduler's
        # ``censoring_by_opponent_policy`` buckets or the recensor utility's
        # ``censoring_after`` buckets; accept both forms and require every
        # policy bucket to meet the same threshold.
        policy_buckets = (
            validation_collection.get("censoring_by_opponent_policy")
            or validation_collection.get("censoring_by_policy")
            or validation_collection.get("censoring_after")
        )
        if isinstance(policy_buckets, Mapping):
            for policy_id, bucket in policy_buckets.items():
                if not isinstance(bucket, Mapping):
                    continue
                rate = bucket.get("censor_rate")
                bucket_rows = bucket.get("rows")
                bucket_censored = bucket.get("censored")
                if rate is None and bucket_rows is not None and bucket_censored is not None:
                    if float(bucket_rows) > 0:
                        rate = float(bucket_censored) / float(bucket_rows)
                if rate is not None:
                    validation_censor_rates_by_policy[str(policy_id)] = float(rate)
    per_policy_censoring_ok = bool(validation_censor_rates_by_policy) and all(
        rate <= censor_threshold for rate in validation_censor_rates_by_policy.values()
    )
    criteria = {
        "overall_regret_ci_upper_below_zero": bool(regret_ci_upper)
        and all(value < 0.0 for value in regret_ci_upper),
        "at_least_two_seed_regret_improvements": sum(value < 0.0 for value in regret_deltas) >= 2,
        "ordinary_no_regression_all_seeds": bool(ordinary_ok) and all(ordinary_ok),
        "switch_advantage_all_seeds": bool(switch_ok) and all(switch_ok),
        "opponent_policy_no_collapse_all_seeds": bool(opponent_ok) and all(opponent_ok),
        "orientation_balanced_all_seeds": bool(orientation_gaps)
        and all(value <= orientation_gap_threshold for value in orientation_gaps),
        "validation_censoring_below_threshold": validation_censor_rate is not None
        and validation_censor_rate <= censor_threshold,
        "validation_censoring_by_policy_below_threshold": per_policy_censoring_ok,
    }
    return {
        "status": "pass" if all(criteria.values()) else "fail",
        "criteria": criteria,
        "thresholds": {
            "validation_censor_rate": censor_threshold,
            "orientation_regret_delta_gap": orientation_gap_threshold,
        },
        "validation_censor_rate": validation_censor_rate,
        "validation_censor_rates_by_policy": validation_censor_rates_by_policy,
        "regret_delta_count": len(regret_deltas),
        "regret_ci_upper_bounds": regret_ci_upper,
        "per_seed": per_seed,
        "promotion": "disconnected_from_reranking_and_live_play",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--train-forks", type=Path, required=True)
    parser.add_argument("--validation-forks", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--policy-registry", type=Path, required=True)
    parser.add_argument("--simulator-pin", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-updates", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--ranking-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--validation-collection-report",
        type=Path,
        default=None,
        help="Optional collection_report.json used for the censoring gate (defaults beside validation forks)",
    )
    parser.add_argument("--censor-threshold", type=float, default=0.05)
    parser.add_argument("--orientation-gap-threshold", type=float, default=0.10)
    args = parser.parse_args()

    seeds = tuple(int(value.strip()) for value in str(args.seeds).split(",") if value.strip())
    if not seeds:
        raise SystemExit("--seeds must contain at least one integer")
    for name in ("epochs", "max_updates", "bootstrap"):
        if int(getattr(args, name)) <= 0:
            raise SystemExit(f"--{name.replace('_', '-')} must be positive")
    if not 0.0 <= args.censor_threshold <= 1.0:
        raise SystemExit("--censor-threshold must be between 0 and 1")
    if args.orientation_gap_threshold < 0.0:
        raise SystemExit("--orientation-gap-threshold must be non-negative")
    for path_name in (
        "model",
        "train_forks",
        "validation_forks",
        "typed_vocab",
        "policy_registry",
        "simulator_pin",
    ):
        path = Path(getattr(args, path_name)).resolve()
        if not path.is_file():
            raise SystemExit(f"required artifact not found: {path}")
        setattr(args, path_name, path)
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.validation_collection_report is None:
        args.validation_collection_report = next(
            (
                candidate
                for candidate in (
                    args.validation_forks.parent / "recollection_report.json",
                    args.validation_forks.parent / "recensor_report.json",
                    args.validation_forks.parent / "collection_report.json",
                )
                if candidate.is_file()
            ),
            None,
        )
    elif not args.validation_collection_report.is_file():
        raise SystemExit(
            f"validation collection report not found: {args.validation_collection_report.resolve()}"
        )
    if args.validation_collection_report is not None:
        args.validation_collection_report = args.validation_collection_report.resolve()

    seed_reports: list[dict[str, Any]] = []
    for seed in seeds:
        seed_dir = args.out_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        heads = seed_dir / "q_heads.pt"
        train_report = seed_dir / "q_train_report.json"
        train_command = [
            sys.executable,
            str(ROOT / "scripts" / "train_counterfactual_q.py"),
            "--model", str(args.model),
            "--forks", str(args.train_forks),
            "--typed-vocab", str(args.typed_vocab),
            "--policy-registry", str(args.policy_registry),
            "--simulator-pin", str(args.simulator_pin),
            "--heads-out", str(heads),
            "--out", str(train_report),
            "--epochs", str(args.epochs),
            "--max-updates", str(args.max_updates),
            "--lr", str(args.lr),
            "--ranking-weight", str(args.ranking_weight),
            "--ranking-margin", str(args.ranking_margin),
            "--seed", str(seed),
            "--device", str(args.device),
        ]
        _run(train_command, cwd=ROOT, log_path=seed_dir / "train.log")
        ranking_report = seed_dir / "q_ranking_report.json"
        eval_command = [
            sys.executable,
            str(ROOT / "scripts" / "evaluate_counterfactual_ranking.py"),
            "--model", str(args.model),
            "--policy-model", str(args.model),
            "--heads", str(heads),
            "--forks", str(args.validation_forks),
            "--typed-vocab", str(args.typed_vocab),
            "--simulator-pin", str(args.simulator_pin),
            "--bootstrap", str(args.bootstrap),
            "--seed", str(seed),
            "--device", str(args.device),
            "--out", str(ranking_report),
        ]
        _run(eval_command, cwd=ROOT, log_path=seed_dir / "evaluate.log")
        seed_reports.append(
            {
                "seed": seed,
                "heads": str(heads),
                "train_report": str(train_report),
                "ranking_report": str(ranking_report),
                "train_forks_sha256": _sha256(args.train_forks),
                "validation_forks_sha256": _sha256(args.validation_forks),
                "metrics": json.loads(ranking_report.read_text(encoding="utf-8")).get("metrics", {}),
            }
        )

    regret_deltas = []
    accuracy_deltas = []
    for item in seed_reports:
        metrics = item["metrics"]
        paired = metrics.get("paired_q_minus_policy", {})
        means = paired.get("battle_macro_means", {})
        if means.get("best_action_regret") is not None:
            regret_deltas.append(float(means["best_action_regret"]))
        if means.get("best_action_accuracy") is not None:
            accuracy_deltas.append(float(means["best_action_accuracy"]))
    validation_collection = None
    if args.validation_collection_report is not None:
        validation_collection = json.loads(
            args.validation_collection_report.read_text(encoding="utf-8")
        )
    gate = _confirmation_gate(
        seed_reports,
        validation_collection,
        censor_threshold=args.censor_threshold,
        orientation_gap_threshold=args.orientation_gap_threshold,
    )
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model),
        "train_forks": str(args.train_forks),
        "validation_forks": str(args.validation_forks),
        "train_forks_sha256": _sha256(args.train_forks),
        "validation_forks_sha256": _sha256(args.validation_forks),
        "seeds": list(seeds),
        "objective": {
            "encoder": "frozen",
            "authoritative_label": "terminal_win_rate",
            "promotion_target": "paired held-out regret and accuracy",
        },
        "seed_reports": seed_reports,
        "summary": {
            "seeds_with_regret_improvement": sum(value < 0 for value in regret_deltas),
            "seed_count": len(seed_reports),
            "mean_battle_macro_regret_delta": (
                sum(regret_deltas) / len(regret_deltas) if regret_deltas else None
            ),
            "mean_battle_macro_accuracy_delta": (
                sum(accuracy_deltas) / len(accuracy_deltas) if accuracy_deltas else None
            ),
        },
        "validation_collection_report": (
            str(args.validation_collection_report)
            if args.validation_collection_report is not None
            else None
        ),
        "gate": gate,
        "status": "completed",
        "promotion": "disconnected_from_reranking_and_live_play",
    }
    out = args.out_dir / "q_confirmation_report.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
