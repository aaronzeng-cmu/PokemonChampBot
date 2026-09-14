#!/usr/bin/env python3
"""Run a battle-count data-scaling curve for counterfactual Q.

Training subsets are selected and reported by independent source battle, never
by individual rollout rows.  All sibling source states and candidate rows from
one battle remain together.  The default 25/50/100/2x/4x schedule records 2x
and 4x as unavailable when the input artifact does not contain that many
independent battles; it never bootstraps or duplicates battles while calling
them independent.

Each available scale trains frozen and partially-unfrozen encoder arms over
the same seeds and update budget, then evaluates both the training subset
(fit diagnostic) and one fixed validation artifact (held-out measure).  The
Q artifact remains disconnected from simulator reranking and live play.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.state_fork_collector import (  # noqa: E402
    ForkSample,
    battle_group_id,
    load_jsonl,
    write_jsonl,
)


DEFAULT_MODEL = ROOT / "models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt"
DEFAULT_TRAIN = ROOT / "models/experiments/counterfactual_general_team_q_medium_train_v2_recensored/forks.jsonl"
DEFAULT_VALIDATION = ROOT / "models/experiments/counterfactual_general_team_q_medium_validation_v2_recensored/forks.jsonl"
DEFAULT_VOCAB = ROOT / "config/datasets/reg_mb_typed_vocab_v2.json"
DEFAULT_REGISTRY = ROOT / "config/counterfactual/policy_registry_v2.json"
DEFAULT_PIN = ROOT / "config/simulator/pokemon_showdown.json"


def parse_scales(spec: str) -> list[dict[str, Any]]:
    """Parse labels such as ``25%,50%,100%,2x,4x`` deterministically."""

    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    for raw in str(spec).split(","):
        token = raw.strip().lower()
        if not token or token in seen:
            continue
        seen.add(token)
        if token.endswith("%"):
            value = float(token[:-1]) / 100.0
            if value <= 0:
                raise ValueError(f"scale percentage must be positive: {raw!r}")
            result.append({"label": token, "fraction": value, "factor": value})
        elif token.endswith("x"):
            value = float(token[:-1])
            if value <= 0:
                raise ValueError(f"scale factor must be positive: {raw!r}")
            result.append({"label": token, "fraction": value, "factor": value})
        else:
            value = float(token)
            if value <= 0:
                raise ValueError(f"scale value must be positive: {raw!r}")
            result.append({"label": token, "fraction": value, "factor": value})
    if not result:
        raise ValueError("at least one data scale is required")
    return result


def _family_id(sample: ForkSample) -> str:
    source = sample.source
    provenance = source.team_provenance if source is not None else None
    provenance = provenance or sample.team_provenance or {}
    return str(
        provenance.get("agent_family_id")
        or (provenance.get("agent_team") or {}).get("family_id")
        or "<unknown-family>"
    )


def _orientation(sample: ForkSample) -> str:
    if sample.source is not None:
        return str(sample.source.agent_side)
    return str((sample.team_provenance or {}).get("agent_side") or "<unknown-side>")


def battle_groups(samples: Iterable[ForkSample]) -> dict[str, list[ForkSample]]:
    groups: dict[str, list[ForkSample]] = defaultdict(list)
    for sample in samples:
        groups[battle_group_id(sample)].append(sample)
    return dict(groups)


def select_battles(
    samples: list[ForkSample],
    count: int,
    *,
    seed: int = 0,
) -> tuple[list[ForkSample], dict[str, Any]]:
    """Select whole battles with family/orientation coverage where possible."""

    groups = battle_groups(samples)
    available = len(groups)
    if count <= 0:
        raise ValueError("battle count must be positive")
    if count > available:
        return [], {
            "status": "unavailable",
            "requested_battles": int(count),
            "available_battles": int(available),
            "reason": "input artifact does not contain enough independent battles; collect new battles",
        }
    metadata: dict[str, dict[str, Any]] = {}
    for group_id, rows in groups.items():
        families = sorted({_family_id(row) for row in rows})
        orientations = sorted({_orientation(row) for row in rows})
        metadata[group_id] = {
            "families": families,
            "orientations": orientations,
            "digest": hashlib.sha256(f"{seed}:{group_id}".encode("utf-8")).hexdigest(),
        }
    remaining = set(groups)
    selected: list[str] = []
    family_counts: defaultdict[str, int] = defaultdict(int)
    orientation_counts: defaultdict[str, int] = defaultdict(int)
    while remaining and len(selected) < count:
        def score(group_id: str) -> tuple[int, int, int, str]:
            info = metadata[group_id]
            new_family = int(all(family_counts[family] > 0 for family in info["families"]))
            orientation_imbalance = sum(orientation_counts[side] for side in info["orientations"])
            family_load = sum(family_counts[family] for family in info["families"])
            return (new_family, orientation_imbalance, family_load, info["digest"])

        chosen = min(remaining, key=score)
        remaining.remove(chosen)
        selected.append(chosen)
        for family in metadata[chosen]["families"]:
            family_counts[family] += 1
        for side in metadata[chosen]["orientations"]:
            orientation_counts[side] += 1
    selected_rows = [row for group_id in selected for row in groups[group_id]]
    selected_rows.sort(key=lambda row: (battle_group_id(row), str(row.source_state_hash)))
    report = {
        "status": "available",
        "requested_battles": int(count),
        "available_battles": int(available),
        "selected_battles": selected,
        "selected_families": sorted({family for group_id in selected for family in metadata[group_id]["families"]}),
        "selected_orientations": sorted({side for group_id in selected for side in metadata[group_id]["orientations"]}),
        "family_counts": dict(sorted(family_counts.items())),
        "orientation_counts": dict(sorted(orientation_counts.items())),
    }
    return selected_rows, report


def _metric_bundle(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    metrics = evaluation.get("metrics") or {}
    battle = metrics.get("battle_macro") or {}
    q = battle.get("q") or {}
    policy = battle.get("policy") or {}
    paired = metrics.get("paired_q_minus_policy") or {}
    return {
        "rankable_groups": evaluation.get("rankable_groups"),
        "groups_scored": evaluation.get("groups_scored"),
        "q_best_action_regret": q.get("best_action_regret", metrics.get("best_action_regret")),
        "policy_best_action_regret": policy.get("best_action_regret"),
        "q_best_action_accuracy": q.get("best_action_accuracy", metrics.get("best_action_accuracy")),
        "policy_best_action_accuracy": policy.get("best_action_accuracy"),
        "q_spearman": q.get("within_state_spearman", metrics.get("within_state_spearman")),
        "policy_spearman": policy.get("within_state_spearman"),
        "paired_regret_battle_bootstrap_ci": (paired.get("battle_bootstrap_ci") or {}).get("best_action_regret"),
        "paired_regret_family_bootstrap_ci": (paired.get("family_bootstrap_ci") or {}).get("best_action_regret"),
    }


def _run_command(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
    log_path.write_text(
        "COMMAND: " + " ".join(command) + "\n\nSTDOUT:\n" + completed.stdout + "\nSTDERR:\n" + completed.stderr,
        encoding="utf-8",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {completed.returncode}; see {log_path}"
        )


def _train_and_evaluate(
    *,
    args: argparse.Namespace,
    scale_label: str,
    mode: str,
    seed: int,
    train_forks: Path,
    validation_forks: Path,
    arm_dir: Path,
) -> dict[str, Any]:
    arm_dir.mkdir(parents=True, exist_ok=True)
    heads = arm_dir / "q_heads.pt"
    train_report_path = arm_dir / "train_report.json"
    val_report_path = arm_dir / "validation_ranking_report.json"
    fit_report_path = arm_dir / "training_ranking_report.json"
    train_cmd = [
        sys.executable,
        str(ROOT / "scripts/train_counterfactual_q.py"),
        "--model",
        str(args.model),
        "--forks",
        str(train_forks),
        "--typed-vocab",
        str(args.typed_vocab),
        "--heads-out",
        str(heads),
        "--out",
        str(train_report_path),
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
        "--encoder-mode",
        mode,
        "--device",
        args.device,
    ]
    early_stop_patience = int(getattr(args, "early_stop_patience", 0) or 0)
    if early_stop_patience:
        train_cmd.extend(
            [
                "--early-stop-patience",
                str(early_stop_patience),
                "--early-stop-min-delta",
                str(float(getattr(args, "early_stop_min_delta", 1e-4))),
            ]
        )
    if args.policy_registry:
        train_cmd.extend(["--policy-registry", str(args.policy_registry)])
    if args.simulator_pin:
        train_cmd.extend(["--simulator-pin", str(args.simulator_pin)])
    _run_command(train_cmd, arm_dir / "train.log")

    def evaluate(forks: Path, output: Path, log_name: str) -> dict[str, Any]:
        command = [
            sys.executable,
            str(ROOT / "scripts/evaluate_counterfactual_ranking.py"),
            "--model",
            str(args.model),
            "--policy-model",
            str(args.model),
            "--heads",
            str(heads),
            "--forks",
            str(forks),
            "--typed-vocab",
            str(args.typed_vocab),
            "--bootstrap",
            str(args.bootstrap),
            "--seed",
            str(seed),
            "--device",
            args.device,
            "--out",
            str(output),
        ]
        if args.simulator_pin:
            command.extend(["--simulator-pin", str(args.simulator_pin)])
        _run_command(command, arm_dir / log_name)
        return json.loads(output.read_text(encoding="utf-8"))

    validation = evaluate(validation_forks, val_report_path, "validation.log")
    fit = evaluate(train_forks, fit_report_path, "training_evaluation.log")
    train_report = json.loads(train_report_path.read_text(encoding="utf-8"))
    return {
        "scale": scale_label,
        "mode": mode,
        "seed": int(seed),
        "status": "completed",
        "heads": str(heads),
        "train_report": str(train_report_path),
        "validation_report": str(val_report_path),
        "training_evaluation_report": str(fit_report_path),
        "updates": train_report.get("updates"),
        "epochs_completed": train_report.get("epochs_completed"),
        "stop_reason": train_report.get("stop_reason"),
        "epoch_losses": train_report.get("epoch_losses"),
        "early_stop_patience": train_report.get("early_stop_patience", 0),
        "train_encoder": train_report.get("train_encoder"),
        "trainable_model_parameter_count": train_report.get("trainable_model_parameter_count"),
        "training_fit": _metric_bundle(fit),
        "validation": _metric_bundle(validation),
    }


def _summary(arms: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode: dict[str, dict[str, Any]] = {}
    for mode in sorted({str(arm.get("mode")) for arm in arms}):
        mode_arms = [arm for arm in arms if arm.get("mode") == mode and arm.get("status") == "completed"]
        by_scale: dict[str, Any] = {}
        def scale_order(label: str) -> tuple[float, str]:
            token = str(label).lower()
            try:
                if token.endswith("%"):
                    return float(token[:-1]) / 100.0, token
                if token.endswith("x"):
                    return float(token[:-1]), token
                return float(token), token
            except ValueError:
                return float("inf"), token

        for scale in sorted({str(arm.get("scale")) for arm in mode_arms}, key=scale_order):
            values = [arm["validation"].get("q_best_action_regret") for arm in mode_arms if arm.get("scale") == scale]
            values = [float(value) for value in values if value is not None]
            by_scale[scale] = {
                "seed_count": len(values),
                "mean_validation_q_regret": sum(values) / len(values) if values else None,
                "seed_values": values,
            }
        ordered = [by_scale[key]["mean_validation_q_regret"] for key in by_scale if by_scale[key]["mean_validation_q_regret"] is not None]
        # Lower regret is better.  This is descriptive only; three points do
        # not establish a scaling law or a promotion decision.
        by_mode[mode] = {
            "by_scale": by_scale,
            "available_curve_nonincreasing_regret": all(left >= right for left, right in zip(ordered, ordered[1:])) if len(ordered) > 1 else None,
        }
    return by_mode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--train-forks", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--validation-forks", type=Path, default=DEFAULT_VALIDATION)
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--policy-registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--simulator-pin", type=Path, default=DEFAULT_PIN)
    parser.add_argument("--scales", default="25%,50%,100%,2x,4x")
    parser.add_argument("--modes", default="frozen,partial,joint")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--max-updates", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--ranking-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--selection-seed", type=int, default=0)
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
    if args.max_updates <= 0 or args.epochs <= 0:
        raise SystemExit("--max-updates and --epochs must be positive")
    scales = parse_scales(args.scales)
    modes = [item.strip().lower() for item in str(args.modes).split(",") if item.strip()]
    if not modes or any(item not in {"frozen", "partial", "joint"} for item in modes):
        raise SystemExit("--modes must contain only frozen, partial, and joint")
    try:
        seeds = [int(item.strip()) for item in str(args.seeds).split(",") if item.strip()]
    except ValueError as exc:
        raise SystemExit("--seeds must be comma-separated integers") from exc
    if not seeds:
        raise SystemExit("at least one seed is required")

    train_samples = load_jsonl(args.train_forks)
    validation_samples = load_jsonl(args.validation_forks)
    total_battles = len(battle_groups(train_samples))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    arms: list[dict[str, Any]] = []
    scale_reports: list[dict[str, Any]] = []
    for scale in scales:
        requested = max(1, int(round(total_battles * float(scale["factor"]))))
        selected, selection = select_battles(train_samples, requested, seed=args.selection_seed)
        scale_dir = args.out_dir / f"scale_{scale['label'].replace('%', 'pct').replace('.', '_')}"
        scale_dir.mkdir(parents=True, exist_ok=True)
        scale_record = {
            "label": scale["label"],
            "factor": scale["factor"],
            "requested_battles": requested,
            "available_battles": total_battles,
            "selection": selection,
            "independent_battle_unit": True,
            "validation_forks": str(args.validation_forks),
        }
        if selection.get("status") != "available":
            scale_record["status"] = "unavailable_requires_new_independent_battles"
            scale_record["reason"] = selection.get("reason")
            scale_reports.append(scale_record)
            continue
        subset_path = scale_dir / "train_forks.jsonl"
        write_jsonl(subset_path, selected)
        scale_record["status"] = "available"
        scale_record["train_forks"] = str(subset_path)
        scale_record["train_rows"] = len(selected)
        scale_record["train_battles"] = len({battle_group_id(row) for row in selected})
        scale_record["train_families"] = len({_family_id(row) for row in selected})
        if args.dry_run:
            scale_record["dry_run"] = True
            for mode in modes:
                for seed in seeds:
                    arms.append({"scale": scale["label"], "mode": mode, "seed": seed, "status": "not_run_dry_run"})
        else:
            for mode in modes:
                for seed in seeds:
                    arm_dir = scale_dir / mode / f"seed_{seed}"
                    print(f"[scaling] {scale['label']} {mode} seed {seed}", flush=True)
                    try:
                        arms.append(
                            _train_and_evaluate(
                                args=args,
                                scale_label=scale["label"],
                                mode=mode,
                                seed=seed,
                                train_forks=subset_path,
                                validation_forks=args.validation_forks,
                                arm_dir=arm_dir,
                            )
                        )
                    except Exception as exc:
                        arms.append({
                            "scale": scale["label"],
                            "mode": mode,
                            "seed": int(seed),
                            "status": "failed",
                            "error": repr(exc),
                            "arm_dir": str(arm_dir),
                        })
                        print(f"[scaling] failed: {exc}", file=sys.stderr, flush=True)
        scale_reports.append(scale_record)
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model),
        "train_forks": str(args.train_forks),
        "validation_forks": str(args.validation_forks),
        "typed_vocab": str(args.typed_vocab),
        "policy_registry": str(args.policy_registry) if args.policy_registry else None,
        "simulator_pin": str(args.simulator_pin) if args.simulator_pin else None,
        "modes": modes,
        "seeds": seeds,
        "epochs": args.epochs,
        "max_updates": args.max_updates,
        "learning_rate": args.lr,
        "ranking_weight": args.ranking_weight,
        "ranking_margin": args.ranking_margin,
        "bootstrap": args.bootstrap,
        "selection_seed": args.selection_seed,
        "available_independent_battles": total_battles,
        "available_validation_battles": len(battle_groups(validation_samples)),
        "scales": scale_reports,
        "arms": arms,
        "curve_summary": _summary(arms),
        "interpretation": "Training x-axis is independent source battles; 2x/4x are reported unavailable unless new battles are collected. Training-fit and held-out validation metrics are descriptive and do not authorize Q reranking/live play.",
        "status": "dry_run" if args.dry_run else ("completed" if all(arm.get("status") == "completed" for arm in arms if arm.get("status") != "not_run_dry_run") else "incomplete"),
    }
    out = args.out_dir / "scaling_curve_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "status": report["status"], "independent_battles": total_battles}, indent=2))
    if report["status"] == "incomplete":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
