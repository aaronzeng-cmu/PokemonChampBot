#!/usr/bin/env python3
"""Run a three-seed ordinary-move-only counterfactual-Q screen.

The hybrid policy contract is explicit: Q is trained and evaluated only on
ordinary move requests where both active slots choose moves.  Forced switches
and voluntary switch candidates are excluded from the Q surface and remain
under the untouched recovered V3a policy.  This is an offline diagnostic, not
a reranking or live-play integration.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.battle.move_order import decode_move_action_index  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    ForkSample,
    SimulatorPin,
    assert_artifact_simulator_pin,
    load_jsonl,
    write_jsonl,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pair(sample: ForkSample) -> tuple[int, int] | None:
    candidate = sample.candidate
    if candidate is None:
        return None
    return int(candidate.slot0), int(candidate.slot1)


def is_ordinary_move_sample(sample: ForkSample) -> bool:
    """True only for a two-move candidate on a non-forced move request."""

    source = sample.source
    pair = _pair(sample)
    if source is None or pair is None:
        return False
    if str(source.request_type or "") != "move":
        return False
    if any(bool(value) for value in source.force_switch or []):
        return False
    return pair[0] >= 7 and pair[1] >= 7


def filter_move_only(samples: list[ForkSample]) -> tuple[list[ForkSample], dict[str, Any]]:
    """Filter rows while retaining all source snapshots and provenance."""

    kept: list[ForkSample] = []
    excluded = Counter()
    all_sources: set[str] = set()
    kept_sources: set[str] = set()
    for sample in samples:
        if sample.source is not None:
            all_sources.add(sample.source_state_hash)
        pair = _pair(sample)
        source = sample.source
        if source is None:
            excluded["missing_source"] += 1
            continue
        if str(source.request_type or "") != "move":
            excluded["non_move_request"] += 1
            continue
        if any(bool(value) for value in source.force_switch or []):
            excluded["forced_switch"] += 1
            continue
        if pair is None:
            excluded["missing_candidate"] += 1
            continue
        if pair[0] < 7 or pair[1] < 7:
            excluded["switch_or_pass_candidate"] += 1
            continue
        kept.append(sample)
        kept_sources.add(sample.source_state_hash)
    source_counts = Counter(sample.source_state_hash for sample in kept)
    return kept, {
        "input_rows": len(samples),
        "kept_rows": len(kept),
        "input_source_states": len(all_sources),
        "kept_source_states": len(kept_sources),
        "sources_with_at_least_two_actions": sum(value >= 2 for value in source_counts.values()),
        "excluded_rows": dict(sorted(excluded.items())),
        "request_contract": "request_type=move, force_switch=[false,false], canonical slot0/slot1 >= 7",
    }


def _target_signature(pair: tuple[int, int]) -> str:
    labels: list[str] = []
    for action in pair:
        if action < 7:
            labels.append(f"nonmove:{action}")
            continue
        _slot, offset, _mega, _tera = decode_move_action_index(action)
        labels.append(f"{offset:+d}")
    return ",".join(labels)


def target_selection_metrics(evaluation: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize whether Q and V3a select the empirical target pattern."""

    groups = [group for group in evaluation.get("group_details") or [] if group.get("rankable")]
    q_hits = 0
    policy_hits = 0
    q_regret = []
    policy_regret = []
    target_counts: Counter[str] = Counter()
    for group in groups:
        details = [item for item in group.get("action_details") or [] if isinstance(item, Mapping)]
        if not details:
            continue
        def pair_for(item: Mapping[str, Any]) -> tuple[int, int]:
            candidate = item.get("candidate") or item.get("action") or {}
            return int(candidate.get("slot0", candidate.get("action_slot0"))), int(
                candidate.get("slot1", candidate.get("action_slot1"))
            )

        q = max(details, key=lambda item: float(item.get("q_score", float("-inf"))))
        policy = max(details, key=lambda item: float(item.get("policy_score", float("-inf"))))
        empirical = max(details, key=lambda item: float(item.get("empirical_return", float("-inf"))))
        empirical_target = _target_signature(pair_for(empirical))
        q_target = _target_signature(pair_for(q))
        policy_target = _target_signature(pair_for(policy))
        target_counts[empirical_target] += 1
        q_hits += int(q_target == empirical_target)
        policy_hits += int(policy_target == empirical_target)
        q_regret.append(float(empirical.get("empirical_return", 0.0)) - float(q.get("empirical_return", 0.0)))
        policy_regret.append(float(empirical.get("empirical_return", 0.0)) - float(policy.get("empirical_return", 0.0)))
    count = len(groups)
    return {
        "rankable_groups": count,
        "q_target_pattern_accuracy": q_hits / count if count else None,
        "policy_target_pattern_accuracy": policy_hits / count if count else None,
        "q_target_pattern_regret": sum(q_regret) / len(q_regret) if q_regret else None,
        "policy_target_pattern_regret": sum(policy_regret) / len(policy_regret) if policy_regret else None,
        "empirical_best_target_patterns": dict(sorted(target_counts.items())),
        "definition": "target offsets of the selected joint action; exact move identity remains part of the full ranking metric",
    }


def _run(command: list[str], *, log: Path) -> None:
    result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=False)
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        "COMMAND: " + " ".join(command) + "\n\nSTDOUT:\n" + (result.stdout or "") + "\nSTDERR:\n" + (result.stderr or ""),
        encoding="utf-8",
    )
    if result.returncode:
        raise RuntimeError(f"command failed ({result.returncode}); see {log}")


def _ints(spec: str) -> list[int]:
    values = [int(token.strip()) for token in str(spec).split(",") if token.strip()]
    if not values:
        raise ValueError("at least one seed is required")
    return list(dict.fromkeys(values))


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
    parser.add_argument("--encoder-mode", choices=("frozen", "partial", "joint"), default="joint")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--max-updates", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--ranking-weight", type=float, default=1.0)
    parser.add_argument("--ranking-margin", type=float, default=0.05)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    for name in (
        "model",
        "train_forks",
        "validation_forks",
        "typed_vocab",
        "policy_registry",
        "simulator_pin",
    ):
        path = Path(getattr(args, name)).resolve()
        if not path.is_file():
            raise SystemExit(f"required artifact not found: {path}")
        setattr(args, name, path)
    args.out_dir = args.out_dir.resolve()
    if min(args.epochs, args.max_updates, args.bootstrap) <= 0:
        raise SystemExit("epochs, max-updates, and bootstrap must be positive")
    try:
        seeds = _ints(args.seeds)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    train_samples = load_jsonl(args.train_forks)
    validation_samples = load_jsonl(args.validation_forks)
    pin = SimulatorPin.from_file(args.simulator_pin)
    assert_artifact_simulator_pin(train_samples, pin)
    assert_artifact_simulator_pin(validation_samples, pin)
    train_rows, train_filter = filter_move_only(train_samples)
    validation_rows, validation_filter = filter_move_only(validation_samples)
    if not train_rows or not validation_rows:
        raise SystemExit("move-only filtering produced no train or validation rows")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    filtered_train = args.out_dir / "train_move_only_forks.jsonl"
    filtered_validation = args.out_dir / "validation_move_only_forks.jsonl"
    write_jsonl(filtered_train, train_rows)
    write_jsonl(filtered_validation, validation_rows)
    arms: list[dict[str, Any]] = []
    for seed in seeds:
        arm_dir = args.out_dir / args.encoder_mode / f"seed_{seed}"
        arm_dir.mkdir(parents=True, exist_ok=True)
        heads = arm_dir / "q_heads.pt"
        train_report = arm_dir / "q_train_report.json"
        train_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "train_counterfactual_q.py"),
            "--model", str(args.model),
            "--forks", str(filtered_train),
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
            "--encoder-mode", args.encoder_mode,
            "--seed", str(seed),
            "--device", args.device,
        ]
        _run(train_cmd, log=arm_dir / "train.log")
        ranking_report = arm_dir / "q_ranking_report.json"
        eval_cmd = [
            sys.executable,
            str(ROOT / "scripts" / "evaluate_counterfactual_ranking.py"),
            "--model", str(args.model),
            "--policy-model", str(args.model),
            "--heads", str(heads),
            "--forks", str(filtered_validation),
            "--typed-vocab", str(args.typed_vocab),
            "--simulator-pin", str(args.simulator_pin),
            "--bootstrap", str(args.bootstrap),
            "--seed", str(seed),
            "--device", args.device,
            "--out", str(ranking_report),
        ]
        _run(eval_cmd, log=arm_dir / "evaluate.log")
        train_payload = json.loads(train_report.read_text(encoding="utf-8"))
        evaluation = json.loads(ranking_report.read_text(encoding="utf-8"))
        metrics = evaluation.get("metrics") or {}
        paired = metrics.get("paired_q_minus_policy") or {}
        battle = paired.get("battle_macro_means") or {}
        ci = paired.get("battle_bootstrap_ci") or {}
        arms.append(
            {
                "seed": seed,
                "mode": args.encoder_mode,
                "heads": str(heads),
                "train_report": str(train_report),
                "ranking_report": str(ranking_report),
                "updates": train_payload.get("updates"),
                "target_selection": target_selection_metrics(evaluation),
                "q_minus_policy": {
                    "battle_macro_regret": battle.get("best_action_regret"),
                    "battle_macro_accuracy": battle.get("best_action_accuracy"),
                    "regret_ci": ci.get("best_action_regret"),
                },
                "orientation": (metrics.get("stratified") or {}).get("orientation", {}),
                "opponent_policy": (metrics.get("opponent_policy_stratified") or {}).get("opponent_policy", {}),
            }
        )
    regret_values = [
        arm["q_minus_policy"]["battle_macro_regret"]
        for arm in arms
        if arm["q_minus_policy"].get("battle_macro_regret") is not None
    ]
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(args.model),
        "train_forks": str(args.train_forks),
        "validation_forks": str(args.validation_forks),
        "train_forks_sha256": _sha256(args.train_forks),
        "validation_forks_sha256": _sha256(args.validation_forks),
        "filtered_train": str(filtered_train),
        "filtered_validation": str(filtered_validation),
        "filtered_train_sha256": _sha256(filtered_train),
        "filtered_validation_sha256": _sha256(filtered_validation),
        "filter": {
            "train": train_filter,
            "validation": validation_filter,
        },
        "encoder_mode": args.encoder_mode,
        "seeds": seeds,
        "objective": {
            "authoritative_label": "terminal_win_rate",
            "q_surface": "ordinary two-move requests only",
            "forced_switch_policy": "untouched V3a",
            "voluntary_switch_policy": "untouched V3a",
            "promotion": "diagnostic screen only; no simulator reranking or live connection",
        },
        "simulator_pin": str(args.simulator_pin),
        "simulator_commit": pin.commit,
        "simulator_dist_sha256": pin.dist_sha256,
        "arms": arms,
        "summary": {
            "seed_count": len(arms),
            "seeds_with_regret_improvement": sum(float(value) < 0.0 for value in regret_values),
            "mean_battle_macro_regret_delta": sum(float(value) for value in regret_values) / len(regret_values)
            if regret_values
            else None,
        },
        "status": "completed",
    }
    out = args.out_dir / "move_only_q_report.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"out": str(out), "status": report["status"], "arms": len(arms), "summary": report["summary"]}, indent=2))


if __name__ == "__main__":
    main()
