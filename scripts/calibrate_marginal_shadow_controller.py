#!/usr/bin/env python3
"""Calibrate the selective marginal shadow controller on validation data.

This is an inference-only calibration utility.  It deliberately reads only a
non-sealed split and never changes a checkpoint, candidate lock, or holdout
artifact.  Each candidate is scored with the same V3a top-k surface used by
the live adapter; the validation transition utility is used only to estimate
whether a proposed override is safer than leaving the V3a choice in place.

The output contains the complete threshold grid, family-bootstrap uncertainty,
override rates, and a selected controller configuration.  The selected JSON
can be passed to ``--marginal-shadow-controller`` or copied into a reviewed
controller artifact after inspection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_marginal_reranker import (  # noqa: E402
    _assert_v3a_top1,
    _group_rows,
    _load_model,
    _source_split,
    _source_tokens,
)
from scripts.train_marginal_reranker import _predict  # noqa: E402
from src.doubles.battle.joint_action_scorer import JointActionSelection  # noqa: E402
from src.doubles.rl.dense_transition import dense_target_contract_hash, load_dense_artifact  # noqa: E402


DEFAULT_ARTIFACT = ROOT / "models/experiments/counterfactual_orientation_dense_full_v1/dense_v2"
DEFAULT_CHECKPOINT = ROOT / "models/experiments/deployable_marginal_selector_v1/marginal_utility_seed20260911.pt"
DEFAULT_V3A = ROOT / "models/experiments/bc_reg_mb_policy_v3a_pos_w1_5_typed_recovered.pt"
DEFAULT_VOCAB = ROOT / "config/datasets/reg_mb_typed_vocab_v2.json"
DEFAULT_OUT = ROOT / "models/experiments/deployable_marginal_selector_v1/marginal_shadow_gate_calibration.json"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _switch(pair: tuple[int, int]) -> bool:
    return 1 <= int(pair[0]) <= 6 or 1 <= int(pair[1]) <= 6


def _family_bootstrap(
    deltas: list[dict[str, Any]], *, seed: int, replicates: int
) -> dict[str, Any]:
    by_family: dict[str, list[float]] = defaultdict(list)
    for item in deltas:
        by_family[str(item["family_id"])].append(float(item["delta"]))
    family_values = {
        family: float(np.mean(values)) for family, values in by_family.items()
    }
    families = sorted(family_values)
    point = float(np.mean(list(family_values.values()))) if families else None
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(max(1, int(replicates))):
        if families:
            draws.append(
                float(np.mean([family_values[rng.choice(families)] for _ in families]))
            )
    return {
        "unit": "family_id",
        "clusters": len(families),
        "point": point,
        "ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
        },
        "replicates": int(replicates),
    }


def _score_calibration(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Return descriptive score/label calibration diagnostics.

    These are deliberately not promotion metrics: labels are one-step
    empirical utilities and the policy/marginal scores have different scales.
    Keeping the distributions in the report makes it possible to audit score
    saturation and rank-vs-value disagreement without selecting on a hidden
    validation statistic.
    """

    pairs = [
        (float(candidate["marginal_score"]), float(candidate["label"]))
        for record in records
        for candidate in record.get("candidates", [])
    ]
    policy_pairs = [
        (float(candidate["policy_score"]), float(candidate["label"]))
        for record in records
        for candidate in record.get("candidates", [])
    ]

    def summarize(values: list[tuple[float, float]]) -> dict[str, Any]:
        if not values:
            return {"count": 0, "mae": None, "rmse": None, "correlation": None}
        predicted = np.asarray([item[0] for item in values], dtype=np.float64)
        labels = np.asarray([item[1] for item in values], dtype=np.float64)
        errors = predicted - labels
        correlation = None
        if predicted.size > 1 and float(np.std(predicted)) > 1e-12 and float(np.std(labels)) > 1e-12:
            correlation = float(np.corrcoef(predicted, labels)[0, 1])
        return {
            "count": int(predicted.size),
            "mae": float(np.mean(np.abs(errors))),
            "rmse": float(np.sqrt(np.mean(errors * errors))),
            "correlation": correlation,
            "predicted_mean": float(np.mean(predicted)),
            "label_mean": float(np.mean(labels)),
            "predicted_p50": float(np.quantile(predicted, 0.5)),
            "label_p50": float(np.quantile(labels, 0.5)),
        }

    return {"marginal": summarize(pairs), "policy": summarize(policy_pairs)}


def _is_tactical(strata: set[str]) -> bool:
    # Validation artifacts do not contain the live tracker’s no-progress
    # streak.  Low-HP, endgame, and explicit no-progress rows are the only
    # observable calibration proxies; live no-progress flags are still honored
    # by MarginalShadowAdapter._tactical_trigger.
    return bool(
        strata
        & {
            "low_hp",
            "one_side_endgame",
            "mutual_endgame",
            "endgame",
            "no_progress",
        }
    )


def _score_sources(
    groups: list[list[Any]],
    sources: Mapping[str, Any],
    *,
    model: Any,
    checkpoint_payload: Mapping[str, Any],
    v3a: Any,
    device: str,
    batch_size: int,
    top_k: int,
) -> list[dict[str, Any]]:
    """Build a compact source/candidate table for all controller arms."""

    examples = [example for group in groups for example in group]
    predictions = _predict(
        model,
        examples,
        device,
        batch_size,
        labels_mean=float(checkpoint_payload.get("label_mean", 0.0)),
        labels_std=float(checkpoint_payload.get("label_std", 1.0)),
    )
    prediction_by_key: dict[tuple[str, tuple[int, int, str]], float] = {}
    example_by_key: dict[tuple[str, tuple[int, int, str]], Any] = {}
    offset = 0
    for group in groups:
        for index, example in enumerate(group):
            key = (example.source_state_hash, example.action_key)
            prediction_by_key[key] = float(predictions[offset + index])
            example_by_key[key] = example
        offset += len(group)

    records: list[dict[str, Any]] = []
    for group in groups:
        if not group:
            continue
        source_hash = str(group[0].source_state_hash)
        source = sources[source_hash]
        masks = {
            "slot_a": np.asarray(source.mask_slot0, dtype=bool),
            "slot_b": np.asarray(source.mask_slot1, dtype=bool),
        }
        roster = getattr(source, "roster_species", None)
        ranked = list(
            v3a.rank_joint_actions(
                _source_tokens(source), masks, top_k=max(2, int(top_k)), roster_species=roster
            )
        )
        if not ranked:
            continue
        baseline = tuple(int(value) for value in ranked[0].actions)
        candidate_by_pair: dict[tuple[int, int], Any] = {}
        for example in group:
            candidate_by_pair.setdefault(
                (int(example.action_key[0]), int(example.action_key[1])), example
            )
        candidates: list[dict[str, Any]] = []
        for item in ranked[: max(2, int(top_k))]:
            pair = (int(item.actions[0]), int(item.actions[1]))
            example = candidate_by_pair.get(pair)
            if example is None:
                continue
            key = (source_hash, example.action_key)
            candidates.append(
                {
                    "pair": list(pair),
                    "policy_score": float(item.score),
                    "marginal_score": float(prediction_by_key[key]),
                    "label": float(example.label),
                    "switch": _switch(pair),
                    "action_key": list(example.action_key),
                }
            )
        if not candidates or not any(tuple(row["pair"]) == baseline for row in candidates):
            # _assert_v3a_top1 already checks this globally; retaining the
            # explicit guard keeps this script fail-closed if its top-k surface
            # handling changes independently.
            raise ValueError(f"V3a top-1 is absent from source {source_hash}")
        strata = {
            str(value).casefold()
            for value in (getattr(source, "coverage_strata", ()) or ())
        }
        battle_id = str(source.battle_id or source.trajectory_id or source_hash)
        records.append(
            {
                "source_state_hash": source_hash,
                "battle_id": battle_id,
                "family_id": str(group[0].family_id),
                "orientation": str(source.agent_side),
                "orientation_pair_id": str(group[0].orientation_pair_id or ""),
                "baseline_pair": list(baseline),
                "strata": sorted(strata),
                "tactical": _is_tactical(strata),
                "candidates": candidates,
            }
        )
    # Override budgets are per battle.  A stable order makes the calibration
    # reproducible and avoids depending on JSONL insertion order.
    records.sort(
        key=lambda row: (
            row["battle_id"],
            row["orientation"],
            row["source_state_hash"],
        )
    )
    return records


def _evaluate_config(
    records: list[dict[str, Any]],
    *,
    min_gain: float,
    max_policy_margin: float,
    residual_beta: float,
    tactical_only: bool,
    max_overrides: int,
    seed: int,
    bootstrap_replicates: int,
    minimum_validation_overrides: int,
    minimum_validation_families: int,
) -> dict[str, Any]:
    by_battle: dict[str, int] = defaultdict(int)
    deltas: list[dict[str, Any]] = []
    overrides = 0
    eligible = 0
    tactical_rows = 0
    changed_tactical = 0
    for record in records:
        candidates = record["candidates"]
        baseline_index = next(
            index
            for index, row in enumerate(candidates)
            if row["pair"] == record["baseline_pair"]
        )
        baseline_row = candidates[baseline_index]
        policy_scores = np.asarray([row["policy_score"] for row in candidates], dtype=np.float64)
        marginal_scores = np.asarray([row["marginal_score"] for row in candidates], dtype=np.float64)
        normalized = (marginal_scores - float(np.mean(marginal_scores))) / max(
            float(np.std(marginal_scores)), 1e-6
        )
        residual = policy_scores + float(residual_beta) * normalized
        baseline_residual = float(residual[baseline_index])
        baseline_margin = (
            float(policy_scores[0] - policy_scores[1])
            if len(policy_scores) > 1
            else float("inf")
        )
        alternative_indices = [
            index
            for index, row in enumerate(candidates)
            if index != baseline_index
            and not row["switch"]
            and float(row["marginal_score"] - baseline_row["marginal_score"]) >= float(min_gain)
        ]
        if any(not row["switch"] for row in candidates):
            eligible += 1
        if record["tactical"]:
            tactical_rows += 1
        selected_index = baseline_index
        if (
            alternative_indices
            and baseline_margin <= float(max_policy_margin)
            and (not tactical_only or record["tactical"])
            and by_battle[record["battle_id"]] < int(max_overrides)
        ):
            candidate_index = max(
                alternative_indices,
                key=lambda index: (
                    float(residual[index]),
                    float(marginal_scores[index]),
                    -int(candidates[index]["pair"][0]),
                    -int(candidates[index]["pair"][1]),
                ),
            )
            if float(residual[candidate_index]) > baseline_residual:
                selected_index = candidate_index
                by_battle[record["battle_id"]] += 1
                overrides += 1
                if record["tactical"]:
                    changed_tactical += 1
        best_label = max(float(row["label"]) for row in candidates)
        baseline_regret = best_label - float(baseline_row["label"])
        selected_regret = best_label - float(candidates[selected_index]["label"])
        deltas.append(
            {
                "family_id": record["family_id"],
                "battle_id": record["battle_id"],
                "orientation": record["orientation"],
                "source_state_hash": record["source_state_hash"],
                "baseline_regret": baseline_regret,
                "selected_regret": selected_regret,
                "delta": selected_regret - baseline_regret,
                "changed": selected_index != baseline_index,
                "tactical": record["tactical"],
            }
        )
    family = _family_bootstrap(
        deltas, seed=seed, replicates=bootstrap_replicates
    )
    mean_delta = float(np.mean([row["delta"] for row in deltas])) if deltas else None
    override_deltas = [row for row in deltas if bool(row["changed"])]
    override_families = sorted({str(row["family_id"]) for row in override_deltas})
    override_values = [float(row["delta"]) for row in override_deltas]
    override_benefits = sum(value < 0 for value in override_values)
    override_regressions = sum(value > 0 for value in override_values)
    return {
        "config": {
            "min_marginal_gain": float(min_gain),
            "max_v3a_policy_margin": float(max_policy_margin),
            "residual_beta": float(residual_beta),
            "low_enemy_hp_threshold": 0.35,
            "no_progress_streak": 2,
            "tactical_only": bool(tactical_only),
            "max_overrides_per_battle": int(max_overrides),
        },
        "sources": len(deltas),
        "families": len({row["family_id"] for row in deltas}),
        "eligible_ordinary_sources": eligible,
        "override_count": overrides,
        "override_rate": overrides / max(1, eligible),
        "families_with_overrides": len(override_families),
        "override_family_ids": override_families,
        "support_requirements": {
            "minimum_validation_overrides": int(minimum_validation_overrides),
            "minimum_validation_families": int(minimum_validation_families),
        },
        "support_eligible": bool(
            overrides >= int(minimum_validation_overrides)
            and len(override_families) >= int(minimum_validation_families)
        ),
        "conditional_override_benefit": {
            "rows": len(override_deltas),
            "mean_delta": float(np.mean(override_values)) if override_values else None,
            "improvement_count": int(override_benefits),
            "regression_count": int(override_regressions),
            "improvement_rate": override_benefits / len(override_values) if override_values else None,
            "regression_rate": override_regressions / len(override_values) if override_values else None,
        },
        "score_calibration": _score_calibration(records),
        "tactical_sources": tactical_rows,
        "tactical_overrides": changed_tactical,
        "state_weighted_delta": mean_delta,
        "family_bootstrap": family,
        "deltas": deltas,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_ARTIFACT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--v3a-checkpoint", type=Path, default=DEFAULT_V3A)
    parser.add_argument("--typed-vocab", type=Path, default=DEFAULT_VOCAB)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--policies", default="bc_v3a_typed_recovered,opponent:max-damage-v1")
    parser.add_argument("--policy-weights", default="0.5,0.5")
    parser.add_argument("--top-k", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260912)
    parser.add_argument(
        "--min-validation-overrides",
        type=int,
        default=20,
        help="Minimum validation overrides required before a controller is supported",
    )
    parser.add_argument(
        "--min-validation-families",
        type=int,
        default=10,
        help="Minimum distinct validation families containing overrides",
    )
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--write-controller",
        type=Path,
        default=None,
        help="Also write the selected validation-calibrated controller JSON",
    )
    args = parser.parse_args()
    if args.min_validation_overrides <= 0 or args.min_validation_families <= 0:
        raise SystemExit("minimum validation support counts must be positive")
    for name in ("artifact", "checkpoint", "v3a_checkpoint", "typed_vocab", "out"):
        setattr(args, name, getattr(args, name).resolve())
    if args.write_controller is not None:
        args.write_controller = args.write_controller.resolve()
    for path in (args.checkpoint, args.v3a_checkpoint, args.typed_vocab):
        if not path.is_file():
            raise SystemExit(f"required file not found: {path}")
    os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab)
    os.environ["POKEMON_MECHANICS_ENCODING"] = "1"
    manifest, sources, transitions = load_dense_artifact(args.artifact)
    if manifest.get("target_contract_sha256") != dense_target_contract_hash():
        raise SystemExit("dense artifact target contract mismatch")
    transitions = [
        row
        for row in transitions
        if _source_split(sources[row.source_state_hash]) == args.split
    ]
    policies = tuple(value.strip() for value in str(args.policies).split(",") if value.strip())
    weights_list = [float(value.strip()) for value in str(args.policy_weights).split(",") if value.strip()]
    if len(policies) != len(weights_list):
        raise SystemExit("--policy-weights must have one value per --policies entry")
    groups, grouping = _group_rows(
        transitions,
        sources,
        policies=policies,
        policy_weights=dict(zip(policies, weights_list)),
        require_all_policies=True,
    )
    if not groups:
        raise SystemExit(f"no complete source/action groups in split={args.split}")
    model, checkpoint_payload = _load_model(args.checkpoint, args.device)
    v3a = __import__("src.cv_bridge.bc_policy", fromlist=["BCPolicy"]).BCPolicy(
        args.v3a_checkpoint, device=args.device
    )
    assertion, _ = _assert_v3a_top1(
        groups,
        sources,
        checkpoint=args.v3a_checkpoint,
        typed_vocab=args.typed_vocab,
        device=args.device,
    )
    records = _score_sources(
        groups,
        sources,
        model=model,
        checkpoint_payload=checkpoint_payload,
        v3a=v3a,
        device=args.device,
        batch_size=args.batch_size,
        top_k=args.top_k,
    )
    grid: list[dict[str, Any]] = []
    for min_gain in (0.2, 0.3, 0.4, 0.5, 0.6):
        for policy_margin in (0.15, 0.25, 0.35, 0.5):
            for beta in (0.1, 0.25, 0.4):
                for max_overrides in (1, 2):
                    grid.append(
                        _evaluate_config(
                            records,
                            min_gain=min_gain,
                            max_policy_margin=policy_margin,
                            residual_beta=beta,
                            tactical_only=True,
                            max_overrides=max_overrides,
                            seed=args.seed,
                            bootstrap_replicates=args.bootstrap_replicates,
                            minimum_validation_overrides=args.min_validation_overrides,
                            minimum_validation_families=args.min_validation_families,
                        )
                    )
    # Only a controller with enough independently supported validation events
    # can be selected.  If none qualifies, retain the least-risk selective
    # configuration for diagnostics but mark it unsupported; the live adapter
    # will expose its ungated suggestions and fail closed on overrides.
    selective = [row for row in grid if row["override_rate"] <= 0.10]
    supported = [row for row in selective if row["support_eligible"]]
    pool = supported or selective or grid
    selected = min(
        pool,
        key=lambda row: (
            float(row["family_bootstrap"]["ci95"]["upper"]),
            float(row["state_weighted_delta"]),
            int(row["override_count"]),
            float(row["config"]["min_marginal_gain"]),
        ),
    )
    selection_supported = bool(supported)
    selection_status = "supported" if selection_supported else "insufficient_support"
    report = {
        "schema_version": 1,
        "artifact_kind": "marginal_shadow_controller_calibration",
        "calibration_split": args.split,
        "calibration_note": "Validation-only; sealed holdout is not read or used.",
        "artifact": str(args.artifact),
        "artifact_manifest_sha256": _sha256(args.artifact if args.artifact.is_file() else args.artifact / "manifest.json"),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "v3a_checkpoint": str(args.v3a_checkpoint),
        "v3a_checkpoint_sha256": _sha256(args.v3a_checkpoint),
        "typed_vocab": str(args.typed_vocab),
        "typed_vocab_sha256": _sha256(args.typed_vocab),
        "target_contract_sha256": dense_target_contract_hash(),
        "policies": list(policies),
        "policy_weights": dict(zip(policies, weights_list)),
        "top_k": int(args.top_k),
        "grouping": grouping,
        "v3a_top1_assertion": assertion,
        "sources_scored": len(records),
        "families_scored": len({row["family_id"] for row in records}),
        "grid_size": len(grid),
        "selected": {
            **selected,
            "support_status": selection_status,
            "selection_rule": "lowest family-bootstrap upper bound among <=10% override-rate arms meeting minimum validation support; no holdout tuning",
        },
        "support_requirements": {
            "minimum_validation_overrides": int(args.min_validation_overrides),
            "minimum_validation_families": int(args.min_validation_families),
            "selected_support_status": selection_status,
        },
        "arms": [
            {key: value for key, value in row.items() if key != "deltas"}
            for row in grid
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.write_controller is not None:
        config = {
            "schema_version": 1,
            "artifact_kind": "marginal_shadow_controller",
            "calibration_split": args.split,
            "calibration_note": "Validation-only controller calibration; sealed holdout is not used.",
            "calibration_report": str(args.out),
            "calibration_report_sha256": _sha256(args.out),
            "calibration_artifact_manifest_sha256": report["artifact_manifest_sha256"],
            "selector_checkpoint_sha256": report["checkpoint_sha256"],
            "v3a_checkpoint_sha256": report["v3a_checkpoint_sha256"],
            "support_status": selection_status,
            "support_requirements": report["support_requirements"],
            "support_observed": {
                "validation_overrides": int(selected["override_count"]),
                "validation_families": int(selected["families_with_overrides"]),
            },
            "gates": selected["config"],
        }
        args.write_controller.parent.mkdir(parents=True, exist_ok=True)
        args.write_controller.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "controller": str(args.write_controller) if args.write_controller else None,
                "sources": len(records),
                "families": len({row["family_id"] for row in records}),
                "grid_size": len(grid),
                "selected": selected["config"],
                "support_status": selection_status,
                "support_eligible": selection_supported,
                "support_observed": {
                    "validation_overrides": selected["override_count"],
                    "validation_families": selected["families_with_overrides"],
                },
                "selected_override_rate": selected["override_rate"],
                "selected_family_ci95": selected["family_bootstrap"]["ci95"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
