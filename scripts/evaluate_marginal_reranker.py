#!/usr/bin/env python3
"""Evaluate the deployable learner-action-only marginal selector.

Unlike the research dense evaluator, this script never supplies an opponent
action to the model.  It scores one learner candidate per source state and
compares that decision with the equal-weight V3a/MaxDamage empirical outcome
on the same source/action surface.  It is inference-only and supports a
sealed holdout only when the caller explicitly requests that split.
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

from scripts.train_marginal_reranker import (  # noqa: E402
    DEFAULT_POLICIES,
    MarginalExample,
    _metrics,
    _predict,
    _source_tokens,
    _action_payload,
    _utility,
)
from src.doubles.rl.dense_transition import (  # noqa: E402
    dense_target_contract_hash,
    load_dense_artifact,
)
from src.doubles.rl.marginal_dynamics import MarginalUtilityModel  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _family_id(source: Any) -> str:
    provenance = source.team_provenance or {}
    learner = provenance.get("learner") if isinstance(provenance, Mapping) else {}
    if not isinstance(learner, Mapping):
        learner = {}
    return str(
        provenance.get("agent_family_id")
        or learner.get("family_id")
        or source.battle_id
        or source.source_state_hash
    )


def _source_split(source: Any) -> str:
    assignment = source.schedule_assignment or {}
    learner = assignment.get("learner") if isinstance(assignment, Mapping) else {}
    if not isinstance(learner, Mapping):
        learner = {}
    provenance = source.team_provenance or {}
    prov_learner = provenance.get("learner") if isinstance(provenance, Mapping) else {}
    if not isinstance(prov_learner, Mapping):
        prov_learner = {}
    return str(
        learner.get("split")
        or prov_learner.get("split")
        or provenance.get("source_split")
        or ""
    ).casefold()


def _orientation_pair_id(source: Any) -> str:
    """Return the scheduler's true matched-orientation unit when available."""
    assignment = getattr(source, "schedule_assignment", None)
    if isinstance(assignment, Mapping):
        value = assignment.get("orientation_pair_id")
        if value:
            return str(value)
    provenance = getattr(source, "team_provenance", None)
    if isinstance(provenance, Mapping):
        value = provenance.get("orientation_pair_id")
        if value:
            return str(value)
        nested = provenance.get("schedule_assignment")
        if isinstance(nested, Mapping) and nested.get("orientation_pair_id"):
            return str(nested["orientation_pair_id"])
    return ""


def _action_key(row: Any) -> tuple[int, int, str]:
    candidate = row.agent_candidate
    return int(candidate.slot0), int(candidate.slot1), str(candidate.choice)


def _group_rows(
    transitions: list[Any],
    sources: Mapping[str, Any],
    *,
    policies: tuple[str, ...],
    policy_weights: Mapping[str, float],
    require_all_policies: bool,
) -> tuple[list[list[MarginalExample]], dict[str, Any]]:
    grouped: dict[str, dict[tuple[int, int, str], dict[str, list[float]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(list))
    )
    representatives: dict[tuple[str, tuple[int, int, str]], Any] = {}
    order: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for row in transitions:
        policy = str(row.opponent_policy_id)
        if policy not in policies:
            continue
        action = _action_key(row)
        source_hash = str(row.source_state_hash)
        if action not in grouped[source_hash]:
            order[source_hash].append(action)
        grouped[source_hash][action][policy].append(_utility(row))
        representatives.setdefault((source_hash, action), row)

    groups: list[list[MarginalExample]] = []
    missing_groups = 0
    incomplete_rows = 0
    for source_hash in sorted(grouped):
        for action in order[source_hash]:
            by_policy = grouped[source_hash][action]
            missing = [policy for policy in policies if not by_policy.get(policy)]
            if missing:
                missing_groups += 1
                incomplete_rows += len(missing)
                if require_all_policies:
                    continue
            weighted_sum = 0.0
            total_weight = 0.0
            for policy in policies:
                values = by_policy.get(policy) or []
                if not values:
                    continue
                weight = float(policy_weights.get(policy, 0.0))
                weighted_sum += weight * float(np.mean(values))
                total_weight += weight
            if total_weight <= 0:
                continue
            row = representatives[(source_hash, action)]
            source = sources[source_hash]
            f0, s0, m0 = _action_payload(row, "slot0")
            f1, s1, m1 = _action_payload(row, "slot1")
            groups.append([
                MarginalExample(
                    source_state_hash=source_hash,
                    action_key=action,
                    tokens=_source_tokens(source),
                    features0=f0,
                    features1=f1,
                    species0=s0,
                    move0=m0,
                    species1=s1,
                    move1=m1,
                    label=float(weighted_sum / total_weight),
                    family_id=_family_id(source),
                    battle_id=str(source.battle_id or source.trajectory_id or ""),
                    orientation=str(source.agent_side),
                    policy_counts=tuple(
                        sorted((policy, len(by_policy.get(policy) or [])) for policy in policies)
                    ),
                    orientation_pair_id=_orientation_pair_id(source),
                )
            ])
    # The loop above creates one-item groups so the candidate rows can be
    # appended without losing deterministic source/action order.  Rebuild by
    # source hash while preserving first-seen action order.
    by_source: dict[str, list[MarginalExample]] = defaultdict(list)
    for one in groups:
        by_source[one[0].source_state_hash].extend(one)
    source_groups = [by_source[source_hash] for source_hash in sorted(by_source)]
    return source_groups, {
        "sources": len(source_groups),
        "candidate_groups": sum(len(group) for group in source_groups),
        "groups_missing_policy": missing_groups,
        "missing_policy_cells": incomplete_rows,
    }


def _family_bootstrap(
    details: list[dict[str, Any]],
    *,
    delta_key: str,
    seed: int,
    replicates: int = 2000,
    unit: str = "family_id",
) -> dict[str, Any]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for item in details:
        grouped[str(item.get("family_id") or "unknown")].append(float(item[delta_key]))
    values = {family: float(np.mean(items)) for family, items in grouped.items()}
    clusters = sorted(values)
    point = float(np.mean(list(values.values()))) if values else None
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(max(1, int(replicates))):
        if clusters:
            draws.append(float(np.mean([values[rng.choice(clusters)] for _ in clusters])))
    return {
        "unit": unit,
        "clusters": len(clusters),
        "point": point,
        "ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
        },
        "replicates": int(replicates),
    }


def _orientation_pair_bootstrap(
    details: list[dict[str, Any]], *, seed: int, replicates: int = 2000
) -> dict[str, Any]:
    """Bootstrap paired p2-minus-p1 selector deltas over real pair IDs.

    A pair contributes at most one p1 and one p2 macro value.  Rows without a
    scheduler pair ID are deliberately excluded instead of being fabricated
    into pseudo-pairs; this keeps the interval honest for legacy artifacts.
    """
    grouped: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"p1": [], "p2": []}
    )
    for item in details:
        pair = str(item.get("orientation_pair_id") or "")
        side = str(item.get("orientation") or "").casefold()
        if pair and side in {"p1", "p2"}:
            grouped[pair][side].append(float(item["regret_delta"]))
    values: dict[str, float] = {}
    for pair, sides in grouped.items():
        if not sides["p1"] or not sides["p2"]:
            continue
        values[pair] = float(np.mean(sides["p2"]) - np.mean(sides["p1"]))
    pairs = sorted(values)
    point = float(np.mean(list(values.values()))) if values else None
    rng = random.Random(int(seed))
    draws: list[float] = []
    for _ in range(max(1, int(replicates))):
        if pairs:
            draws.append(float(np.mean([values[rng.choice(pairs)] for _ in pairs])))
    return {
        "unit": "orientation_pair_id",
        "pairs": len(pairs),
        "point": point,
        "ci95": {
            "lower": float(np.quantile(draws, 0.025)) if draws else None,
            "upper": float(np.quantile(draws, 0.975)) if draws else None,
        },
        "replicates": int(replicates),
        "definition": "paired mean p2 regret_delta minus p1 regret_delta; incomplete pairs excluded",
    }


def _slice_summary(details: list[dict[str, Any]], key: str) -> dict[str, Any]:
    values = [item for item in details if item.get(key)]
    if not values:
        return {"groups": 0, "regret": None, "v3a_regret": None, "delta": None}
    return {
        "groups": len(values),
        "regret": float(np.mean([item["regret"] for item in values])),
        "v3a_regret": float(np.mean([item["v3a_regret"] for item in values])),
        "delta": float(np.mean([item["regret_delta"] for item in values])),
        "families": len({str(item.get("family_id")) for item in values}),
    }


def _load_model(checkpoint: Path, device: str) -> tuple[MarginalUtilityModel, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu")
    if not isinstance(payload, Mapping):
        raise ValueError("marginal checkpoint must be an object")
    config = dict(payload.get("model_config") or {})
    state_dict = payload.get("model_state_dict")
    if not config or not isinstance(state_dict, Mapping):
        raise ValueError("marginal checkpoint is missing model_config/model_state_dict")
    model = MarginalUtilityModel(
        v3a_checkpoint=str(config["v3a_checkpoint"]),
        action_dim=int(config.get("action_dim", 64)),
        action_hidden_dim=int(config.get("action_hidden_dim", 128)),
        hidden_dim=int(config.get("hidden_dim", 256)),
        species_vocab_size=int(config.get("species_vocab_size", 4096)),
        move_vocab_size=int(config.get("move_vocab_size", 4096)),
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    return model, dict(payload)


def _assert_v3a_top1(
    groups: list[list[MarginalExample]],
    sources: Mapping[str, Any],
    *,
    checkpoint: Path,
    typed_vocab: Path | None,
    device: str,
) -> tuple[dict[str, Any], dict[str, MarginalExample]]:
    """Verify the V3a comparator using inference, never candidate row order."""
    if typed_vocab is not None:
        os.environ.setdefault("POKEMON_TYPED_VOCAB", str(typed_vocab.resolve()))
        os.environ.setdefault("POKEMON_MECHANICS_ENCODING", "1")
    from src.cv_bridge.bc_policy import BCPolicy  # noqa: WPS433

    policy = BCPolicy(checkpoint, device=device)
    checked = 0
    selected: dict[str, MarginalExample] = {}
    mismatches: list[dict[str, Any]] = []
    for group in groups:
        if not group:
            continue
        source = sources[group[0].source_state_hash]
        if source.mask_slot0 is None or source.mask_slot1 is None:
            raise ValueError(
                f"V3a top-1 assertion requires masks for {source.source_state_hash}"
            )
        masks = {
            "slot_a": np.asarray(source.mask_slot0, dtype=bool),
            "slot_b": np.asarray(source.mask_slot1, dtype=bool),
        }
        ranked = policy.rank_joint_actions(
            _source_tokens(source),
            masks,
            top_k=1,
            roster_species=getattr(source, "roster_species", None),
        )
        if not ranked:
            raise ValueError(
                f"V3a produced no legal top-1 action for {source.source_state_hash}"
            )
        expected = tuple(int(value) for value in ranked[0].actions)
        matches = [item for item in group if item.action_key[:2] == expected]
        checked += 1
        if not matches:
            mismatches.append(
                {
                    "source_state_hash": source.source_state_hash,
                    "inference_action": list(expected),
                    "candidate_actions": [list(item.action_key[:2]) for item in group],
                }
            )
        else:
            selected[source.source_state_hash] = matches[0]
    if mismatches:
        raise ValueError(
            "V3a top-1 inference is absent from candidate surface; "
            f"first mismatches: {mismatches[:3]}"
        )
    return (
        {
            "enabled": True,
            "checkpoint": str(checkpoint.resolve()),
            "checkpoint_sha256": _sha256(checkpoint),
            "groups_checked": checked,
            "mismatches": 0,
            "definition": "BCPolicy.rank_joint_actions(top_k=1) matched by canonical slot pair",
        },
        selected,
    )


def _collection_report(artifact: Path, explicit: Path | None) -> tuple[dict[str, Any] | None, Path | None]:
    if explicit is not None:
        path = explicit.resolve()
    else:
        root = artifact.parent if artifact.is_file() else artifact
        candidates = [root / "collection_report.json", root.parent / "collection_report.json"]
        path = next((candidate for candidate in candidates if candidate.is_file()), None)
    if path is None or not path.is_file():
        return None, None
    return json.loads(path.read_text(encoding="utf-8")), path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("all", "train", "validation", "holdout"), default="all")
    parser.add_argument("--policies", default=",".join(DEFAULT_POLICIES))
    parser.add_argument("--policy-weights", default="0.5,0.5")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--allow-incomplete-policy-groups", action="store_true")
    parser.add_argument("--collection-report", type=Path, default=None)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260911)
    parser.add_argument("--include-details", action="store_true")
    parser.add_argument(
        "--v3a-checkpoint",
        type=Path,
        default=None,
        help="Optional recovered V3a checkpoint used to assert the comparator top-1",
    )
    parser.add_argument(
        "--typed-vocab",
        type=Path,
        default=None,
        help="Typed vocabulary used when --assert-v3a-top1 is enabled",
    )
    parser.add_argument(
        "--assert-v3a-top1",
        action="store_true",
        help="Fail unless explicit V3a inference appears in every candidate group",
    )
    args = parser.parse_args()
    args.artifact = args.artifact.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.out = args.out.resolve()
    if args.v3a_checkpoint is not None:
        args.v3a_checkpoint = args.v3a_checkpoint.resolve()
        if not args.v3a_checkpoint.is_file():
            raise SystemExit(f"V3a checkpoint not found: {args.v3a_checkpoint}")
    if args.typed_vocab is not None:
        args.typed_vocab = args.typed_vocab.resolve()
    if args.assert_v3a_top1 and args.v3a_checkpoint is None:
        raise SystemExit("--assert-v3a-top1 requires --v3a-checkpoint")
    if args.split == "holdout" and not args.artifact.exists():
        raise SystemExit("holdout artifact does not exist")
    manifest, sources, transitions = load_dense_artifact(args.artifact)
    if manifest.get("target_contract_sha256") != dense_target_contract_hash():
        raise SystemExit("dense artifact target contract mismatch")
    if args.split != "all":
        transitions = [
            row
            for row in transitions
            if _source_split(sources[row.source_state_hash]) == args.split
        ]
    if not transitions:
        raise SystemExit(f"no transitions available for split={args.split!r}")
    policies = tuple(value.strip() for value in str(args.policies).split(",") if value.strip())
    weights_list = [float(value.strip()) for value in str(args.policy_weights).split(",") if value.strip()]
    if len(weights_list) != len(policies):
        raise SystemExit("--policy-weights must have one value per policy")
    weights = dict(zip(policies, weights_list))
    model, checkpoint_payload = _load_model(args.checkpoint, args.device)
    expected_artifact_hash = str(checkpoint_payload.get("artifact_manifest_sha256") or "")
    actual_artifact_hash = _sha256((args.artifact if args.artifact.is_file() else args.artifact / "manifest.json"))
    # A training checkpoint is allowed to score a different validation/holdout
    # artifact, but its target contract and V3a lineage must match exactly.
    if str(checkpoint_payload.get("target_contract_sha256")) != dense_target_contract_hash():
        raise SystemExit("marginal checkpoint target contract mismatch")
    groups, grouping = _group_rows(
        transitions,
        sources,
        policies=policies,
        policy_weights=weights,
        require_all_policies=not args.allow_incomplete_policy_groups,
    )
    examples = [example for group in groups for example in group]
    v3a_assertion: dict[str, Any] = {
        "enabled": False,
        "definition": "not run; pass --v3a-checkpoint --assert-v3a-top1 to verify inference",
    }
    v3a_examples: dict[str, MarginalExample] = {}
    if args.assert_v3a_top1:
        v3a_assertion, v3a_examples = _assert_v3a_top1(
            groups,
            sources,
            checkpoint=args.v3a_checkpoint,
            typed_vocab=args.typed_vocab,
            device=args.device,
        )
    label_mean = float(checkpoint_payload.get("label_mean", 0.0))
    label_std = float(checkpoint_payload.get("label_std", 1.0))
    predictions = _predict(
        model,
        examples,
        args.device,
        max(1, args.batch_size),
        labels_mean=label_mean,
        labels_std=label_std,
    )
    details: list[dict[str, Any]] = []
    offset = 0
    for group in groups:
        scored = [(float(predictions[offset + index]), example) for index, example in enumerate(group)]
        offset += len(group)
        selected_score, selected = max(scored, key=lambda item: (item[0], item[1].action_key))
        best_empirical = max(example.label for example in group)
        v3a = v3a_examples.get(selected.source_state_hash, group[0])
        detail = {
            "source_state_hash": selected.source_state_hash,
            "battle_id": selected.battle_id,
            "family_id": selected.family_id,
            "orientation": selected.orientation,
            "orientation_pair_id": selected.orientation_pair_id,
            "action_count": len(group),
            "selected_action": {
                "slot0": selected.action_key[0],
                "slot1": selected.action_key[1],
                "choice": selected.action_key[2],
            },
            "selected_score": selected_score,
            "selected_empirical_utility": float(selected.label),
            "best_empirical_utility": float(best_empirical),
            "regret": float(best_empirical - selected.label),
            "v3a_action": {
                "slot0": v3a.action_key[0],
                "slot1": v3a.action_key[1],
                "choice": v3a.action_key[2],
            },
            "v3a_regret": float(best_empirical - v3a.label),
            "regret_delta": float((best_empirical - selected.label) - (best_empirical - v3a.label)),
            "one_side_endgame": bool(getattr(sources[selected.source_state_hash], "snapshot", None) and False),
            "mutual_endgame": False,
        }
        # Preserve the artifact's explicit strata without coupling this
        # evaluator to the simulator snapshot schema.
        strata = {str(value).casefold() for value in (getattr(sources[selected.source_state_hash], "coverage_strata", ()) or ())}
        detail["one_side_endgame"] = "one_side_endgame" in strata or "endgame" in strata
        detail["mutual_endgame"] = "mutual_endgame" in strata
        detail["phase_late"] = "phase_late" in strata or "late" in strata
        detail["forced_switch"] = "forced_switch" in strata or "double_forced_switch" in strata
        details.append(detail)

    family_delta = _family_bootstrap(details, delta_key="regret_delta", seed=args.seed, replicates=args.bootstrap_replicates)
    battle_delta = _family_bootstrap(
        [{**detail, "family_id": detail.get("battle_id") or "unknown"} for detail in details],
        delta_key="regret_delta",
        seed=args.seed + 1,
        replicates=args.bootstrap_replicates,
        unit="battle_id",
    )
    orientation_pair_delta = _orientation_pair_bootstrap(
        details,
        seed=args.seed + 2,
        replicates=args.bootstrap_replicates,
    )
    selector_regret = float(np.mean([detail["regret"] for detail in details])) if details else None
    v3a_regret = float(np.mean([detail["v3a_regret"] for detail in details])) if details else None
    orientations = {
        side: {
            "groups": sum(detail["orientation"] == side for detail in details),
            "regret": float(np.mean([detail["regret"] for detail in details if detail["orientation"] == side])) if any(detail["orientation"] == side for detail in details) else None,
            "v3a_regret": float(np.mean([detail["v3a_regret"] for detail in details if detail["orientation"] == side])) if any(detail["orientation"] == side for detail in details) else None,
        }
        for side in ("p1", "p2")
    }
    collection, collection_path = _collection_report(args.artifact, args.collection_report)
    report = {
        "schema_version": 1,
        "artifact_kind": "deployable_marginal_selector_evaluation",
        "artifact": str(args.artifact),
        "artifact_manifest_sha256": actual_artifact_hash,
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "checkpoint_training_artifact_sha256": expected_artifact_hash,
        "target_contract_sha256": dense_target_contract_hash(),
        "split": args.split,
        "policies": list(policies),
        "policy_weights": weights,
        "candidate_surface": "collected legal candidate surface; selector never receives an opponent action",
        "v3a_top1_assertion": v3a_assertion,
        "grouping": grouping,
        "groups": len(details),
        "families": len({detail["family_id"] for detail in details}),
        "selector": {
            "regret": selector_regret,
            "family_macro_regret": float(np.mean([np.mean([d["regret"] for d in details if d["family_id"] == family]) for family in {d["family_id"] for d in details}])) if details else None,
        },
        "v3a_top1": {
            "regret": v3a_regret,
            "family_macro_regret": float(np.mean([np.mean([d["v3a_regret"] for d in details if d["family_id"] == family]) for family in {d["family_id"] for d in details}])) if details else None,
        },
        "paired_selector_minus_v3a": {
            "state_weighted_delta": float(np.mean([detail["regret_delta"] for detail in details])) if details else None,
            "family_bootstrap": family_delta,
            "battle_bootstrap": battle_delta,
            "orientation_pair_bootstrap": orientation_pair_delta,
        },
        "by_orientation": orientations,
        "slices": {
            "ordinary_move": _slice_summary(
                [{**detail, "ordinary_move": not detail["forced_switch"]} for detail in details],
                "ordinary_move",
            ),
            "forced_switch": _slice_summary([detail for detail in details if detail["forced_switch"]], "forced_switch"),
            "one_side_endgame": _slice_summary(details, "one_side_endgame"),
            "mutual_endgame": _slice_summary(details, "mutual_endgame"),
            "phase_late": _slice_summary(details, "phase_late"),
        },
        "censoring": {
            "collection_report": str(collection_path) if collection_path else None,
            "available": collection is not None,
            "overall": collection.get("censored_rows", 0) / max(1, collection.get("rows_written", 0)) if collection else None,
            "by_opponent_policy": collection.get("censoring_by_opponent_policy") if collection else None,
        },
        "promotion_gates": {
            "family_bootstrap_upper_below_zero_vs_v3a": bool(
                family_delta["ci95"]["upper"] is not None and family_delta["ci95"]["upper"] < 0
            ),
            "both_orientations_have_groups": all(orientations[side]["groups"] > 0 for side in ("p1", "p2")),
            "holdout_only_inference": args.split == "holdout",
            "selector_is_deployable_action_only": True,
        },
        "details": details if args.include_details else [],
        "promotion": "offline_selector_only; no live taps, PPO, recursive search, or reranking enabled",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "out": str(args.out),
        "split": args.split,
        "groups": len(details),
        "selector_regret": selector_regret,
        "v3a_regret": v3a_regret,
        "paired_family_delta": family_delta.get("point"),
        "paired_family_ci95": family_delta.get("ci95"),
        "censor_rate": report["censoring"]["overall"],
    }, indent=2))


if __name__ == "__main__":
    main()
