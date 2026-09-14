#!/usr/bin/env python3
"""Evaluate a saved dense-dynamics checkpoint on a versioned artifact.

This is intentionally inference-only: it never re-fits the model or changes
the artifact split.  It is useful for scoring a trained checkpoint on a fresh
validation-only slice (for example the matched endgame canary) while keeping
the training reports and their optimizer budgets unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_dense_dynamics import (  # noqa: E402
    aggregate_hidden_opponent_predictions,
    evaluate,
    predict_transition_utilities,
)
from src.doubles.rl.dense_dynamics import DenseDynamicsModel  # noqa: E402
from src.doubles.rl.dense_transition import (  # noqa: E402
    dense_target_contract_hash,
    load_dense_artifact,
)


def _model_from_checkpoint(checkpoint: Path, *, device: str) -> tuple[DenseDynamicsModel, dict[str, Any]]:
    payload = torch.load(checkpoint, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"invalid dense checkpoint payload: {checkpoint}")
    config = dict(payload.get("model_config") or {})
    state_dict = payload.get("model_state_dict")
    if not config or not isinstance(state_dict, dict):
        raise ValueError(f"checkpoint is missing model_config/model_state_dict: {checkpoint}")
    model = DenseDynamicsModel(
        vocab_size=int(config.get("vocab_size", 4096)),
        species_vocab_size=int(config.get("species_vocab_size", 4096)),
        move_vocab_size=int(config.get("move_vocab_size", 4096)),
        encoder_mode=str(config.get("encoder_mode", payload.get("encoder_mode", "frozen"))),
        encoder_kind=str(config.get("encoder_kind", payload.get("encoder_kind", "compact"))),
        v3a_checkpoint=(
            config.get("v3a_checkpoint")
            or payload.get("v3a_checkpoint")
            if str(config.get("encoder_kind", payload.get("encoder_kind", "compact"))).casefold() == "v3a"
            else None
        ),
        encoder_lr=float(payload.get("encoder_lr", 1e-5)),
    ).to(device)
    model.load_state_dict(state_dict, strict=True)
    return model, payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split", choices=("all", "train", "validation"), default="all")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--hidden-opponent", action="store_true")
    parser.add_argument(
        "--include-group-details",
        action="store_true",
        help="retain candidate-level validation details for fixed-ensemble aggregation",
    )
    parser.add_argument("--allow-blocked", action="store_true")
    args = parser.parse_args()
    args.artifact = args.artifact.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.out = args.out.resolve()
    manifest, sources, transitions = load_dense_artifact(args.artifact)
    canary_path = args.artifact / "dense_canary_report.json"
    if canary_path.is_file() and not args.allow_blocked:
        canary = json.loads(canary_path.read_text(encoding="utf-8"))
        if not bool((canary.get("canary_gate") or {}).get("ready_for_dynamics", False)):
            raise SystemExit("dense collector gate is blocked; pass --allow-blocked only for debugging")
    if args.split != "all":
        transitions = [
            row
            for row in transitions
            if str((sources[row.source_state_hash].source_split or "")) == args.split
        ]
    if not transitions:
        raise SystemExit(f"no transitions available for split={args.split!r}")
    model, checkpoint_payload = _model_from_checkpoint(args.checkpoint, device=args.device)
    metrics = evaluate(
        model,
        transitions,
        sources,
        device=args.device,
        batch_size=max(1, int(args.batch_size)),
        include_group_details=args.include_group_details,
    )
    if args.hidden_opponent:
        records = predict_transition_utilities(
            model,
            transitions,
            sources,
            device=args.device,
            batch_size=max(1, int(args.batch_size)),
        )
        metrics["hidden_opponent"] = aggregate_hidden_opponent_predictions(
            records,
            sources,
            policy_weights={
                "bc_v3a_typed_recovered": 0.5,
                "opponent:max-damage-v1": 0.5,
            },
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "schema_version": 1,
        "artifact": str(args.artifact),
        "artifact_manifest_sha256": hashlib.sha256((args.artifact / "manifest.json").read_bytes()).hexdigest(),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "checkpoint_seed": checkpoint_payload.get("seed"),
        "checkpoint_encoder_kind": checkpoint_payload.get("encoder_kind"),
        "checkpoint_encoder_mode": checkpoint_payload.get("encoder_mode"),
        "target_contract_sha256": dense_target_contract_hash(),
        "split": args.split,
        "rows": len(transitions),
        "metrics": metrics,
        "validation_ranking_group_details": (
            metrics.pop("_ranking_group_details", []) if args.include_group_details else []
        ),
        "evaluation_scope": "inference-only over the artifact's collected legal candidate surface",
        "promotion": "disconnected_from_live_reranking_ppo_and_terminal_q",
        "note": "Use paired endgame/orientation results as a gate; this script does not select a best seed.",
    }
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "checkpoint": str(args.checkpoint),
        "rows": len(transitions),
        "regret": metrics.get("immediate_ranking_regret"),
        "hit_rate": metrics.get("immediate_ranking_hit_rate"),
        "matched_orientation": metrics.get("matched_orientation"),
        "hidden_policy_weighted_regret": (
            metrics.get("hidden_opponent", {}).get("modes", {}).get("policy_weighted", {}).get("regret")
            if args.hidden_opponent else None
        ),
        "out": str(args.out),
    }, indent=2))


if __name__ == "__main__":
    main()
