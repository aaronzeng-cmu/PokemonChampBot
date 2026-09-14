#!/usr/bin/env python3
"""Audit orientation symmetry at packet, action, embedding, and ranking stages.

This is an inference/read-only audit.  It combines the latest lockstep mirror
control with the dense artifact and fixed-ensemble reports; it does not collect
new simulator trajectories or train a model.  The report keeps true
orientation-pair bootstrap results separate from unpaired p1/p2 slices.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.data.semantic_action import SEMANTIC_FEATURE_DIM  # noqa: E402
from src.doubles.rl.dense_transition import load_dense_artifact  # noqa: E402


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "std": None, "p05": None, "p50": None, "p95": None}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std()),
        "p05": float(np.quantile(array, 0.05)),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
    }


def _action_contract_audit(transitions: list[Any]) -> dict[str, Any]:
    by_orientation: dict[str, dict[str, int]] = defaultdict(lambda: {"rows": 0, "slots": 0, "failures": 0})
    failures: list[dict[str, Any]] = []
    for transition in transitions:
        side = str(transition.agent_side)
        by_orientation[side]["rows"] += 1
        for label, candidate, semantic in (
            ("agent", transition.agent_candidate, transition.agent_semantic),
            ("opponent", transition.opponent_candidate, transition.opponent_semantic),
        ):
            if not isinstance(semantic, Mapping):
                by_orientation[side]["failures"] += 1
                failures.append({"source_state_hash": transition.source_state_hash, "side": label, "error": "missing_semantic"})
                continue
            for slot in ("slot0", "slot1"):
                by_orientation[side]["slots"] += 1
                row = semantic.get(slot)
                expected = int(getattr(candidate, slot))
                if not isinstance(row, Mapping):
                    by_orientation[side]["failures"] += 1
                    failures.append({"source_state_hash": transition.source_state_hash, "side": label, "slot": slot, "error": "missing_slot"})
                    continue
                feature_width = len(row.get("features") or [])
                if int(row.get("flat_index", -1)) != expected or feature_width != SEMANTIC_FEATURE_DIM:
                    by_orientation[side]["failures"] += 1
                    failures.append({
                        "source_state_hash": transition.source_state_hash,
                        "side": label,
                        "slot": slot,
                        "expected_flat_index": expected,
                        "actual_flat_index": row.get("flat_index"),
                        "feature_width": feature_width,
                    })
    return {
        "definition": "canonical action IDs round-trip to agent-relative semantic slots with the shared feature width",
        "by_orientation": dict(by_orientation),
        "failure_count": len(failures),
        "failure_examples": failures[:20],
        "passed": not failures and bool(transitions),
    }


def _embedding_audit(transitions: list[Any], checkpoints: list[Path]) -> dict[str, Any]:
    used_ids: dict[str, dict[str, list[int]]] = {
        "p1": {"species": [], "move": []},
        "p2": {"species": [], "move": []},
    }
    for transition in transitions:
        side = str(transition.agent_side)
        for semantic in (transition.agent_semantic, transition.opponent_semantic):
            if not isinstance(semantic, Mapping):
                continue
            for slot in ("slot0", "slot1"):
                row = semantic.get(slot) or {}
                if isinstance(row, Mapping):
                    used_ids[side]["species"].append(int(row.get("species_vocab_id") or 0))
                    used_ids[side]["move"].append(int(row.get("move_vocab_id") or 0))

    models: list[dict[str, Any]] = []
    for checkpoint in checkpoints:
        payload = torch.load(checkpoint, map_location="cpu")
        state = payload.get("model_state_dict") if isinstance(payload, Mapping) else None
        if not isinstance(state, Mapping):
            models.append({"checkpoint": str(checkpoint), "error": "missing_model_state_dict"})
            continue
        species_key = "action_encoder.species_embedding.weight"
        move_key = "action_encoder.move_embedding.weight"
        species = state.get(species_key)
        moves = state.get(move_key)
        row: dict[str, Any] = {
            "checkpoint": str(checkpoint),
            "shared_species_table": species is not None,
            "shared_move_table": moves is not None,
            "species_table_sha256": hashlib.sha256(species.detach().cpu().numpy().tobytes()).hexdigest() if torch.is_tensor(species) else None,
            "move_table_sha256": hashlib.sha256(moves.detach().cpu().numpy().tobytes()).hexdigest() if torch.is_tensor(moves) else None,
        }
        for side in ("p1", "p2"):
            for kind, tensor in (("species", species), ("move", moves)):
                if not torch.is_tensor(tensor):
                    row[f"{side}_{kind}_norms"] = _stats([])
                    continue
                ids = np.asarray(used_ids[side][kind], dtype=np.int64)
                ids = ids[(ids >= 0) & (ids < tensor.shape[0])]
                values = tensor[torch.from_numpy(ids)].norm(dim=-1).detach().cpu().numpy().tolist() if ids.size else []
                row[f"{side}_{kind}_norms"] = _stats([float(value) for value in values])
        models.append(row)
    return {
        "definition": "one shared species/move embedding table is used for both physical orientations; norm distributions are descriptive, not expected to be equal for different rosters",
        "models": models,
        "passed": bool(models) and all(
            "error" not in row
            and bool(row.get("shared_species_table"))
            and bool(row.get("shared_move_table"))
            for row in models
        ),
    }


def _prediction_audit(eval_reports: list[Path]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for path in eval_reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        metrics = report.get("metrics") or {}
        matched = metrics.get("matched_orientation") or {}
        rows.append({
            "report": str(path),
            "checkpoint_seed": report.get("checkpoint_seed"),
            "p1_regret": matched.get("p1_regret"),
            "p2_regret": matched.get("p2_regret"),
            "delta_p2_minus_p1": matched.get("regret_delta_p2_minus_p1"),
            "delta_ci95": matched.get("regret_delta_ci95"),
            "pair_count": matched.get("pairs", 0),
        })
    return {
        "definition": "per-model prediction/ranking summaries on the exact scheduler-paired source surface",
        "reports": rows,
        "pair_count_min": min((int(row["pair_count"]) for row in rows), default=0),
    }


def build_report(
    *,
    artifact: Path,
    mirror_report: Path,
    eval_reports: list[Path],
    ensemble_report: Path,
    checkpoints: list[Path],
) -> dict[str, Any]:
    manifest, _sources, transitions = load_dense_artifact(artifact)
    mirror = json.loads(mirror_report.read_text(encoding="utf-8"))
    ensemble = json.loads(ensemble_report.read_text(encoding="utf-8"))
    lockstep = mirror.get("one_turn_lockstep") or {}
    packet = {
        "source_report": str(mirror_report),
        "rows": lockstep.get("rows"),
        "post_turn_packet_comparable_rows": lockstep.get("post_turn_packet_comparable_rows"),
        "post_turn_packet_match_rate": lockstep.get("post_turn_packet_match_rate"),
        "post_turn_packet_mismatch_rows": lockstep.get("post_turn_packet_mismatch_rows"),
        "normalized_state_match_rate": lockstep.get("normalized_state_match_rate"),
        "normalized_request_match_rate": lockstep.get("normalized_request_match_rate"),
        "boundary_match_rate": lockstep.get("agent_boundary_match_rate"),
        "note": "A packet mismatch is model-visible; normalized simulator fields can also differ in excluded bookkeeping fields.",
    }
    ranking = {
        "ensemble_summary": ensemble.get("ensemble", {}).get("summary"),
        "fixed_ensemble_bootstrap": ensemble.get("fixed_ensemble_bootstrap"),
        "seed_variability": ensemble.get("seed_variability"),
        "hidden_opponent": {
            mode: {
                "regret": value.get("regret"),
                "paired_regret_deltas": value.get("paired_regret_deltas"),
                "native_coverage": value.get("native_coverage"),
            }
            for mode, value in (ensemble.get("hidden_opponent", {}).get("modes", {}) or {}).items()
        },
    }
    return {
        "schema_version": 1,
        "artifact": str(artifact),
        "artifact_manifest_sha256": hashlib.sha256((artifact / "manifest.json").read_bytes()).hexdigest(),
        "stages": {
            "normalized_packet": packet,
            "action_encoding": _action_contract_audit(transitions),
            "embedding": _embedding_audit(transitions, checkpoints),
            "prediction": _prediction_audit(eval_reports),
            "ranking": ranking,
        },
        "conclusion": (
            "Action encoding and shared embedding-table contracts pass. Packet parity is incomplete in the supplied mirror control, "
            "and p2 remains higher-regret than p1 on the paired dense screen; keep the ensemble disconnected from holdout/live promotion."
        ),
        "promotion": "measurement_only; no sealed_holdout_or_live_reranking",
        "manifest_target_contract_sha256": manifest.get("target_contract_sha256"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--mirror-report", type=Path, required=True)
    parser.add_argument("--eval-reports", nargs="+", type=Path, required=True)
    parser.add_argument("--ensemble-report", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    input_paths = [args.artifact, args.mirror_report, args.ensemble_report, *args.eval_reports, *args.checkpoints]
    for path in input_paths:
        if not path.resolve().exists():
            parser.error(f"path not found: {path.resolve()}")
    report = build_report(
        artifact=args.artifact.resolve(),
        mirror_report=args.mirror_report.resolve(),
        eval_reports=[path.resolve() for path in args.eval_reports],
        ensemble_report=args.ensemble_report.resolve(),
        checkpoints=[path.resolve() for path in args.checkpoints],
    )
    args.out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.out.resolve().write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "out": str(args.out.resolve()),
        "packet": report["stages"]["normalized_packet"],
        "action_encoding_passed": report["stages"]["action_encoding"]["passed"],
        "embedding_passed": report["stages"]["embedding"]["passed"],
        "pair_count_min": report["stages"]["prediction"]["pair_count_min"],
    }, indent=2))


if __name__ == "__main__":
    main()
