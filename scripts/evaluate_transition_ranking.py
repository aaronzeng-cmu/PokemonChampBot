#!/usr/bin/env python3
"""Audit whether a transition-Q head ranks alternative legal actions.

This deliberately reports an *unvalidated* behavioral rank: replay logs only
contain the chosen action, so no claim about counterfactual regret is made
until the same states are replayed against an opponent-policy mixture.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.train_transition_value import _TransitionValueHeads
from src.core.model.transformer_bot import load_model
from src.core.training.replay_splits import load_split_indices
from src.core.training.data_contract import (
    assert_contract_compatible,
    build_feature_contract,
    contract_fingerprint,
)
from src.doubles.data.semantic_action import (
    SEMANTIC_ACTION_SCHEMA_VERSION,
    semantic_candidate_from_tokens,
)
from src.core.data.typed_vocab import load_typed_vocab
from src.doubles.data.mechanics_targets import MECHANICS_TARGET_SCHEMA_VERSION
from src.core.training.mmap_dataset import DoublesMmapStore


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _q_scores(
    heads: _TransitionValueHeads,
    pooled: torch.Tensor,
    features0: torch.Tensor,
    features1: torch.Tensor,
    *,
    species0: torch.Tensor | None = None,
    move0: torch.Tensor | None = None,
    species1: torch.Tensor | None = None,
    move1: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate a batch of joint candidates with the twin-Q minimum."""
    encoded0 = heads.action_encoder(
        features0,
        species_ids=species0,
        move_ids=move0,
    )
    encoded1 = heads.action_encoder(
        features1,
        species_ids=species1,
        move_ids=move1,
    )
    state = pooled.expand(encoded0.shape[0], -1)
    joined = torch.cat([state, encoded0, encoded1], dim=1)
    return torch.minimum(heads.q1(joined).squeeze(1), heads.q2(joined).squeeze(1))


def _rank_one(
    heads: _TransitionValueHeads,
    model,
    row: dict,
    *,
    typed_vocab: Path | None,
    device: str,
) -> tuple[dict[str, float], dict[str, int]]:
    tokens = row["tokens"].unsqueeze(0).to(device)
    pooled = model.encode_state(tokens)
    behavior0 = int(row["action_slot0"])
    behavior1 = int(row["action_slot1"])
    mask0 = row["mask_slot0"].cpu().numpy().astype(bool)
    mask1 = row["mask_slot1"].cpu().numpy().astype(bool)
    legal0 = [int(i) for i in np.flatnonzero(mask0)]
    legal1 = [int(i) for i in np.flatnonzero(mask1)]
    if not legal0 or not legal1:
        return {}, {"legal0": len(legal0), "legal1": len(legal1)}

    roster = list((row.get("meta") or {}).get("roster_species") or [])

    def _candidate_batch(actions: list[int], actor_slot: int):
        candidates = [
            semantic_candidate_from_tokens(
                row["tokens"],
                action,
                actor_slot=actor_slot,
                vocab_path=typed_vocab,
                roster_species=roster,
            )
            for action in actions
        ]
        return (
            torch.from_numpy(np.stack([candidate.features for candidate in candidates])).to(device),
            torch.tensor(
                [candidate.species_vocab_id for candidate in candidates],
                dtype=torch.long,
                device=device,
            ),
            torch.tensor(
                [candidate.move_vocab_id for candidate in candidates],
                dtype=torch.long,
                device=device,
            ),
        )

    f0, species0, move0 = _candidate_batch(legal0, 0)
    f1, species1, move1 = _candidate_batch(legal1, 1)
    candidate0 = semantic_candidate_from_tokens(
        row["tokens"], behavior0, actor_slot=0, vocab_path=typed_vocab,
        roster_species=roster,
    )
    candidate1 = semantic_candidate_from_tokens(
        row["tokens"], behavior1, actor_slot=1, vocab_path=typed_vocab,
        roster_species=roster,
    )
    f0_behavior = torch.from_numpy(candidate0.features).to(device)
    f1_behavior = torch.from_numpy(candidate1.features).to(device)
    behavior0_species = torch.tensor([candidate0.species_vocab_id], dtype=torch.long, device=device)
    behavior0_move = torch.tensor([candidate0.move_vocab_id], dtype=torch.long, device=device)
    behavior1_species = torch.tensor([candidate1.species_vocab_id], dtype=torch.long, device=device)
    behavior1_move = torch.tensor([candidate1.move_vocab_id], dtype=torch.long, device=device)
    with torch.no_grad():
        # Rank slot A while holding slot B at the recorded action, then vice
        # versa. This is a diagnostic slice of the full joint action surface.
        score0 = _q_scores(
            heads,
            pooled,
            f0,
            torch.repeat_interleave(f1_behavior[None, :], len(legal0), dim=0),
            species0=species0,
            move0=move0,
            species1=behavior1_species.expand(len(legal0)),
            move1=behavior1_move.expand(len(legal0)),
        )
        score1 = _q_scores(
            heads,
            pooled,
            torch.repeat_interleave(f0_behavior[None, :], len(legal1), dim=0),
            f1,
            species0=behavior0_species.expand(len(legal1)),
            move0=behavior0_move.expand(len(legal1)),
            species1=species1,
            move1=move1,
        )
    index0 = legal0.index(behavior0) if behavior0 in legal0 else None
    index1 = legal1.index(behavior1) if behavior1 in legal1 else None
    if index0 is None or index1 is None:
        return {}, {"legal0": len(legal0), "legal1": len(legal1)}
    rank0 = 1 + int((score0 > score0[index0]).sum().item())
    rank1 = 1 + int((score1 > score1[index1]).sum().item())
    return {
        "slot0_behavior_rank": float(rank0),
        "slot1_behavior_rank": float(rank1),
        "slot0_legal_count": float(len(legal0)),
        "slot1_legal_count": float(len(legal1)),
        "slot0_behavior_percentile": float(1.0 - (rank0 - 1) / max(1, len(legal0) - 1)),
        "slot1_behavior_percentile": float(1.0 - (rank1 - 1) / max(1, len(legal1) - 1)),
        "slot0_q_margin_to_best": float((score0.max() - score0[index0]).item()),
        "slot1_q_margin_to_best": float((score1.max() - score1[index1]).item()),
    }, {"legal0": len(legal0), "legal1": len(legal1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--heads", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", default="reg_mb")
    parser.add_argument("--split", default="validation", choices=("validation", "test"))
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--typed-vocab", type=Path, default=None)
    parser.add_argument("--max-rows", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to read sealed test split without --allow-test")
    mmap_dir, indices, source = load_split_indices(
        args.manifest.resolve(), args.source, args.split
    )
    expected_contract = (source.get("report") or {}).get("feature_contract")
    requested_contract = build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=bool((expected_contract or {}).get("mechanics_encoding", False)),
    )
    if expected_contract:
        assert_contract_compatible(
            expected_contract,
            requested_contract,
            context=f"measurement source {args.source}",
        )
    model_path = args.model.resolve()
    heads_path = args.heads.resolve()
    model = load_model(
        model_path, device=args.device, expected_contract=expected_contract
    )
    payload = torch.load(heads_path, map_location=args.device, weights_only=False)
    # A jointly-trained transition run changes the BC encoder.  Refuse to
    # evaluate such heads against the original checkpoint unless the trained
    # model state was serialized in the transition artifact.
    train_encoder = bool(payload.get("train_encoder", False))
    saved_model_state = payload.get("model_state_dict")
    if saved_model_state is None and train_encoder:
        raise SystemExit(
            "Transition artifact was trained with --train-encoder but does not "
            "contain model_state_dict; retrain it before ranking"
        )
    model_state_loaded = False
    if saved_model_state is not None:
        recorded_source_hash = payload.get("model_checkpoint_sha256")
        if recorded_source_hash:
            actual_source_hash = _sha256_file(model_path)
            if actual_source_hash != recorded_source_hash:
                raise SystemExit(
                    "Transition artifact source checkpoint hash mismatch: "
                    f"{recorded_source_hash} != {actual_source_hash}"
                )
        try:
            model.load_state_dict(saved_model_state, strict=True)
        except RuntimeError as exc:
            raise SystemExit(
                "Transition artifact model state is incompatible with --model: "
                f"{exc}"
            ) from exc
        model_state_loaded = True
    if payload.get("semantic_action_schema_version") != SEMANTIC_ACTION_SCHEMA_VERSION:
        raise SystemExit("Transition heads were not trained with semantic candidates")
    if payload.get("mechanics_target_schema_version") not in {
        None,
        MECHANICS_TARGET_SCHEMA_VERSION,
    }:
        raise SystemExit("Transition heads use an unsupported mechanics-target schema")
    if expected_contract and payload.get("feature_contract"):
        assert_contract_compatible(
            expected_contract,
            payload["feature_contract"],
            context="transition head feature contract",
        )
        recorded_hash = payload.get("feature_contract_sha256")
        if recorded_hash and recorded_hash != contract_fingerprint(payload["feature_contract"]):
            raise SystemExit("Transition head feature-contract hash mismatch")
    if args.typed_vocab is not None:
        vocab_tables = load_typed_vocab(str(args.typed_vocab.resolve()))
        species_vocab_size = max(vocab_tables.get("species", {}).values(), default=0) + 1
        move_vocab_size = max(vocab_tables.get("move", {}).values(), default=0) + 1
    else:
        species_vocab_size = int(payload.get("species_vocab_size", 4096))
        move_vocab_size = int(payload.get("move_vocab_size", 4096))
    heads = _TransitionValueHeads(
        model.config.d_model,
        model.config.action_size,
        species_vocab_size=species_vocab_size,
        move_vocab_size=move_vocab_size,
    ).to(args.device)
    heads.load_state_dict(payload["heads"])
    heads.eval()
    model.eval()
    store = DoublesMmapStore(mmap_dir)
    metric_rows: list[dict[str, float]] = []
    legal_totals = {"legal0": 0, "legal1": 0}
    for raw_index in indices[: max(0, args.max_rows)]:
        result, counts = _rank_one(
            heads,
            model,
            store.get(int(raw_index)),
            typed_vocab=args.typed_vocab.resolve() if args.typed_vocab else None,
            device=args.device,
        )
        if result:
            metric_rows.append(result)
        for key in legal_totals:
            legal_totals[key] += counts[key]

    def mean(name: str) -> float | None:
        values = [row[name] for row in metric_rows if name in row]
        return sum(values) / len(values) if values else None

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(model_path),
        "heads": str(heads_path),
        "model_state_loaded": model_state_loaded,
        "model_state_saved": saved_model_state is not None,
        "train_encoder": train_encoder,
        "measurement_manifest": str(args.manifest.resolve()),
        "source": args.source,
        "split": args.split,
        "rows_requested": min(len(indices), max(0, args.max_rows)),
        "rows_scored": len(metric_rows),
        "semantic_action_schema_version": SEMANTIC_ACTION_SCHEMA_VERSION,
        "typed_vocab": str(args.typed_vocab.resolve()) if args.typed_vocab else None,
        "species_vocab_size": species_vocab_size,
        "move_vocab_size": move_vocab_size,
        "mechanics_target_schema_version": payload.get(
            "mechanics_target_schema_version"
        ),
        "auxiliary_target_dim": payload.get("auxiliary_target_dim"),
        "feature_contract": expected_contract,
        "feature_contract_sha256": contract_fingerprint(expected_contract)
        if expected_contract
        else None,
        "dataset_fingerprint_sha256": (source.get("report") or {}).get(
            "dataset_fingerprint_sha256",
            (source.get("report") or {}).get("metadata_fingerprint_sha256"),
        ),
        "mean_legal_actions": {
            key: value / max(1, min(len(indices), max(0, args.max_rows)))
            for key, value in legal_totals.items()
        },
        "metrics": {
            name: mean(name)
            for name in (
                "slot0_behavior_rank",
                "slot1_behavior_rank",
                "slot0_behavior_percentile",
                "slot1_behavior_percentile",
                "slot0_q_margin_to_best",
                "slot1_q_margin_to_best",
            )
        },
        "counterfactual_labels_available": False,
        "status": "diagnostic_only",
        "interpretation": (
            "Behavior-action rank is not counterfactual regret. Run repeated "
            "simulator rollouts for each legal candidate against an opponent "
            "mixture before connecting Q to search or policy improvement."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
