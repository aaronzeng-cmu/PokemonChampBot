#!/usr/bin/env python3
"""Score a BC checkpoint on a fixed held-out measurement split."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from config.settings import BC_MODEL_PATH
from src.core.model.transformer_bot import load_model
from src.core.training.data_contract import (
    assert_contract_compatible,
    build_feature_contract,
    contract_fingerprint,
)
from src.core.training.mmap_dataset import build_chunked_dataset
from src.core.training.replay_splits import load_split_indices
from src.doubles.data.action_space_spec import ACTION_PASS, ACTION_UNKNOWN


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


@torch.inference_mode()
def evaluate(
    *,
    model_path: Path,
    measurement_manifest: Path,
    source_name: str,
    split_name: str,
    batch_size: int,
    device: str,
    typed_vocab: Path | None = None,
    mechanics_encoding: bool = False,
) -> dict:
    mmap_dir, indices, source = load_split_indices(
        measurement_manifest, source_name, split_name
    )
    dataset = build_chunked_dataset(mmap_dir, indices)
    source_contract = (source.get("report") or {}).get("feature_contract")
    requested_contract = build_feature_contract(
        typed_vocab_path=typed_vocab,
        mechanics_encoding=mechanics_encoding,
    )
    if source_contract:
        assert_contract_compatible(
            source_contract,
            requested_contract,
            context=f"measurement source {source_name}",
        )
    model = load_model(
        model_path,
        device=device,
        expected_contract=source_contract or requested_contract,
    )
    if model.action_space != "doubles":
        raise ValueError("Measurement evaluator requires a doubles checkpoint")
    if model.config.semantic_actions:
        from scripts.train_bc import _SemanticCandidateDataset

        semantic_path = typed_vocab.resolve() if typed_vocab else getattr(model, "semantic_vocab_path", None)
        dataset = _SemanticCandidateDataset(dataset, mmap_dir, indices, semantic_path)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    totals = {
        "samples": 0,
        "valid_slots": 0,
        "valid_joint_samples": 0,
        "raw_slot_hits": 0,
        "raw_joint_hits": 0,
        "masked_slot_hits": 0,
        "masked_joint_hits": 0,
        "raw_illegal_predictions": 0,
    }
    raw_nll_sum = 0.0
    masked_nll_sum = 0.0

    for batch in loader:
        if model.config.semantic_actions:
            (
                xb,
                y0,
                y1,
                mask0,
                mask1,
                features0,
                species0,
                moves0,
                features1,
                species1,
                moves1,
            ) = batch
        else:
            xb, y0, y1, mask0, mask1 = batch
        xb, y0, y1 = xb.to(device), y0.to(device), y1.to(device)
        mask0, mask1 = mask0.to(device), mask1.to(device)
        slot0_condition = y0.masked_fill(y0 == ACTION_UNKNOWN, ACTION_PASS)
        logits0, logits1 = model(
            xb,
            slot0_actions=(
                slot0_condition
                if model.config.slot1_conditioned or model.config.semantic_actions
                else None
            ),
            semantic_features0=features0.to(device) if model.config.semantic_actions else None,
            semantic_features1=features1.to(device) if model.config.semantic_actions else None,
            semantic_species_ids0=species0.to(device) if model.config.semantic_actions else None,
            semantic_move_ids0=moves0.to(device) if model.config.semantic_actions else None,
            semantic_species_ids1=species1.to(device) if model.config.semantic_actions else None,
            semantic_move_ids1=moves1.to(device) if model.config.semantic_actions else None,
        )
        masked0 = logits0.masked_fill(~mask0, -1e9)
        masked1 = logits1.masked_fill(~mask1, -1e9)
        raw0, raw1 = logits0.argmax(1), logits1.argmax(1)
        legal0, legal1 = masked0.argmax(1), masked1.argmax(1)
        valid0, valid1 = y0 != ACTION_UNKNOWN, y1 != ACTION_UNKNOWN
        joint_valid = valid0 & valid1

        totals["samples"] += int(xb.shape[0])
        totals["valid_slots"] += int(valid0.sum() + valid1.sum())
        totals["valid_joint_samples"] += int(joint_valid.sum())
        totals["raw_slot_hits"] += int(((raw0 == y0) & valid0).sum())
        totals["raw_slot_hits"] += int(((raw1 == y1) & valid1).sum())
        totals["masked_slot_hits"] += int(((legal0 == y0) & valid0).sum())
        totals["masked_slot_hits"] += int(((legal1 == y1) & valid1).sum())
        totals["raw_joint_hits"] += int(
            ((raw0 == y0) & (raw1 == y1) & joint_valid).sum()
        )
        totals["masked_joint_hits"] += int(
            ((legal0 == y0) & (legal1 == y1) & joint_valid).sum()
        )
        totals["raw_illegal_predictions"] += int(
            ((~mask0.gather(1, raw0[:, None]).squeeze(1)) & valid0).sum()
        )
        totals["raw_illegal_predictions"] += int(
            ((~mask1.gather(1, raw1[:, None]).squeeze(1)) & valid1).sum()
        )
        if valid0.any():
            raw_nll_sum += float(F.cross_entropy(logits0[valid0], y0[valid0], reduction="sum"))
            masked_nll_sum += float(F.cross_entropy(masked0[valid0], y0[valid0], reduction="sum"))
        if valid1.any():
            raw_nll_sum += float(F.cross_entropy(logits1[valid1], y1[valid1], reduction="sum"))
            masked_nll_sum += float(F.cross_entropy(masked1[valid1], y1[valid1], reduction="sum"))

    valid_slots = max(1, totals["valid_slots"])
    valid_joint = max(1, totals["valid_joint_samples"])
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "model": str(model_path.resolve()),
        "model_sha256": _sha256(model_path),
        "measurement_manifest": str(measurement_manifest.resolve()),
        "source": source_name,
        "regulation": source["regulation"],
        "split": split_name,
        "slot1_conditioned": model.config.slot1_conditioned,
        "semantic_actions": bool(model.config.semantic_actions),
        "semantic_residual": bool(getattr(model.config, "semantic_residual", False)),
        "semantic_action_schema_version": (
            getattr(model, "semantic_contract", {}) or {}
        ).get("schema_version") if model.config.semantic_actions else None,
        "semantic_contract": getattr(model, "semantic_contract", None),
        "slot1_conditioning": (
            "logged_slot0"
            if model.config.slot1_conditioned or model.config.semantic_actions
            else None
        ),
        "metadata_fingerprint_sha256": source["report"]["metadata_fingerprint_sha256"],
        "dataset_fingerprint_sha256": source["report"].get(
            "dataset_fingerprint_sha256",
            source["report"]["metadata_fingerprint_sha256"],
        ),
        "feature_contract": source_contract or requested_contract,
        "feature_contract_sha256": contract_fingerprint(
            source_contract or requested_contract
        ),
        "counts": totals,
        "metrics": {
            "raw_slot_top1": totals["raw_slot_hits"] / valid_slots,
            "raw_joint_top1": totals["raw_joint_hits"] / valid_joint,
            "raw_slot_nll": raw_nll_sum / valid_slots,
            "raw_illegal_prediction_rate": totals["raw_illegal_predictions"] / valid_slots,
            "teacher_conditioned_masked_slot_top1": totals["masked_slot_hits"] / valid_slots,
            "teacher_conditioned_masked_joint_top1": totals["masked_joint_hits"] / valid_joint,
            "teacher_conditioned_masked_slot_nll": masked_nll_sum / valid_slots,
        },
        "metric_note": (
            "The semantic candidate head conditions slot1 on logged slot0. These "
            "metrics are teacher-conditioned diagnostics; use evaluate_joint_decoder.py "
            "for end-to-end semantic autoregressive decoding."
            if model.config.semantic_actions
            else (
                "mask_slot1 is conditioned on logged slot0. For a conditioned model, "
                "slot1 logits also use logged slot0. These metrics are teacher-conditioned "
                "diagnostics; use evaluate_joint_decoder.py for end-to-end V2b decoding."
                if model.config.slot1_conditioned
                else (
                    "mask_slot1 is conditioned on logged slot0. Masked metrics are "
                    "diagnostic/oracle metrics; raw metrics are the comparable end-to-end "
                    "BC baseline."
                )
            )
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=BC_MODEL_PATH)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", default="reg_mb")
    parser.add_argument(
        "--split",
        default="validation",
        help="Use validation during iteration; reserve test for milestone/final checks",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--typed-vocab", type=Path, default=None)
    parser.add_argument("--mechanics-encoding", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    report = evaluate(
        model_path=args.model.resolve(),
        measurement_manifest=args.manifest.resolve(),
        source_name=args.source,
        split_name=args.split,
        batch_size=args.batch_size,
        device=args.device,
        typed_vocab=args.typed_vocab.resolve() if args.typed_vocab else None,
        mechanics_encoding=args.mechanics_encoding,
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        temp = args.out.with_name(f"{args.out.name}.tmp")
        temp.write_text(json.dumps(report, indent=2), encoding="utf-8")
        temp.replace(args.out)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
