#!/usr/bin/env python3
"""Compare greedy and additive-joint BC decoders on exact replay-grouped rows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.model.transformer_bot import load_model
from src.core.training.data_contract import (
    assert_contract_compatible,
    build_feature_contract,
    contract_fingerprint,
)
from src.core.training.mmap_dataset import DoublesMmapStore
from src.core.training.replay_splits import load_split_indices
from src.doubles.battle.joint_action_scorer import (
    score_additive_legal_joint_actions,
    score_autoregressive_legal_joint_actions,
)
from src.doubles.data.action_space_spec import ACTION_UNKNOWN
from src.doubles.data.semantic_action import semantic_candidate_feature_tensors
from src.doubles.data.log_action_mask import (
    _apply_joint_turn_constraints,
    base_slot_masks,
    pick_masked_argmax,
)
from src.doubles.data.replay_parser import ParsedSample, parse_log_file
from src.doubles.planning.meta_database import MetaDatabase


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _meta_key(row: dict | ParsedSample) -> tuple[int, str, str]:
    if isinstance(row, dict):
        return int(row["turn"]), str(row["side"]), str(row["sample_kind"])
    return int(row.turn), str(row.side), str(row.sample_kind)


def _verify_sample(global_index: int, stored: dict, parsed: ParsedSample) -> None:
    expected_meta = stored["meta"]
    if _meta_key(expected_meta) != _meta_key(parsed):
        raise ValueError(
            f"Metadata drift at row {global_index}: "
            f"{_meta_key(expected_meta)} != {_meta_key(parsed)}"
        )
    expected_actions = int(stored["action_slot0"]), int(stored["action_slot1"])
    parsed_actions = int(parsed.action_slot0), int(parsed.action_slot1)
    if expected_actions != parsed_actions:
        raise ValueError(
            f"Action drift at row {global_index}: {expected_actions} != {parsed_actions}"
        )
    if not np.array_equal(stored["tokens"].numpy(), parsed.tokens):
        raise ValueError(f"Token drift at row {global_index}")


def _evaluation_masks(
    stored: dict,
    *,
    sample_kind: str,
    reconstructed0: np.ndarray,
    reconstructed1: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Select independent turn masks or exact partial force-switch masks."""
    if sample_kind != "force_switch":
        return reconstructed0, reconstructed1
    return stored["mask_slot0"].numpy(), stored["mask_slot1"].numpy()


def _load_exact_rows(
    mmap_dir: Path,
    indices: np.ndarray,
    raw_logs: Path,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[np.ndarray],
    list[np.ndarray],
    list[str],
    list[list[str]],
    int,
]:
    store = DoublesMmapStore(mmap_dir)
    by_replay: dict[str, list[int]] = defaultdict(list)
    for raw_index in indices:
        global_index = int(raw_index)
        replay_id = str(store.get(global_index)["meta"]["replay_id"])
        by_replay[replay_id].append(global_index)

    meta_db = MetaDatabase(live_fetch=False)
    tokens: list[torch.Tensor] = []
    labels0: list[int] = []
    labels1: list[int] = []
    masks0: list[np.ndarray] = []
    masks1: list[np.ndarray] = []
    sample_kinds: list[str] = []
    roster_species: list[list[str]] = []

    for replay_id in tqdm(sorted(by_replay), desc="Reconstructing base masks", unit="replay"):
        path = raw_logs / f"{replay_id}.log"
        if not path.is_file():
            raise FileNotFoundError(f"Missing source replay: {path}")
        parsed = parse_log_file(
            path,
            skip_rating=True,
            keep_view_state=True,
            meta_db=meta_db,
        )
        replay_indices = sorted(by_replay[replay_id])
        if len(parsed) != len(replay_indices):
            raise ValueError(
                f"Sample-count drift for {replay_id}: "
                f"parsed {len(parsed)} != stored {len(replay_indices)}"
            )
        for global_index, sample in zip(replay_indices, parsed, strict=True):
            stored = store.get(global_index)
            _verify_sample(global_index, stored, sample)
            if sample.view_state is None:
                raise ValueError(f"Parser omitted view state for row {global_index}")
            mask0, mask1 = base_slot_masks(
                sample.view_state,
                sample.side,
                sample.sample_kind,
            )
            mask0, mask1 = _evaluation_masks(
                stored,
                sample_kind=sample.sample_kind,
                reconstructed0=mask0,
                reconstructed1=mask1,
            )
            if sample.sample_kind == "force_switch":
                # Force-switch rows are deliberately partial: exactly one slot
                # has a logged replacement and the other is UNKNOWN/pass. The
                # replay sample's view is captured after that replacement is
                # applied, so reparsing it cannot recover the pre-choice party
                # mask. The mmap mask is the exact pre-choice mask produced by
                # the parser and is authoritative for these rows. Normal turns
                # still use independently reconstructed base masks so joint
                # alternatives are not conditioned on the logged slot-A move.
                for target, mask, slot in (
                    (int(stored["action_slot0"]), mask0, "A"),
                    (int(stored["action_slot1"]), mask1, "B"),
                ):
                    if target != ACTION_UNKNOWN and not bool(mask[target]):
                        raise ValueError(
                            f"Stored target for slot {slot} is absent from the exact "
                            f"force-switch mask at row {global_index}"
                        )
            tokens.append(stored["tokens"])
            labels0.append(int(stored["action_slot0"]))
            labels1.append(int(stored["action_slot1"]))
            masks0.append(mask0)
            masks1.append(mask1)
            sample_kinds.append(sample.sample_kind)
            roster_species.append(
                list((stored.get("meta") or {}).get("roster_species") or [])
            )

    return (
        torch.stack(tokens),
        torch.tensor(labels0, dtype=torch.long),
        torch.tensor(labels1, dtype=torch.long),
        masks0,
        masks1,
        sample_kinds,
        roster_species,
        len(by_replay),
    )


def _metrics_template() -> dict[str, int]:
    return {
        "slot_hits": 0,
        "joint_hits": 0,
        "valid_slots": 0,
        "valid_joint_samples": 0,
        "switch_slots": 0,
        "switch_hits": 0,
        "switch_joint_samples": 0,
        "switch_joint_hits": 0,
    }


def _record(metrics: dict[str, int], pred: tuple[int, int], y0: int, y1: int) -> None:
    valid0 = y0 != ACTION_UNKNOWN
    valid1 = y1 != ACTION_UNKNOWN
    metrics["valid_slots"] += int(valid0) + int(valid1)
    metrics["slot_hits"] += int(valid0 and pred[0] == y0)
    metrics["slot_hits"] += int(valid1 and pred[1] == y1)
    switch0 = valid0 and 1 <= y0 <= 6
    switch1 = valid1 and 1 <= y1 <= 6
    metrics["switch_slots"] += int(switch0) + int(switch1)
    metrics["switch_hits"] += int(switch0 and 1 <= pred[0] <= 6 and pred[0] == y0)
    metrics["switch_hits"] += int(switch1 and 1 <= pred[1] <= 6 and pred[1] == y1)
    if switch0 and switch1:
        metrics["switch_joint_samples"] += 1
        metrics["switch_joint_hits"] += int(
            1 <= pred[0] <= 6 and 1 <= pred[1] <= 6 and pred == (y0, y1)
        )
    if valid0 and valid1:
        metrics["valid_joint_samples"] += 1
        metrics["joint_hits"] += int(pred == (y0, y1))


def _rates(counts: dict[str, int]) -> dict[str, float]:
    return {
        "slot_top1": counts["slot_hits"] / max(1, counts["valid_slots"]),
        "joint_top1": counts["joint_hits"] / max(1, counts["valid_joint_samples"]),
        "switch_slot_top1": counts["switch_hits"] / max(1, counts["switch_slots"]),
        "switch_joint_top1": counts["switch_joint_hits"]
        / max(1, counts["switch_joint_samples"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", default="reg_mb")
    parser.add_argument("--split", default="validation")
    parser.add_argument("--raw-logs", type=Path, default=Path("data/raw_logs/reg_mb"))
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, default=None)
    parser.add_argument("--mechanics-encoding", action="store_true")
    parser.add_argument(
        "--allow-test",
        action="store_true",
        help="Explicitly unlock the sealed test split",
    )
    args = parser.parse_args()
    if args.typed_vocab is not None:
        os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab.resolve())
    if args.mechanics_encoding:
        os.environ["POKEMON_MECHANICS_ENCODING"] = "1"

    if args.split == "test" and not args.allow_test:
        raise SystemExit("Refusing to read sealed test split without --allow-test")

    manifest_path = args.manifest.resolve()
    mmap_dir, indices, source = load_split_indices(
        manifest_path,
        args.source,
        args.split,
    )
    source_contract = (source.get("report") or {}).get("feature_contract")
    requested_contract = build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=args.mechanics_encoding,
    )
    if source_contract:
        assert_contract_compatible(
            source_contract,
            requested_contract,
            context=f"measurement source {args.source}",
        )
    tokens, y0, y1, masks0, masks1, sample_kinds, roster_species, replay_count = _load_exact_rows(
        mmap_dir,
        indices,
        args.raw_logs.resolve(),
    )

    model_path = args.model.resolve()
    expected_contract = source_contract or requested_contract
    model = load_model(
        model_path,
        device=args.device,
        expected_contract=expected_contract,
    )
    if model.action_space != "doubles":
        raise SystemExit(f"Expected doubles checkpoint: {model_path}")

    greedy = _metrics_template()
    joint = _metrics_template()
    joint_decoder_name = (
        "semantic_residual_autoregressive_joint"
        if model.config.semantic_actions and getattr(model.config, "semantic_residual", False)
        else "semantic_autoregressive_joint"
        if model.config.semantic_actions
        else "autoregressive_joint"
        if model.config.slot1_conditioned
        else "additive_joint"
    )
    decoder_differences = 0
    legal_pairs_total = 0

    for start in tqdm(range(0, len(tokens), args.batch_size), desc="Scoring", unit="batch"):
        stop = min(start + args.batch_size, len(tokens))
        xb = tokens[start:stop].to(args.device)
        with torch.no_grad():
            if model.config.semantic_actions:
                vocab_path = args.typed_vocab.resolve() if args.typed_vocab else getattr(model, "semantic_vocab_path", None)
                f0, s0, m0 = zip(
                    *[
                        semantic_candidate_feature_tensors(
                            tokens[row], actor_slot=0, vocab_path=vocab_path,
                            roster_species=roster_species[row],
                        )
                        for row in range(start, stop)
                    ]
                )
                f1, s1, m1 = zip(
                    *[
                        semantic_candidate_feature_tensors(
                            tokens[row], actor_slot=1, vocab_path=vocab_path,
                            roster_species=roster_species[row],
                        )
                        for row in range(start, stop)
                    ]
                )
                features0 = torch.from_numpy(np.stack(f0)).to(args.device)
                features1 = torch.from_numpy(np.stack(f1)).to(args.device)
                species0 = torch.from_numpy(np.stack(s0)).to(args.device)
                moves0 = torch.from_numpy(np.stack(m0)).to(args.device)
                species1 = torch.from_numpy(np.stack(s1)).to(args.device)
                moves1 = torch.from_numpy(np.stack(m1)).to(args.device)
                logits0, logits1 = model(
                    xb,
                    semantic_features0=features0,
                    semantic_features1=features1,
                    semantic_species_ids0=species0,
                    semantic_move_ids0=moves0,
                    semantic_species_ids1=species1,
                    semantic_move_ids1=moves1,
                )
                conditional_logits1 = model.all_conditioned_policy_slot1_logits(
                    model.encode_state(xb),
                    features1,
                    species_ids1=species1,
                    move_ids1=moves1,
                )
            elif model.config.slot1_conditioned:
                pooled = model.encode_state(xb)
                logits0 = model.slot0_logits_from_pooled(pooled)
                conditional_logits1 = model.all_conditioned_slot1_logits(pooled)
                logits1 = None
            else:
                logits0, logits1 = model(xb)
                conditional_logits1 = None
        logits0 = logits0.cpu()
        if logits1 is not None:
            logits1 = logits1.cpu()
        if conditional_logits1 is not None:
            conditional_logits1 = conditional_logits1.cpu()

        for offset in range(stop - start):
            row = start + offset
            force_switch = sample_kinds[row] == "force_switch"
            g0 = pick_masked_argmax(logits0[offset], masks0[row])
            g1_mask = _apply_joint_turn_constraints(
                masks1[row],
                a0=g0,
                force_switch=force_switch,
            )
            if conditional_logits1 is not None:
                greedy_logits1 = conditional_logits1[offset, g0]
                greedy_pred = (
                    g0,
                    pick_masked_argmax(greedy_logits1, g1_mask),
                )
                selected = score_autoregressive_legal_joint_actions(
                    logits0[offset],
                    lambda a0, offset=offset: conditional_logits1[offset, a0],
                    masks0[row],
                    lambda a0, row=row: _apply_joint_turn_constraints(
                        masks1[row],
                        a0=a0,
                        force_switch=force_switch,
                    ),
                )
            else:
                assert logits1 is not None
                greedy_pred = (
                    g0,
                    pick_masked_argmax(logits1[offset], g1_mask),
                )
                selected = score_additive_legal_joint_actions(
                    logits0[offset],
                    logits1[offset],
                    masks0[row],
                    lambda a0, row=row: _apply_joint_turn_constraints(
                        masks1[row],
                        a0=a0,
                        force_switch=force_switch,
                    ),
                )
            joint_pred = selected.actions
            legal_pairs_total += selected.legal_pair_count
            decoder_differences += int(joint_pred != greedy_pred)
            _record(greedy, greedy_pred, int(y0[row]), int(y1[row]))
            _record(joint, joint_pred, int(y0[row]), int(y1[row]))

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": str(model_path),
        "model_sha256": _sha256(model_path),
        "measurement_manifest": str(manifest_path),
        "source": args.source,
        "split": args.split,
        "slot1_conditioned": model.config.slot1_conditioned,
        "semantic_actions": bool(model.config.semantic_actions),
        "semantic_residual": bool(getattr(model.config, "semantic_residual", False)),
        "joint_decoder": joint_decoder_name,
        "metadata_fingerprint_sha256": source["report"][
            "metadata_fingerprint_sha256"
        ],
        "dataset_fingerprint_sha256": source["report"].get(
            "dataset_fingerprint_sha256",
            source["report"]["metadata_fingerprint_sha256"],
        ),
        "feature_contract": expected_contract,
        "feature_contract_sha256": contract_fingerprint(expected_contract),
        "exact_reparse_verified": True,
        "counts": {
            "samples": len(tokens),
            "replays": replay_count,
            "decoder_differences": decoder_differences,
            "legal_pairs_total": legal_pairs_total,
            "greedy": greedy,
            joint_decoder_name: joint,
        },
        "metrics": {
            "decoder_difference_rate": decoder_differences / max(1, len(tokens)),
            "mean_legal_pairs": legal_pairs_total / max(1, len(tokens)),
            "greedy": _rates(greedy),
            joint_decoder_name: _rates(joint),
        },
        "metric_note": (
            "Both decoders use independently reconstructed base masks from exact "
            "source replays for normal turns and exact stored pre-choice masks "
            "for partial force-switch rows; every token and action row was "
            "verified against the sealed mmap lineage before scoring."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
