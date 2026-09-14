#!/usr/bin/env python3
"""Supervised behavior cloning training for VGCBehaviorCloner (dual 107-class heads)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, TensorDataset, WeightedRandomSampler

from config.settings import (
    BC_DATASET_PATH,
    BC_MODEL_PATH,
    BC_TRAINING_LOG_DIR,
    CHECKPOINTS_DIR,
    SINGLES_BC_DATASET_PATH,
    SINGLES_BC_MODEL_PATH,
)
from src.doubles.data.action_space_spec import ACTION_PASS, ACTION_UNKNOWN, ACTION_SIZE
from src.doubles.data.semantic_action import (
    SEMANTIC_ACTION_SCHEMA_VERSION,
    semantic_candidate_feature_tensors,
)
from src.core.data.typed_vocab import load_typed_vocab
from src.core.data.state_tokenizer import FIELD_MOVE_START, FIELD_SPECIES
from src.singles.log_action_codec import ACTION_UNKNOWN as SINGLES_ACTION_UNKNOWN
from src.singles.evaluation.eval_pipeline import EvalPipelineConfig, run_eval_pipeline
from src.core.model.transformer_bot import (
    SINGLES_ACTION_SIZE,
    VGCBehaviorCloner,
    VGCBehaviorClonerConfig,
    load_model,
    save_model,
    upgrade_to_semantic_residual,
    upgrade_to_slot1_conditioned,
)
from src.core.training.bc_objective import legal_aware_cross_entropy
from src.core.training.mmap_dataset import (
    build_chunked_datasets,
    build_chunked_dataset,
    DoublesMmapStore,
    has_mmap_dataset,
    load_doubles_sample_count,
    mmap_dataset_dir,
)
from src.core.training.data_contract import (
    assert_contract_compatible,
    build_feature_contract,
    contract_fingerprint,
)
from src.core.training.replay_splits import fraction_indices_by_replay, load_split_indices
from src.core.training.supervision import (
    SUPERVISION_SCHEMA_VERSION,
    combine_sampling_weights,
    dataset_index_order,
    load_reviewed_hard_examples,
    sha256_file,
)

_MASK_NEG = -1e9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_supervised_training_dataset(
    base_dataset: Dataset,
    *,
    mmap_dir: Path,
    train_indices: np.ndarray,
    manifest_path: Path,
    measurement_source: dict,
    source_name: str,
    generator: torch.Generator,
) -> tuple[Dataset, WeightedRandomSampler, dict]:
    """Bind a supervision manifest to the exact measurement training rows."""
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("schema_version", -1)) != SUPERVISION_SCHEMA_VERSION:
        raise SystemExit(f"Unsupported supervision schema: {manifest_path}")
    if manifest.get("split") != "train":
        raise SystemExit("Supervision manifest must target the train split")
    if manifest.get("measurement_source") != source_name:
        raise SystemExit(
            "Supervision source does not match --measurement-source: "
            f"{manifest.get('measurement_source')} != {source_name}"
        )
    expected_fingerprint = measurement_source["report"][
        "metadata_fingerprint_sha256"
    ]
    if manifest.get("measurement_fingerprint_sha256") != expected_fingerprint:
        raise SystemExit(
            "Supervision manifest is bound to a different measurement corpus; "
            "rebuild it before training"
        )

    weights_path = (manifest_path.parent / manifest["weights_file"]).resolve()
    if sha256_file(weights_path) != manifest.get("weights_sha256"):
        raise SystemExit(f"Supervision weights hash mismatch: {weights_path}")
    with np.load(weights_path) as archive:
        global_indices = np.asarray(archive["global_indices"], dtype=np.int64)
        replay_weights = np.asarray(archive["sampling_weights"], dtype=np.float64)
    expected_order = dataset_index_order(mmap_dir, train_indices)
    if not np.array_equal(global_indices, expected_order):
        raise SystemExit(
            "Supervision weights do not align with the current train rows; rebuild them"
        )
    if replay_weights.shape != (len(base_dataset),):
        raise SystemExit(
            f"Supervision weight count {len(replay_weights)} != {len(base_dataset)} rows"
        )

    hard = manifest.get("hard_examples") or {}
    review_path = (manifest_path.parent / hard["review_file"]).resolve()
    expected_review_hash = hard.get("review_sha256")
    actual_review_hash = sha256_file(review_path) if review_path.is_file() else None
    if actual_review_hash != expected_review_hash:
        raise SystemExit(
            "Live review corpus changed after the supervision manifest was built; "
            "rebuild the manifest so reviewed corrections remain auditable"
        )
    hard_dataset, hard_report = load_reviewed_hard_examples(review_path)
    expected_accepted = int((hard.get("report") or {}).get("accepted", 0))
    if int(hard_report.get("accepted", 0)) != expected_accepted:
        raise SystemExit("Live hard-example count differs from the supervision manifest")
    hard_count = len(hard_dataset) if hard_dataset is not None else 0
    target_fraction = float(hard.get("target_fraction", 0.0))
    combined_weights = combine_sampling_weights(
        replay_weights, hard_count, target_fraction
    )
    dataset: Dataset = (
        ConcatDataset((base_dataset, hard_dataset))
        if hard_dataset is not None
        else base_dataset
    )
    # Preserve the baseline's number of optimizer examples per epoch.  Sampling
    # is with replacement because replay balancing intentionally changes the
    # exposure frequency of rows from short and long battles.
    sampler = WeightedRandomSampler(
        torch.as_tensor(combined_weights, dtype=torch.double),
        num_samples=len(base_dataset),
        replacement=True,
        generator=generator,
    )
    summary = {
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "weights_sha256": manifest["weights_sha256"],
        "sampling_report": manifest.get("sampling_report"),
        "hard_examples": {
            "available": hard_count,
            "target_fraction": target_fraction if hard_count else 0.0,
            "report": hard_report,
        },
        "base_train_rows": len(base_dataset),
        "dataset_rows_with_hard_examples": len(dataset),
        "samples_per_epoch": len(base_dataset),
    }
    return dataset, sampler, summary


def _apply_action_mask(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return logits.masked_fill(~mask, _MASK_NEG)


def _mmap_order(mmap_dir: Path, indices: np.ndarray) -> np.ndarray:
    """Return global indices in the same order as ``build_chunked_dataset``."""
    root = json.loads((mmap_dir / "manifest.json").read_text(encoding="utf-8"))
    chunks = root.get("chunks") or []
    indices = np.asarray(indices, dtype=np.int64)
    if not chunks or not isinstance(chunks[0], dict):
        return indices.copy()
    ordered: list[np.ndarray] = []
    offset = 0
    for chunk in chunks:
        n = int(chunk["samples"])
        selected = indices[(indices >= offset) & (indices < offset + n)]
        if selected.size:
            ordered.append(selected)
        offset += n
    return np.concatenate(ordered) if ordered else np.zeros(0, dtype=np.int64)


class _SemanticCandidateDataset(Dataset):
    """Attach roster-aware semantic candidates to a mmap dataset view."""

    def __init__(
        self,
        base: Dataset,
        mmap_dir: Path,
        indices: np.ndarray,
        vocab_path: Path | None,
    ) -> None:
        self.base = base
        self.store = DoublesMmapStore(mmap_dir)
        self.indices = _mmap_order(mmap_dir, indices)
        if len(self.indices) != len(base):
            raise ValueError(
                "Semantic dataset metadata order does not match mmap rows: "
                f"{len(self.indices)} != {len(base)}"
            )
        self.vocab_path = vocab_path.resolve() if vocab_path else None
        self._feature_cache: OrderedDict[tuple, tuple[torch.Tensor, ...]] = OrderedDict()

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        x, y0, y1, mask0, mask1 = self.base[index]
        meta = self.store.get(int(self.indices[index])).get("meta") or {}
        roster = meta.get("roster_species") or []
        # Candidate identities only depend on species/move fields and the full
        # roster, not HP/boost/temporal fields.  Cache these matrices so a long
        # replay does not rebuild the same 107 candidates on every turn.
        frame = x.detach().cpu().numpy()[-13:]
        # Candidate identity depends only on active species/moves and the
        # ordered roster.  HP, boosts, status, disabled flags, and temporal
        # fields change every turn but do not change any semantic candidate;
        # including them here would defeat the cache on long replays.
        identity_fields = [FIELD_SPECIES, *range(FIELD_MOVE_START, FIELD_MOVE_START + 4)]
        relevant = np.concatenate(
            [
                frame[np.ix_([1, 2], identity_fields)].reshape(-1),
                # Keep the compact bench fallback keyed as well for old rows
                # whose metadata lacks the full six-species roster.
                frame[5:9, FIELD_SPECIES].reshape(-1),
            ]
        )
        cache_key = (relevant.tobytes(), tuple(str(item) for item in roster), str(self.vocab_path))
        cached = self._feature_cache.get(cache_key)
        if cached is None:
            features0, species0, moves0 = _semantic_candidate_arrays(
                x, actor_slot=0, vocab_path=self.vocab_path, roster_species=roster
            )
            features1, species1, moves1 = _semantic_candidate_arrays(
                x, actor_slot=1, vocab_path=self.vocab_path, roster_species=roster
            )
            cached = (
                torch.from_numpy(features0),
                torch.from_numpy(species0),
                torch.from_numpy(moves0),
                torch.from_numpy(features1),
                torch.from_numpy(species1),
                torch.from_numpy(moves1),
            )
            self._feature_cache[cache_key] = cached
            self._feature_cache.move_to_end(cache_key)
            # A replay's active species/move tuple is stable over many turns.
            # Keep enough keys for a full MB epoch so shuffled batches do not
            # repeatedly rematerialize the same 107-candidate matrices.  The
            # cache is bounded to avoid unbounded growth when many corpora are
            # mixed in one process.
            while len(self._feature_cache) > 32768:
                self._feature_cache.popitem(last=False)
        else:
            self._feature_cache.move_to_end(cache_key)
        features0, species0, moves0, features1, species1, moves1 = cached
        return (
            x,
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
        )


def _semantic_candidate_arrays(
    tokens: torch.Tensor,
    *,
    actor_slot: int,
    vocab_path: Path | None,
    roster_species: list[str] | tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Build the full candidate matrix from one decoded frame.  Calling
    # semantic_candidate_from_tokens once per action would repeatedly load
    # the typed vocabulary and re-parse the same token frame on every cache
    # miss, dominating semantic training time without changing the features.
    return semantic_candidate_feature_tensors(
        tokens,
        actor_slot=actor_slot,
        vocab_path=vocab_path,
        action_size=ACTION_SIZE,
        roster_species=roster_species,
    )


def _run_epoch(
    model: VGCBehaviorCloner,
    loader: DataLoader,
    *,
    device: str,
    optimizer: torch.optim.Optimizer | None,
    illegal_mass_weight: float,
    illegal_rank_weight: float,
    illegal_rank_margin: float,
    max_batches: int | None = None,
) -> tuple[float, dict[str, float]]:
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    total = 0
    slot_hits = 0.0
    joint_hits = 0.0
    masked_slot_hits = 0.0
    masked_joint_hits = 0.0
    illegal_predictions = 0.0
    valid_slots = 0
    valid_joint_samples = 0
    raw_nll_sum = 0.0
    masked_nll_sum = 0.0
    illegal_mass_nll_sum = 0.0
    illegal_rank_loss_sum = 0.0

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        xb, y0, y1, m0, m1 = [t.to(device) for t in batch]
        if train_mode:
            optimizer.zero_grad()

        slot0_condition = y0.masked_fill(y0 == ACTION_UNKNOWN, ACTION_PASS)
        logits0, logits1 = model(
            xb,
            slot0_actions=(
                slot0_condition if model.config.slot1_conditioned else None
            ),
        )

        objective0 = legal_aware_cross_entropy(
            logits0,
            y0,
            m0,
            ignore_index=ACTION_UNKNOWN,
            illegal_mass_weight=illegal_mass_weight,
            illegal_rank_weight=illegal_rank_weight,
            illegal_rank_margin=illegal_rank_margin,
        )
        objective1 = legal_aware_cross_entropy(
            logits1,
            y1,
            m1,
            ignore_index=ACTION_UNKNOWN,
            illegal_mass_weight=illegal_mass_weight,
            illegal_rank_weight=illegal_rank_weight,
            illegal_rank_margin=illegal_rank_margin,
        )
        loss = objective0.total + objective1.total

        if train_mode:
            loss.backward()
            optimizer.step()

        batch_n = xb.size(0)
        total_loss += loss.item() * batch_n
        total += batch_n

        valid0 = y0 != ACTION_UNKNOWN
        valid1 = y1 != ACTION_UNKNOWN
        with torch.no_grad():
            pred0 = logits0.argmax(1)
            pred1 = logits1.argmax(1)
            masked0 = logits0.masked_fill(~m0, _MASK_NEG).argmax(1)
            masked1 = logits1.masked_fill(~m1, _MASK_NEG).argmax(1)
            slot_hits += (pred0 == y0)[valid0].float().sum().item()
            slot_hits += (pred1 == y1)[valid1].float().sum().item()
            masked_slot_hits += (masked0 == y0)[valid0].float().sum().item()
            masked_slot_hits += (masked1 == y1)[valid1].float().sum().item()
            illegal_predictions += (
                (~m0.gather(1, pred0[:, None]).squeeze(1)) & valid0
            ).float().sum().item()
            illegal_predictions += (
                (~m1.gather(1, pred1[:, None]).squeeze(1)) & valid1
            ).float().sum().item()
            joint_mask = valid0 & valid1
            if joint_mask.any():
                joint_hits += (
                    (pred0 == y0) & (pred1 == y1)
                )[joint_mask].float().sum().item()
                masked_joint_hits += (
                    (masked0 == y0) & (masked1 == y1)
                )[joint_mask].float().sum().item()
            batch_valid_slots = objective0.valid_count + objective1.valid_count
            valid_slots += batch_valid_slots
            valid_joint_samples += int(joint_mask.sum().item())
            raw_nll_sum += float(objective0.raw_nll.item()) * objective0.valid_count
            raw_nll_sum += float(objective1.raw_nll.item()) * objective1.valid_count
            masked_nll_sum += (
                float(objective0.legal_choice_nll.item()) * objective0.valid_count
            )
            masked_nll_sum += (
                float(objective1.legal_choice_nll.item()) * objective1.valid_count
            )
            illegal_mass_nll_sum += (
                float(objective0.illegal_mass_nll.item()) * objective0.valid_count
            )
            illegal_mass_nll_sum += (
                float(objective1.illegal_mass_nll.item()) * objective1.valid_count
            )
            illegal_rank_loss_sum += (
                float(objective0.illegal_rank_loss.item()) * objective0.valid_count
            )
            illegal_rank_loss_sum += (
                float(objective1.illegal_rank_loss.item()) * objective1.valid_count
            )

    denom = max(1, total)
    valid_slot_denom = max(1, valid_slots)
    valid_joint_denom = max(1, valid_joint_samples)
    return total_loss / denom, {
        "slot_top1": slot_hits / valid_slot_denom,
        "joint_top1": joint_hits / valid_joint_denom,
        "teacher_conditioned_masked_slot_top1": masked_slot_hits / valid_slot_denom,
        "teacher_conditioned_masked_joint_top1": masked_joint_hits / valid_joint_denom,
        "raw_illegal_prediction_rate": illegal_predictions / valid_slot_denom,
        "raw_slot_nll": raw_nll_sum / valid_slot_denom,
        "teacher_conditioned_masked_slot_nll": masked_nll_sum / valid_slot_denom,
        "illegal_mass_nll": illegal_mass_nll_sum / valid_slot_denom,
        "illegal_rank_loss": illegal_rank_loss_sum / valid_slot_denom,
    }


def _run_semantic_epoch(
    model: VGCBehaviorCloner,
    loader: DataLoader,
    *,
    device: str,
    optimizer: torch.optim.Optimizer | None,
    illegal_mass_weight: float,
    illegal_rank_weight: float,
    illegal_rank_margin: float,
    max_batches: int | None = None,
) -> tuple[float, dict[str, float]]:
    """Train/evaluate the opt-in candidate-centric semantic action head."""
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    total = 0
    slot_hits = joint_hits = masked_slot_hits = masked_joint_hits = 0.0
    illegal_predictions = 0.0
    valid_slots = valid_joint_samples = 0
    raw_nll_sum = masked_nll_sum = illegal_mass_nll_sum = illegal_rank_loss_sum = 0.0

    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        (
            xb,
            y0,
            y1,
            m0,
            m1,
            features0,
            species0,
            move0,
            features1,
            species1,
            move1,
        ) = [tensor.to(device) for tensor in batch]
        if train_mode:
            optimizer.zero_grad()
        slot0_condition = y0.masked_fill(y0 == ACTION_UNKNOWN, ACTION_PASS)
        logits0, logits1 = model(
            xb,
            slot0_actions=slot0_condition,
            semantic_features0=features0,
            semantic_features1=features1,
            semantic_species_ids0=species0,
            semantic_move_ids0=move0,
            semantic_species_ids1=species1,
            semantic_move_ids1=move1,
        )
        objective0 = legal_aware_cross_entropy(
            logits0,
            y0,
            m0,
            ignore_index=ACTION_UNKNOWN,
            illegal_mass_weight=illegal_mass_weight,
            illegal_rank_weight=illegal_rank_weight,
            illegal_rank_margin=illegal_rank_margin,
        )
        objective1 = legal_aware_cross_entropy(
            logits1,
            y1,
            m1,
            ignore_index=ACTION_UNKNOWN,
            illegal_mass_weight=illegal_mass_weight,
            illegal_rank_weight=illegal_rank_weight,
            illegal_rank_margin=illegal_rank_margin,
        )
        loss = objective0.total + objective1.total
        if train_mode:
            loss.backward()
            optimizer.step()

        batch_n = xb.size(0)
        total_loss += float(loss.item()) * batch_n
        total += batch_n
        valid0 = y0 != ACTION_UNKNOWN
        valid1 = y1 != ACTION_UNKNOWN
        with torch.no_grad():
            pred0, pred1 = logits0.argmax(1), logits1.argmax(1)
            masked0 = logits0.masked_fill(~m0, _MASK_NEG).argmax(1)
            masked1 = logits1.masked_fill(~m1, _MASK_NEG).argmax(1)
            slot_hits += (pred0 == y0)[valid0].float().sum().item()
            slot_hits += (pred1 == y1)[valid1].float().sum().item()
            masked_slot_hits += (masked0 == y0)[valid0].float().sum().item()
            masked_slot_hits += (masked1 == y1)[valid1].float().sum().item()
            illegal_predictions += (
                (~m0.gather(1, pred0[:, None]).squeeze(1)) & valid0
            ).float().sum().item()
            illegal_predictions += (
                (~m1.gather(1, pred1[:, None]).squeeze(1)) & valid1
            ).float().sum().item()
            joint_mask = valid0 & valid1
            if joint_mask.any():
                joint_hits += ((pred0 == y0) & (pred1 == y1))[joint_mask].float().sum().item()
                masked_joint_hits += (
                    (masked0 == y0) & (masked1 == y1)
                )[joint_mask].float().sum().item()
            count = objective0.valid_count + objective1.valid_count
            valid_slots += count
            valid_joint_samples += int(joint_mask.sum().item())
            raw_nll_sum += float(objective0.raw_nll.item()) * objective0.valid_count
            raw_nll_sum += float(objective1.raw_nll.item()) * objective1.valid_count
            masked_nll_sum += float(objective0.legal_choice_nll.item()) * objective0.valid_count
            masked_nll_sum += float(objective1.legal_choice_nll.item()) * objective1.valid_count
            illegal_mass_nll_sum += float(objective0.illegal_mass_nll.item()) * objective0.valid_count
            illegal_mass_nll_sum += float(objective1.illegal_mass_nll.item()) * objective1.valid_count
            illegal_rank_loss_sum += float(objective0.illegal_rank_loss.item()) * objective0.valid_count
            illegal_rank_loss_sum += float(objective1.illegal_rank_loss.item()) * objective1.valid_count

    denom = max(1, total)
    slot_denom = max(1, valid_slots)
    joint_denom = max(1, valid_joint_samples)
    return total_loss / denom, {
        "slot_top1": slot_hits / slot_denom,
        "joint_top1": joint_hits / joint_denom,
        "teacher_conditioned_masked_slot_top1": masked_slot_hits / slot_denom,
        "teacher_conditioned_masked_joint_top1": masked_joint_hits / joint_denom,
        "raw_illegal_prediction_rate": illegal_predictions / slot_denom,
        "raw_slot_nll": raw_nll_sum / slot_denom,
        "teacher_conditioned_masked_slot_nll": masked_nll_sum / slot_denom,
        "illegal_mass_nll": illegal_mass_nll_sum / slot_denom,
        "illegal_rank_loss": illegal_rank_loss_sum / slot_denom,
    }


def _run_singles_epoch(
    model: VGCBehaviorCloner,
    loader: DataLoader,
    *,
    device: str,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    masked_loss: bool = False,
) -> tuple[float, dict[str, float]]:
    train_mode = optimizer is not None
    model.train(train_mode)
    total_loss = 0.0
    total = 0
    hits = 0.0
    valid = 0.0

    for batch in loader:
        xb, y, mask = [t.to(device) for t in batch]
        if train_mode:
            optimizer.zero_grad()

        logits = model(xb)
        loss_logits = _apply_action_mask(logits, mask) if masked_loss else logits
        loss = loss_fn(loss_logits, y)

        if train_mode:
            loss.backward()
            optimizer.step()

        batch_n = xb.size(0)
        total_loss += loss.item() * batch_n
        total += batch_n

        label_valid = y != SINGLES_ACTION_UNKNOWN
        with torch.no_grad():
            pred = logits.argmax(1)
            hits += (pred == y)[label_valid].float().sum().item()
            valid += label_valid.float().sum().item()

    denom = max(1, total)
    return total_loss / denom, {
        "top1": hits / max(1.0, valid),
    }


def _plot_curves(history: list[dict], out_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [row["val_slot_top1"] for row in history], label="val slot top-1")
    axes[1].plot(epochs, [row["val_joint_top1"] for row in history], label="val joint top-1")
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_singles_curves(history: list[dict], out_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, [row["val_top1"] for row in history], label="val top-1")
    axes[1].set_title("Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _train_singles(args: argparse.Namespace) -> None:
    dataset_path = args.dataset or SINGLES_BC_DATASET_PATH
    out_path = args.out or SINGLES_BC_MODEL_PATH
    log_dir = BC_TRAINING_LOG_DIR / "singles"

    data = torch.load(dataset_path, map_location="cpu", weights_only=False)
    if "action_mask" not in data:
        raise SystemExit(
            f"Dataset {dataset_path} lacks action_mask. "
            "Re-run: python scripts/parse_replays.py --format singles"
        )

    x = torch.as_tensor(data["token_ids"], dtype=torch.long)
    y = torch.as_tensor(data["action"], dtype=torch.long)
    mask = torch.as_tensor(data["action_mask"], dtype=torch.bool)

    n = x.shape[0]
    if n == 0:
        raise SystemExit(f"No samples in {dataset_path}")

    idx = torch.randperm(n)
    split = int(n * (1.0 - args.val_frac))
    train_idx, val_idx = idx[:split], idx[split:]

    train_ds = TensorDataset(x[train_idx], y[train_idx], mask[train_idx])
    val_ds = TensorDataset(x[val_idx], y[val_idx], mask[val_idx])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, pin_memory=True)

    model = VGCBehaviorCloner(
        VGCBehaviorClonerConfig(action_space="singles", action_size=SINGLES_ACTION_SIZE)
    ).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(ignore_index=SINGLES_ACTION_UNKNOWN)

    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    stale_epochs = 0
    history: list[dict] = []

    masked_loss = False
    print(
        f"[singles] Training on {len(train_ds)} samples, validating on {len(val_ds)} "
        f"(batch_size={args.batch_size}, device={args.device}, masked_loss={masked_loss})"
    )

    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics = _run_singles_epoch(
            model,
            train_loader,
            device=args.device,
            loss_fn=loss_fn,
            optimizer=opt,
            masked_loss=masked_loss,
        )
        val_loss, val_metrics = _run_singles_epoch(
            model,
            val_loader,
            device=args.device,
            loss_fn=loss_fn,
            optimizer=None,
            masked_loss=masked_loss,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_top1": train_metrics["top1"],
            "val_top1": val_metrics["top1"],
        }
        history.append(row)
        print(
            f"epoch {epoch:02d}: "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_top1={val_metrics['top1']:.3f}"
        )

        epoch_ckpt = CHECKPOINTS_DIR / f"singles_bc_epoch_{epoch:02d}.pt"
        save_model(model, epoch_ckpt, extra={"epoch": epoch, **row})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stale_epochs = 0
            save_model(
                model,
                out_path,
                extra={"best_val_loss": val_loss, "epoch": epoch, **row},
            )
        else:
            stale_epochs += 1

        _plot_singles_curves(history, log_dir / "latest.png")

        if stale_epochs >= args.patience:
            print(f"Early stopping: val loss plateaued for {args.patience} epochs.")
            break

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    singles_contract = build_feature_contract(
        action_size=model.config.action_size,
        n_tokens=model.config.n_tokens,
        n_fields=model.config.n_fields,
    )
    summary = {
        "format": "singles",
        "dataset": str(dataset_path),
        "samples": n,
        "train_samples": len(train_ds),
        "val_samples": len(val_ds),
        "batch_size": args.batch_size,
        "device": args.device,
        "masked_loss": masked_loss,
        "best_val_loss": best_val_loss,
        "epochs_run": len(history),
        "history": history,
        "model": str(out_path),
        "timestamp": stamp,
        "dataset_sha256": _sha256(dataset_path),
        "feature_contract": singles_contract,
        "feature_contract_sha256": contract_fingerprint(singles_contract),
    }
    summary_path = log_dir / f"train_summary_{stamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (log_dir / "train_summary_latest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved summary to {summary_path}")
    print(f"Best model: {out_path} (val_loss={best_val_loss:.4f})")

    if not args.skip_post_eval:
        print("\n--- Post-training eval (BC examples + inference trace) ---")
        run_eval_pipeline(
            EvalPipelineConfig(
                model_path=out_path,
                device=args.device,
                skip_replays=True,
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BC Transformer")
    parser.add_argument(
        "--format",
        choices=("doubles", "singles"),
        default="doubles",
        help="doubles=VGC dual-head; singles=22-class head_singles",
    )
    parser.add_argument("--dataset", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=0, help="0 = auto (512 cuda, 256 cpu)")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--dim-feedforward", type=int, default=512)
    parser.add_argument(
        "--illegal-mass-weight",
        type=float,
        default=1.0,
        help=(
            "Doubles only: weight on -log P(any legal action). "
            "1.0 exactly recovers historical raw CE; >1 suppresses illegal mass."
        ),
    )
    parser.add_argument(
        "--init-model",
        type=Path,
        default=None,
        help="Doubles only: warm-start from this model checkpoint",
    )
    parser.add_argument(
        "--slot1-conditioned",
        action="store_true",
        help=(
            "Doubles only: upgrade/train an autoregressive slot-B head "
            "conditioned on the logged slot-A action"
        ),
    )
    parser.add_argument(
        "--illegal-rank-weight",
        type=float,
        default=0.0,
        help="Doubles only: weight on softplus(highest_illegal - highest_legal + margin)",
    )
    parser.add_argument(
        "--illegal-rank-margin",
        type=float,
        default=0.0,
        help="Doubles only: desired legal-over-illegal logit margin",
    )
    parser.add_argument("--seed", type=int, default=20260823)
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Doubles epoch-checkpoint directory (default: configured checkpoints dir)",
    )
    parser.add_argument(
        "--training-log-dir",
        type=Path,
        default=None,
        help="Doubles curves and summaries directory (default: configured BC log dir)",
    )
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument(
        "--measurement-manifest",
        type=Path,
        default=None,
        help="Use replay-grouped train/validation indices from this manifest",
    )
    parser.add_argument(
        "--measurement-source",
        default="reg_mb",
        help="Source name within --measurement-manifest",
    )
    parser.add_argument(
        "--train-fraction",
        type=float,
        default=1.0,
        help="Deterministic fraction of replay-grouped train rows (data-scaling curves)",
    )
    parser.add_argument(
        "--pretrain-source",
        action="append",
        default=[],
        help=(
            "Optional pretraining-only source in --measurement-manifest; repeat for "
            "multiple sources. Validation/test remain authoritative."
        ),
    )
    parser.add_argument(
        "--pretrain-fraction",
        type=float,
        default=1.0,
        help="Replay-grouped fraction of each optional pretraining source",
    )
    parser.add_argument(
        "--pretrain-ratio",
        "--ma-ratio",
        dest="pretrain_ratio",
        type=float,
        default=None,
        help=(
            "Joint-sampling ratio of optional source rows relative to authoritative "
            "MB rows (e.g. 0.1, 0.5, 1.0). Omitting preserves legacy concatenation."
        ),
    )
    parser.add_argument(
        "--max-updates",
        type=int,
        default=None,
        help=(
            "Cap total optimizer updates across epochs. Use this to compare MB-only "
            "and MA-mixed runs at identical compute."
        ),
    )
    parser.add_argument(
        "--pretrain-mode",
        choices=("joint", "warmup"),
        default="joint",
        help="How optional legacy MA sources are exposed: joint mixing or warmup then MB fine-tune",
    )
    parser.add_argument(
        "--pretrain-epochs",
        type=int,
        default=1,
        help="Warmup epochs when --pretrain-mode=warmup",
    )
    parser.add_argument(
        "--typed-vocab",
        type=Path,
        default=None,
        help="Typed vocabulary used to build the dataset (must match its contract)",
    )
    parser.add_argument(
        "--mechanics-encoding",
        action="store_true",
        help="Enable compact mechanics flags used when parsing the dataset",
    )
    parser.add_argument(
        "--semantic-actions",
        action="store_true",
        help=(
            "Doubles only: train the opt-in candidate-centric semantic policy with "
            "learned species/move embeddings"
        ),
    )
    parser.add_argument(
        "--semantic-residual",
        action="store_true",
        help=(
            "Doubles only: add semantic logits to the flat policy through a "
            "learnable alpha initialized at zero (requires --semantic-actions)"
        ),
    )
    parser.add_argument(
        "--supervision-manifest",
        type=Path,
        default=None,
        help=(
            "Doubles only: train-split sampling weights and reviewed live "
            "corrections bound to --measurement-manifest"
        ),
    )
    parser.add_argument(
        "--patience", type=int, default=4, help="Early stopping patience (val loss)"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--skip-post-eval",
        action="store_true",
        help="Skip post-training BC examples + inference trace",
    )
    args = parser.parse_args()

    if args.illegal_mass_weight < 0:
        parser.error("--illegal-mass-weight must be non-negative")
    if args.illegal_rank_weight < 0:
        parser.error("--illegal-rank-weight must be non-negative")
    if args.max_updates is not None and args.max_updates <= 0:
        parser.error("--max-updates must be positive")
    if args.pretrain_ratio is not None and args.pretrain_ratio <= 0.0:
        parser.error("--pretrain-ratio must be positive")
    if args.pretrain_epochs <= 0:
        parser.error("--pretrain-epochs must be positive")
    if not 0.0 < args.train_fraction <= 1.0:
        parser.error("--train-fraction must be in (0, 1]")
    if not 0.0 < args.pretrain_fraction <= 1.0:
        parser.error("--pretrain-fraction must be in (0, 1]")
    if args.supervision_manifest is not None and args.measurement_manifest is None:
        parser.error("--supervision-manifest requires --measurement-manifest")
    if args.pretrain_source and args.measurement_manifest is None:
        parser.error("--pretrain-source requires --measurement-manifest")
    if args.pretrain_source and args.supervision_manifest is not None:
        parser.error("--pretrain-source cannot be combined with --supervision-manifest")
    if args.pretrain_mode == "warmup" and not args.pretrain_source:
        parser.error("--pretrain-mode=warmup requires --pretrain-source")
    if args.pretrain_mode == "warmup" and args.pretrain_ratio is not None:
        parser.error("--pretrain-ratio is only defined for --pretrain-mode=joint")
    if args.semantic_actions and args.format != "doubles":
        parser.error("--semantic-actions is currently supported for doubles only")
    if args.semantic_residual and not args.semantic_actions:
        parser.error("--semantic-residual requires --semantic-actions")
    if args.semantic_actions and args.typed_vocab is None:
        parser.error(
            "--semantic-actions requires --typed-vocab so species/move identities "
            "are learned as categorical embeddings rather than all-unknown IDs"
        )
    if args.semantic_actions and args.supervision_manifest is not None:
        parser.error(
            "--semantic-actions cannot combine with --supervision-manifest until "
            "reviewed hard-example rows carry roster metadata"
        )
    if args.typed_vocab is not None:
        os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab.resolve())
    if args.mechanics_encoding:
        os.environ["POKEMON_MECHANICS_ENCODING"] = "1"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    if args.batch_size <= 0:
        args.batch_size = 512 if args.device.startswith("cuda") else 256

    if args.format == "singles":
        if args.dataset is None:
            args.dataset = SINGLES_BC_DATASET_PATH
        if args.out is None:
            args.out = SINGLES_BC_MODEL_PATH
        _train_singles(args)
        return

    measurement_source = None
    source_contract: dict | None = None
    requested_contract = build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=args.mechanics_encoding,
    )
    pretrain_sources: list[dict] = []
    pretrain_datasets: list[Dataset] = []
    pretrain_specs: list[tuple[Path, np.ndarray]] = []
    if args.measurement_manifest is not None:
        mmap_dir, train_idx, measurement_source = load_split_indices(
            args.measurement_manifest.resolve(), args.measurement_source, "train"
        )
        val_mmap_dir, val_idx, _ = load_split_indices(
            args.measurement_manifest.resolve(), args.measurement_source, "validation"
        )
        if val_mmap_dir != mmap_dir:
            raise SystemExit("Measurement train and validation splits use different datasets")
        if args.train_fraction < 1.0:
            train_idx = fraction_indices_by_replay(
                mmap_dir,
                train_idx,
                args.train_fraction,
                seed=args.seed,
                salt="authoritative_train_fraction",
            )
        source_contract = (measurement_source.get("report") or {}).get(
            "feature_contract"
        )
        if source_contract:
            assert_contract_compatible(
                source_contract,
                requested_contract,
                context=f"measurement source {args.measurement_source}",
            )
        args.dataset = mmap_dir
        for pretrain_name in args.pretrain_source:
            pre_mmap_dir, pre_idx, pre_source = load_split_indices(
                args.measurement_manifest.resolve(), pretrain_name, "pretrain"
            )
            pre_source_contract = (pre_source.get("report") or {}).get(
                "feature_contract"
            )
            if pre_source_contract:
                assert_contract_compatible(
                    source_contract or requested_contract,
                    pre_source_contract,
                    context=f"pretraining source {pretrain_name}",
                )
            if args.pretrain_fraction < 1.0:
                pre_idx = fraction_indices_by_replay(
                    pre_mmap_dir,
                    pre_idx,
                    args.pretrain_fraction,
                    seed=args.seed,
                    salt=f"pretrain:{pretrain_name}",
                )
            pretrain_datasets.append(build_chunked_dataset(pre_mmap_dir, pre_idx))
            pretrain_specs.append((pre_mmap_dir, np.asarray(pre_idx, dtype=np.int64)))
            pretrain_sources.append(
                {
                    "name": pretrain_name,
                    "mmap_dir": str(pre_mmap_dir),
                    "rows": len(pre_idx),
                    "fraction": args.pretrain_fraction,
                    "fingerprint": (pre_source.get("report") or {}).get(
                        "metadata_fingerprint_sha256"
                    ),
                    "feature_contract_sha256": contract_fingerprint(
                        pre_source_contract
                    )
                    if pre_source_contract
                    else None,
                }
            )
    elif args.dataset is None:
        args.dataset = BC_DATASET_PATH
    if args.out is None:
        args.out = BC_MODEL_PATH

    if args.measurement_manifest is None:
        mmap_dir = mmap_dataset_dir(args.dataset)
    if not has_mmap_dataset(mmap_dir):
        raise SystemExit(
            f"No mmap dataset at {mmap_dir}. "
            "Run: python scripts/build_bc_mmap.py"
        )

    # Bind every checkpoint and summary to both the representation contract and
    # the exact mmap manifest.  The latter catches a dataset replacement even
    # when the tokenizer/vocabulary settings happen to be unchanged.
    dataset_manifest_path = mmap_dir / "manifest.json"
    dataset_manifest = json.loads(dataset_manifest_path.read_text(encoding="utf-8"))
    manifest_contract = dataset_manifest.get("feature_contract")
    if source_contract is None:
        source_contract = manifest_contract
    elif manifest_contract:
        assert_contract_compatible(
            source_contract,
            manifest_contract,
            context=f"dataset manifest for {args.measurement_source}",
        )
    if source_contract:
        assert_contract_compatible(
            source_contract,
            requested_contract,
            context=f"training dataset {mmap_dir}",
        )
    training_contract = source_contract or requested_contract
    dataset_fingerprint = (
        (measurement_source.get("report") or {}).get("dataset_fingerprint_sha256")
        if measurement_source
        else None
    ) or _sha256(dataset_manifest_path)

    n = load_doubles_sample_count(mmap_dir)
    if n == 0:
        raise SystemExit(f"No samples in {mmap_dir}")

    if args.measurement_manifest is None:
        print(
            "WARNING: using a row-random split, which can leak replay state. "
            "Use --measurement-manifest for comparable model results.",
            flush=True,
        )
        idx = torch.randperm(n).numpy()
        split = int(n * (1.0 - args.val_frac))
        train_idx, val_idx = idx[:split], idx[split:]

    train_ds, val_ds = build_chunked_datasets(mmap_dir, train_idx, val_idx)
    base_train_samples = len(train_ds)
    loader_generator = torch.Generator().manual_seed(args.seed)
    supervision_summary = None
    train_sampler = None
    if args.supervision_manifest is not None:
        if measurement_source is None:
            raise SystemExit("Supervision requires a resolved measurement source")
        train_ds, train_sampler, supervision_summary = _load_supervised_training_dataset(
            train_ds,
            mmap_dir=mmap_dir,
            train_indices=train_idx,
            manifest_path=args.supervision_manifest,
            measurement_source=measurement_source,
            source_name=args.measurement_source,
            generator=loader_generator,
        )

    if args.semantic_actions:
        semantic_vocab_path = args.typed_vocab.resolve() if args.typed_vocab else None
        if semantic_vocab_path is None:
            print(
                "WARNING: --semantic-actions without --typed-vocab leaves identity "
                "embedding IDs at unknown; use the typed MB/MA corpus for learning.",
                flush=True,
            )
        train_ds = _SemanticCandidateDataset(
            train_ds, mmap_dir, train_idx, semantic_vocab_path
        )
        val_ds = _SemanticCandidateDataset(
            val_ds, mmap_dir, val_idx, semantic_vocab_path
        )
        pretrain_datasets = [
            _SemanticCandidateDataset(dataset, source_dir, source_idx, semantic_vocab_path)
            for dataset, (source_dir, source_idx) in zip(pretrain_datasets, pretrain_specs)
        ]

    warmup_loader = None
    if pretrain_datasets and args.pretrain_mode == "joint":
        train_ds = ConcatDataset([train_ds, *pretrain_datasets])
        if args.pretrain_ratio is not None:
            # Weight the concatenated rows so total expected MA exposure is an
            # explicit ratio of MB exposure, independent of corpus size.
            weights = np.concatenate(
                [
                    np.ones(len(train_ds.datasets[0]), dtype=np.float64),
                    *[
                        np.full(
                            len(dataset),
                            float(args.pretrain_ratio) * base_train_samples / max(1, len(dataset)),
                            dtype=np.float64,
                        )
                        for dataset in pretrain_datasets
                    ],
                ]
            )
            steps_per_epoch = max(1, int(np.ceil(base_train_samples / args.batch_size)))
            train_sampler = WeightedRandomSampler(
                torch.as_tensor(weights, dtype=torch.double),
                num_samples=steps_per_epoch * args.batch_size,
                replacement=True,
                generator=loader_generator,
            )
    elif pretrain_datasets and args.pretrain_mode == "warmup":
        warmup_ds = ConcatDataset(pretrain_datasets)
        warmup_loader = DataLoader(
            warmup_ds,
            batch_size=args.batch_size,
            shuffle=True,
            pin_memory=True,
            num_workers=0,
            generator=loader_generator,
        )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        pin_memory=True,
        num_workers=0,
        generator=loader_generator if train_sampler is None else None,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, pin_memory=True, num_workers=0)

    init_model_sha256 = None
    semantic_config: dict[str, int | bool] = {
        "semantic_actions": bool(args.semantic_actions),
        "semantic_residual": bool(args.semantic_residual),
    }
    semantic_contract = None
    if args.semantic_actions and args.typed_vocab is not None:
        tables = load_typed_vocab(str(args.typed_vocab.resolve()))
        semantic_config.update(
            {
                "semantic_species_vocab_size": max(tables.get("species", {}).values(), default=0) + 1,
                "semantic_move_vocab_size": max(tables.get("move", {}).values(), default=0) + 1,
            }
        )
        semantic_contract = {
            "schema_version": SEMANTIC_ACTION_SCHEMA_VERSION,
            "typed_vocab_sha256": training_contract.get("typed_vocab_sha256"),
            "typed_vocab": str(args.typed_vocab.resolve()),
            "species_vocab_size": semantic_config["semantic_species_vocab_size"],
            "move_vocab_size": semantic_config["semantic_move_vocab_size"],
            "identity_representation": "categorical_embedding",
            "policy_head": (
                "semantic_residual" if args.semantic_residual else "semantic_replacement"
            ),
        }
    elif args.semantic_actions:
        semantic_contract = {
            "schema_version": SEMANTIC_ACTION_SCHEMA_VERSION,
            "typed_vocab_sha256": None,
            "typed_vocab": None,
            "species_vocab_size": 4096,
            "move_vocab_size": 4096,
            "identity_representation": "categorical_embedding",
            "policy_head": (
                "semantic_residual" if args.semantic_residual else "semantic_replacement"
            ),
        }
    if args.init_model is not None:
        init_path = args.init_model.resolve()
        init_expected_contract = (
            (measurement_source.get("report") or {}).get("feature_contract")
            if measurement_source is not None
            else None
        )
        model = load_model(
            init_path,
            device=args.device,
            expected_contract=init_expected_contract,
        )
        if model.action_space != "doubles":
            raise SystemExit(f"Initial model is not a doubles model: {init_path}")
        initial_semantic = bool(getattr(model.config, "semantic_actions", False))
        initial_residual = bool(getattr(model.config, "semantic_residual", False))
        if args.semantic_residual and not initial_semantic:
            if args.typed_vocab is None:
                raise SystemExit(
                    "Adding a semantic residual to a flat checkpoint requires "
                    "--typed-vocab"
                )
            tables = load_typed_vocab(str(args.typed_vocab.resolve()))
            model = upgrade_to_semantic_residual(
                model,
                species_vocab_size=max(tables.get("species", {}).values(), default=0) + 1,
                move_vocab_size=max(tables.get("move", {}).values(), default=0) + 1,
            )
            initial_semantic = True
            initial_residual = True
        if initial_semantic != bool(args.semantic_actions) or initial_residual != bool(
            args.semantic_residual
        ):
            raise SystemExit(
                "Initial checkpoint semantic/residual settings do not match the "
                "requested --semantic-actions/--semantic-residual configuration"
            )
        if args.slot1_conditioned:
            model = upgrade_to_slot1_conditioned(model)
        init_model_sha256 = _sha256(init_path)
    else:
        model = VGCBehaviorCloner(
            VGCBehaviorClonerConfig(
                d_model=args.d_model,
                nhead=args.nhead,
                num_layers=args.num_layers,
                dim_feedforward=args.dim_feedforward,
                slot1_conditioned=args.slot1_conditioned,
                **semantic_config,
            )
        ).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Keep performance measurements with the training artifact.  This is
    # intentionally measured in the child process so CUDA's allocator peak is
    # not polluted by a preceding evaluator or another architecture run.
    training_started = time.perf_counter()
    if args.device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(torch.device(args.device))

    checkpoint_dir = args.checkpoint_dir or CHECKPOINTS_DIR
    training_log_dir = args.training_log_dir or BC_TRAINING_LOG_DIR
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    training_log_dir.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    stale_epochs = 0
    history: list[dict] = []

    print(
        f"Training on {len(train_ds)} rows ({base_train_samples:,} authoritative), "
        f"validating on {len(val_ds)} "
        f"(batch_size={args.batch_size}, device={args.device}, "
        f"illegal_mass_weight={args.illegal_mass_weight:g}, "
        f"illegal_rank_weight={args.illegal_rank_weight:g}, "
        f"illegal_rank_margin={args.illegal_rank_margin:g}, "
        f"slot1_conditioned={model.config.slot1_conditioned}, "
        f"semantic_actions={args.semantic_actions}, "
        f"semantic_residual={args.semantic_residual}, seed={args.seed})"
    )
    if args.init_model is not None:
        print(f"Warm start: {args.init_model} (sha256={init_model_sha256})")
    if supervision_summary is not None:
        hard = supervision_summary["hard_examples"]
        print(
            f"Supervision: replay-balanced sampling from "
            f"{supervision_summary['manifest']} "
            f"(hard_examples={hard['available']}, "
            f"hard_fraction={hard['target_fraction']:.3f})"
        )
    if pretrain_sources:
        print(
            "Pretraining sources: "
            + ", ".join(
                f"{row['name']}={row['rows']:,} rows" for row in pretrain_sources
            ),
            flush=True,
        )

    epoch_runner = _run_semantic_epoch if args.semantic_actions else _run_epoch
    updates_done = 0
    if warmup_loader is not None:
        print(
            f"Legacy MA warmup: {len(warmup_loader.dataset):,} rows for "
            f"{args.pretrain_epochs} epoch(s)",
            flush=True,
        )
        for warm_epoch in range(1, args.pretrain_epochs + 1):
            if args.max_updates is not None and updates_done >= args.max_updates:
                break
            remaining = None if args.max_updates is None else args.max_updates - updates_done
            warm_batches = None if remaining is None else min(len(warmup_loader), remaining)
            epoch_runner(
                model,
                warmup_loader,
                device=args.device,
                optimizer=opt,
                illegal_mass_weight=args.illegal_mass_weight,
                illegal_rank_weight=args.illegal_rank_weight,
                illegal_rank_margin=args.illegal_rank_margin,
                max_batches=warm_batches,
            )
            updates_done += len(warmup_loader) if warm_batches is None else warm_batches

    for epoch in range(1, args.epochs + 1):
        if args.max_updates is not None and updates_done >= args.max_updates:
            break
        remaining = None if args.max_updates is None else args.max_updates - updates_done
        train_batches = None if remaining is None else min(len(train_loader), remaining)
        train_loss, train_metrics = epoch_runner(
            model,
            train_loader,
            device=args.device,
            optimizer=opt,
            illegal_mass_weight=args.illegal_mass_weight,
            illegal_rank_weight=args.illegal_rank_weight,
            illegal_rank_margin=args.illegal_rank_margin,
            max_batches=train_batches,
        )
        updates_done += len(train_loader) if train_batches is None else train_batches
        val_loss, val_metrics = epoch_runner(
            model,
            val_loader,
            device=args.device,
            optimizer=None,
            illegal_mass_weight=args.illegal_mass_weight,
            illegal_rank_weight=args.illegal_rank_weight,
            illegal_rank_margin=args.illegal_rank_margin,
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        print(
            f"epoch {epoch:02d}: "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_slot_top1={val_metrics['slot_top1']:.3f} "
            f"val_joint_top1={val_metrics['joint_top1']:.3f} "
            f"val_illegal={val_metrics['raw_illegal_prediction_rate']:.3f} "
            f"val_raw_nll={val_metrics['raw_slot_nll']:.3f}"
        )

        epoch_ckpt = checkpoint_dir / f"bc_epoch_{epoch:02d}.pt"
        checkpoint_extra = {
            "epoch": epoch,
            "objective": (
                "legal_choice_nll + illegal_mass_weight * illegal_mass_nll + "
                "illegal_rank_weight * illegal_rank_loss"
            ),
            "illegal_mass_weight": args.illegal_mass_weight,
            "illegal_rank_weight": args.illegal_rank_weight,
            "illegal_rank_margin": args.illegal_rank_margin,
            "slot1_conditioned": model.config.slot1_conditioned,
            "model_config": model.config.__dict__,
            "train_fraction": args.train_fraction,
            "seed": args.seed,
            "init_model": str(args.init_model) if args.init_model is not None else None,
            "init_model_sha256": init_model_sha256,
            "supervision": supervision_summary,
            "pretrain_sources": pretrain_sources,
            "pretrain_mode": args.pretrain_mode,
            "pretrain_ratio": args.pretrain_ratio,
            "max_updates": args.max_updates,
            "optimizer_updates": updates_done,
            "semantic_actions": args.semantic_actions,
            "semantic_residual": args.semantic_residual,
            "semantic_residual_alpha": (
                float(model.semantic_residual_alpha.detach().cpu().item())
                if getattr(model, "semantic_residual_alpha", None) is not None
                else None
            ),
            "semantic_action_schema_version": (
                SEMANTIC_ACTION_SCHEMA_VERSION if args.semantic_actions else None
            ),
            "semantic_contract": semantic_contract,
            "feature_contract": training_contract,
            "feature_contract_sha256": contract_fingerprint(training_contract),
            "dataset_fingerprint_sha256": dataset_fingerprint,
            "dataset_manifest": str(dataset_manifest_path.resolve()),
            "measurement_manifest": (
                str(args.measurement_manifest.resolve())
                if args.measurement_manifest is not None
                else None
            ),
            "measurement_source": args.measurement_source if measurement_source else None,
            **row,
        }
        save_model(model, epoch_ckpt, extra=checkpoint_extra)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            stale_epochs = 0
            save_model(
                model,
                args.out,
                extra={"best_val_loss": val_loss, **checkpoint_extra},
            )
        else:
            stale_epochs += 1

        _plot_curves(history, training_log_dir / "latest.png")

        if stale_epochs >= args.patience:
            print(f"Early stopping: val loss plateaued for {args.patience} epochs.")
            break

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    training_seconds = max(0.0, time.perf_counter() - training_started)
    optimizer_examples = int(updates_done * args.batch_size)
    peak_memory_allocated = None
    peak_memory_reserved = None
    if args.device.startswith("cuda") and torch.cuda.is_available():
        device_index = torch.device(args.device)
        peak_memory_allocated = int(torch.cuda.max_memory_allocated(device_index))
        peak_memory_reserved = int(torch.cuda.max_memory_reserved(device_index))
    summary = {
        "dataset": str(args.dataset),
        "samples": n,
        "train_samples": base_train_samples,
        "train_dataset_rows": len(train_ds),
        "val_samples": len(val_ds),
        "batch_size": args.batch_size,
        "device": args.device,
        "objective": (
            "legal_choice_nll + illegal_mass_weight * illegal_mass_nll + "
            "illegal_rank_weight * illegal_rank_loss"
        ),
        "illegal_mass_weight": args.illegal_mass_weight,
        "illegal_rank_weight": args.illegal_rank_weight,
        "illegal_rank_margin": args.illegal_rank_margin,
        "slot1_conditioned": model.config.slot1_conditioned,
        "model_config": model.config.__dict__,
        "train_fraction": args.train_fraction,
        "seed": args.seed,
        "init_model": str(args.init_model) if args.init_model is not None else None,
        "init_model_sha256": init_model_sha256,
        "supervision": supervision_summary,
        "pretrain_sources": pretrain_sources,
        "pretrain_mode": args.pretrain_mode,
        "pretrain_ratio": args.pretrain_ratio,
        "max_updates": args.max_updates,
        "optimizer_updates": updates_done,
        "optimizer_examples": optimizer_examples,
        "training_seconds": training_seconds,
        "examples_per_second": optimizer_examples / max(training_seconds, 1e-9),
        "peak_memory_allocated_bytes": peak_memory_allocated,
        "peak_memory_reserved_bytes": peak_memory_reserved,
        "semantic_actions": args.semantic_actions,
        "semantic_residual": args.semantic_residual,
        "semantic_residual_alpha": (
            float(model.semantic_residual_alpha.detach().cpu().item())
            if getattr(model, "semantic_residual_alpha", None) is not None
            else None
        ),
        "semantic_action_schema_version": (
            SEMANTIC_ACTION_SCHEMA_VERSION if args.semantic_actions else None
        ),
        "semantic_contract": semantic_contract,
        "feature_contract": training_contract,
        "feature_contract_sha256": contract_fingerprint(training_contract),
        "dataset_fingerprint_sha256": dataset_fingerprint,
        "dataset_manifest": str(dataset_manifest_path.resolve()),
        "best_val_loss": best_val_loss,
        "epochs_run": len(history),
        "history": history,
        "model": str(args.out),
        "timestamp": stamp,
        "measurement_manifest": (
            str(args.measurement_manifest.resolve())
            if args.measurement_manifest is not None
            else None
        ),
        "measurement_source": args.measurement_source if measurement_source else None,
        "measurement_fingerprint_sha256": (
            measurement_source["report"]["metadata_fingerprint_sha256"]
            if measurement_source
            else None
        ),
        "heldout_test_samples": (
            measurement_source["report"]["splits"].get("test", {}).get("samples", 0)
            if measurement_source
            else 0
        ),
    }
    summary_path = training_log_dir / f"train_summary_{stamp}.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (training_log_dir / "train_summary_latest.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"Saved summary to {summary_path}")
    print(f"Best model: {args.out} (val_loss={best_val_loss:.4f})")


if __name__ == "__main__":
    main()
