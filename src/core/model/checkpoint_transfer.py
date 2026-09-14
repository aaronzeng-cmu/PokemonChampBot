"""Checkpoint migrations that preserve learned flat-policy priors.

The typed observation representation deliberately changes the IDs used by the
species/move/ability/item fields.  Loading a legacy checkpoint into that
representation therefore preserves the Transformer and action heads but gives
the model unrelated rows in its embedding tables.  This module provides the
small, auditable migration used by the typed-flat recovery experiment:

* every non-identity parameter is copied exactly;
* typed rows are filled from the legacy MD5 bucket for the same normalized
  token; and
* unused/new rows have a deterministic fallback (the legacy unknown row).

The resulting artifact carries a new typed/mechanics feature contract and the
source hash, so it cannot be mistaken for the original legacy checkpoint.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch

from src.core.data.perspective import hash_token
from src.core.data.state_tokenizer import (
    FIELD_ABILITY,
    FIELD_ITEM,
    FIELD_LAST_MOVE_ID,
    FIELD_MOVE_START,
    FIELD_SPECIES,
)
from src.core.data.typed_vocab import load_typed_vocab, vocab_fingerprint, vocab_size
from src.core.model.transformer_bot import (
    VGCBehaviorCloner,
    VGCBehaviorClonerConfig,
    save_model,
)
from src.core.training.data_contract import build_feature_contract, contract_fingerprint


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _typed_field_for_index(index: int) -> str | None:
    """Return the categorical vocabulary used by one tokenizer field."""

    if index == FIELD_SPECIES:
        return "species"
    if index == FIELD_ABILITY:
        return "ability"
    if index == FIELD_ITEM:
        return "item"
    if FIELD_MOVE_START <= index < FIELD_MOVE_START + 4 or index == FIELD_LAST_MOVE_ID:
        return "move"
    return None


def _copy_embedding_rows(
    source_rows: torch.Tensor,
    target_rows: torch.Tensor,
    *,
    typed_table: dict[str, int],
) -> dict[str, int]:
    """Copy a legacy table, then overwrite typed IDs with mapped source rows."""

    if source_rows.ndim != 2 or target_rows.ndim != 2:
        raise ValueError("field embedding weights must be rank-2 tensors")
    if source_rows.shape[1] != target_rows.shape[1]:
        raise ValueError(
            "field embedding width changed during transfer: "
            f"{source_rows.shape[1]} != {target_rows.shape[1]}"
        )

    source_count = int(source_rows.shape[0])
    target_count = int(target_rows.shape[0])
    # Start with same-index rows where possible.  This preserves all numeric
    # and non-categorical behavior and gives a sensible deterministic fallback
    # for an ID not present in a particular typed table.
    common = min(source_count, target_count)
    target_rows[:common].copy_(source_rows[:common])
    if target_count > source_count:
        target_rows[common:].copy_(source_rows[0].expand(target_count - common, -1))

    mapped = 0
    legacy_buckets: set[int] = set()
    for token, typed_id in sorted(typed_table.items()):
        target_id = int(typed_id)
        if not 0 < target_id < target_count:
            raise ValueError(
                f"typed vocabulary ID {target_id} is outside target table size "
                f"{target_count} for {token!r}"
            )
        source_id = hash_token(token, mod=source_count)
        target_rows[target_id].copy_(source_rows[source_id])
        mapped += 1
        legacy_buckets.add(source_id)
    return {
        "typed_entries": mapped,
        "unique_legacy_buckets": len(legacy_buckets),
        "legacy_bucket_collisions": mapped - len(legacy_buckets),
    }


def recover_typed_flat_checkpoint(
    source: Path,
    destination: Path,
    *,
    typed_vocab: Path,
    mechanics_encoding: bool = True,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Migrate a flat legacy checkpoint into the typed observation contract.

    The source must be a doubles flat-head checkpoint.  Slot-B conditioning is
    preserved when present, as are the temporal embeddings and both flat action
    heads.  Semantic modules are intentionally rejected here: this artifact is
    the recovered flat control against which residual/semantic variants are
    compared.
    """

    source = source.resolve()
    destination = destination.resolve()
    typed_vocab = typed_vocab.resolve()
    if not source.is_file():
        raise FileNotFoundError(f"Source checkpoint does not exist: {source}")
    if not typed_vocab.is_file():
        raise FileNotFoundError(f"Typed vocabulary does not exist: {typed_vocab}")
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite recovered checkpoint: {destination}. "
            "Pass overwrite=True or --overwrite explicitly."
        )

    payload = torch.load(source, map_location="cpu", weights_only=False)
    raw_config = dict(payload.get("config") or {})
    config = VGCBehaviorClonerConfig(**raw_config)
    if config.action_space != "doubles":
        raise ValueError("Typed-flat recovery currently requires a doubles checkpoint")
    if bool(getattr(config, "semantic_actions", False)):
        raise ValueError(
            "Source already uses semantic actions; recover from the flat V3a "
            "checkpoint before adding a semantic residual"
        )

    source_state = payload.get("state_dict")
    if not isinstance(source_state, dict):
        raise ValueError(f"Checkpoint has no state_dict: {source}")
    target_vocab_size = max(int(config.vocab_size), int(vocab_size(typed_vocab)))
    target_config = VGCBehaviorClonerConfig(
        **{
            **raw_config,
            "vocab_size": target_vocab_size,
            "semantic_actions": False,
            "semantic_residual": False,
        }
    )
    target = VGCBehaviorCloner(target_config).cpu()
    target_state = target.state_dict()

    copied = 0
    for key, target_value in target_state.items():
        source_value = source_state.get(key)
        if source_value is None:
            raise RuntimeError(f"Source checkpoint is missing parameter {key!r}")
        if key.endswith(".weight") and key.startswith("field_embeddings."):
            # Field embeddings are handled below because typed IDs are not the
            # same integers as the legacy hash buckets.
            continue
        if tuple(source_value.shape) != tuple(target_value.shape):
            raise RuntimeError(
                f"Non-embedding parameter shape changed for {key}: "
                f"{tuple(source_value.shape)} != {tuple(target_value.shape)}"
            )
        target_value.copy_(source_value)
        copied += 1

    tables = load_typed_vocab(str(typed_vocab))
    embedding_report: dict[str, dict[str, int]] = {}
    for index in range(target_config.n_fields):
        key = f"field_embeddings.{index}.weight"
        source_value = source_state[key]
        target_value = target_state[key]
        field = _typed_field_for_index(index)
        if field is None:
            common = min(source_value.shape[0], target_value.shape[0])
            target_value[:common].copy_(source_value[:common])
            if target_value.shape[0] > source_value.shape[0]:
                target_value[common:].copy_(source_value[0].expand(target_value.shape[0] - common, -1))
            embedding_report[str(index)] = {
                "typed_entries": 0,
                "unique_legacy_buckets": 0,
                "legacy_bucket_collisions": 0,
            }
        else:
            embedding_report[str(index)] = _copy_embedding_rows(
                source_value,
                target_value,
                typed_table=tables.get(field, {}),
            )

    target.load_state_dict(target_state, strict=True)
    contract = build_feature_contract(
        typed_vocab_path=typed_vocab,
        mechanics_encoding=mechanics_encoding,
        action_size=target_config.action_size,
        n_tokens=target_config.n_tokens,
        n_fields=target_config.n_fields,
    )
    source_extra = dict(payload.get("extra") or {})
    # A source contract describes the old hash representation.  Replace it,
    # rather than leaving two contradictory contracts in the artifact.
    source_extra.pop("semantic_contract", None)
    source_extra.update(
        {
            "feature_contract": contract,
            "feature_contract_sha256": contract_fingerprint(contract),
            "checkpoint_role": "typed_flat_recovered",
            "embedding_transfer": {
                "schema_version": 1,
                "source_checkpoint": str(source),
                "source_checkpoint_sha256": _sha256(source),
                "source_vocab_size": int(config.vocab_size),
                "target_vocab_size": int(target_config.vocab_size),
                "typed_vocab": str(typed_vocab),
                "typed_vocab_sha256": vocab_fingerprint(typed_vocab),
                "mechanics_encoding": bool(mechanics_encoding),
                "copied_non_embedding_parameters": copied,
                "embedding_fields": embedding_report,
            },
        }
    )
    save_model(target, destination, extra=source_extra)
    return {
        "source": str(source),
        "destination": str(destination),
        "source_sha256": _sha256(source),
        "destination_sha256": _sha256(destination),
        "feature_contract": contract,
        "feature_contract_sha256": contract_fingerprint(contract),
        "checkpoint_role": "typed_flat_recovered",
        "embedding_transfer": source_extra["embedding_transfer"],
    }


__all__ = ["recover_typed_flat_checkpoint"]
