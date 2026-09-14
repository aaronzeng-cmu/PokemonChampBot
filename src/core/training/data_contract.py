"""Shared feature-lineage contract for datasets and model checkpoints.

The model consumes integer tensors, so a checkpoint cannot infer whether those
integers came from legacy hash buckets, a typed vocabulary, or a mechanics
aware parser.  This module gives every newly-built corpus and checkpoint a
small, explicit representation contract.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping

from src.core.data.state_tokenizer import N_FIELDS, STACKED_N_TOKENS
from src.doubles.data.action_space_spec import ACTION_SIZE

DATASET_SCHEMA_VERSION = 2
OBSERVATION_SCHEMA_VERSION = 2
PARSER_VERSION = "replay_parser_v2"
EVALUATOR_VERSION = "bc_joint_decoder_v2"
VOCAB_ENV = "POKEMON_TYPED_VOCAB"
MECHANICS_ENV = "POKEMON_MECHANICS_ENCODING"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mechanics_enabled(value: bool | None = None) -> bool:
    if value is not None:
        return bool(value)
    return os.environ.get(MECHANICS_ENV, "").casefold() in {"1", "true", "yes"}


def build_feature_contract(
    *,
    typed_vocab_path: str | Path | None = None,
    mechanics_encoding: bool | None = None,
    action_size: int = ACTION_SIZE,
    n_tokens: int = STACKED_N_TOKENS,
    n_fields: int = N_FIELDS,
    parser_version: str = PARSER_VERSION,
    evaluator_version: str = EVALUATOR_VERSION,
) -> dict[str, Any]:
    """Build a JSON-safe contract for the current observation/action encoder."""
    raw_vocab = typed_vocab_path or os.environ.get(VOCAB_ENV)
    vocab_path = Path(raw_vocab).resolve() if raw_vocab else None
    if vocab_path is not None and not vocab_path.is_file():
        raise FileNotFoundError(f"Typed vocabulary artifact does not exist: {vocab_path}")
    return {
        "dataset_schema_version": DATASET_SCHEMA_VERSION,
        "observation_schema_version": OBSERVATION_SCHEMA_VERSION,
        "n_tokens": int(n_tokens),
        "n_fields": int(n_fields),
        "action_size": int(action_size),
        "typed_vocab_enabled": vocab_path is not None,
        "typed_vocab_sha256": sha256_file(vocab_path) if vocab_path and vocab_path.is_file() else None,
        "typed_vocab_name": vocab_path.name if vocab_path else None,
        "mechanics_encoding": _mechanics_enabled(mechanics_encoding),
        "parser_version": parser_version,
        "evaluator_version": evaluator_version,
    }


def contract_fingerprint(contract: Mapping[str, Any]) -> str:
    payload = json.dumps(dict(contract), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def representation_keys() -> tuple[str, ...]:
    return (
        "dataset_schema_version",
        "observation_schema_version",
        "n_tokens",
        "n_fields",
        "action_size",
        "typed_vocab_enabled",
        "typed_vocab_sha256",
        "mechanics_encoding",
        "parser_version",
        "evaluator_version",
    )


def contract_mismatches(
    expected: Mapping[str, Any] | None,
    actual: Mapping[str, Any] | None,
) -> dict[str, tuple[Any, Any]]:
    """Return representation mismatches, ignoring provenance-only versions."""
    if not expected or not actual:
        return {}
    return {
        key: (expected.get(key), actual.get(key))
        for key in representation_keys()
        if expected.get(key) != actual.get(key)
    }


def assert_contract_compatible(
    expected: Mapping[str, Any] | None,
    actual: Mapping[str, Any] | None,
    *,
    context: str,
) -> None:
    mismatches = contract_mismatches(expected, actual)
    if mismatches:
        details = ", ".join(
            f"{key}: expected={pair[0]!r}, actual={pair[1]!r}"
            for key, pair in mismatches.items()
        )
        raise ValueError(f"{context} feature contract mismatch ({details})")
