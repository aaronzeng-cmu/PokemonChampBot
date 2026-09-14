"""Deterministic, collision-free categorical vocabularies for experiments.

The production tokenizer intentionally keeps the historical MD5 buckets.  This
module provides an opt-in vocabulary for representation ablations: each field
gets its own sorted ID table, with zero reserved for unknown/empty values.
"""

from __future__ import annotations

import json
import hashlib
import os
from functools import lru_cache
from pathlib import Path

from poke_env.data import to_id_str

VOCAB_ENV = "POKEMON_TYPED_VOCAB"
VOCAB_FIELDS = ("species", "move", "ability", "item")


def _normalise(value: str) -> str:
    return to_id_str(str(value or ""))


@lru_cache(maxsize=4)
def load_typed_vocab(path: str) -> dict[str, dict[str, int]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    fields = payload.get("fields", payload)
    out: dict[str, dict[str, int]] = {}
    for field in VOCAB_FIELDS:
        table = fields.get(field, {})
        normalized: dict[str, int] = {}
        raw_keys: dict[str, str] = {}
        for raw_key, raw_value in table.items():
            key = _normalise(raw_key)
            if not key:
                continue
            if key in normalized and raw_keys[key] != str(raw_key):
                raise ValueError(
                    f"Vocabulary {path} has normalization collision in {field}: "
                    f"{raw_keys[key]!r} and {raw_key!r} -> {key!r}"
                )
            value = int(raw_value)
            if value <= 0:
                raise ValueError(
                    f"Vocabulary {path} reserves IDs <= 0 for {field}; got {value}"
                )
            normalized[key] = value
            raw_keys[key] = str(raw_key)
        if len(set(normalized.values())) != len(normalized):
            raise ValueError(f"Vocabulary {path} has duplicate IDs in {field}")
        out[field] = normalized
    return out


@lru_cache(maxsize=4)
def reverse_typed_vocab(path: str) -> dict[str, dict[int, str]]:
    """Return the exact reverse tables for offline semantic-action decoding."""
    tables = load_typed_vocab(str(Path(path).resolve()))
    return {
        field: {int(index): value for value, index in table.items()}
        for field, table in tables.items()
    }


def typed_token(value: str, field: str) -> int:
    """Return an explicit field-typed ID when the opt-in vocab is enabled."""
    path = os.environ.get(VOCAB_ENV)
    if not path:
        # Import lazily to avoid changing the legacy tokenizer's import graph.
        from src.core.data.perspective import hash_token

        return hash_token(value)
    if field not in VOCAB_FIELDS:
        raise ValueError(f"Unsupported typed vocabulary field: {field!r}")
    return int(load_typed_vocab(str(Path(path).resolve()))[field].get(_normalise(value), 0))


def vocab_size(path: str | Path) -> int:
    """Return a safe shared embedding size for a typed-vocab checkpoint."""
    tables = load_typed_vocab(str(Path(path).resolve()))
    return max((max(table.values(), default=0) for table in tables.values()), default=0) + 1


def vocab_fingerprint(path: str | Path) -> str:
    """SHA-256 of the exact vocabulary artifact used to assign IDs."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
