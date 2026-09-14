#!/usr/bin/env python3
"""Add array hashes and feature contracts to an existing mmap corpus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.training.data_contract import build_feature_contract, contract_fingerprint
from src.core.training.mmap_dataset import (
    _array_hashes,
    write_mmap_manifest,
)


def annotate(root: Path, *, contract: dict) -> dict:
    root_manifest_path = root / "manifest.json"
    root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
    chunks = root_manifest.get("chunks") or []
    chunk_dirs = []
    for item in chunks:
        chunk_dir = root / item["dir"] if isinstance(item, dict) else root / str(item)
        chunk_manifest_path = chunk_dir / "manifest.json"
        chunk_manifest = json.loads(chunk_manifest_path.read_text(encoding="utf-8"))
        chunk_manifest.update(
            {
                "schema_version": 2,
                "array_sha256": _array_hashes(chunk_dir),
                "feature_contract": contract,
                "feature_contract_sha256": contract_fingerprint(contract),
            }
        )
        chunk_manifest_path.write_text(
            json.dumps(chunk_manifest, indent=2), encoding="utf-8"
        )
        chunk_dirs.append(chunk_dir)
    if chunks and isinstance(chunks[0], dict):
        write_mmap_manifest(root, chunk_dirs, contract=contract)
    else:
        root_manifest.update(
            {
                "schema_version": 2,
                "array_sha256": _array_hashes(root),
                "feature_contract": contract,
                "feature_contract_sha256": contract_fingerprint(contract),
            }
        )
        root_manifest_path.write_text(
            json.dumps(root_manifest, indent=2), encoding="utf-8"
        )
    return json.loads(root_manifest_path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mmap-dir", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, default=None)
    parser.add_argument("--mechanics-encoding", action="store_true")
    args = parser.parse_args()
    contract = build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=args.mechanics_encoding,
    )
    payload = annotate(args.mmap_dir.resolve(), contract=contract)
    print(
        json.dumps(
            {
                "mmap_dir": str(args.mmap_dir.resolve()),
                "samples": payload.get("samples"),
                "chunks": len(payload.get("chunks") or []),
                "contract": contract,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
