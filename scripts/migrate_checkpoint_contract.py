#!/usr/bin/env python3
"""Copy an older checkpoint while adding an explicit feature-lineage contract.

The migration never overwrites the input.  It is intended for pre-contract
reference checkpoints so they can participate in the same strict evaluator as
newly trained models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.training.data_contract import build_feature_contract, contract_fingerprint


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def migrate(
    source: Path,
    destination: Path,
    *,
    typed_vocab: Path | None = None,
    mechanics_encoding: bool = False,
) -> dict:
    payload = torch.load(source, map_location="cpu", weights_only=False)
    extra = dict(payload.get("extra") or {})
    contract = build_feature_contract(
        typed_vocab_path=typed_vocab,
        mechanics_encoding=mechanics_encoding,
        action_size=int((payload.get("config") or {}).get("action_size", 107)),
        n_tokens=int((payload.get("config") or {}).get("n_tokens", 39)),
        n_fields=int((payload.get("config") or {}).get("n_fields", 25)),
    )
    extra.update(
        {
            "feature_contract": contract,
            "feature_contract_sha256": contract_fingerprint(contract),
            "contract_migrated_from": str(source.resolve()),
            "contract_migrated_from_sha256": _sha256(source),
        }
    )
    payload["extra"] = extra
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, destination)
    return {
        "source": str(source.resolve()),
        "destination": str(destination.resolve()),
        "source_sha256": _sha256(source),
        "destination_sha256": _sha256(destination),
        "feature_contract": contract,
        "feature_contract_sha256": contract_fingerprint(contract),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, default=None)
    parser.add_argument("--mechanics-encoding", action="store_true")
    args = parser.parse_args()
    report = migrate(
        args.source.resolve(),
        args.out.resolve(),
        typed_vocab=args.typed_vocab.resolve() if args.typed_vocab else None,
        mechanics_encoding=args.mechanics_encoding,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
