#!/usr/bin/env python3
"""Recover a typed flat-policy checkpoint from a learned legacy V3a model.

The migration copies the temporal encoder and flat autoregressive heads exactly,
while mapping each typed identity row to the corresponding legacy MD5 bucket.
It never overwrites the source checkpoint unless ``--overwrite`` is supplied.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.model.checkpoint_transfer import recover_typed_flat_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--typed-vocab", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mechanics-encoding",
        action="store_true",
        help="Record the mechanics-aware typed contract (the normal MB recipe)",
    )
    parser.add_argument(
        "--no-mechanics-encoding",
        dest="mechanics_encoding",
        action="store_false",
    )
    parser.set_defaults(mechanics_encoding=True)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow replacing an existing destination checkpoint",
    )
    args = parser.parse_args()
    report = recover_typed_flat_checkpoint(
        args.source,
        args.out,
        typed_vocab=args.typed_vocab,
        mechanics_encoding=args.mechanics_encoding,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
