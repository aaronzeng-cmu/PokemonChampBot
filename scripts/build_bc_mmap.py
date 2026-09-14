#!/usr/bin/env python3
"""Stream-parse replay logs into chunked mmap .npy files (low peak RAM)."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm

from config.settings import BC_DATASET_PATH, RAW_LOGS_DIR
from src.core.training.mmap_dataset import (
    _array_hashes,
    mmap_dataset_dir,
    save_mmap_chunk,
    write_mmap_manifest,
)
from src.core.training.data_contract import (
    assert_contract_compatible,
    build_feature_contract,
    contract_fingerprint,
)
from src.doubles.data.replay_parser import build_dataset, parse_log_file
from src.singles.meta_database import load_meta_database


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RAW_LOGS_DIR)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument(
        "--glob",
        default="*.log",
        help=(
            "Input filename glob relative to --input. This permits building a "
            "source-labelled corpus from a shared raw-log directory, e.g. "
            "'*regma*.log' for legacy MA."
        ),
    )
    parser.add_argument(
        "--chunk-logs",
        type=int,
        default=250,
        help="Flush a mmap chunk every N log files",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue after existing chunks in --out (skip already-parsed logs)",
    )
    parser.add_argument("--skip-rating", action="store_true")
    parser.add_argument("--typed-vocab", type=Path, default=None)
    parser.add_argument("--mechanics-encoding", action="store_true")
    args = parser.parse_args()

    contract = build_feature_contract(
        typed_vocab_path=args.typed_vocab,
        mechanics_encoding=args.mechanics_encoding,
    )

    if args.typed_vocab is not None:
        os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab.resolve())
    if args.mechanics_encoding:
        os.environ["POKEMON_MECHANICS_ENCODING"] = "1"

    out_root = args.out or mmap_dataset_dir(BC_DATASET_PATH)
    chunks_dir = out_root / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    paths = sorted(args.input.glob(args.glob))
    if not paths:
        raise SystemExit(f"No .log files in {args.input}")

    meta_db = load_meta_database(format="doubles", live_fetch=False)
    chunk_dirs: list[Path] = []
    batch_samples: list = []
    chunk_idx = 0
    total = 0
    skip_logs = 0
    flush_logs = args.chunk_logs

    if args.resume:
        existing = sorted(chunks_dir.glob("chunk_*"))
        if existing:
            # A resume must continue the exact representation lineage.  Without
            # this check it is possible to append legacy-token chunks to a
            # typed/mechanics corpus and overwrite the root manifest with a
            # misleading contract.  Array hashes are checked as well so a
            # partially edited chunk cannot be silently reused.
            root_manifest_path = out_root / "manifest.json"
            if root_manifest_path.is_file():
                root_manifest = json.loads(root_manifest_path.read_text(encoding="utf-8"))
                root_contract = root_manifest.get("feature_contract")
                if root_contract is None:
                    raise SystemExit(
                        f"Cannot resume {out_root}: root manifest has no feature contract; "
                        "start a fresh output directory or annotate it explicitly"
                    )
                assert_contract_compatible(
                    root_contract,
                    contract,
                    context=f"resume root {out_root}",
                )
                recorded_root_hash = root_manifest.get("feature_contract_sha256")
                if recorded_root_hash and recorded_root_hash != contract_fingerprint(root_contract):
                    raise SystemExit(
                        f"Cannot resume {out_root}: root feature-contract hash is invalid"
                    )
            summary_path = out_root / "build_summary.json"
            if summary_path.is_file():
                prev = json.loads(summary_path.read_text(encoding="utf-8"))
                previous_glob = prev.get("input_glob")
                if previous_glob and previous_glob != args.glob:
                    raise SystemExit(
                        f"Cannot resume {out_root}: input glob changed from "
                        f"{previous_glob!r} to {args.glob!r}"
                    )
                skip_logs = int(prev.get("logs_parsed", len(existing) * flush_logs))
            else:
                skip_logs = len(existing) * flush_logs
            chunk_dirs = existing
            chunk_idx = len(existing)
            for chunk_dir in existing:
                meta = json.loads((chunk_dir / "manifest.json").read_text(encoding="utf-8"))
                chunk_contract = meta.get("feature_contract")
                if chunk_contract is None:
                    raise SystemExit(
                        f"Cannot resume {out_root}: chunk {chunk_dir} has no feature contract"
                    )
                assert_contract_compatible(
                    chunk_contract,
                    contract,
                    context=f"resume chunk {chunk_dir}",
                )
                recorded_hash = meta.get("feature_contract_sha256")
                if recorded_hash and recorded_hash != contract_fingerprint(chunk_contract):
                    raise SystemExit(
                        f"Cannot resume {out_root}: chunk {chunk_dir} feature-contract hash is invalid"
                    )
                recorded_arrays = meta.get("array_sha256") or {}
                actual_arrays = _array_hashes(chunk_dir)
                for key, digest in recorded_arrays.items():
                    if key in actual_arrays and actual_arrays[key] != digest:
                        raise SystemExit(
                            f"Cannot resume {out_root}: chunk {chunk_dir} array {key} changed"
                        )
                total += int(meta["samples"])
            paths = paths[skip_logs:]
            print(
                f"Resume: {chunk_idx} chunks, {total:,} samples, skipping {skip_logs:,} logs "
                f"(flush every {flush_logs} logs)",
                flush=True,
            )

    def _flush() -> None:
        nonlocal chunk_idx, total, batch_samples
        if not batch_samples:
            return
        dataset = build_dataset(batch_samples)
        n = int(dataset["token_ids"].shape[0])
        if n == 0:
            batch_samples = []
            return
        name = f"chunk_{chunk_idx:04d}"
        chunk_dir = chunks_dir / name
        save_mmap_chunk(dataset, chunk_dir, chunk_name=name, contract=contract)
        chunk_dirs.append(chunk_dir)
        total += n
        chunk_idx += 1
        batch_samples = []
        del dataset
        gc.collect()
        write_mmap_manifest(out_root, chunk_dirs, contract=contract)
        print(f"  wrote {name}: {n:,} samples (total {total:,})", flush=True)

    for i, path in enumerate(tqdm(paths, desc="Parsing to mmap chunks", unit="log")):
        batch_samples.extend(
            parse_log_file(path, skip_rating=args.skip_rating, meta_db=meta_db)
        )
        if (i + 1) % flush_logs == 0:
            _flush()
    _flush()

    summary = {
        "files": len(paths) + skip_logs,
        "chunks": len(chunk_dirs),
        "samples": total,
        "flush_logs": flush_logs,
        "logs_parsed": skip_logs + len(paths),
        "input": str(args.input),
        "input_glob": args.glob,
        "out": str(out_root),
    }
    (out_root / "build_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_mmap_manifest(out_root, chunk_dirs, contract=contract)
    print(f"Done: {total:,} samples in {len(chunk_dirs)} chunks -> {out_root}", flush=True)


if __name__ == "__main__":
    main()
