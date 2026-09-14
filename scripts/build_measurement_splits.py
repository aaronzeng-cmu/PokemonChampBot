#!/usr/bin/env python3
"""Build versioned, replay-grouped indices from a dataset recipe."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.core.training.replay_splits import build_replay_grouped_splits

MEASUREMENT_MANIFEST_SCHEMA_VERSION = 2


def _relative_to_manifest(path: Path, manifest_dir: Path) -> str:
    return Path(os.path.relpath(path.resolve(), manifest_dir.resolve())).as_posix()


def build_from_recipe(recipe_path: Path, out_dir: Path, *, include_optional: bool) -> dict:
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)
    source_reports: list[dict] = []

    for source in recipe["sources"]:
        enabled = bool(source.get("enabled_by_default", True)) or include_optional
        if not enabled:
            continue
        role = source["role"]
        if role == "authoritative":
            fractions = recipe["authoritative_splits"]
        elif role == "pretrain":
            fractions = {"pretrain": 1.0}
        else:
            raise ValueError(f"Unsupported source role: {role!r}")

        mmap_dir = (REPO_ROOT / source["mmap_dir"]).resolve()
        arrays, report = build_replay_grouped_splits(
            mmap_dir,
            regulation=source["regulation"],
            fractions=fractions,
            seed=int(recipe["seed"]),
        )
        if role == "authoritative" and any(
            report["splits"].get(name, {}).get("samples", 0) == 0
            for name in ("train", "validation", "test")
        ):
            raise ValueError(f"Authoritative source {source['name']} has an empty split")
        index_path = out_dir / f"{source['name']}_indices.npz"
        np.savez_compressed(index_path, **arrays)
        source_reports.append(
            {
                **source,
                "mmap_dir": _relative_to_manifest(mmap_dir, out_dir),
                "index_file": index_path.name,
                "report": report,
            }
        )

    if not any(source["role"] == "authoritative" for source in source_reports):
        raise ValueError("Recipe produced no authoritative source")
    manifest = {
        "schema_version": MEASUREMENT_MANIFEST_SCHEMA_VERSION,
        "name": recipe["name"],
        "created_at_utc": datetime.now(tz=timezone.utc).isoformat(),
        "recipe": _relative_to_manifest(recipe_path.resolve(), out_dir),
        "seed": int(recipe["seed"]),
        "authoritative_regulation": recipe["authoritative_regulation"],
        "policy": {
            "group_by": "replay_id",
            "stable_hash": "sha256(seed:replay_id)",
            "authoritative_validation_and_test_only": True,
            "optional_sources_may_only_use_pretrain_split": True,
        },
        "sources": source_reports,
    }
    manifest_path = out_dir / "manifest.json"
    temp_path = out_dir / "manifest.json.tmp"
    temp_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temp_path.replace(manifest_path)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recipe", type=Path, default=Path("config/datasets/reg_mb_measurement.json")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("data/measurements/reg_mb_v1")
    )
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help="Also index legacy sources as pretraining-only data",
    )
    args = parser.parse_args()
    manifest = build_from_recipe(args.recipe.resolve(), args.out.resolve(), include_optional=args.include_optional)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
