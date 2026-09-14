#!/usr/bin/env python3
"""Build a lineage-bound sampling manifest for doubles BC training."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.core.training.replay_splits import load_split_indices
from src.core.training.supervision import (
    SUPERVISION_SCHEMA_VERSION,
    build_replay_sampling_weights,
    load_reviewed_hard_examples,
    sha256_file,
)


def _resolve(value: str | Path) -> Path:
    # Recipe paths are repository-root/cwd relative, matching the measurement
    # recipes and CLI examples elsewhere in this project.
    return Path(value).expanduser().resolve()


def _relative(target: Path, parent: Path) -> str:
    return Path(os.path.relpath(target, parent)).as_posix()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    recipe_path = args.recipe.resolve()
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    measurement_path = _resolve(recipe["measurement_manifest"])
    source_name = str(recipe.get("measurement_source", "reg_mb"))
    split_name = str(recipe.get("split", "train"))
    if split_name != "train":
        raise SystemExit("Supervision manifests may only target the train split")
    mmap_dir, indices, source = load_split_indices(
        measurement_path, source_name, split_name
    )

    raw_logs = _resolve(recipe["raw_logs"])
    parameters = recipe.get("sampling") or {}
    ordered, weights, report = build_replay_sampling_weights(
        mmap_dir,
        indices,
        raw_logs,
        replay_balanced=bool(parameters.get("replay_balanced", True)),
        rating_floor=int(parameters.get("rating_floor", 1350)),
        rating_ceiling=int(parameters.get("rating_ceiling", 1800)),
        rating_max_weight=float(parameters.get("rating_max_weight", 1.5)),
        winner_weight=float(parameters.get("winner_weight", 1.25)),
        loser_weight=float(parameters.get("loser_weight", 0.75)),
    )

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path = out_path.with_name(f"{out_path.stem}_weights.npz")
    np.savez_compressed(weights_path, global_indices=ordered, sampling_weights=weights)

    review_path = _resolve(recipe.get("live_review", "data/cv/live_decision_review.jsonl"))
    _, hard_report = load_reviewed_hard_examples(review_path)
    hard_fraction = float(recipe.get("hard_example_fraction", 0.0))
    if not 0.0 <= hard_fraction < 1.0:
        raise SystemExit("hard_example_fraction must be in [0, 1)")

    manifest = {
        "schema_version": SUPERVISION_SCHEMA_VERSION,
        "name": recipe.get("name", out_path.stem),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "recipe": _relative(recipe_path, out_path.parent),
        "recipe_sha256": sha256_file(recipe_path),
        "measurement_manifest": _relative(measurement_path, out_path.parent),
        "measurement_source": source_name,
        "split": split_name,
        "measurement_fingerprint_sha256": source["report"][
            "metadata_fingerprint_sha256"
        ],
        "weights_file": _relative(weights_path, out_path.parent),
        "weights_sha256": sha256_file(weights_path),
        "raw_logs": _relative(raw_logs, out_path.parent),
        "sampling_report": report,
        "hard_examples": {
            "review_file": _relative(review_path, out_path.parent),
            "review_sha256": hard_report.get("sha256"),
            "target_fraction": hard_fraction,
            "report": hard_report,
        },
    }
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Supervision manifest: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
