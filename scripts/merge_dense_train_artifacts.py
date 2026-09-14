#!/usr/bin/env python3
"""Merge contract-compatible train-only dense transition artifacts.

This is intentionally separate from ``merge_dense_artifacts.py``.  The latter
combines a train artifact with a validation artifact and requires both split
manifests.  Targeted late/endgame recollections are train-only and must be
added without weakening the two-sided family/holdout declarations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.rl.dense_transition import (  # noqa: E402
    dense_target_contract_hash,
    load_dense_artifact,
    write_dense_artifact,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact",
        dest="artifacts",
        action="append",
        type=Path,
        required=True,
        help="train-only dense artifact directory; repeat for each input",
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.artifacts) < 2:
        raise SystemExit("provide at least two train artifacts")

    manifests: list[dict] = []
    sources: dict[str, object] = {}
    transitions: list[object] = []
    train_families: set[str] = set()
    input_hashes: list[str] = []
    for path in args.artifacts:
        root = path.resolve()
        manifest, artifact_sources, artifact_transitions = load_dense_artifact(root)
        if manifest.get("target_contract_sha256") != dense_target_contract_hash():
            raise SystemExit(f"target contract mismatch: {root}")
        validation_families = {
            str(value)
            for value in manifest.get("validation_families", [])
            if value is not None
        }
        if validation_families:
            raise SystemExit(
                f"train-only merge received validation families in {root}: "
                f"{sorted(validation_families)[:5]}"
            )
        manifests.append(manifest)
        input_hashes.append(
            hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()
        )
        train_families.update(
            str(value)
            for value in manifest.get("train_families", [])
            if value is not None
        )
        for source_hash, source in artifact_sources.items():
            if source_hash in sources and sources[source_hash] != source:
                raise SystemExit(f"source hash collision with different packets: {source_hash}")
            sources[source_hash] = source
        transitions.extend(artifact_transitions)

    if not train_families:
        raise SystemExit("merged train artifact requires explicit train_families metadata")
    out_dir = args.out_dir.resolve()
    metadata = {
        "artifact_role": "dense_train_expanded_plus_targeted_rare",
        "input_artifacts": [str(path.resolve()) for path in args.artifacts],
        "input_manifest_sha256": input_hashes,
        "train_families": sorted(train_families),
        "validation_families": [],
        "holdout_sealed": True,
        "two_sided_family_isolation": True,
        "source_count": len(sources),
        "transition_count": len(transitions),
        "input_statuses": [manifest.get("status") for manifest in manifests],
        "promotion": "dynamics_only_disconnected_from_live_reranking_ppo_and_terminal_q",
    }
    manifest = write_dense_artifact(out_dir, transitions, sources.values(), metadata=metadata)
    manifest["status"] = (
        "ready_for_dynamics"
        if all(item.get("status") == "ready_for_dynamics" for item in manifests)
        else "blocked_input_artifact"
    )
    manifest["gate_reasons"] = (
        [] if manifest["status"] == "ready_for_dynamics" else ["input_artifact_not_ready"]
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report = {
        **manifest,
        "merge_gate": {
            "ready_for_dynamics": manifest["status"] == "ready_for_dynamics",
            "train_only": True,
            "two_sided_family_isolation": True,
            "train_families": len(train_families),
            "source_count": len(sources),
            "transition_count": len(transitions),
            "input_artifacts_ready": manifest["status"] == "ready_for_dynamics",
        },
    }
    (out_dir / "dense_train_merge_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if manifest["status"] != "ready_for_dynamics":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
