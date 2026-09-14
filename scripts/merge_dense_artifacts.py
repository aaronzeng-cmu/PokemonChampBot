#!/usr/bin/env python3
"""Merge contract-compatible dense artifacts without mixing family splits.

The general-team collector is intentionally run once for the train family
pool and once for validation.  This small utility combines those immutable
artifacts, preserving each source's scheduler provenance and recording the
explicit two-sided family declarations used by the trainer.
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

from src.doubles.rl.dense_transition import dense_target_contract_hash, load_dense_artifact, write_dense_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", dest="artifacts", action="append", type=Path, required=True, help="input dense artifact directory; repeat for train and validation")
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    if len(args.artifacts) < 2:
        raise SystemExit("provide at least train and validation artifacts")
    manifests = []
    sources = {}
    transitions = []
    train_families: set[str] = set()
    validation_families: set[str] = set()
    for path in args.artifacts:
        root = path.resolve()
        manifest, artifact_sources, artifact_transitions = load_dense_artifact(root)
        if manifest.get("target_contract_sha256") != dense_target_contract_hash():
            raise SystemExit(f"target contract mismatch: {root}")
        manifests.append(manifest)
        for source_hash, source in artifact_sources.items():
            if source_hash in sources and sources[source_hash] != source:
                raise SystemExit(f"source hash collision with different packets: {source_hash}")
            sources[source_hash] = source
        transitions.extend(artifact_transitions)
        train_families.update(str(value) for value in manifest.get("train_families", []))
        validation_families.update(str(value) for value in manifest.get("validation_families", []))
    overlap = train_families & validation_families
    if overlap:
        raise SystemExit(f"train/validation family overlap: {sorted(overlap)[:5]}")
    if not train_families or not validation_families:
        raise SystemExit("merged artifact requires explicit non-empty train and validation family sets")
    metadata = {
        "artifact_role": "medium_two_sided_family_isolated",
        "input_artifacts": [str(path.resolve()) for path in args.artifacts],
        "input_manifest_sha256": [hashlib.sha256((path.resolve() / "manifest.json").read_bytes()).hexdigest() for path in args.artifacts],
        "train_families": sorted(train_families),
        "validation_families": sorted(validation_families),
        "holdout_sealed": True,
        "two_sided_family_isolation": True,
        "source_count": len(sources),
        "transition_count": len(transitions),
        "input_statuses": [manifest.get("status") for manifest in manifests],
        "promotion": "dynamics_only_disconnected_from_live_reranking_ppo_and_terminal_q",
    }
    manifest = write_dense_artifact(args.out_dir.resolve(), transitions, sources.values(), metadata=metadata)
    manifest["status"] = "ready_for_dynamics" if all(item.get("status") == "ready_for_dynamics" for item in manifests) else "blocked_input_artifact"
    manifest["gate_reasons"] = [] if manifest["status"] == "ready_for_dynamics" else ["input_artifact_not_ready"]
    (args.out_dir.resolve() / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report = {
        **manifest,
        "canary_gate": {
            "ready_for_dynamics": manifest["status"] == "ready_for_dynamics",
            "two_sided_family_isolation": True,
            "train_families": len(train_families),
            "validation_families": len(validation_families),
            "input_artifacts_ready": manifest["status"] == "ready_for_dynamics",
        },
    }
    (args.out_dir.resolve() / "dense_canary_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if manifest["status"] != "ready_for_dynamics":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
