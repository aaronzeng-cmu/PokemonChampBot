#!/usr/bin/env python3
"""Score a BC checkpoint on fixed, inspection-only MB validation probes.

The probe report is deliberately separate from the training corpus.  It must
be bound to the same measurement manifest and raw logs as the checkpoint.  The
deployed BC decoder is used (including semantic roster context), so this is a
small tactical/qualitative complement to aggregate validation metrics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cv_bridge.bc_policy import BCPolicy
from src.doubles.data.action_space_spec import ACTION_UNKNOWN
from src.doubles.rl.validation_probe import load_validation_probes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(counts: dict[str, int], prediction: tuple[int, int], truth: tuple[int, int]) -> None:
    y0, y1 = truth
    valid0 = y0 != ACTION_UNKNOWN
    valid1 = y1 != ACTION_UNKNOWN
    counts["valid_slots"] += int(valid0) + int(valid1)
    counts["slot_hits"] += int(valid0 and prediction[0] == y0)
    counts["slot_hits"] += int(valid1 and prediction[1] == y1)
    if valid0 and valid1:
        counts["valid_joint_samples"] += 1
        counts["joint_hits"] += int(prediction == truth)
    switch0 = valid0 and 1 <= y0 <= 6
    switch1 = valid1 and 1 <= y1 <= 6
    counts["switch_slots"] += int(switch0) + int(switch1)
    counts["switch_hits"] += int(switch0 and prediction[0] == y0)
    counts["switch_hits"] += int(switch1 and prediction[1] == y1)
    if switch0 and switch1:
        counts["switch_joint_samples"] += 1
        counts["switch_joint_hits"] += int(prediction == truth)


def _rates(counts: dict[str, int]) -> dict[str, float]:
    return {
        "slot_top1": counts["slot_hits"] / max(1, counts["valid_slots"]),
        "joint_top1": counts["joint_hits"] / max(1, counts["valid_joint_samples"]),
        "switch_slot_top1": counts["switch_hits"] / max(1, counts["switch_slots"]),
        "switch_joint_top1": counts["switch_joint_hits"]
        / max(1, counts["switch_joint_samples"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--probe-report", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", default=None)
    parser.add_argument("--raw-logs", type=Path, default=Path("data/raw_logs/reg_mb"))
    parser.add_argument("--probe-count", type=int, default=12)
    parser.add_argument("--typed-vocab", type=Path, default=None)
    parser.add_argument("--mechanics-encoding", action="store_true")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.probe_count <= 0:
        parser.error("--probe-count must be positive")
    if args.typed_vocab is not None:
        os.environ["POKEMON_TYPED_VOCAB"] = str(args.typed_vocab.resolve())
    if args.mechanics_encoding:
        os.environ["POKEMON_MECHANICS_ENCODING"] = "1"

    model_path = args.model.resolve()
    probe_path = args.probe_report.resolve()
    manifest = args.manifest.resolve()
    probes = load_validation_probes(
        report_path=probe_path,
        measurement_manifest=manifest,
        raw_logs=args.raw_logs.resolve(),
        source_name=args.source,
        count=args.probe_count,
    )
    policy = BCPolicy(model_path, device=args.device)
    if policy.is_singles:
        raise SystemExit("Tactical BC probes require a doubles checkpoint")

    overall: dict[str, int] = defaultdict(int)
    by_category: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    examples: list[dict] = []
    for probe in probes:
        roster = list(
            ((getattr(probe.view, "team_roster", {}) or {}).get(probe.side, []))
            if probe.view is not None
            else []
        )
        masks = {"slot_a": probe.mask0, "slot_b": probe.mask1}
        prediction = tuple(
            int(value)
            for value in policy._select(
                np.asarray(probe.token_ids, dtype=np.int64),
                masks,
                roster_species=roster,
            )
        )
        truth = tuple(int(value) for value in probe.truth)
        _record(overall, prediction, truth)
        _record(by_category[probe.category], prediction, truth)
        examples.append(
            {
                "global_index": probe.global_index,
                "category": probe.category,
                "replay_id": probe.replay_id,
                "turn": probe.turn,
                "side": probe.side,
                "sample_kind": probe.sample_kind,
                "logged_actions": list(truth),
                "predicted_actions": list(prediction),
                "joint_correct": prediction == truth,
                "switch_target": any(1 <= value <= 6 for value in truth),
            }
        )

    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inspection_only": True,
        "model": str(model_path),
        "model_sha256": _sha256(model_path),
        "probe_report": str(probe_path),
        "probe_report_sha256": _sha256(probe_path),
        "measurement_manifest": str(manifest),
        "probe_count": len(probes),
        "decoder": policy.contract_metadata().get("decoder"),
        "metrics": _rates(overall),
        "counts": dict(overall),
        "by_category": {
            category: {"counts": dict(counts), "metrics": _rates(counts)}
            for category, counts in sorted(by_category.items())
        },
        "examples": examples,
        "note": (
            "Inspection-only tactical probes. They are not training rows and "
            "must not replace replay-level MB validation or simulator gates."
        ),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
