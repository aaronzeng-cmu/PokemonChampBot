#!/usr/bin/env python3
"""Build a typed, lineage-bound validation-probe report for PPO monitoring.

The probes are deliberately selected from an authoritative validation split and
reconstructed from the matching raw replay logs.  The report contains no model
predictions: it is a small, inspection-only fixture that the league trainer can
load before constructing an environment.  Keeping generation separate makes a
missing or stale probe report a loud preflight error instead of silently
disabling the BC regression diagnostic.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.data.state_tokenizer import human_readable_state  # noqa: E402
from src.core.training.mmap_dataset import DoublesMmapStore  # noqa: E402
from src.core.training.replay_splits import load_split_indices  # noqa: E402
from src.doubles.data.action_codec import format_log_action_pair  # noqa: E402
from src.doubles.data.replay_parser import find_sample_view_state  # noqa: E402
from src.doubles.evaluation.bc_examples import format_state_brief  # noqa: E402


def _resolve(value: str | Path, root: Path = ROOT) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def _balanced_rows(
    rows: list[tuple[int, dict]], count: int, *, unique_replays: bool
) -> list[tuple[int, dict]]:
    """Choose rows in round-robin sample-kind order, deterministically."""
    groups: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for index, meta in sorted(rows, key=lambda item: item[0]):
        groups[str(meta.get("sample_kind", "other"))].append((index, meta))
    selected: list[tuple[int, dict]] = []
    used_replays: set[str] = set()
    offsets = {kind: 0 for kind in sorted(groups)}
    while len(selected) < min(count, len(rows)):
        added = False
        for kind in sorted(groups):
            candidates = groups[kind]
            while offsets[kind] < len(candidates):
                item = candidates[offsets[kind]]
                offsets[kind] += 1
                replay_id = str(item[1].get("replay_id", ""))
                if unique_replays and replay_id in used_replays:
                    continue
                selected.append(item)
                used_replays.add(replay_id)
                added = True
                break
            if len(selected) >= count:
                break
        if not added:
            break
    return selected


def build_report(
    *,
    manifest: Path,
    source: str,
    split: str,
    raw_logs: Path,
    count: int,
    unique_replays: bool = True,
) -> dict:
    if split == "test":
        raise ValueError("Validation probes intentionally refuse the sealed test split")
    mmap_dir, indices, source_record = load_split_indices(manifest, source, split)
    store = DoublesMmapStore(mmap_dir)
    rows = [(int(index), store.get(int(index))["meta"]) for index in indices]
    selected = _balanced_rows(rows, count, unique_replays=unique_replays)
    if len(selected) < count:
        raise ValueError(
            f"Only {len(selected)} reconstructable row candidates available; "
            f"requested {count}"
        )

    examples: list[dict] = []
    for global_index, meta in selected:
        replay_id = str(meta["replay_id"])
        turn = int(meta["turn"])
        side = str(meta["side"])
        sample_kind = str(meta["sample_kind"])
        view = find_sample_view_state(
            raw_logs,
            replay_id=replay_id,
            turn=turn,
            side=side,
            sample_kind=sample_kind,
        )
        if view is None:
            raise FileNotFoundError(
                f"Could not reconstruct validation row {global_index}: "
                f"{replay_id} turn {turn} {side} {sample_kind}"
            )
        stored = store.get(global_index)
        truth = (int(stored["action_slot0"]), int(stored["action_slot1"]))
        examples.append(
            {
                "example": len(examples) + 1,
                "global_index": global_index,
                "category": "force_switch" if sample_kind == "force_switch" else "turn",
                "replay_id": replay_id,
                "turn": turn,
                "side": side,
                "sample_kind": sample_kind,
                "state": format_state_brief(human_readable_state(view, side)),
                "logged_actions": list(truth),
                "logged_action_label": format_log_action_pair(view, side, *truth),
                "roster_species": list(meta.get("roster_species") or []),
            }
        )

    source_report = source_record.get("report") or {}
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inspection_only": True,
        "measurement_manifest": str(manifest),
        "measurement_fingerprint_sha256": source_report.get(
            "metadata_fingerprint_sha256"
        ),
        "source": source,
        "split": split,
        "samples": int(len(indices)),
        "replays": int(source_report.get("splits", {}).get(split, {}).get("replays", 0)),
        "feature_contract": source_report.get("feature_contract"),
        "feature_contract_sha256": source_report.get("feature_contract_sha256"),
        "examples": examples,
        "selection": {
            "count": len(examples),
            "unique_replays": unique_replays,
            "categories": {
                key: sum(1 for row in examples if row["category"] == key)
                for key in sorted({row["category"] for row in examples})
            },
        },
        "note": (
            "Typed V3a-lineage validation probes are an inspection-only BC drift "
            "diagnostic; they are not a training source or sealed-test result."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--split", default="validation")
    parser.add_argument("--raw-logs", type=Path, required=True)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--allow-repeated-replays",
        action="store_true",
        help="Allow multiple rows from one replay when the requested count is large",
    )
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be positive")
    report = build_report(
        manifest=_resolve(args.manifest),
        source=args.source,
        split=args.split,
        raw_logs=_resolve(args.raw_logs),
        count=args.count,
        unique_replays=not args.allow_repeated_replays,
    )
    output = _resolve(args.out)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"report": str(output), "examples": len(report["examples"])}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
