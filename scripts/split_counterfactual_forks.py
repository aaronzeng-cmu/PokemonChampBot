#!/usr/bin/env python3
"""Split counterfactual fork rows by complete battle trajectory.

All sibling candidate/seed rows and neighboring source states from one battle
stay in one split.  Censored rows are kept with their battle so the audit
remains complete even though trainers ignore them as labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.doubles.rl.state_fork_collector import (  # noqa: E402
    battle_group_split,
    load_jsonl,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forks", type=Path, required=True)
    parser.add_argument("--train-out", type=Path, required=True)
    parser.add_argument("--validation-out", type=Path, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 0.0 < args.validation_fraction < 1.0:
        raise SystemExit("--validation-fraction must be in (0, 1)")

    samples = load_jsonl(args.forks.resolve())
    split = battle_group_split(
        samples,
        validation_fraction=args.validation_fraction,
        seed=args.seed,
    )
    train_count = write_jsonl(args.train_out.resolve(), split["train"])
    validation_count = write_jsonl(args.validation_out.resolve(), split["validation"])
    train_states = sorted({sample.source_state_hash for sample in split["train"]})
    validation_states = sorted({sample.source_state_hash for sample in split["validation"]})
    overlap = sorted(set(train_states) & set(validation_states))
    if overlap:
        raise RuntimeError(f"source-state leakage detected: {overlap[:3]}")
    train_battles = list(split["train_battles"])
    validation_battles = list(split["validation_battles"])
    battle_overlap = sorted(set(train_battles) & set(validation_battles))
    if battle_overlap:
        raise RuntimeError(f"battle leakage detected: {battle_overlap[:3]}")
    report = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "forks": str(args.forks.resolve()),
        "train_out": str(args.train_out.resolve()),
        "validation_out": str(args.validation_out.resolve()),
        "validation_fraction": args.validation_fraction,
        "seed": args.seed,
        "rows_total": len(samples),
        "train_rows": train_count,
        "validation_rows": validation_count,
        "train_source_states": len(train_states),
        "validation_source_states": len(validation_states),
        "train_battles": train_battles,
        "validation_battles": validation_battles,
        "train_battle_count": len(train_battles),
        "validation_battle_count": len(validation_battles),
        "source_state_overlap": overlap,
        "battle_overlap": battle_overlap,
        "split_unit": "battle_id_then_trajectory_id_then_source_state_hash",
        "status": "split"
        if train_count and validation_count and not overlap and not battle_overlap
        else "incomplete",
    }
    args.out.resolve().parent.mkdir(parents=True, exist_ok=True)
    args.out.resolve().write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
