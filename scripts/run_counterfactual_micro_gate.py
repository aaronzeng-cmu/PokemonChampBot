#!/usr/bin/env python3
"""Run the 2-state x 3-action x 2-seed counterfactual pipeline gate.

The gate uses real typed MB observations and the collector/JSONL/trainer/
evaluator interfaces, but a deterministic backend so CI can verify the data
contract without launching thousands of Showdown battles. Production drivers
replace ``_MicroBackend`` with ``ShowdownForkBackend``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.training.data_contract import contract_fingerprint  # noqa: E402
from src.core.training.replay_splits import load_split_indices  # noqa: E402
from src.core.training.mmap_dataset import DoublesMmapStore  # noqa: E402
from src.doubles.rl.state_fork_collector import (  # noqa: E402
    CounterfactualCandidate,
    CounterfactualSource,
    RolloutResult,
    StateForkCollector,
    stable_state_hash,
    write_jsonl,
    load_jsonl,
)


class _MicroBackend:
    """Deterministic stand-in that preserves the backend protocol semantics."""

    def __init__(self, state_id: int, mmap_row: int) -> None:
        self.state = {
            "micro_state": int(state_id),
            "mmap_row": int(mmap_row),
            "turn": 0,
            "action": "",
            "seed": None,
        }

    def snapshot(self):
        return dict(self.state)

    def restore(self, snapshot):
        self.state = dict(snapshot)

    def state_hash(self, snapshot=None):
        return stable_state_hash(self.state if snapshot is None else snapshot)

    def rollout(self, action, *, agent_side, agent_policy, opponent_policy, horizon, prng_seed, wall_clock_cap_s=None):
        del agent_side, agent_policy, opponent_policy, wall_clock_cap_s
        text = str(action)
        parts = text.split(":")
        ordinal = int(parts[-1]) if parts and parts[-1].isdigit() else 0
        seed_value = int(prng_seed[0]) if isinstance(prng_seed, (list, tuple)) else int(prng_seed or 0)
        self.state.update({"turn": 1, "action": text, "seed": seed_value})
        # Distinct action returns make the ranking gate meaningful; the seed
        # adds a common, reproducible perturbation to every sibling action.
        value = float((2 - ordinal) + (seed_value % 2) * 0.1)
        return RolloutResult(
            return_value=value,
            final_state_hash=self.state_hash(),
            prng_seed=prng_seed,
            horizon=min(1, int(horizon)),
            terminal=True,
            terminal_status="win" if value > 0 else "loss",
        )


def _candidate_records(store: DoublesMmapStore, index: int) -> list[CounterfactualCandidate]:
    row = store.get(index)
    legal0 = [int(x) for x in np.flatnonzero(row["mask_slot0"].numpy())]
    legal1 = [int(x) for x in np.flatnonzero(row["mask_slot1"].numpy())]
    if len(legal0) < 3 or len(legal1) < 1:
        raise ValueError(f"Micro state {index} does not have three legal slot-A actions")
    return [
        CounterfactualCandidate(a0, legal1[0], f"micro:{a0}:{ordinal}")
        for ordinal, a0 in enumerate(legal0[:3])
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/measurements/reg_mb_typed_v3/manifest.json"))
    parser.add_argument("--source", default="reg_mb_typed_v3")
    parser.add_argument("--typed-vocab", type=Path, default=Path("config/datasets/reg_mb_typed_vocab_v2.json"))
    parser.add_argument("--model", type=Path, default=Path("models/experiments/architecture_ablation_7m_v1/flat_7m_s20260827.pt"))
    parser.add_argument("--out-dir", type=Path, default=Path("models/experiments/counterfactual_micro_gate_v1"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    mmap_dir, validation_indices, source_entry = load_split_indices(manifest, args.source, "validation")
    store = DoublesMmapStore(mmap_dir)
    selected = [int(value) for value in validation_indices[:2]]
    if len(selected) != 2:
        raise SystemExit("The validation split must contain at least two rows")
    contract = (source_entry.get("report") or {}).get("feature_contract")
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    all_samples = []
    for state_number, index in enumerate(selected):
        row = store.get(index)
        snapshot = {"micro_state": state_number, "mmap_row": index}
        backend = _MicroBackend(state_number, index)
        snapshot = backend.snapshot()
        source = CounterfactualSource(
            source_state_hash=stable_state_hash(snapshot),
            agent_side="p1",
            battle_id=f"micro-battle-{state_number}",
            trajectory_id=f"micro-trajectory-{state_number}",
            source_state_id=str(index),
            tokens=row["tokens"].tolist(),
            mask_slot0=row["mask_slot0"].tolist(),
            mask_slot1=row["mask_slot1"].tolist(),
            roster_species=tuple((row.get("meta") or {}).get("roster_species") or ()),
            request_type=str((row.get("meta") or {}).get("sample_kind", "turn")),
            force_switch=(row.get("meta") or {}).get("force_switch"),
            snapshot=snapshot,
            feature_contract=contract,
            feature_contract_sha256=(source_entry.get("report") or {}).get("feature_contract_sha256"),
            typed_vocab_sha256=(contract or {}).get("typed_vocab_sha256"),
        )
        collector = StateForkCollector(backend, simulator_commit="micro-simulator", simulator_dist_sha256="0" * 64)
        all_samples.extend(
            collector.collect(
                _candidate_records(store, index),
                agent_side="p1",
                opponent_policy_id="micro-opponent-v1",
                opponent_checkpoint="micro-opponent-checkpoint",
                opponent_policy=lambda _request: "micro-opponent",
                horizon=2,
                prng_seeds=[[101, 0, 0, 0], [102, 0, 0, 0]],
                source=source,
                strict_candidates=True,
            )
        )
    artifact_path = out_dir / "micro_forks.jsonl"
    write_jsonl(artifact_path, all_samples)
    reloaded = load_jsonl(artifact_path)
    if len(reloaded) != 12:
        raise SystemExit(f"Micro gate expected 12 fork rows, got {len(reloaded)}")
    heads_path = out_dir / "counterfactual_q_heads.pt"
    train_report = out_dir / "train_report.json"
    eval_report = out_dir / "ranking_report.json"
    common = [
        "--model", str(args.model.resolve()),
        "--forks", str(artifact_path),
        "--typed-vocab", str(args.typed_vocab.resolve()),
        "--device", args.device,
    ]
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "train_counterfactual_q.py"), *common,
         "--heads-out", str(heads_path), "--out", str(train_report),
         "--epochs", "2", "--max-updates", "4", "--lr", "0.0001", "--ranking-weight", "1.0"],
        check=True,
    )
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "evaluate_counterfactual_ranking.py"), *common,
         "--heads", str(heads_path), "--out", str(eval_report), "--bootstrap", "100"],
        check=True,
    )
    report = {
        "schema_version": 2,
        "states": 2,
        "actions_per_state": 3,
        "future_seeds_per_action": 2,
        "rows_written": len(all_samples),
        "rows_reloaded": len(reloaded),
        "manual_state_index": False,
        "feature_contract_sha256": contract_fingerprint(contract) if contract else None,
        "artifact": str(artifact_path),
        "train_report": str(train_report),
        "ranking_report": str(eval_report),
        "status": "passed",
    }
    (out_dir / "micro_gate_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
