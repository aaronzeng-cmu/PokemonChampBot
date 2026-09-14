#!/usr/bin/env python3
"""Collect counterfactual Showdown outcomes from one serialized source state.

The CLI accepts a JSON snapshot (or a source envelope) and a JSON array of
validated candidate records.  Each candidate must contain canonical ``slot0`` /
``slot1`` IDs and the exact Showdown choice string.  Production callers can
provide frozen agent/opponent policy callbacks through ``StateForkCollector``;
this command supplies a deterministic fixed-choice opponent for smoke runs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.state_fork_collector import (  # noqa: E402
    CounterfactualCandidate,
    CounterfactualSource,
    ShowdownBattleBridge,
    ShowdownForkBackend,
    SimulatorPin,
    StateForkCollector,
    battle_group_split,
    verify_simulator_pin,
    write_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True, help="Raw Battle.toJSON() or source envelope")
    parser.add_argument("--actions", type=Path, required=True, help="JSON array of {slot0, slot1, choice} candidate records")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--split-out", type=Path, default=None)
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument("--agent-side", choices=("p1", "p2"), default="p1")
    parser.add_argument("--opponent-choice", default="move 1")
    parser.add_argument(
        "--opponent-continuation-choice",
        default="move 1 +1, move 1 +1",
        help="Fixed opponent choice after team preview",
    )
    parser.add_argument(
        "--agent-continuation-choice",
        default="move 1 +1, move 1 +1",
        help="Fixed agent choice after the first candidate (useful for preview smoke runs)",
    )
    parser.add_argument("--opponent-policy-id", default="fixed")
    parser.add_argument("--opponent-checkpoint", default=None)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--wall-clock-cap", type=float, default=None)
    parser.add_argument("--prng-seeds", default=None, help="JSON array of future seeds; each is reused for every candidate")
    parser.add_argument("--agent-policy-id", default=None)
    parser.add_argument("--agent-checkpoint", default=None)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--split-seed", type=int, default=0)
    args = parser.parse_args()

    pin = SimulatorPin.from_file(args.pin.resolve())
    simulator_root = args.simulator_root.resolve()
    provenance = verify_simulator_pin(simulator_root, pin)
    envelope = json.loads(args.snapshot.resolve().read_text(encoding="utf-8"))
    if isinstance(envelope, dict) and "snapshot" in envelope:
        state = envelope["snapshot"]
        source_payload = envelope.get("source")
    else:
        state = envelope
        source_payload = None
    actions = json.loads(args.actions.resolve().read_text(encoding="utf-8"))
    if not isinstance(actions, list) or not actions:
        raise SystemExit("--actions must contain a non-empty JSON array")
    try:
        candidates = [CounterfactualCandidate.from_dict(item) for item in actions]
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"--actions contains an invalid candidate: {exc}") from exc
    source = CounterfactualSource.from_dict(source_payload) if isinstance(source_payload, dict) else None
    future_seeds = None
    if args.prng_seeds is not None:
        try:
            future_seeds = json.loads(args.prng_seeds)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"--prng-seeds must be valid JSON: {exc}") from exc
        if not isinstance(future_seeds, list) or not future_seeds:
            raise SystemExit("--prng-seeds must be a non-empty JSON array")

    def fixed_opponent(request):
        return (
            args.opponent_choice
            if str((request.get("summary") or {}).get("requestState", "")) == "teampreview"
            else args.opponent_continuation_choice
        )

    def fixed_agent(_request):
        return args.agent_continuation_choice

    with ShowdownBattleBridge(simulator_root=simulator_root) as bridge:
        bridge.restore(state)
        parity = bridge.roundtrip()
        if not parity["equal"]:
            raise SystemExit(
                f"Simulator clone parity failed: {parity['before_hash']} != {parity['after_hash']}"
            )
        backend = ShowdownForkBackend(bridge)
        collector = StateForkCollector(
            backend,
            simulator_commit=provenance["commit"],
            simulator_dist_sha256=provenance["dist_sha256"],
        )
        samples = collector.collect(
            candidates,
            agent_side=args.agent_side,
            opponent_policy_id=args.opponent_policy_id,
            opponent_checkpoint=args.opponent_checkpoint,
            opponent_policy=fixed_opponent,
            agent_policy=fixed_agent,
            horizon=args.horizon,
            prng_seeds=future_seeds,
            source=source,
            source_state_id=(source.source_state_id if source else None),
            strict_candidates=True,
            wall_clock_cap_s=args.wall_clock_cap,
            agent_policy_id=args.agent_policy_id,
            agent_checkpoint=args.agent_checkpoint,
        )

    count = write_jsonl(args.out.resolve(), samples)
    report = {
        "schema_version": 2,
        "simulator": provenance,
        "source_state_hash": samples[0].source_state_hash if samples else None,
        "actions_requested": len(actions),
        "samples_written": count,
        "out": str(args.out.resolve()),
        "clone_parity": parity,
        "opponent_policy_id": args.opponent_policy_id,
        "opponent_checkpoint": args.opponent_checkpoint,
        "horizon": args.horizon,
        "prng_seeds": future_seeds if future_seeds is not None else [None],
        "censored_samples": sum(bool(row.censored) for row in samples),
        "simulator_dist_sha256": provenance["dist_sha256"],
    }
    if args.split_out is not None:
        split = battle_group_split(
            samples,
            validation_fraction=args.validation_fraction,
            seed=args.split_seed,
        )
        split_dir = args.split_out.resolve()
        split_dir.mkdir(parents=True, exist_ok=True)
        report["split"] = {
            name: {
                "samples": len(split[name]),
                "path": str(split_dir / f"{name}.jsonl"),
                "battles": split[f"{name}_battles"],
            }
            for name in ("train", "validation")
        }
        for name in ("train", "validation"):
            rows = split[name]
            write_jsonl(split_dir / f"{name}.jsonl", rows)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
