#!/usr/bin/env python3
"""Replay marginal-selector override events through pinned Showdown forks.

The live websocket canary cannot expose Showdown's internal Battle object.
This command consumes its override queue plus a handoff map of raw
Battle.toJSON() snapshots, then evaluates the baseline and selected choices
under identical future PRNG seeds. Missing snapshots remain pending and are
reported; model packets are never treated as simulator-restorable state.

Snapshot-map JSON examples:

    {"battle-tag|decision=4|fingerprint=abc": "snapshots/override-004.json"}

or:

    {"events": [
      {"event_id": "battle-tag|decision=4|fingerprint=abc",
       "path": "snapshots/override-004.json"}
    ]}

Each snapshot file may be a raw Battle.toJSON() object or an envelope with
snapshot and source fields. The optional source object should carry the exact
model packet, masks, roster and feature-contract hashes when the resulting
forks will feed a model evaluator.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.rl.marginal_override_forks import (  # noqa: E402
    collect_override_forks,
    load_override_events,
    load_snapshot_index,
    write_override_fork_outputs,
)
from src.doubles.rl.state_fork_collector import SimulatorPin  # noqa: E402


def _parse_seeds(value: str) -> list[object]:
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError:
        parsed = [int(part.strip()) for part in value.split(",") if part.strip()]
    if not isinstance(parsed, list) or not parsed:
        raise argparse.ArgumentTypeError(
            "future seeds must be a non-empty JSON array or comma-separated integers"
        )
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        type=Path,
        required=True,
        help="override_events.jsonl produced by run_marginal_simulator_canary.py",
    )
    parser.add_argument(
        "--snapshot-map",
        type=Path,
        default=None,
        help="JSON/JSONL event-id map to raw Battle.toJSON snapshots",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="fork JSONL output (baseline and selected rows)",
    )
    parser.add_argument("--sources-out", type=Path, default=None)
    parser.add_argument("--event-results-out", type=Path, default=None)
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--simulator-root",
        type=Path,
        default=Path("..") / "pokemon-showdown",
    )
    parser.add_argument(
        "--pin",
        type=Path,
        default=Path("config/simulator/pokemon_showdown.json"),
    )
    parser.add_argument("--horizon", type=int, default=16)
    parser.add_argument(
        "--future-seeds",
        type=_parse_seeds,
        default=[1, 2, 3, 4],
        help="Common future seeds as JSON, e.g. '[1,2,3,4]'",
    )
    parser.add_argument(
        "--opponent-policy",
        choices=("native_max_damage", "fixed"),
        default="native_max_damage",
        help="Continuation policy for the non-learner side",
    )
    parser.add_argument("--opponent-choice", default="move 1 +1, move 1 +1")
    parser.add_argument(
        "--agent-continuation-policy",
        choices=("native_max_damage", "fixed"),
        default="native_max_damage",
        help="Continuation policy after the queued learner action",
    )
    parser.add_argument("--agent-continuation-choice", default="move 1 +1, move 1 +1")
    parser.add_argument("--opponent-policy-id", default=None)
    parser.add_argument("--opponent-checkpoint", default=None)
    parser.add_argument("--agent-policy-id", default=None)
    parser.add_argument("--agent-checkpoint", default=None)
    parser.add_argument("--wall-clock-cap", type=float, default=None)
    parser.add_argument(
        "--require-source-observation",
        action="store_true",
        help=(
            "Fail unresolved events that lack tokens/masks/roster/contract metadata; "
            "raw causal forks can otherwise still be collected for simulator-only review."
        ),
    )
    args = parser.parse_args()

    events = load_override_events(args.events)
    index = load_snapshot_index(args.snapshot_map) if args.snapshot_map is not None else None
    pin = SimulatorPin.from_file(args.pin.resolve())
    samples, report, event_results, sources = collect_override_forks(
        events,
        index,
        simulator_root=args.simulator_root.resolve(),
        pin=pin,
        horizon=args.horizon,
        future_seeds=args.future_seeds,
        opponent_policy=args.opponent_policy,
        opponent_choice=args.opponent_choice,
        agent_policy=args.agent_continuation_policy,
        agent_choice=args.agent_continuation_choice,
        opponent_policy_id=args.opponent_policy_id,
        opponent_checkpoint=args.opponent_checkpoint,
        agent_policy_id=args.agent_policy_id,
        agent_checkpoint=args.agent_checkpoint,
        wall_clock_cap_s=args.wall_clock_cap,
    )
    if args.require_source_observation:
        incomplete = [
            row["event_id"]
            for row in event_results
            if row.get("status") == "completed" and not row.get("observation_complete")
        ]
        if incomplete:
            raise SystemExit(
                "completed snapshots lack model-facing source metadata for "
                f"{len(incomplete)} event(s); add source envelopes or omit "
                "--require-source-observation for simulator-only review"
            )
    paths = write_override_fork_outputs(
        samples,
        sources,
        out_path=args.out,
        report=report,
        event_results_path=args.event_results_out,
        sources_path=args.sources_out,
        report_path=args.report,
    )
    output = {
        "events": len(events),
        "samples": len(samples),
        "common_seed_fork_ready": bool(report["common_seed_fork_ready"]),
        "status": report["status"],
        "paths": paths,
    }
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

