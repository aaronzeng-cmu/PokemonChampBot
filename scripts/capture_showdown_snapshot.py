#!/usr/bin/env python3
"""Create a pinned Showdown ``Battle.toJSON()`` snapshot for fork collection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.rl.state_fork_collector import (  # noqa: E402
    CounterfactualSource,
    ShowdownBattleBridge,
    SimulatorPin,
    verify_simulator_pin,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--p1-team", type=Path, required=True)
    parser.add_argument("--p2-team", type=Path, required=True)
    parser.add_argument("--p1-name", default="ForkAgent")
    parser.add_argument("--p2-name", default="ForkOpponent")
    parser.add_argument("--format-id", default=None)
    parser.add_argument("--seed", default="1,2,3,4")
    parser.add_argument("--simulator-root", type=Path, default=Path("..") / "pokemon-showdown")
    parser.add_argument("--pin", type=Path, default=Path("config/simulator/pokemon_showdown.json"))
    parser.add_argument(
        "--source-metadata",
        type=Path,
        default=None,
        help="Optional JSON source metadata (tokens, masks, roster, contracts, IDs); writes a source envelope",
    )
    args = parser.parse_args()

    pin = SimulatorPin.from_file(args.pin.resolve())
    simulator_root = args.simulator_root.resolve()
    provenance = verify_simulator_pin(simulator_root, pin)
    seed = [int(item.strip()) for item in args.seed.split(",") if item.strip()]
    if len(seed) != 4:
        raise SystemExit("--seed must contain four comma-separated integers")
    format_id = args.format_id or pin.format_id
    options = {
        "formatid": format_id,
        "seed": seed,
        "p1": {"name": args.p1_name, "team": args.p1_team.resolve().read_text(encoding="utf-8")},
        "p2": {"name": args.p2_name, "team": args.p2_team.resolve().read_text(encoding="utf-8")},
    }
    with ShowdownBattleBridge(simulator_root=simulator_root) as bridge:
        created = bridge.create(options)
        parity = bridge.roundtrip()
        if not parity["equal"]:
            raise SystemExit("Showdown snapshot round-trip parity failed")
        state = created["state"]
    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    source_payload = None
    if args.source_metadata is not None:
        metadata = json.loads(args.source_metadata.resolve().read_text(encoding="utf-8"))
        if not isinstance(metadata, dict):
            raise SystemExit("--source-metadata must contain a JSON object")
        metadata.setdefault("source_state_hash", created["state_hash"])
        if str(metadata["source_state_hash"]) != str(created["state_hash"]):
            raise SystemExit(
                "--source-metadata source_state_hash does not match the captured snapshot"
            )
        metadata.setdefault("agent_side", "p1")
        metadata["snapshot"] = state
        source_payload = CounterfactualSource.from_dict(metadata).to_dict()
        output_payload = {"schema_version": 2, "snapshot": state, "source": source_payload}
    else:
        output_payload = state
    output.write_text(json.dumps(output_payload, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(output),
                "state_hash": created["state_hash"],
                "clone_parity": parity,
                "simulator": provenance,
                "format_id": format_id,
                "source_envelope": source_payload is not None,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
