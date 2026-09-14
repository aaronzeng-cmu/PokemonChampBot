#!/usr/bin/env python3
"""Validate and print the explicitly selected live-team contract.

This is a read-only preflight for operators.  It makes the current roster
registry visible and prevents a capture session from silently falling back to
the dated regression mirror.  Adding a current in-game roster still requires
the user to provide its six-Pokémon JSON profile and Showdown export; this
script never invents roster data.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.cv_bridge.team_contract import load_live_team_manifest  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "teams/live_team_manifest.json",
    )
    parser.add_argument("--team-id", default=None)
    parser.add_argument(
        "--require-team-id",
        default=None,
        help="Fail unless the selected manifest entry has this explicit ID",
    )
    args = parser.parse_args()
    manifest = args.manifest.resolve()
    contract = load_live_team_manifest(manifest, team_id=args.team_id)
    if args.require_team_id is not None and contract.team_id != args.require_team_id:
        raise SystemExit(
            f"selected live team {contract.team_id!r} does not match required "
            f"{args.require_team_id!r}"
        )
    payload = contract.as_dict()
    entry = next(row for row in json.loads(manifest.read_text(encoding="utf-8"))["entries"]
                 if row["team_id"] == contract.team_id)
    payload["execution_status"] = entry.get("execution_status", "explicitly_registered")
    payload["operator_note"] = entry.get("profile_source", "Verify the saved profile matches the in-game team before capture.")
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
