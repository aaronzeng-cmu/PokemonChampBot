"""Replay a memory-battle journal through the A.6 private clone. Logs only, no taps."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from src.cv_bridge.direct_live_canary import replay_journal


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def summarize(jsonl_path: Path) -> dict:
    applied_fields: dict[str, int] = {}
    fainted_rows = 0
    rows = 0
    last_mons = None
    last_sequence = None
    last_field = None
    observation_hashes: set[str] = set()
    terrains: set[str] = set()
    weathers: set[str] = set()
    for line in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        rows += 1
        last_sequence = row.get("sequence")
        last_mons = row.get("mons")
        last_field = row.get("field")
        fainted_rows += int(bool(row.get("fainted_native")))
        for field_name in row.get("applied_fields") or []:
            applied_fields[field_name] = applied_fields.get(field_name, 0) + 1
        field = row.get("field") if isinstance(row.get("field"), dict) else {}
        if field.get("terrain"):
            terrains.add(str(field["terrain"]))
        if field.get("weather"):
            weathers.add(str(field["weather"]))
        policy = row.get("policy") if isinstance(row.get("policy"), dict) else {}
        digest = policy.get("observation_sha256")
        if isinstance(digest, str):
            observation_hashes.add(digest)
    return {
        "canary_rows": rows,
        "fainted_native_rows": fainted_rows,
        "last_sequence": last_sequence,
        "last_mons": last_mons,
        "last_field": last_field,
        "weathers": sorted(weathers),
        "terrains": sorted(terrains),
        "distinct_observation_sha256": len(observation_hashes),
        "applied_field_kinds": sorted(applied_fields),
        "command_ready": False,
        "taps_enabled": False,
        "state_authority": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--clock-mode", choices=("replay", "live"), default="replay")
    args = parser.parse_args()
    session = args.session
    output = args.output or (session / f"a6_canary_replay_{args.clock_mode}.jsonl")
    canary = replay_journal(
        session / "events.jsonl",
        output,
        clock_mode=args.clock_mode,
        exclusive=True,
    )
    report = {
        "session": session.name,
        "output": str(output),
        "clock_mode": args.clock_mode,
        "packets": canary.packets,
        "applied": canary.applied,
        "sha256": _sha256(output),
        **summarize(output),
    }
    summary_path = output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
