"""Stream a direct-reader journal for native field/MdId joins. Does not apply state."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.cv_bridge.direct_native_ids import DirectNativeIdInventory


def analyze(
    session: Path,
    *,
    jsonl_path: Path | None = None,
    summary_path: Path | None = None,
    unnamed_volatiles_path: Path | None = None,
) -> dict:
    inventory = DirectNativeIdInventory(
        jsonl_path,
        unnamed_volatiles_path=unnamed_volatiles_path,
        exclusive=False,
    )
    with (session / "events.jsonl").open(encoding="utf-8") as source:
        for line in source:
            inventory.consume_row(json.loads(line))
    report = inventory.summary()
    report["session"] = session.name
    inventory.close()
    if summary_path is not None:
        summary_path.write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--jsonl", type=Path)
    args = parser.parse_args()
    output = args.output or (args.session / "native_id_review.json")
    jsonl_path = args.jsonl or (args.session / "native_ids.jsonl")
    unnamed_path = args.session / "unnamed_volatiles.jsonl"
    report = analyze(
        args.session,
        jsonl_path=jsonl_path,
        summary_path=output,
        unnamed_volatiles_path=unnamed_path,
    )
    print(json.dumps({
        "output": str(output),
        "jsonl": str(jsonl_path),
        "unnamed_volatiles": str(unnamed_path),
        "unknown_ids": report["unknown_ids"],
        "weather_ids": report["weather_ids"],
        "world_effects": report["world_effects"],
        "side_effects": report["side_effects"],
        "player_volatiles": report["player_volatiles"],
        "abilities": report["abilities"],
        "items": report["items"],
        "parsed_event_types": report["parsed_event_types"],
        "interesting_event_count": report["interesting_event_count"],
        "unnamed_volatile_context_count": report.get("unnamed_volatile_context_count"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
