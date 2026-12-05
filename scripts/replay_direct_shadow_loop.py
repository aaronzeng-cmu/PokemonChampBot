"""Replay a Frida journal through ShadowLoop direct-primary-no-input. Logs only, no taps."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.cv_bridge.shadow_loop import run_shadowloop_direct_journal


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="Session directory or events.jsonl")
    parser.add_argument(
        "--output",
        type=Path,
        help="Policy jsonl path (default: SESSION/shadowloop_direct_policy.jsonl)",
    )
    args = parser.parse_args()
    summary = run_shadowloop_direct_journal(args.session, output=args.output)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
