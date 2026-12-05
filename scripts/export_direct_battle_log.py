"""Export a PCB Battle Log 1.0 archive from a direct-reader journal."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.cv_bridge.direct_battle_log import export_journal


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    summary = export_journal(args.session)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
