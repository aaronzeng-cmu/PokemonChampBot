"""Validate the role-neutral Regulation MC team-corpus scaffold."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.doubles.teams.team_corpus import load_team_corpus


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "teams" / "reg_mb_general" / "manifest.json",
    )
    parser.add_argument("--require-nonempty", action="store_true")
    parser.add_argument("--require-showdown-verified", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    corpus = load_team_corpus(
        args.manifest,
        require_nonempty=args.require_nonempty,
        require_showdown_verified=args.require_showdown_verified,
    )
    print(json.dumps(corpus.summary(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
