#!/usr/bin/env python
"""Lean passive helper: shared analysis/UI, no OCR or diagnostic sidecars."""

import _path_setup  # noqa: F401

from src.battle_helper.cli import main as shared_main
from src.battle_helper.runtime import LEAN_PROFILE


def main(argv: list[str] | None = None) -> int:
    return shared_main(argv, profile=LEAN_PROFILE)


if __name__ == "__main__":
    raise SystemExit(main())
