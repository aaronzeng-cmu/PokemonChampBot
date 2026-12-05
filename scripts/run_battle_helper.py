#!/usr/bin/env python
"""Standard helper entry point; implementation is shared with the lean helper."""

import _path_setup  # noqa: F401

from src.battle_helper.cli import build_parser, main


if __name__ == "__main__":
    raise SystemExit(main())
