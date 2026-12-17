"""Bundler entry; shares every feature with the source helper."""
import _path_setup  # noqa: F401
from src.battle_helper.portable import main

if __name__ == "__main__":
    raise SystemExit(main())
