"""Where the pinned Pokémon Showdown engine lives and which commit it is.

``config/simulator/pokemon_showdown.json`` is the single pin. Source checkouts use
``vendor/showdown-engine/node_modules/pokemon-showdown`` (installed by
``scripts/setup_showdown_engine.py``); set ``SHOWDOWN_DIR`` to use another build.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
PIN_PATH = ROOT_DIR / "config" / "simulator" / "pokemon_showdown.json"
_DEFAULT_RELATIVE = "vendor/showdown-engine/node_modules/pokemon-showdown"


def pin() -> dict:
    try:
        return json.loads(PIN_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def pinned_showdown_dir() -> Path:
    return ROOT_DIR / str(pin().get("checkout_relative_to_repo") or _DEFAULT_RELATIVE)


def showdown_commit(showdown_dir: Path | str) -> str | None:
    """Commit of a Showdown build: git HEAD for a checkout, the npm lock for the vendored pin."""
    root = Path(showdown_dir).resolve()
    if (root / ".git").exists():
        try:
            return subprocess.check_output(
                ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root), "rev-parse", "HEAD"],
                text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    # npm records the resolved git commit of a git dependency in node_modules/.package-lock.json.
    lock = root.parent / ".package-lock.json"
    try:
        resolved = json.loads(lock.read_text(encoding="utf-8"))["packages"]["node_modules/pokemon-showdown"]["resolved"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    commit = str(resolved).rpartition("#")[2]
    return commit if len(commit) == 40 else None


def chacha20_dir(showdown_dir: Path | str) -> Path:
    """``ts-chacha20`` (Showdown's only runtime dependency), nested or hoisted by npm."""
    root = Path(showdown_dir)
    nested = root / "node_modules" / "ts-chacha20"
    return nested if nested.is_dir() else root.parent / "ts-chacha20"
