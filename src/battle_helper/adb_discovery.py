"""Find LDPlayer's bundled ADB across common Windows installation drives."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Iterable


def find_ldplayer_adb(configured: str | Path | None = None, *, roots: Iterable[Path] | None = None) -> Path | None:
    if configured and Path(configured).is_file():
        return Path(configured)
    if roots is None:
        roots = [Path(f"{letter}:/") for letter in "CDEFGHIJKLMNOPQRSTUVWXYZ"] if os.name == "nt" else []
    for root in roots:
        for version in ("LDPlayer14", "LDPlayer9"):
            candidate = root / "LDPlayer" / version / "adb.exe"
            if candidate.is_file():
                return candidate
        candidate = root / "Program Files" / "LDPlayer" / "LDPlayer14" / "adb.exe"
        if candidate.is_file():
            return candidate
    on_path = shutil.which("adb")
    return Path(on_path) if on_path else None
