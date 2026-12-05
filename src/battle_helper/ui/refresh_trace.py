"""Small opt-in UI refresh trace; no board or calculation payloads are written."""

from __future__ import annotations

import json
import os
from pathlib import Path
from time import monotonic_ns

_path = os.environ.get("POKEMON_CHAMP_UI_REFRESH_TRACE", "").strip()
_count = 0
_LIMIT = 2048
_MAX_BYTES = 2 * 1024 * 1024


def enabled() -> bool:
    return bool(_path) and _count < _LIMIT


def trace(event: str, **fields: object) -> None:
    global _count
    if not _path or _count >= _LIMIT:
        return
    target = Path(_path)
    try:
        if target.exists() and target.stat().st_size >= _MAX_BYTES:
            _count = _LIMIT
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"time_ns": monotonic_ns(), "event": event, **fields}, separators=(",", ":")) + "\n")
        _count += 1
    except OSError:
        _count = _LIMIT
