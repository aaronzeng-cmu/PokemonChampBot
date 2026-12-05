"""Prune only completed portable recordings; never touch active sessions."""
from pathlib import Path
import shutil
import time

from .hosted import read_json
from .recording_archive import recorded_events_path


def prune_finished(logs: Path, *, now: float | None = None, max_age_days: int = 30, max_bytes: int = 1024**3) -> int:
    logs = Path(logs).resolve()
    if not logs.exists():
        return 0
    now = time.time() if now is None else now
    sessions = []
    for path in logs.iterdir():
        # Junctions/symlinks must not turn retention into deletion elsewhere.
        if not path.is_dir() or path.is_symlink() or path.resolve().parent != logs:
            continue
        try:
            summary = read_json(path / "summary.json", 65536)
            events = recorded_events_path(path)
            if type(summary.get("exit_code")) is not int or not events.is_file():
                continue
            children = list(path.rglob("*"))
            if any(p.is_symlink() or not p.resolve().is_relative_to(logs) for p in children):
                continue
            size = sum(p.stat().st_size for p in children if p.is_file())
            sessions.append((events.stat().st_mtime, size, path))
        except (OSError, ValueError):
            continue
    sessions.sort(reverse=True)
    total = sum(size for _, size, _ in sessions)
    removed = 0
    # Keep at least the two newest completed sessions even above quota.
    for stamp, size, path in reversed(sessions[2:]):
        if now - stamp < max_age_days * 86400 and total <= max_bytes:
            continue
        try:
            shutil.rmtree(path)
            total -= size
            removed += 1
        except OSError:
            continue
    return removed
