"""Finished helper journals: compact on disk, readable for replay and sharing."""
from __future__ import annotations

import hashlib
import lzma
from pathlib import Path


def recorded_events_path(session: Path) -> Path:
    session = Path(session)
    if session.is_file():
        return session
    plain = session / "events.jsonl"
    return plain if plain.is_file() else session / "events.jsonl.xz"


def open_recorded_events(session: Path):
    path = recorded_events_path(session)
    if path.suffix == ".xz":
        return lzma.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def open_recorded_events(session: Path):
    path = recorded_events_path(session)
    if path.suffix == ".xz":
        return lzma.open(path, "rt", encoding="utf-8")
    return path.open("rt", encoding="utf-8")


def archive_finished_journal(session: Path) -> Path:
    """Archive only a closed journal; leave the original intact on any failure."""
    plain = Path(session) / "events.jsonl"
    archive = plain.with_suffix(plain.suffix + ".xz")
    temporary = archive.with_suffix(archive.suffix + ".tmp")
    original_hash = hashlib.sha256()
    original_size = 0
    try:
        with plain.open("rb") as source, lzma.open(temporary, "wb", preset=3) as target:
            while chunk := source.read(1024 * 1024):
                original_hash.update(chunk)
                original_size += len(chunk)
                target.write(chunk)
        if temporary.stat().st_size >= original_size:
            temporary.unlink()
            return plain
        check_hash = hashlib.sha256()
        with lzma.open(temporary, "rb") as source:
            while chunk := source.read(1024 * 1024):
                check_hash.update(chunk)
        if check_hash.digest() != original_hash.digest():
            raise OSError("Archived journal verification failed")
        temporary.replace(archive)
        plain.unlink()
        return archive
    except Exception:
        temporary.unlink(missing_ok=True)
        return plain
