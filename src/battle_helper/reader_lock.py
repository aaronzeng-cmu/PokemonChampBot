"""OS-released reader launch lock, also valid if the launcher crashes."""
from contextlib import contextmanager
import os
from pathlib import Path


@contextmanager
def reader_launch_lock(logs: Path):
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / "helper-launch.lock").open("a+b") as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            try:
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError("Another helper is connecting to the reader. Wait for it to finish.") from exc
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise RuntimeError("Another helper is connecting to the reader") from exc
            try:
                yield
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)
