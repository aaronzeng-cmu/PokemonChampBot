"""Small local performance log; never part of automatic network traffic."""
import json
import os
import threading
import time
from config.helper_paths import user_root
from .version import build_identity

_START = time.perf_counter()
_LOCK = threading.Lock()


def mark(event: str, **fields) -> None:
    try:
        with _LOCK:
            path = user_root() / "logs" / "helper-performance.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.stat().st_size > 1024 * 1024:
                os.replace(path, path.with_suffix(".previous.jsonl"))
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"event": event, "elapsed_s": round(time.perf_counter() - _START, 4),
                                         "process_cpu_s": time.process_time(), "pid": os.getpid(),
                                         "build": build_identity(), **fields}) + "\n")
    except OSError:
        pass
