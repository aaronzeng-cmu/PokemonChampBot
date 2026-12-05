"""Warm-worker client for the pinned Showdown Champions calculation engine.

One Node process stays alive and answers batched JSON-lines requests, so a
turn's worth of damage queries costs no process launches. The client owns
request ids, timeouts and restart supervision; the worker owns mechanics.

A restart bumps :attr:`ChampionsEngine.generation`. Battle contexts live inside
the worker, so callers must treat every handle from an older generation as
invalid rather than silently recomputing against a rebuilt process.
"""

from __future__ import annotations

import itertools
import hashlib
import json
import os
import queue
import subprocess
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from config.settings import (
    BATTLE_FORMAT,
    BATTLE_HELPER_ENGINE_SCRIPT,
    BATTLE_HELPER_ENGINE_TIMEOUT_S,
    BATTLE_HELPER_NODE,
    SHOWDOWN_DIR,
)

_MAX_RESTARTS = 3
_STDERR_HISTORY = 20


class EngineError(RuntimeError):
    """The worker rejected a request."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class EngineUnavailable(RuntimeError):
    """The worker cannot be started, or has exhausted its restart budget."""


class EngineTimeout(RuntimeError):
    """The worker did not answer within the deadline; it has been restarted."""


@dataclass(frozen=True)
class EngineVersion:
    """Identity of the engine behind the numbers, for the trust strip."""

    engine: str = ""
    protocol_version: int = 0
    node_version: str = ""
    format_id: str = ""
    format_name: str = ""
    mod: str = ""
    level: int | None = None
    level_clause_mod: bool = False
    roll_count: int = 16
    showdown_dir: str = ""
    content_sha256: str = ""

    @property
    def label(self) -> str:
        return f"{self.engine} {self.mod}@{self.format_id}"


@dataclass
class EngineHealth:
    """Live health for the UI: silence about a dead engine is not acceptable."""

    alive: bool = False
    generation: int = 0
    restarts: int = 0
    requests: int = 0
    timeouts: int = 0
    last_error: str = ""
    stderr_tail: tuple[str, ...] = field(default_factory=tuple)


class ChampionsEngine:
    """Synchronous client for ``tools/champions_engine/engine_worker.js``."""

    def __init__(
        self,
        *,
        node: str | None = None,
        script: Path | str | None = None,
        showdown_dir: Path | str | None = None,
        format_id: str | None = None,
        timeout_s: float | None = None,
        autostart: bool = True,
    ):
        self.node = str(node or BATTLE_HELPER_NODE)
        self.script = Path(script or BATTLE_HELPER_ENGINE_SCRIPT)
        self.showdown_dir = Path(showdown_dir or SHOWDOWN_DIR)
        self.format_id = str(format_id or BATTLE_FORMAT)
        self.timeout_s = float(timeout_s if timeout_s is not None else BATTLE_HELPER_ENGINE_TIMEOUT_S)

        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.RLock()
        self._ids = itertools.count(1)
        self._pending: dict[int, queue.Queue] = {}
        self._reader: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: deque[str] = deque(maxlen=_STDERR_HISTORY)
        self._generation = 0
        self._restarts = 0
        self._requests = 0
        self._timeouts = 0
        self._last_error = ""
        self.version = EngineVersion()

        if autostart:
            self.start()

    # --- lifecycle ----------------------------------------------------------

    @property
    def generation(self) -> int:
        """Increments on every (re)start; invalidates worker-side contexts."""
        return self._generation

    @property
    def alive(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def health(self) -> EngineHealth:
        return EngineHealth(
            alive=self.alive,
            generation=self._generation,
            restarts=self._restarts,
            requests=self._requests,
            timeouts=self._timeouts,
            last_error=self._last_error,
            stderr_tail=tuple(self._stderr_tail),
        )

    def start(self) -> EngineVersion:
        with self._lock:
            if self.alive:
                return self.version
            if not self.script.is_file():
                raise EngineUnavailable(f"Engine worker script not found: {self.script}")
            if not (self.showdown_dir / "dist" / "sim" / "battle.js").is_file():
                raise EngineUnavailable(
                    f"Pinned Showdown build not found under {self.showdown_dir}. "
                    "Run `npm install && npm run build` in the checkout (see setup_showdown.md)."
                )
            try:
                popen_kwargs: dict[str, Any] = {
                    "stdin": subprocess.PIPE,
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.PIPE,
                    "text": True,
                    "encoding": "utf-8",
                    "bufsize": 1,
                }
                if os.name == "nt":
                    startupinfo = subprocess.STARTUPINFO()
                    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                    startupinfo.wShowWindow = 0
                    popen_kwargs["startupinfo"] = startupinfo
                    no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                    new_group = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    flags = int(no_window or 0) | int(new_group or 0)
                    if flags:
                        popen_kwargs["creationflags"] = flags
                self._process = subprocess.Popen(
                    [
                        self.node,
                        str(self.script),
                        "--showdown",
                        str(self.showdown_dir),
                        "--format",
                        self.format_id,
                    ],
                    **popen_kwargs,
                )
            except OSError as exc:
                raise EngineUnavailable(f"Cannot start Node engine ({self.node}): {exc}") from exc

            self._generation += 1
            self._pending = {}
            self._reader = threading.Thread(
                target=self._read_stdout, args=(self._process,), daemon=True, name="champions-engine-stdout"
            )
            self._reader.start()
            self._stderr_thread = threading.Thread(
                target=self._read_stderr, args=(self._process,), daemon=True, name="champions-engine-stderr"
            )
            self._stderr_thread.start()

            payload = self.request("hello")
            self.version = EngineVersion(
                engine=str(payload.get("engine") or ""),
                protocol_version=int(payload.get("protocol_version") or 0),
                node_version=str(payload.get("node_version") or ""),
                format_id=str(payload.get("format_id") or ""),
                format_name=str(payload.get("format_name") or ""),
                mod=str(payload.get("mod") or ""),
                level=payload.get("level"),
                level_clause_mod=bool(payload.get("level_clause_mod")),
                roll_count=int(payload.get("roll_count") or 16),
                showdown_dir=str(payload.get("showdown_dir") or ""),
                content_sha256=self._content_hash(),
            )
            if self.version.format_id and self.version.format_id != self.format_id:
                raise EngineUnavailable(
                    f"Engine reports format {self.version.format_id}, expected {self.format_id}"
                )
            return self.version

    def _content_hash(self) -> str:
        """Pin the local runtime code, including uncommitted simulator changes."""
        digest = hashlib.sha256()
        inputs = [("worker/" + path.name, path) for path in
                  (self.script, self.script.parent / "sim_support.js")]
        for relative in ("dist/sim", "dist/data", "dist/config", "dist/lib"):
            directory = self.showdown_dir / relative
            inputs.extend((path.relative_to(self.showdown_dir).as_posix(), path)
                          for path in directory.rglob("*.js"))
        for label, path in sorted(inputs):
            if path.is_file():
                digest.update(label.encode("utf-8") + b"\0")
                digest.update(path.read_bytes())
        return digest.hexdigest()

    def close(self) -> None:
        with self._lock:
            process, self._process = self._process, None
            if process is None:
                return
            try:
                if process.stdin:
                    process.stdin.close()
            except OSError:
                pass
            try:
                process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                process.kill()

    def __enter__(self) -> "ChampionsEngine":
        if not self.alive:
            self.start()
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    # --- transport ----------------------------------------------------------

    def _read_stdout(self, process: subprocess.Popen[str]) -> None:
        stream = process.stdout
        if stream is None:
            return
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                self._stderr_tail.append(f"unparseable stdout: {line[:200]}")
                continue
            slot = self._pending.pop(message.get("id"), None)
            if slot is not None:
                slot.put(message)
        # Fail every waiter rather than letting a caller block on a dead pipe.
        for slot in list(self._pending.values()):
            slot.put({"ok": False, "error": {"code": "worker_exited", "message": "engine stdout closed"}})
        self._pending.clear()

    def _read_stderr(self, process: subprocess.Popen[str]) -> None:
        stream = process.stderr
        if stream is None:
            return
        for line in stream:
            text = line.rstrip()
            if text:
                self._stderr_tail.append(text)

    def request(self, op: str, **payload: Any) -> Mapping[str, Any]:
        """Send one request and return its result, restarting on timeout."""
        for attempt in range(_MAX_RESTARTS + 1):
            if not self.alive:
                if attempt == 0 and self._process is None and self._generation == 0:
                    raise EngineUnavailable("Engine has not been started")
                self._restart(f"worker not alive before op {op}")
            try:
                return self._request_once(op, payload)
            except EngineTimeout:
                if attempt >= _MAX_RESTARTS:
                    raise
                self._restart(f"timeout on op {op}")
        raise EngineUnavailable(f"Engine could not answer op {op}")

    def _request_once(self, op: str, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        with self._lock:
            process = self._process
            if process is None or process.poll() is not None or process.stdin is None:
                raise EngineTimeout(f"engine unavailable for op {op}")
            request_id = next(self._ids)
            slot: queue.Queue = queue.Queue(maxsize=1)
            self._pending[request_id] = slot
            body = dict(payload)
            body["id"] = request_id
            body["op"] = op
            try:
                process.stdin.write(json.dumps(body) + "\n")
                process.stdin.flush()
            except (OSError, ValueError) as exc:
                self._pending.pop(request_id, None)
                raise EngineTimeout(f"cannot write op {op}: {exc}") from exc
            self._requests += 1

        try:
            message = slot.get(timeout=self.timeout_s)
        except queue.Empty:
            self._pending.pop(request_id, None)
            self._timeouts += 1
            self._last_error = f"timeout waiting for op {op}"
            raise EngineTimeout(self._last_error)

        if not message.get("ok"):
            error = message.get("error") or {}
            code = str(error.get("code") or "engine_error")
            detail = str(error.get("message") or "")
            self._last_error = f"{code}: {detail}"
            if code == "worker_exited":
                raise EngineTimeout(self._last_error)
            raise EngineError(code, detail)
        return message.get("result") or {}

    def _restart(self, reason: str) -> None:
        with self._lock:
            self._last_error = reason
            self._stderr_tail.append(f"restarting engine: {reason}")
            self.close()
            if self._restarts >= _MAX_RESTARTS:
                raise EngineUnavailable(
                    f"Engine restart budget exhausted ({self._restarts}); last reason: {reason}"
                )
            self._restarts += 1
            self.start()

    # --- operations ---------------------------------------------------------

    def stats(self, sets: Sequence[Mapping[str, Any]], *, level: int | None = None) -> Mapping[str, Any]:
        """Stored stats for standalone sets; no battle context required."""
        return self.request("stats", sets=list(sets), format_id=self.format_id, level=level)

    def create_context(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        body = dict(payload)
        body.setdefault("format_id", self.format_id)
        return self.request("context.create", **body)

    def release_context(self, context_id: int) -> None:
        try:
            self.request("context.release", context_id=context_id)
        except (EngineError, EngineTimeout, EngineUnavailable):
            # A released context on a dead or rebuilt worker is already gone.
            pass

    def damage(self, context_id: int, queries: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
        result = self.request("damage", context_id=context_id, queries=list(queries))
        return tuple(result.get("results") or ())

    def speed(self, context_id: int) -> Mapping[str, Any]:
        return self.request("speed", context_id=context_id)

    def priority(self, context_id: int, queries: Sequence[Mapping[str, Any]]) -> tuple[Mapping[str, Any], ...]:
        result = self.request("priority", context_id=context_id, queries=list(queries))
        return tuple(result.get("results") or ())

    def move_info(self, moves: Sequence[str]) -> tuple[Mapping[str, Any], ...]:
        result = self.request("moveinfo", moves=list(moves), format_id=self.format_id)
        return tuple(result.get("moves") or ())
