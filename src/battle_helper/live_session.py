"""Find or start a hidden direct-reader session for the live helper.

The helper never attaches Frida itself. It starts the localhost observer,
then ``pythonw -m src.cv_bridge.direct_reader``, without a console window.
"""

from __future__ import annotations

import json
import lzma
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from config.settings import ROOT_DIR
from config.helper_paths import working_root, standalone
from .version import build_identity, READER_PROTOCOL
from src.cv_bridge.direct_observer_host import ensure_frida_observer

LIVE_LOGS = working_root() / "logs" / "direct_reader"
DEFAULT_ADB = Path("C:/LDPlayer/LDPlayer14/adb.exe")
DEFAULT_SERIAL = "emulator-5554"
# A sitting, not a short recording. The reader still stops on stop.request.
# 4 hours covers the observed ~11 events/s without hitting the event cap first.
LIVE_READER_SECONDS = 4 * 60 * 60
LIVE_READER_MAX_EVENTS = 400_000
MIN_READER_FREE_BYTES = 256 * 1024 * 1024
_READER_CMDLINE = re.compile(
    r"src\.cv_bridge\.direct_reader|record_direct_battle\.(ps1|cmd)|PokemonChampHelper(?:\.exe)?[\" ]+--reader",
    re.IGNORECASE,
)
_READER_EXCLUDE = re.compile(r"pytest|test_direct_reader|run_battle_helper", re.IGNORECASE)
_PIDFILE_NAME = "helper_reader.pid"
_LIVE_EVENT_KINDS = frozenset({
    "ready",
    "validated_class",
    "hud_initialization_wait",
    "hud_fields",
    "battle_ui_graph_candidate",
    "battle_world_graph_candidate",
    "battle_world_graph_partial",
    "hud_snapshot_candidate",
    "battle_info_candidate",
    "ui_text_candidate",
    "popup_snapshot_candidate",
})
_ACTIVE_IDLE_S = 45.0
_EVENT_TAIL_BYTES = 65536


def _hidden_startupinfo() -> Any:
    if os.name != "nt":
        return None
    startupinfo = subprocess.STARTUPINFO()
    startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    startupinfo.wShowWindow = 0
    return startupinfo


def _hidden_creationflags() -> int:
    if os.name != "nt":
        return 0
    flags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0) or 0)
    flags |= int(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) or 0)
    return flags


def _hidden_popen_kwargs(*, stderr: Any = subprocess.DEVNULL) -> dict[str, object]:
    """Start a child process without a new visible console."""

    kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": stderr,
    }
    startupinfo = _hidden_startupinfo()
    if startupinfo is not None:
        kwargs["startupinfo"] = startupinfo
    flags = _hidden_creationflags()
    if flags:
        kwargs["creationflags"] = flags
    return kwargs


def _reader_python() -> str:
    """Prefer pythonw so the reader never allocates a console."""

    executable = Path(sys.executable)
    pythonw = executable.with_name("pythonw.exe")
    if os.name == "nt" and pythonw.is_file():
        return str(pythonw)
    return str(executable)


def _iter_windows_command_lines() -> tuple[str, ...]:
    """List python/powershell command lines without opening Windows Terminal."""

    hidden = {key: value for key, value in _hidden_popen_kwargs().items() if key not in {"stdout", "stderr", "stdin"}}
    wmic = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "wbem" / "wmic.exe"
    if wmic.is_file():
        completed = subprocess.run(
            [
                str(wmic),
                "process",
                "where",
                "Name='python.exe' or Name='pythonw.exe' or Name='powershell.exe' or Name='PokemonChampHelper.exe'",
                "get",
                "CommandLine",
                "/VALUE",
            ],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
            **hidden,
        )
        lines = []
        for raw in completed.stdout.splitlines():
            if raw.lower().startswith("commandline="):
                text = raw.split("=", 1)[1].strip()
                if text:
                    lines.append(text)
        if lines or completed.returncode == 0:
            return tuple(lines)
    # WMIC is absent on recent Windows installations. PowerShell/CIM is a
    # built-in fallback, used only when no owned PID record answered first.
    powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    if powershell.is_file():
        completed = subprocess.run(
            [str(powershell), "-NoProfile", "-NonInteractive", "-Command",
             "Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe' OR Name='PokemonChampHelper.exe' OR Name='powershell.exe'\" | Select-Object -ExpandProperty CommandLine"],
            capture_output=True, text=True, timeout=20, check=False, **hidden,
        )
        return tuple(line.strip() for line in completed.stdout.splitlines() if line.strip())
    return ()


def _iter_command_lines() -> tuple[str, ...]:
    if os.name == "nt":
        return _iter_windows_command_lines()
    completed = subprocess.run(
        ["ps", "-ax", "-o", "args="],
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    return tuple(line.strip() for line in completed.stdout.splitlines() if line.strip())


def _pidfile_path(logs: Path) -> Path:
    return logs / _PIDFILE_NAME


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        from ctypes import wintypes
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return int(code.value) == STILL_ACTIVE
        finally:
            ctypes.windll.kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def owned_reader_pid(session: Path) -> int | None:
    """Return the process ID recorded by this session's reader."""

    try:
        manifest = json.loads((session / "manifest.json").read_text(encoding="utf-8"))
        pid = manifest.get("reader_pid")
    except (OSError, ValueError, AttributeError):
        return None
    return pid if type(pid) is int and pid > 0 else None


def owned_reader_running(session: Path) -> bool:
    """Check the exact reader created for a helper-owned session."""

    pid = owned_reader_pid(session)
    return (
        pid is not None
        and _pid_is_alive(pid)
        and session_follow_state(session) not in {"stopped", "failed"}
    )


def wait_for_owned_reader_exit(session: Path, *, timeout_s: float = 20.0) -> bool:
    pid = owned_reader_pid(session)
    if pid is None:
        return False
    deadline = time.monotonic() + timeout_s
    while _pid_is_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.2)
    return not _pid_is_alive(pid)


def _pidfile_running(logs: Path) -> bool:
    path = _pidfile_path(logs)
    if not path.is_file():
        return False
    try:
        pid = int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return False
    alive = _pid_is_alive(pid)
    if not alive:
        try:
            path.unlink()
        except OSError:
            pass
    return alive


def _write_pidfile(logs: Path, pid: int | None) -> None:
    if not isinstance(pid, int) or pid <= 0:
        return
    path = _pidfile_path(logs)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(pid), encoding="utf-8")


def _load_event(line: str) -> Mapping[str, Any] | None:
    text = line.strip()
    if not text:
        return None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, Mapping) else None


def _iter_event_payloads(session: Path) -> tuple[Mapping[str, Any], ...]:
    events = session / "events.jsonl"
    if not events.is_file():
        archive = session / "events.jsonl.xz"
        if not archive.is_file():
            return ()
        from collections import deque
        try:
            with lzma.open(archive, "rt", encoding="utf-8") as handle:
                return tuple(payload for line in deque(handle, maxlen=256)
                             if (payload := _load_event(line)) is not None)
        except (OSError, lzma.LZMAError):
            return ()
    try:
        size = events.stat().st_size
        with events.open("rb") as handle:
            if size > _EVENT_TAIL_BYTES:
                handle.seek(size - _EVENT_TAIL_BYTES)
                handle.readline()
            text = handle.read().decode("utf-8", errors="replace")
    except OSError:
        return ()
    payloads = []
    for line in text.splitlines():
        payload = _load_event(line)
        if payload is not None:
            payloads.append(payload)
    return tuple(payloads)


def _row_body(row: Mapping[str, Any]) -> Mapping[str, Any]:
    body = row.get("payload")
    return body if isinstance(body, Mapping) else {}


def session_follow_state(session: Path) -> str:
    """Classify a journal as live, failed, starting, or stopped."""

    if (session / "stop.request").is_file():
        return "stopped"
    try:
        summary = json.loads((session / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        summary = None
    if isinstance(summary, Mapping) and type(summary.get("exit_code")) is int:
        return "failed" if summary.get("failed") is True else "stopped"
    payloads = _iter_event_payloads(session)
    kinds = [str(payload.get("kind") or "") for payload in payloads]
    if "finished" in kinds:
        last_finished = next(
            payload for payload in reversed(payloads) if payload.get("kind") == "finished"
        )
        if _row_body(last_finished).get("failed") is True:
            return "failed"
        return "stopped"
    if "host_error" in kinds and not any(kind in _LIVE_EVENT_KINDS for kind in kinds):
        return "failed"
    if any(kind in _LIVE_EVENT_KINDS for kind in kinds):
        return "live"
    if (session / "manifest.json").is_file() or kinds:
        return "starting"
    return "starting"


def session_failure_message(session: Path) -> str:
    payloads = _iter_event_payloads(session)
    storage = next((row for row in reversed(payloads) if row.get("kind") == "storage_limit"), None)
    if storage is not None:
        body = _row_body(storage)
        if body.get("reason") == "recording_size":
            return "Direct reader reached its recording-size limit. Stop and start a fresh session."
        if body.get("reason") == "low_disk_space":
            free = body.get("free_bytes")
            remaining = f" ({free // (1024 * 1024)} MiB available)" if type(free) is int else ""
            return ("Direct reader stopped because its recordings drive is low on space"
                    f"{remaining}. Free space on the drive holding helper data, then reconnect.")
        # Older journals have only frame and journal byte counts. They still
        # identify a storage failure, even if a cleanup detach followed it.
        return ("Direct reader stopped at its storage safety limit. Check free space "
                "on the drive holding helper data, then reconnect.")
    host = next((row for row in reversed(payloads) if row.get("kind") == "host_error"), None)
    if host is not None:
        body = _row_body(host)
        name = str(body.get("type") or "host_error")
        message = str(body.get("message") or "").strip()
        if "ServerNotRunningError" in name or "frida-server" in message.lower():
            return (
                "Frida observer is not running on the emulator. "
                "Enable root in LDPlayer, then retry."
            )
        if message:
            return f"Direct reader failed to attach ({name}: {message})."
        return f"Direct reader failed to attach ({name})."
    agent = next((row for row in reversed(payloads) if row.get("kind") in {"error", "agent_error"}), None)
    if agent is not None:
        body = _row_body(agent)
        detail = " ".join(str(body.get("message") or body.get("description") or "").split())[:240]
        if "scan deadline exceeded" in detail.casefold():
            return ("The reader's first game-memory scan timed out. Keep Champions open, "
                    "close other heavy programs, then reconnect. If it repeats, report the "
                    "game and LDPlayer versions plus the newest reader session summary.")
        return f"Direct reader agent error: {detail}" if detail else "Direct reader agent error."
    detached = next((row for row in reversed(payloads) if row.get("kind") == "detached"), None)
    if detached is not None:
        return "Direct reader disconnected from LDPlayer. Reconnect to start a fresh session."
    if any(
        row.get("kind") == "finished" and _row_body(row).get("failed") is True
        for row in payloads
    ):
        return "Direct reader exited before battle snapshots arrived."
    return "Direct reader failed before battle snapshots arrived."


def _session_mtime(path: Path) -> float:
    events = path / "events.jsonl"
    if events.is_file():
        return events.stat().st_mtime
    archive = path / "events.jsonl.xz"
    if archive.is_file():
        return archive.stat().st_mtime
    manifest = path / "manifest.json"
    if manifest.is_file():
        return manifest.stat().st_mtime
    return path.stat().st_mtime


def _session_is_fresh(path: Path, *, now: float | None = None) -> bool:
    stamp = now if now is not None else time.time()
    return stamp - _session_mtime(path) <= _ACTIVE_IDLE_S


def reader_process_running(
    command_lines: Sequence[str] | None = None,
    *,
    logs: Path = LIVE_LOGS,
) -> bool:
    if command_lines is None and _pidfile_running(logs):
        return True
    lines = _iter_command_lines() if command_lines is None else command_lines
    if any(
        _READER_CMDLINE.search(line) and not _READER_EXCLUDE.search(line)
        for line in lines
    ):
        return True
    if command_lines is not None:
        return False
    return _pidfile_running(logs)


def find_live_session(
    logs: Path = LIVE_LOGS,
    *,
    reader_running: bool | None = None,
    command_lines: Sequence[str] | None = None,
) -> Path | None:
    """Newest live reader session. Failed journals are never reused."""

    if not logs.is_dir():
        return None
    if reader_running is None:
        reader_running = reader_process_running(command_lines, logs=logs)
    ranked: list[Path] = []
    for path in logs.iterdir():
        if not path.is_dir():
            continue
        state = session_follow_state(path)
        if state in {"failed", "stopped"}:
            continue
        if state == "live" and (reader_running or _session_is_fresh(path)):
            ranked.append(path)
            continue
        if reader_running and state == "starting":
            ranked.append(path)
    if not ranked:
        return None
    return max(ranked, key=_session_mtime)


def _resolve_serial(adb: Path, preferred: str) -> str:
    from src.cv_bridge.adb_serial import resolve_champions_serial

    return resolve_champions_serial(str(adb), preferred=preferred)


def start_reader_session(
    *,
    logs: Path = LIVE_LOGS,
    recorder: Path | None = None,
    popen: Callable[..., subprocess.Popen] = subprocess.Popen,
    sleep: Callable[[float], None] = time.sleep,
    timeout_s: float = 270.0,
    clock: Callable[[], float] = time.monotonic,
    python: str | None = None,
    adb: Path = DEFAULT_ADB,
    serial: str = DEFAULT_SERIAL,
    resolve_serial: Callable[[Path, str], str] | None = None,
    prepare: Callable[..., None] | None = None,
    diagnostics: bool = False,
    owner_pid: int | None = None,
) -> Path:
    """Start the observer, then the hidden reader, and wait for a live journal."""

    del recorder  # kept for call-site compatibility; PowerShell is not used
    logs.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(logs).free
    if free_bytes < MIN_READER_FREE_BYTES:
        raise RuntimeError(
            f"Not enough space on the helper recordings drive ({logs.anchor or logs}): "
            f"{free_bytes // (1024 * 1024)} MiB free; at least 256 MiB is required."
        )
    before = {path.resolve() for path in logs.iterdir() if path.is_dir()}
    resolver = resolve_serial or _resolve_serial
    chosen_serial = resolver(adb, serial)
    preparer = prepare if prepare is not None else ensure_frida_observer
    preparer(adb=adb, serial=chosen_serial)
    log_path = logs / "helper_reader.log"
    command = ([sys.executable, "--reader"] if getattr(sys, "frozen", False) else [
        python or _reader_python(), "-m", "src.cv_bridge.direct_reader",
    ]) + [
        "--adb",
        str(adb),
        "--serial",
        chosen_serial,
        "--mode",
        "memory-battle",
        "--preview-identities",
        "--seconds",
        str(LIVE_READER_SECONDS),
        "--screen-interval",
        "1.0",
        "--max-recording-mb",
        "4096",
        "--max-events",
        str(LIVE_READER_MAX_EVENTS),
    ]
    if not diagnostics:
        command.append("--helper-only")
    if owner_pid is not None:
        command.extend(["--owner-pid", str(owner_pid)])
    stderr = log_path.open("ab")
    try:
        proc = popen(command, cwd=str(ROOT_DIR), **_hidden_popen_kwargs(stderr=stderr))
    finally:
        stderr.close()
    _write_pidfile(logs, getattr(proc, "pid", None))
    def stop_failed_child():
        # Only the child just created here is owned by this launcher.
        terminate = getattr(proc, "terminate", None)
        if callable(terminate):
            try:
                terminate()
                proc.wait(timeout=5)
            except (OSError, subprocess.SubprocessError):
                pass
        _pidfile_path(logs).unlink(missing_ok=True)
    deadline = clock() + timeout_s
    while clock() < deadline:
        for path in logs.iterdir():
            if not path.is_dir():
                continue
            resolved = path.resolve()
            if resolved in before or (path / "stop.request").is_file():
                continue
            state = session_follow_state(path)
            if state == "failed":
                stop_failed_child()
                path_pid = _pidfile_path(logs)
                try:
                    path_pid.unlink()
                except OSError:
                    pass
                raise RuntimeError(session_failure_message(path))
            if state == "live":
                return path
        poll = getattr(proc, "poll", None)
        if callable(poll):
            code = poll()
            if code is not None:
                _pidfile_path(logs).unlink(missing_ok=True)
                raise RuntimeError(
                    f"Direct reader exited ({code}) before battle snapshots arrived. See {log_path}."
                )
        sleep(0.25)
    stop_failed_child()
    raise TimeoutError(
        "Timed out waiting for a reader session. Open Champions on LDPlayer, then retry."
    )


def _ensure_live_journal(
    *,
    logs: Path = LIVE_LOGS,
    command_lines: Sequence[str] | None = None,
    start: Callable[..., Path] | None = None,
    diagnostics: bool = False,
    require_matching_profile: bool = False,
    adb: Path | None = None,
    serial: str | None = None,
    on_started: Callable[[Path], None] | None = None,
    owner_pid: int | None = None,
) -> Path:
    """Reuse a running reader session, or start the hidden direct reader."""

    running = reader_process_running(command_lines, logs=logs) if standalone() else None
    existing = find_live_session(logs, command_lines=command_lines, reader_running=running)
    if existing is not None:
        if standalone():
            manifest = json.loads((existing / "manifest.json").read_text(encoding="utf-8"))
            if manifest.get("helper_build") != build_identity() or manifest.get("helper_reader_protocol") != READER_PROTOCOL:
                raise RuntimeError("A reader from another helper build is running. Finish it before connecting this version.")
            if serial is not None and manifest.get("serial") != serial:
                raise RuntimeError("The running reader belongs to a different emulator. Disconnect its owner before changing instances.")
        if require_matching_profile:
            try:
                manifest = json.loads((existing / "manifest.json").read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise RuntimeError(f"Cannot verify the running reader profile: {existing}") from exc
            lean = manifest.get("helper_only", False) if isinstance(manifest, dict) else None
            if type(lean) is not bool or lean != (not diagnostics):
                wanted = "diagnostic" if diagnostics else "lean"
                raise RuntimeError(
                    f"A reader with a different profile is already running at {existing}. "
                    f"Finish that session using its stop.request file before starting the {wanted} reader, "
                    "or deliberately follow it with --ui --follow-direct-journal."
                )
        return existing
    if standalone() and running:
        raise RuntimeError("Another reader is running outside this helper's available sessions. Finish it before connecting.")
    starter = start_reader_session if start is None else start
    options = {"logs": logs}
    if diagnostics:
        options["diagnostics"] = True
    if adb is not None:
        options["adb"] = adb
    if serial is not None:
        options["serial"] = serial
    if owner_pid is not None:
        options["owner_pid"] = owner_pid
    session = starter(**options)
    if on_started is not None:
        on_started(session)
    return session


def ensure_live_journal(**kwargs) -> Path:
    from .reader_lock import reader_launch_lock
    logs = kwargs.get("logs", LIVE_LOGS)
    with reader_launch_lock(logs):
        return _ensure_live_journal(**kwargs)
