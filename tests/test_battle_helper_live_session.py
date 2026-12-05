"""Live reader session selection for the helper launcher. Does not attach Frida."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.battle_helper.live_session import (
    ensure_live_journal,
    find_live_session,
    owned_reader_running,
    reader_process_running,
    session_failure_message,
    session_follow_state,
    start_reader_session,
    wait_for_owned_reader_exit,
)


def _write_events(session: Path, rows: list[dict]) -> None:
    session.mkdir(parents=True, exist_ok=True)
    (session / "events.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_missing_ldplayer_is_reported_to_live_ui(monkeypatch):
    from src.battle_helper.live_session import _resolve_serial
    from src.cv_bridge import adb_serial

    def missing(_adb, *, preferred):
        raise RuntimeError("No usable ADB device")

    monkeypatch.setattr(adb_serial, "resolve_champions_serial", missing)
    with pytest.raises(RuntimeError, match="No usable ADB device"):
        _resolve_serial(Path("adb.exe"), "emulator-5554")


def test_scan_timeout_message_gives_recovery_step(tmp_path):
    _write_events(tmp_path, [{"kind": "error", "payload": {"message": "Scan deadline exceeded"}}])
    assert "reconnect" in session_failure_message(tmp_path).lower()


def test_reader_process_running_ignores_pytest_and_helper():
    assert reader_process_running((
        "python -m pytest tests/test_direct_reader.py",
        "python scripts/run_battle_helper.py --live",
    )) is False
    assert reader_process_running((
        r"C:\Users\Aaron\miniconda3\envs\PokemonChampBot\python.exe -m src.cv_bridge.direct_reader --mode memory-battle",
    )) is True
    assert reader_process_running((
        r"C:\Users\Aaron\miniconda3\envs\PokemonChampBot\pythonw.exe -m src.cv_bridge.direct_reader --mode memory-battle",
    )) is True
    assert reader_process_running((
        r"powershell.exe -File C:\Projects\Fun\PokemonChampBot\scripts\record_direct_battle.ps1",
    )) is True


def test_find_live_session_picks_newest_without_stop(tmp_path):
    older = tmp_path / "20260918_a"
    newer = tmp_path / "20260918_b"
    stopped = tmp_path / "20260918_c"
    for path in (older, newer, stopped):
        path.mkdir()
        (path / "manifest.json").write_text("{}", encoding="utf-8")
    (stopped / "stop.request").write_text("", encoding="utf-8")
    (older / "manifest.json").write_text('{"n": 1}', encoding="utf-8")
    (newer / "manifest.json").write_text('{"n": 2}', encoding="utf-8")
    import os

    os.utime(older / "manifest.json", (1, 1))
    os.utime(newer / "manifest.json", (2, 2))
    assert find_live_session(tmp_path, reader_running=False) is None
    assert find_live_session(tmp_path, reader_running=True) == newer


def test_find_live_session_skips_failed_attach_journal(tmp_path):
    failed = tmp_path / "20260919_failed"
    _write_events(failed, [
        {"kind": "attach_requested", "payload": {"pid": 2181}},
        {
            "kind": "host_error",
            "payload": {
                "type": "ServerNotRunningError",
                "message": "unable to connect to remote frida-server: closed",
            },
        },
        {"kind": "finished", "payload": {"failed": True, "exit_code": 1}},
    ])
    (failed / "manifest.json").write_text("{}", encoding="utf-8")
    assert session_follow_state(failed) == "failed"
    assert find_live_session(tmp_path, reader_running=True) is None


def test_storage_failure_is_not_hidden_by_cleanup_detach(tmp_path):
    session = tmp_path / "full-drive"
    _write_events(session, [
        {"kind": "storage_limit", "payload": {"reason": "low_disk_space",
                                               "free_bytes": 12 * 1024 * 1024}},
        {"kind": "detached", "payload": {"reason": "application-requested", "expected": True}},
        {"kind": "finished", "payload": {"failed": True, "exit_code": 1}},
    ])
    message = session_failure_message(session)
    assert "low on space" in message
    assert "12 MiB available" in message
    assert "disconnected" not in message


def test_older_storage_failure_journal_still_identifies_storage(tmp_path):
    session = tmp_path / "old-full-drive"
    _write_events(session, [
        {"kind": "storage_limit", "payload": {"frame_bytes": 0, "journal_bytes": 501}},
        {"kind": "detached", "payload": {"reason": "application-requested", "expected": True}},
        {"kind": "finished", "payload": {"failed": True, "exit_code": 1}},
    ])
    assert "storage safety limit" in session_failure_message(session)


def test_agent_error_is_not_hidden_by_cleanup_detach(tmp_path):
    session = tmp_path / "agent-failed"
    _write_events(session, [
        {"kind": "error", "payload": {"message": "Scan deadline exceeded"}},
        {"kind": "detached", "payload": {"reason": "application-requested", "expected": True}},
        {"kind": "finished", "payload": {"failed": True, "exit_code": 1}},
    ])
    assert "game-memory scan timed out" in session_failure_message(session)


def test_reader_checks_recordings_drive_space_before_adb_or_attach(tmp_path, monkeypatch):
    import src.battle_helper.live_session as live_session

    monkeypatch.setattr(live_session.shutil, "disk_usage",
                        lambda _path: SimpleNamespace(free=128 * 1024 * 1024))
    def unexpected_resolve(_adb, _serial):
        pytest.fail("ADB should not be used when the recordings drive is full")

    with pytest.raises(RuntimeError, match="128 MiB free; at least 256 MiB is required"):
        start_reader_session(logs=tmp_path / "logs", resolve_serial=unexpected_resolve)


def test_session_follow_state_scan_metadata_is_starting(tmp_path):
    session = tmp_path / "scan"
    _write_events(session, [
        {"kind": "attach_requested", "payload": {"pid": 1}},
        {"kind": "metadata", "payload": {"sha256": "abc"}},
        {"kind": "scan_complete", "payload": {"patterns": 24}},
    ])
    assert session_follow_state(session) == "starting"
    assert find_live_session(tmp_path, reader_running=True) == session


def test_find_live_session_reuses_fresh_live_journal_without_wmic(tmp_path):
    session = tmp_path / "live"
    _write_events(session, [{"kind": "hud_snapshot_candidate", "payload": {}}])
    (session / "manifest.json").write_text("{}", encoding="utf-8")
    assert find_live_session(tmp_path, command_lines=()) == session


def test_reader_process_running_uses_pidfile_without_enumerating_processes(tmp_path):
    (tmp_path / "helper_reader.pid").write_text(str(os.getpid()), encoding="utf-8")
    assert reader_process_running(logs=tmp_path) is True


def test_owned_reader_health_uses_session_pid_and_stop_state(tmp_path, monkeypatch):
    session = tmp_path / "owned"
    _write_events(session, [{"kind": "hud_snapshot_candidate", "payload": {}}])
    (session / "manifest.json").write_text('{"reader_pid": 12345}', encoding="utf-8")
    monkeypatch.setattr("src.battle_helper.live_session._pid_is_alive", lambda pid: pid == 12345)
    assert owned_reader_running(session)
    (session / "stop.request").touch()
    assert not owned_reader_running(session)


def test_missing_owned_reader_pid_does_not_allow_duplicate_start(tmp_path):
    session = tmp_path / "unknown"
    session.mkdir()
    assert not wait_for_owned_reader_exit(session)


def test_ensure_live_journal_reuses_running_session(tmp_path):
    session = tmp_path / "live"
    session.mkdir()
    (session / "manifest.json").write_text("{}", encoding="utf-8")

    def start(**_kwargs):
        raise AssertionError("should not start a second recorder")

    assert ensure_live_journal(
        logs=tmp_path,
        command_lines=("python -m src.cv_bridge.direct_reader --mode memory-battle",),
        start=start,
    ) == session


def test_ensure_live_journal_starts_when_idle(tmp_path):
    created = tmp_path / "new"

    def start(*, logs: Path):
        created.mkdir()
        (created / "manifest.json").write_text("{}", encoding="utf-8")
        return created

    assert ensure_live_journal(logs=tmp_path, command_lines=(), start=start) == created


@pytest.mark.parametrize("diagnostics", [False, True])
def test_start_reader_session_launches_hidden_python_not_powershell(tmp_path, diagnostics):
    logs = tmp_path / "logs"
    logs.mkdir()
    launched = []
    prepared = []

    class FakePopen:
        pid = 4242

        def __init__(self, command, **kwargs):
            launched.append((command, kwargs))
            session = logs / "sess"
            session.mkdir()
            (session / "manifest.json").write_text("{}", encoding="utf-8")
            (session / "events.jsonl").write_text(
                json.dumps({"kind": "validated_class", "payload": {"name": "PKB.Battle.UserInterface.BattleUIHub"}}) + "\n",
                encoding="utf-8",
            )

    path = start_reader_session(
        logs=logs,
        python="pythonw.exe",
        popen=FakePopen,
        sleep=lambda _s: None,
        timeout_s=1.0,
        clock=lambda: 0.0,
        serial="emulator-5554",
        resolve_serial=lambda _adb, preferred: preferred,
        prepare=lambda **kwargs: prepared.append(kwargs),
        diagnostics=diagnostics,
        owner_pid=12345,
    )
    assert path == logs / "sess"
    assert prepared and prepared[0]["serial"] == "emulator-5554"
    assert launched
    command, kwargs = launched[0]
    joined = " ".join(str(part) for part in command)
    assert "src.cv_bridge.direct_reader" in joined
    assert "powershell" not in joined.lower()
    assert "-File" not in command
    assert ("--helper-only" in command) is (not diagnostics)
    assert "--preview-identities" in command
    assert command[command.index("--owner-pid") + 1] == "12345"
    from src.battle_helper.live_session import LIVE_READER_MAX_EVENTS, LIVE_READER_SECONDS

    assert command[command.index("--seconds") + 1] == str(LIVE_READER_SECONDS)
    assert int(command[command.index("--seconds") + 1]) > 1800
    assert command[command.index("--max-events") + 1] == str(LIVE_READER_MAX_EVENTS)
    flags = int(kwargs.get("creationflags") or 0)
    assert flags & getattr(subprocess, "CREATE_NEW_CONSOLE", 0) == 0
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        assert flags & subprocess.CREATE_NO_WINDOW
    assert kwargs.get("stdout") is subprocess.DEVNULL
    assert kwargs.get("stderr") is not subprocess.DEVNULL
    assert (logs / "helper_reader.pid").read_text(encoding="utf-8") == "4242"


def test_start_reader_session_rejects_failed_attach(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()

    class FakePopen:
        pid = 7

        def __init__(self, command, **kwargs):
            session = logs / "sess"
            session.mkdir()
            (session / "manifest.json").write_text("{}", encoding="utf-8")
            (session / "events.jsonl").write_text(
                "".join(
                    json.dumps(row) + "\n"
                    for row in (
                        {"kind": "attach_requested", "payload": {"pid": 2181}},
                        {
                            "kind": "host_error",
                            "payload": {
                                "type": "ServerNotRunningError",
                                "message": "unable to connect to remote frida-server: closed",
                            },
                        },
                        {"kind": "finished", "payload": {"failed": True, "exit_code": 1}},
                    )
                ),
                encoding="utf-8",
            )

    try:
        start_reader_session(
            logs=logs,
            python="pythonw.exe",
            popen=FakePopen,
            sleep=lambda _s: None,
            timeout_s=1.0,
            clock=lambda: 0.0,
            resolve_serial=lambda _adb, preferred: preferred,
            prepare=lambda **_kwargs: None,
        )
    except RuntimeError as exc:
        assert "Frida observer is not running" in str(exc)
    else:
        raise AssertionError("failed attach journal must not be followed")
    assert not (logs / "helper_reader.pid").exists()
