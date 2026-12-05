"""Localhost Frida observer startup. Does not attach to Champions."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from src.cv_bridge.direct_observer_host import SERVER_NAME, ensure_frida_observer


def test_ensure_frida_observer_starts_server_when_missing(tmp_path):
    local_server = tmp_path / "frida-server"
    payload = b"observer-bytes"
    local_server.write_bytes(payload)
    metadata = tmp_path / "global-metadata.dat"
    commands = []

    def runner(cmd, **kwargs):
        commands.append(cmd)
        joined = " ".join(str(part) for part in cmd)
        if "su -c id" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="uid=0(root) gid=0(root)\n", stderr="")
        if f"pidof {SERVER_NAME}" in joined:
            stdout = "99\n" if any("push" in " ".join(map(str, item)) for item in commands) else ""
            return subprocess.CompletedProcess(cmd, 0 if stdout else 1, stdout=stdout, stderr="")
        if "pidof jp.pokemon.pokemonchampions" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="2181\n", stderr="")
        if "pull" in cmd:
            Path(cmd[-1]).write_bytes(b"meta")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if "push" in cmd or "chmod" in joined or "daemonize" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(joined)

    ensure_frida_observer(
        adb="adb.exe",
        serial="emulator-5554",
        runner=runner,
        local_server=local_server,
        metadata_local=metadata,
        expected_hash=hashlib.sha256(payload).hexdigest(),
    )
    joined = [" ".join(str(part) for part in cmd) for cmd in commands]
    assert any("push" in item for item in joined)
    assert any("daemonize" in item for item in joined)
    assert metadata.is_file()


def test_ensure_frida_observer_reuses_running_server(tmp_path):
    local_server = tmp_path / "frida-server"
    payload = b"observer-bytes"
    local_server.write_bytes(payload)
    metadata = tmp_path / "global-metadata.dat"
    commands = []

    def runner(cmd, **kwargs):
        commands.append(cmd)
        joined = " ".join(str(part) for part in cmd)
        if "su -c id" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="uid=0(root)\n", stderr="")
        if "pidof jp.pokemon.pokemonchampions" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="2181\n", stderr="")
        if f"pidof {SERVER_NAME}" in joined:
            return subprocess.CompletedProcess(cmd, 0, stdout="77\n", stderr="")
        if "pull" in cmd:
            Path(cmd[-1]).write_bytes(b"meta")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        raise AssertionError(f"unexpected adb call: {joined}")

    ensure_frida_observer(
        adb="adb.exe",
        serial="emulator-5554",
        runner=runner,
        local_server=local_server,
        metadata_local=metadata,
        expected_hash=hashlib.sha256(payload).hexdigest(),
    )
    joined = " ".join(" ".join(str(part) for part in cmd) for cmd in commands)
    assert "push" not in joined
    assert "daemonize" not in joined
