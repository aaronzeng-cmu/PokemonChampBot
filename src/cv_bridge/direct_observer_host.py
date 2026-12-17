"""Start the localhost Frida observer without PowerShell. Does not attach."""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
from pathlib import Path

from config.settings import ROOT_DIR
from config.helper_paths import observer_binary, reader_metadata, standalone

PACKAGE = "jp.pokemon.pokemonchampions"
SERVER_NAME = "pokemonchampbot-frida-server-17.17.0"
REMOTE_SERVER = f"/data/local/tmp/{SERVER_NAME}"
LOCAL_SERVER = observer_binary()
EXPECTED_HASH = "b34a33bdbcd2f737ef59811ca57a4c2675a528b7ffae71acd4c35337d3cb93f5"
METADATA_REMOTE = (
    "/storage/emulated/0/Android/data/jp.pokemon.pokemonchampions/files/"
    "il2cpp/Metadata/global-metadata.dat"
)
METADATA_LOCAL = reader_metadata()


def _adb_run(
    adb: Path | str,
    serial: str,
    *args: str,
    timeout: float = 20,
    runner=subprocess.run,
) -> subprocess.CompletedProcess[str]:
    kwargs: dict[str, object] = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "timeout": timeout,
        "check": False,
    }
    if os.name == "nt":
        kwargs["creationflags"] = int(getattr(subprocess, "CREATE_NO_WINDOW", 0) or 0)
    return runner([str(adb), "-s", serial, *args], **kwargs)


def ensure_frida_observer(
    *,
    adb: Path | str,
    serial: str,
    runner=subprocess.run,
    local_server: Path = LOCAL_SERVER,
    metadata_local: Path = METADATA_LOCAL,
    expected_hash: str = EXPECTED_HASH,
) -> None:
    """Upload/start frida-server if needed. Does not attach to Champions."""

    if not local_server.is_file():
        raise RuntimeError("Missing Frida observer binary. Run scripts/setup_direct_reader.ps1 first.")
    digest = hashlib.sha256(local_server.read_bytes()).hexdigest()
    if digest != expected_hash:
        raise RuntimeError("Observer binary hash mismatch. Re-run scripts/setup_direct_reader.ps1.")
    root = _adb_run(adb, serial, "shell", "su -c id", runner=runner)
    identity = f"{root.stdout or ''}{root.stderr or ''}"
    if "no devices/emulators" in identity or "not found" in identity:
        raise RuntimeError("ADB serial disappeared after selection. Start LDPlayer, then retry.")
    if root.returncode != 0 or "uid=0(root)" not in identity:
        raise RuntimeError("Enable root permission in LDPlayer first.")
    game = _adb_run(adb, serial, "shell", "pidof", PACKAGE, runner=runner)
    pid = (game.stdout or "").strip()
    if not pid.isdigit():
        raise RuntimeError("Open Champions on LDPlayer before starting the helper.")
    metadata_local.parent.mkdir(parents=True, exist_ok=True)
    cached = False
    if standalone() and metadata_local.is_file():
        from src.cv_bridge.direct_reader import validate_build_metadata
        dump = _adb_run(adb, serial, "shell", "dumpsys", "package", PACKAGE, runner=runner)
        name = re.search(r"versionName=([^\s]+)", dump.stdout or "")
        code = re.search(r"versionCode=(\d+)", dump.stdout or "")
        if dump.returncode == 0 and name and code:
            try:
                validate_build_metadata(name[1], code[1], hashlib.sha256(metadata_local.read_bytes()).hexdigest())
                cached = True
            except ValueError:
                pass
    if not cached:
        pulled = _adb_run(adb, serial, "pull", METADATA_REMOTE, str(metadata_local), runner=runner, timeout=60)
        if pulled.returncode != 0 or not metadata_local.is_file():
            raise RuntimeError("Could not read installed game metadata. Open Champions once, then retry.")
    existing = _adb_run(adb, serial, "shell", "pidof", SERVER_NAME, runner=runner)
    if (existing.stdout or "").strip().isdigit():
        return
    pushed = _adb_run(adb, serial, "push", str(local_server), REMOTE_SERVER, runner=runner, timeout=60)
    if pushed.returncode != 0:
        raise RuntimeError((pushed.stderr or pushed.stdout or "Frida observer upload failed.").strip())
    chmod = _adb_run(adb, serial, "shell", "chmod", "755", REMOTE_SERVER, runner=runner)
    if chmod.returncode != 0:
        raise RuntimeError("Could not mark the observer executable. Enable root in LDPlayer.")
    command = (
        f"su -c '{REMOTE_SERVER} --listen 127.0.0.1:27042 --daemonize "
        "> /data/local/tmp/pokemonchampbot-frida-server.log 2>&1 < /dev/null'"
    )
    try:
        started = _adb_run(adb, serial, "shell", command, runner=runner, timeout=5)
        if started.returncode != 0:
            raise RuntimeError(
                (started.stderr or started.stdout or "Frida observer failed to start.").strip()
            )
    except subprocess.TimeoutExpired:
        pass
    process = _adb_run(adb, serial, "shell", "pidof", SERVER_NAME, runner=runner)
    if not (process.stdout or "").strip().isdigit():
        raise RuntimeError("Frida observer did not start. Enable root in LDPlayer, then retry.")
