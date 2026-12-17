"""Pick a single LDPlayer ADB serial and drop the USB/TCP duplicate.

LDPlayer often exposes the same VM as ``emulator-5554`` and ``127.0.0.1:5555``.
``adb connect 127.0.0.1:5555`` recreates that pair. When the TCP transport goes
offline, ``adb -s emulator-5554`` fails and the recorder misreports it as a
root-permission error.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Callable, Sequence

DEFAULT_EMULATOR_SERIAL = "emulator-5554"
DEFAULT_TCP_SERIAL = "127.0.0.1:5555"


@dataclass(frozen=True)
class AdbDevice:
    serial: str
    state: str


@dataclass(frozen=True)
class SerialPlan:
    serial: str
    disconnect: tuple[str, ...]
    connect: str | None


def is_tcp_serial(serial: str) -> bool:
    return ":" in serial and not serial.startswith("emulator-")


def is_emulator_serial(serial: str) -> bool:
    return serial.startswith("emulator-")


def parse_adb_devices(text: str) -> list[AdbDevice]:
    devices: list[AdbDevice] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.lower().startswith("list of devices"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        devices.append(AdbDevice(serial=parts[0], state=parts[1]))
    return devices


def plan_ldplayer_serial(
    devices: Sequence[AdbDevice],
    *,
    preferred: str = DEFAULT_EMULATOR_SERIAL,
) -> SerialPlan:
    """Choose one serial. Drop TCP duplicates whenever an emulator transport exists."""

    online = [device for device in devices if device.state == "device"]
    offline_tcp = tuple(
        device.serial
        for device in devices
        if is_tcp_serial(device.serial) and device.state != "device"
    )
    emulator_online = [device.serial for device in online if is_emulator_serial(device.serial)]
    emulator_listed = [device.serial for device in devices if is_emulator_serial(device.serial)]
    tcp_online = [device.serial for device in online if is_tcp_serial(device.serial)]

    if preferred in emulator_online or (not emulator_online and preferred in tcp_online):
        chosen = preferred
    elif emulator_online:
        chosen = emulator_online[0]
    elif tcp_online:
        chosen = DEFAULT_TCP_SERIAL if DEFAULT_TCP_SERIAL in tcp_online else tcp_online[0]
    elif emulator_listed:
        # Disconnecting TCP can briefly mark emulator-* offline. Wait; do not reconnect TCP.
        chosen = preferred if preferred in emulator_listed else emulator_listed[0]
        return SerialPlan(serial=chosen, disconnect=offline_tcp, connect=None)
    else:
        return SerialPlan(
            serial=preferred or DEFAULT_EMULATOR_SERIAL,
            disconnect=offline_tcp,
            connect=DEFAULT_TCP_SERIAL,
        )

    disconnect = []
    for device in devices:
        if not is_tcp_serial(device.serial):
            continue
        if device.serial == chosen:
            continue
        if is_emulator_serial(chosen) or device.state != "device":
            disconnect.append(device.serial)
    return SerialPlan(serial=chosen, disconnect=tuple(dict.fromkeys(disconnect)), connect=None)


def _run_adb(
    adb: str,
    args: Sequence[str],
    *,
    runner=subprocess.run,
    timeout: float = 15,
) -> subprocess.CompletedProcess[str]:
    return runner(
        [adb, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )


def list_adb_devices(adb: str, *, runner=subprocess.run) -> tuple[list[AdbDevice], str]:
    completed = _run_adb(adb, ["devices"], runner=runner)
    text = (completed.stdout or "") + (completed.stderr or "")
    return parse_adb_devices(completed.stdout or ""), text


def resolve_ldplayer_serial(
    adb: str,
    *,
    preferred: str = DEFAULT_EMULATOR_SERIAL,
    runner=subprocess.run,
    sleeper: Callable[[float], None] = time.sleep,
) -> str:
    """Return one live serial, disconnecting the LDPlayer TCP duplicate when needed."""

    last_listing = ""
    for _ in range(6):
        devices, last_listing = list_adb_devices(adb, runner=runner)
        plan = plan_ldplayer_serial(devices, preferred=preferred)
        for serial in plan.disconnect:
            _run_adb(adb, ["disconnect", serial], runner=runner)
            print(f"Dropped duplicate ADB transport {serial}", file=sys.stderr)
        if plan.connect:
            _run_adb(adb, ["connect", plan.connect], runner=runner)
            sleeper(0.4)
            continue
        for _poll in range(8):
            devices, last_listing = list_adb_devices(adb, runner=runner)
            online = {device.serial for device in devices if device.state == "device"}
            if plan.serial in online:
                return plan.serial
            emulator_online = [
                device.serial
                for device in devices
                if is_emulator_serial(device.serial) and device.state == "device"
            ]
            if emulator_online:
                return emulator_online[0]
            if not any(is_emulator_serial(device.serial) for device in devices):
                break
            sleeper(0.4)
    raise RuntimeError(
        "No usable ADB device. Last listing:\n"
        f"{last_listing.strip() or '(empty)'}"
    )


def resolve_champions_serial(
    adb: str,
    *,
    preferred: str = DEFAULT_EMULATOR_SERIAL,
    runner=subprocess.run,
    sleeper: Callable[[float], None] = time.sleep,
) -> str:
    """Choose the LDPlayer instance running Champions, without asking for a serial."""
    fallback = resolve_ldplayer_serial(adb, preferred=preferred, runner=runner, sleeper=sleeper)
    devices, _ = list_adb_devices(adb, runner=runner)
    candidates = [item.serial for item in devices if item.state == "device" and is_emulator_serial(item.serial)]
    if not candidates:
        candidates = [fallback]
    running = []
    for serial in candidates:
        result = _run_adb(adb, ["-s", serial, "shell", "pidof", "jp.pokemon.pokemonchampions"],
                          runner=runner, timeout=5)
        if result.returncode == 0 and (result.stdout or "").strip().split()[:1]:
            running.append(serial)
    if len(running) == 1:
        return running[0]
    if len(running) > 1:
        raise RuntimeError("Pokémon Champions is open in multiple LDPlayer instances. Close it in all but one, then reconnect.")
    raise RuntimeError("Pokémon Champions is not open in a connected LDPlayer instance. Open the game, then reconnect.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Resolve a single LDPlayer ADB serial.")
    parser.add_argument("--adb", required=True, help="Path to adb.exe")
    parser.add_argument(
        "--preferred",
        default=DEFAULT_EMULATOR_SERIAL,
        help=f"Preferred serial (default: {DEFAULT_EMULATOR_SERIAL})",
    )
    args = parser.parse_args(argv)
    print(resolve_ldplayer_serial(args.adb, preferred=args.preferred))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
