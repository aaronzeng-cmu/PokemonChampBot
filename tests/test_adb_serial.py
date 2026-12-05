import subprocess
from types import SimpleNamespace

import pytest

from src.cv_bridge.adb_serial import (
    DEFAULT_TCP_SERIAL,
    parse_adb_devices,
    plan_ldplayer_serial,
    resolve_ldplayer_serial,
    resolve_champions_serial,
)
from src.cv_bridge.emulator_bridge import EmulatorBridge


def _listing(*rows: str) -> str:
    return "List of devices attached\n" + "".join(f"{row}\n" for row in rows)


def test_parse_ignores_header_and_blank_lines():
    devices = parse_adb_devices(
        _listing("emulator-5554\tdevice", "127.0.0.1:5555\toffline")
    )
    assert [(item.serial, item.state) for item in devices] == [
        ("emulator-5554", "device"),
        ("127.0.0.1:5555", "offline"),
    ]


def test_plan_drops_offline_tcp_when_emulator_is_live():
    devices = parse_adb_devices(
        _listing("127.0.0.1:5555\toffline", "emulator-5554\tdevice")
    )
    plan = plan_ldplayer_serial(devices)
    assert plan.serial == "emulator-5554"
    assert plan.disconnect == ("127.0.0.1:5555",)
    assert plan.connect is None


def test_plan_drops_online_tcp_duplicate_of_emulator():
    devices = parse_adb_devices(
        _listing("emulator-5554\tdevice", "127.0.0.1:5555\tdevice")
    )
    plan = plan_ldplayer_serial(devices)
    assert plan.serial == "emulator-5554"
    assert plan.disconnect == ("127.0.0.1:5555",)


def test_plan_keeps_tcp_when_it_is_the_only_device():
    devices = parse_adb_devices(_listing("127.0.0.1:5555\tdevice"))
    plan = plan_ldplayer_serial(devices)
    assert plan.serial == DEFAULT_TCP_SERIAL
    assert plan.disconnect == ()
    assert plan.connect is None


def test_plan_connects_when_nothing_is_online():
    devices = parse_adb_devices(_listing("127.0.0.1:5555\toffline"))
    plan = plan_ldplayer_serial(devices)
    assert plan.disconnect == ("127.0.0.1:5555",)
    assert plan.connect == DEFAULT_TCP_SERIAL


def test_plan_waits_for_offline_emulator_instead_of_reconnecting_tcp():
    devices = parse_adb_devices(
        _listing("127.0.0.1:5555\toffline", "emulator-5554\toffline")
    )
    plan = plan_ldplayer_serial(devices)
    assert plan.serial == "emulator-5554"
    assert plan.disconnect == ("127.0.0.1:5555",)
    assert plan.connect is None


class _FakeAdb:
    def __init__(self, listings: list[str]) -> None:
        self.listings = list(listings)
        self.commands: list[list[str]] = []

    def __call__(self, argv, **kwargs):
        self.commands.append(list(argv))
        verb = argv[1] if len(argv) > 1 else ""
        stdout = ""
        if verb == "devices":
            stdout = self.listings.pop(0) if self.listings else "List of devices attached\n"
        elif verb == "disconnect":
            stdout = f"disconnected {argv[2]}\n"
        elif verb == "connect":
            stdout = f"connected to {argv[2]}\n"
        return SimpleNamespace(stdout=stdout, stderr="", returncode=0)


def test_resolve_disconnects_offline_tcp_and_returns_emulator():
    runner = _FakeAdb(
        [
            _listing("127.0.0.1:5555\toffline", "emulator-5554\tdevice"),
            _listing("emulator-5554\tdevice"),
        ]
    )
    serial = resolve_ldplayer_serial("adb.exe", runner=runner, sleeper=lambda _delay: None)
    assert serial == "emulator-5554"
    assert ["adb.exe", "disconnect", "127.0.0.1:5555"] in runner.commands
    assert not any(cmd[1] == "connect" for cmd in runner.commands if len(cmd) > 1)


def test_resolve_recovers_when_emulator_is_briefly_offline():
    runner = _FakeAdb(
        [
            _listing("emulator-5554\tdevice", "127.0.0.1:5555\tdevice"),
            _listing("emulator-5554\toffline"),
            _listing("emulator-5554\tdevice"),
        ]
    )
    serial = resolve_ldplayer_serial("adb.exe", runner=runner, sleeper=lambda _delay: None)
    assert serial == "emulator-5554"
    assert not any(cmd[1] == "connect" for cmd in runner.commands if len(cmd) > 1)


def test_resolve_errors_when_no_device_stays_online():
    runner = _FakeAdb([_listing("127.0.0.1:5555\toffline")] * 8)
    with pytest.raises(RuntimeError, match="No usable ADB device"):
        resolve_ldplayer_serial("adb.exe", runner=runner, sleeper=lambda _delay: None)


def test_champions_instance_is_selected_when_not_default():
    class Runner(_FakeAdb):
        def __call__(self, argv, **kwargs):
            if "pidof" in argv:
                active = argv[2] == "emulator-5556"
                return SimpleNamespace(stdout="2776\n" if active else "", stderr="",
                                       returncode=0 if active else 1)
            return super().__call__(argv, **kwargs)

    listing = _listing("emulator-5554\tdevice", "emulator-5556\tdevice")
    runner = Runner([listing] * 3)
    assert resolve_champions_serial("adb.exe", runner=runner, sleeper=lambda _: None) == "emulator-5556"


def test_champions_instance_requires_open_game():
    runner = _FakeAdb([_listing("emulator-5554\tdevice")] * 3)
    with pytest.raises(RuntimeError, match="not open"):
        resolve_champions_serial("adb.exe", runner=runner, sleeper=lambda _: None)


def test_champions_instance_rejects_ambiguous_two_running_games():
    class Runner(_FakeAdb):
        def __call__(self, argv, **kwargs):
            if "pidof" in argv:
                return SimpleNamespace(stdout="2776\n", stderr="", returncode=0)
            return super().__call__(argv, **kwargs)

    listing = _listing("emulator-5554\tdevice", "emulator-5556\tdevice")
    with pytest.raises(RuntimeError, match="multiple LDPlayer instances"):
        resolve_champions_serial("adb.exe", runner=Runner([listing] * 3), sleeper=lambda _: None)


def test_emulator_bridge_auto_connect_uses_resolved_emulator(monkeypatch):
    monkeypatch.setattr(
        "src.cv_bridge.adb_serial.resolve_ldplayer_serial",
        lambda *args, **kwargs: "emulator-5554",
    )
    bridge = EmulatorBridge(adb_path="adb.exe", auto_connect=True)
    assert bridge.device_serial == "emulator-5554"
    assert bridge.base_cmd[-2:] == ["-s", "emulator-5554"]
