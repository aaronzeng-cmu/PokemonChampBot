import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_portable_paths_do_not_use_repository_for_user_files(tmp_path):
    code = """
import json
from config import settings
from config.helper_paths import own_team_file, reader_metadata, observer_binary
print(json.dumps({
 'team':str(own_team_file()), 'metadata':str(reader_metadata()),
 'node':str(settings.BATTLE_HELPER_NODE), 'observer':str(observer_binary()),
 'dex':str(settings.BATTLE_HELPER_DEX_PATH), 'showdown':str(settings.SHOWDOWN_DIR)}))
"""
    env = dict(os.environ, BATTLE_HELPER_STANDALONE="1", BATTLE_HELPER_HOME=str(tmp_path / "user"), BATTLE_HELPER_RESOURCES=str(tmp_path / "application"))
    result = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    paths = json.loads(result.stdout)
    for key in ("team", "metadata"):
        assert Path(paths[key]).is_relative_to(tmp_path / "user")
    for key in ("node", "observer", "dex", "showdown"):
        assert Path(paths[key]).is_relative_to(tmp_path / "application")


def test_portable_first_run_prompts_then_reconnects_with_a_saved_team(tmp_path, monkeypatch):
    from config.helper_paths import own_team_file, user_root
    from config.regulation import REGULATION
    from src.battle_helper.ui.app import portable_startup_state

    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    assert portable_startup_state() == (True, False)
    assert portable_startup_state(explicit_source=True) == (False, False)
    team = own_team_file(REGULATION.singles_format)
    team.parent.mkdir(parents=True)
    team.write_text("Indeedee\n- Expanding Force\n", encoding="utf-8")
    assert portable_startup_state() == (True, False)
    (user_root() / "desktop.json").write_text('{"setup_prompt_seen":true}', encoding="utf-8")
    assert portable_startup_state() == (False, True)
    team.unlink()
    assert portable_startup_state() == (False, False)
    from src.battle_helper.own_teams import imported_team_file
    imported_team_file().write_text("Indeedee\n- Expanding Force\n", encoding="utf-8")
    assert portable_startup_state() == (False, True)


def test_portable_launch_opens_setup_with_existing_team(qapp, tmp_path, monkeypatch):
    from PySide6.QtCore import QTimer
    from config.helper_paths import own_team_file
    from config.regulation import REGULATION
    from src.battle_helper.runtime import LEAN_PROFILE
    from src.battle_helper.ui.app import launch
    from src.battle_helper.ui.desktop_services import DesktopServices

    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "")
    team = own_team_file(REGULATION.singles_format)
    team.parent.mkdir(parents=True)
    team.write_text("Indeedee\n- Expanding Force\n", encoding="utf-8")
    seen = []
    def show_setup(services):
        seen.append(services.window.isVisible())
        services.window.close()
        QTimer.singleShot(0, qapp.quit)
    monkeypatch.setattr(DesktopServices, "show_setup", show_setup)
    QTimer.singleShot(2000, qapp.quit)
    assert launch(runtime_profile=LEAN_PROFILE, argv=[]) == 0
    assert seen == [True]


def test_setup_prompt_records_first_run_without_attaching(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QCheckBox, QDialog
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.desktop_services import DesktopServices
    from src.battle_helper.ui.main_window import CompanionWindow
    from src.battle_helper.runtime import LEAN_PROFILE

    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "")
    def inspect_setup(dialog):
        checkbox = dialog.findChild(QCheckBox)
        assert checkbox.text() == "Agree to share your battle data to help improve helper"
        assert not checkbox.isEnabled()
        return QDialog.Rejected
    monkeypatch.setattr(QDialog, "exec", inspect_setup)
    window = CompanionWindow(HelperController(start_worker=False))
    services = DesktopServices(window, LEAN_PROFILE)
    window.desktop_services = services
    monkeypatch.setattr(services, "connect_live", lambda: pytest.fail("setup must not attach"))
    services.show_setup()
    assert json.loads((tmp_path / "desktop.json").read_text())["setup_prompt_seen"] is True
    window.close()


def test_setup_can_record_explicit_upload_consent_without_connecting(qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QCheckBox, QDialog
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.desktop_services import DesktopServices
    from src.battle_helper.ui.main_window import CompanionWindow
    from src.battle_helper.runtime import LEAN_PROFILE

    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "https://example.test")
    window = CompanionWindow(HelperController(start_worker=False))
    services = DesktopServices(window, LEAN_PROFILE)
    window.desktop_services = services
    monkeypatch.setattr(services, "_auto_upload", lambda: None)
    monkeypatch.setattr(services, "connect_live", lambda: pytest.fail("Later must not connect"))
    def consent(dialog):
        checkbox = dialog.findChild(QCheckBox)
        assert checkbox.isEnabled()
        assert not checkbox.isChecked()
        checkbox.setChecked(True)
        return QDialog.Accepted
    monkeypatch.setattr(QDialog, "exec", consent)
    services.show_setup()
    assert services.hosted.upload_allowed()
    assert services.sharing.isChecked()
    window.close()


def test_connect_menu_explains_existing_attempt(qapp, tmp_path, monkeypatch):
    import threading
    from PySide6.QtWidgets import QMessageBox
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.desktop_services import DesktopServices
    from src.battle_helper.ui.main_window import CompanionWindow
    from src.battle_helper.runtime import LEAN_PROFILE

    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    window = CompanionWindow(HelperController(start_worker=False))
    services = DesktopServices(window, LEAN_PROFILE)
    window.desktop_services = services
    notices = []
    monkeypatch.setattr(QMessageBox, "information", lambda _parent, title, message: notices.append((title, message)))
    services.busy.add("Connecting")
    services.connect_live()
    assert len(notices) == 1
    assert "Already connecting" in notices[0][1]
    services.busy.clear()
    release = threading.Event()
    services._job("Connecting", lambda: release.wait(2))
    assert services.connection_notice.text() == "LDPlayer: connecting…"
    window.close()
    release.set()


def test_frozen_reader_dispatch_does_not_invoke_python_module(tmp_path, monkeypatch):
    from src.battle_helper import live_session
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    commands = []
    class Child:
        pid = 42
        def __init__(self, command, **kw):
            commands.append(command)
            p = tmp_path / "session"
            p.mkdir()
            (p / "manifest.json").write_text("{}")
            (p / "events.jsonl").write_text(json.dumps({"kind": "validated_class"}) + "\n")
    live_session.start_reader_session(logs=tmp_path, popen=Child, prepare=lambda **kw: None, resolve_serial=lambda *a: "emulator-5554", clock=lambda: 0, sleep=lambda n: None)
    assert commands[0][:2] == [sys.executable, "--reader"]
    assert "-m" not in commands[0]


def test_packaged_reader_reuse_requires_matching_build(tmp_path, monkeypatch):
    from src.battle_helper import live_session
    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    monkeypatch.setattr(live_session, "find_live_session", lambda *a, **kw: tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"helper_only": True, "helper_build": "old", "helper_reader_protocol": 1}))
    with pytest.raises(RuntimeError, match="another helper build"):
        live_session.ensure_live_journal(logs=tmp_path)


def test_launch_lock_rejects_second_owner_and_releases(tmp_path):
    from src.battle_helper.reader_lock import reader_launch_lock
    with reader_launch_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another helper"):
            with reader_launch_lock(tmp_path): pass
    with reader_launch_lock(tmp_path): pass


def test_sharing_menu_defaults_off_and_server_absent(qapp, monkeypatch, tmp_path):
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.main_window import CompanionWindow
    from src.battle_helper.ui.desktop_services import DesktopServices
    from src.battle_helper.runtime import LEAN_PROFILE
    monkeypatch.setenv("BATTLE_HELPER_HOME", str(tmp_path))
    monkeypatch.setenv("BATTLE_HELPER_SERVER_URL", "")
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    services = DesktopServices(window, LEAN_PROFILE)
    window.desktop_services = services
    assert not services.sharing.isChecked()
    services.disconnect()  # clear feed without any owned process
    assert controller.source_kind == "none"
    window.close()


def test_owned_reader_restarts_after_exit_and_stops_with_window(qapp, monkeypatch, tmp_path):
    from src.battle_helper.ui.controller import HelperController
    from src.battle_helper.ui.main_window import CompanionWindow
    from src.battle_helper.ui.desktop_services import DesktopServices
    from src.battle_helper.runtime import LEAN_PROFILE

    session = tmp_path / "owned"
    session.mkdir()
    controller = HelperController(start_worker=False)
    window = CompanionWindow(controller)
    services = DesktopServices(window, LEAN_PROFILE, owned_session=session)
    window.desktop_services = services
    jobs = []
    monkeypatch.setattr("src.battle_helper.live_session.owned_reader_running", lambda _session: False)
    monkeypatch.setattr(services, "_job", lambda name, job: jobs.append(name))
    services._check_owned_reader()
    assert jobs == ["Reconnecting"]
    replacement = tmp_path / "replacement"
    replacement.mkdir()
    monkeypatch.setattr("src.battle_helper.live_session.wait_for_owned_reader_exit", lambda _session: True)
    monkeypatch.setattr("src.battle_helper.ui.desktop_services.find_ldplayer_adb", lambda _configured=None: tmp_path / "adb.exe")

    def ensure(**kwargs):
        assert kwargs["owner_pid"] == os.getpid()
        kwargs["on_started"](replacement)
        return replacement

    monkeypatch.setattr("src.battle_helper.live_session.ensure_live_journal", ensure)
    assert services._restart_owned_reader(session) == replacement
    assert services.owned_session == replacement
    assert (session / "stop.request").is_file()
    opened = []
    monkeypatch.setattr(controller, "open_direct_follow", lambda path: opened.append(path))
    services._complete("Reconnecting", replacement, "")
    assert opened == [replacement]
    window.close()
    assert (replacement / "stop.request").is_file()
    late = tmp_path / "late"
    late.mkdir()
    services._claim_started_reader(late)
    assert (late / "stop.request").is_file()
    assert services.owned_session is None


def test_new_metadata_can_be_loaded_without_optional_libraries(tmp_path):
    # The hosted client itself must not defeat lean startup.
    code = "import sys; import src.battle_helper.hosted; assert not any(x in sys.modules for x in ('torch','cv2','PySide6'))"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_example_has_no_checkout_relative_team_dependency():
    from config.helper_paths import resource_root
    spec = json.loads((resource_root() / "src/battle_helper/resources/example_board.json").read_text())
    assert "our_team_file" not in spec
    assert spec["our_team_paste"]


def test_retention_keeps_active_and_two_latest_completed(tmp_path):
    from src.battle_helper.retention import prune_finished
    for index in range(4):
        session = tmp_path / str(index)
        session.mkdir()
        (session / "events.jsonl").write_text("{}\n")
        os.utime(session / "events.jsonl", (index + 1, index + 1))
        if index < 3:
            (session / "summary.json").write_text('{"exit_code":0}')
    assert prune_finished(tmp_path, now=90 * 86400, max_bytes=0) == 1
    assert not (tmp_path / "0").exists()
    assert all((tmp_path / str(index)).exists() for index in (1, 2, 3))


def test_metadata_cache_only_skips_pull_for_exact_validated_build(tmp_path, monkeypatch):
    import hashlib
    from src.cv_bridge import direct_observer_host as host
    from src.cv_bridge import direct_reader
    monkeypatch.setenv("BATTLE_HELPER_STANDALONE", "1")
    meta = tmp_path / "metadata.dat"
    meta.write_bytes(b"reviewed")
    binary = tmp_path / "observer"
    binary.write_bytes(b"server")
    monkeypatch.setattr(direct_reader, "REVIEWED_BUILDS", {("test", "1"): hashlib.sha256(b"reviewed").hexdigest()})
    calls = []
    def runner(command, **kw):
        calls.append(command)
        joined = " ".join(map(str, command))
        if "su -c id" in joined: out = "uid=0(root)"
        elif "dumpsys" in command: out = "versionName=test\nversionCode=1"
        elif "pidof" in command: out = "123"
        elif "pull" in command:
            meta.write_bytes(b"reviewed")
            out = ""
        else: raise AssertionError(command)
        return subprocess.CompletedProcess(command, 0, stdout=out, stderr="")
    args = dict(adb="adb", serial="test", runner=runner, local_server=binary, metadata_local=meta, expected_hash=hashlib.sha256(b"server").hexdigest())
    host.ensure_frida_observer(**args)
    assert not any("pull" in c for c in calls)
    meta.write_bytes(b"stale")
    host.ensure_frida_observer(**args)
    assert any("pull" in c for c in calls)


def test_start_timeout_terminates_only_owned_child(tmp_path):
    from src.battle_helper.live_session import start_reader_session
    stopped = []
    class Child:
        pid = 42
        def __init__(self, *a, **kw): pass
        def terminate(self): stopped.append("terminate")
        def wait(self, timeout): return 0
    times = iter((0, 2))
    with pytest.raises(TimeoutError):
        start_reader_session(logs=tmp_path, popen=Child, prepare=lambda **kw: None,
                             resolve_serial=lambda *a: "emulator-5554", timeout_s=1, clock=lambda: next(times))
    assert stopped == ["terminate"]
    assert not (tmp_path / "helper_reader.pid").exists()
