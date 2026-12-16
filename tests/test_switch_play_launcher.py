import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit
from urllib.request import url2pathname

import pytest

if sys.platform != "win32":
    pytest.skip("Switch Play launches Windows desktop processes", allow_module_level=True)

from scripts import run_switch_play as play

REAL_GRANT = play.grant_media_permissions
REAL_ENSURE = play.ensure_obs_recording
REAL_WS_SETTINGS = play.obs_websocket_settings
REAL_STOP = play.stop_obs_recording


@pytest.fixture(autouse=True)
def no_external_programs(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail(f"Unexpected external launch: {args}")

    monkeypatch.setattr(subprocess, "Popen", unexpected)
    monkeypatch.setattr(play.webbrowser, "open", unexpected)


@pytest.fixture(autouse=True)
def obs_recording(monkeypatch):
    # Never read the real OBS config or reach a real OBS from tests.
    control = Mock(ensure=Mock(return_value=True), stop=Mock(return_value=True))
    monkeypatch.setattr(play, "ensure_obs_recording", control.ensure)
    monkeypatch.setattr(play, "stop_obs_recording", control.stop)
    monkeypatch.setattr(play, "obs_websocket_settings", lambda *a: None)  # default: no OBS WebSocket server
    return control


@pytest.fixture(autouse=True)
def media_grant(monkeypatch):
    # Session tests use the default profile path: never write Edge preferences into the real profile.
    grant = Mock(return_value=True)
    monkeypatch.setattr(play, "grant_media_permissions", grant)
    return grant


@pytest.fixture
def server():
    events = []
    health = {"ok": True, "app": "switch_play", "pid": 123, "ui_state": "ready"}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            events.append(("GET", self.path))
            self.send_response(200 if self.path == "/api/switch_play/health" else 404)
            self.end_headers()
            self.wfile.write(json.dumps(health).encode())

        def do_POST(self):
            events.append(("POST", self.path))
            self.send_response(202 if self.path == f"/api/switch_play/shutdown?pid={health['pid']}" else 404)
            self.end_headers()
            self.wfile.write(b'{"ok":true}')

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield httpd, health, events
        finally:
            httpd.shutdown()
            thread.join()


@pytest.mark.parametrize("flags,recording", [([], True), (["--no-record"], False)])
def test_obs_command(flags, recording):
    exe = Path("OBS Studio/bin/64bit/obs64.exe")
    args = play.parse_args(flags)
    assert play.obs_command(exe, not args.no_record) == [
        str(exe), "--startvirtualcam", "--minimize-to-tray", "--disable-shutdown-check",
        *(["--startrecording"] if recording else []),
    ]


def test_browser_command():
    exe, profile = Path("Edge/msedge.exe"), Path("Profiles/Play Window")
    url = "file:///starting.html?target=play&log=file"
    assert play.browser_command(exe, url, profile) == [
        str(exe), f"--app={url}", f"--user-data-dir={profile}", "--no-first-run",
        "--no-default-browser-check", "--start-maximized", "--disable-features=CalculateNativeWinOcclusion",
        "--disable-background-timer-throttling", "--disable-renderer-backgrounding",
        "--autoplay-policy=no-user-gesture-required",
        "--disable-sync", "--disable-extensions", "--hide-crash-restore-bubble",
    ]


def test_starting_page_url():
    log = play.ROOT / "logs/A & B #1/advisor.log"
    target = "http://127.0.0.1:8788/play/?a=1&b=2"
    url = play.starting_page_url(target, log)
    parts = urlsplit(url)
    assert url.startswith("file:///")
    assert Path(url2pathname(parts.path)) == play.ROOT / "web/switch_play/starting.html"
    assert target not in parts.query and str(log) not in parts.query
    assert parse_qs(parts.query) == {"target": [target], "log": [str(log)]}
    assert not parts.fragment


@pytest.mark.parametrize("replay", [False, True])
def test_advisor_command(replay):
    video = Path("logs/replay 1.mkv")
    flags = ["--video", str(video)] if replay else []
    args = play.parse_args([*flags, "--", "--video-fps", "2"])
    assert play.advisor_command(args, "python.exe") == [
        "python.exe", "-u", str(play.ROOT / "scripts/run_switch_live_advisor.py"),
        "--source", "obs", "--team", str(play.ROOT / "teams" / play.REGULATION.team_filename),
        "--port", "8788", "--host", "127.0.0.1",
        *(["--video", str(video.resolve()), "--video-realtime"] if replay else []),
        "--format", "auto",
        "--ui", "play", "--no-browser", "--video-fps", "2",
    ]


def test_health_and_foreign_port(server, monkeypatch):
    httpd, health, events = server
    monkeypatch.setattr(play, "existing_window", lambda profile: None)
    args = play.parse_args(["--no-obs", "--port", str(httpd.server_port), "--browser", "default"])
    assert play.probe_health(args.host, args.port, 1) == health
    health["app"] = "unrelated"
    assert play.probe_health(args.host, args.port, 1) is None
    messages = []
    assert play.run_session(args, play.ROOT, messages.append, None) == 2
    assert "in use" in messages[-1]
    httpd.shutdown()
    httpd.server_close()
    assert play.probe_health(args.host, args.port, 0.1) is None
    args.attach = True
    assert play.run_session(args, play.ROOT, messages.append, None) == 2
    assert "attach" in messages[-1]
    assert all(method == "GET" for method, _ in events)


def test_shutdown_refuses_another_pid(server):
    httpd, health, events = server
    with pytest.raises(OSError, match="cannot verify"):
        play.request_shutdown("127.0.0.1", httpd.server_port, health["pid"] + 1)
    assert all(method == "GET" for method, _ in events)


class Clock:
    def __init__(self):
        self.now = 0

    def read(self):
        return self.now

    def sleep(self, seconds):
        assert seconds == 0.5
        self.now += seconds


@pytest.mark.parametrize("hangs", [False, True])
def test_window_close_posts_then_waits_before_kill(server, hangs):
    httpd, health, events = server
    args = play.parse_args(["--port", str(httpd.server_port)])
    proc = Mock(pid=health["pid"])
    proc.poll.return_value = None

    def wait(timeout):
        events.append(("wait", timeout))
        if hangs:
            raise subprocess.TimeoutExpired("advisor", timeout)

    proc.wait.side_effect = wait
    browser = Mock()
    browser.poll.return_value = 0
    kill = lambda pid: events.append(("kill", pid))
    workers = Mock()
    supervisor = play.Supervisor(args, Mock(), Mock(), advisor=proc, browser=browser,
                                 kill=kill, workers=workers)
    assert supervisor.run() == 0
    assert events == [("GET", "/api/switch_play/health"), ("POST", f"/api/switch_play/shutdown?pid={proc.pid}"),
                      ("wait", 10), *([("kill", proc.pid)] if hangs else [])]
    workers.finish.assert_called_once_with(proc.pid)


def test_clean_exit_waits_for_window_without_restart():
    proc, browser, start, workers = Mock(pid=23), Mock(), Mock(), Mock()
    proc.poll.return_value = 0
    browser.poll.side_effect = [None, None, 0]
    logs = []
    supervisor = play.Supervisor(play.parse_args([]), logs.append, start, advisor=proc,
                                 browser=browser, sleep=Mock(), workers=workers)
    assert supervisor.run() == 0
    assert logs == ["Advisor finished (code 0)", "Play window closed"]
    start.assert_not_called()
    workers.finish.assert_called_once_with(proc.pid)


@pytest.mark.parametrize("second_crash", [599.5, 600.0])
def test_restart_budget(second_crash):
    clock = Clock()
    first, second, third = (Mock(pid=pid) for pid in (1, 2, 3))
    first.poll.return_value = 1
    second.poll.side_effect = lambda: 1 if clock.now >= second_crash else None
    third.poll.return_value = 1
    start = Mock(side_effect=[second, third])
    browser = Mock()
    browser.poll.return_value = None
    logs, workers, shutdown = [], Mock(), Mock()
    supervisor = play.Supervisor(play.parse_args([]), logs.append, start, advisor=first,
                                 browser=browser, clock=clock.read, sleep=clock.sleep,
                                 health=lambda *a: {"pid": 2}, shutdown=shutdown, workers=workers)
    assert supervisor.run() == 1
    assert start.call_count == (1 if second_crash < 600 else 2)
    assert workers.finish.call_count == start.call_count + 1
    assert "leaving window open" in logs[-1]
    shutdown.assert_not_called()
    browser.terminate.assert_not_called()


def test_startup_timeout_continues_until_interrupt():
    clock, logs = Clock(), []
    proc = Mock(pid=2)
    proc.poll.return_value = None

    def sleep(seconds):
        clock.sleep(seconds)
        if clock.now == 2:
            raise KeyboardInterrupt

    shutdown = Mock()
    supervisor = play.Supervisor(play.parse_args(["--startup-timeout", "0.5"]), logs.append, Mock(),
                                 advisor=proc, clock=clock.read, sleep=sleep, health=lambda *a: None,
                                 shutdown=shutdown, workers=Mock())
    assert supervisor.run() == 130
    assert sum("timed out" in line for line in logs) == 1
    assert clock.now == 2
    shutdown.assert_called_once_with("127.0.0.1", 8788, proc.pid)
    proc.wait.assert_called_once_with(timeout=10)


def test_existing_window_without_healthy_advisor(monkeypatch):
    args = play.parse_args(["--no-obs", "--browser", "default"])
    window = Mock(pid=77)
    monkeypatch.setattr(play, "existing_window", lambda profile: window)
    monkeypatch.setattr(play, "probe_health", lambda *args: None)
    logs = []
    assert play.run_session(args, play.ROOT, logs.append, None) == 2
    assert logs == ["A Switch Play window is already open (PID 77); close it or use --attach"]
    window.close.assert_called_once_with()


@pytest.mark.parametrize("flags", [[], ["--attach"]])
def test_attach_reuses_existing_window_and_never_stops_advisor(server, monkeypatch, flags):
    httpd, health, events = server
    args = play.parse_args([*flags, "--port", str(httpd.server_port), "--no-obs", "--browser", "default"])
    window = Mock(pid=77)
    window.poll.return_value = 0
    monkeypatch.setattr(play, "existing_window", lambda profile: window)
    logs = []
    assert play.run_session(args, play.ROOT, logs.append, None) == 0
    assert events == [("GET", "/api/switch_play/health")]
    assert any("play window already open" in line for line in logs)
    window.close.assert_called_once()


def test_window_discovery_matches_exact_profile_and_browser_parent(monkeypatch):
    profile = (play.ROOT / "profile with spaces").resolve()
    arg = f"--user-data-dir={profile}"
    rows = [(1, [arg + "-other"]), (2, [arg, "--type=renderer"]), (3, [arg])]
    processes = Mock(return_value=rows)
    monkeypatch.setattr(play, "processes", processes)
    monkeypatch.setattr(play, "ProcessHandle", lambda pid: pid)
    assert play.existing_window(profile) == 3
    processes.assert_called_once_with({"chrome.exe", "msedge.exe"})


def test_worker_cleanup_preserves_other_children_and_already_exited_workers(monkeypatch):
    workers = {n: Mock() for n in (11, 12)}
    workers[11].poll.return_value = None
    workers[12].poll.return_value = 0
    rows = [[(11, ["node", "engine_worker.js"]), (12, ["node", "engine_worker.js"])],
            [(11, ["node", "engine_worker.js"]), (13, ["node", "another.js"])],
            [(11, ["node", "engine_worker.js"]), (13, ["node", "another.js"])]]
    processes = Mock(side_effect=rows)
    monkeypatch.setattr(play, "processes", processes)
    monkeypatch.setattr(play, "ProcessHandle", lambda pid, can_terminate: workers[pid])
    tracker = play.WorkerTracker()
    tracker.collect(1)
    tracker.finish(1)
    assert all(args == ({"node.exe"},) and kwargs == {"parent": 1}
               for args, kwargs in processes.call_args_list)
    workers[11].kill.assert_called_once()
    workers[12].kill.assert_not_called()
    for worker in workers.values():
        worker.close.assert_called_once()


@pytest.mark.parametrize("mode", ["live", "running OBS", "missing OBS", "replay", "no OBS"])
def test_session_launch_order_and_process_options(monkeypatch, mode, media_grant, obs_recording):
    args = play.parse_args({"replay": ["--video", "capture.mkv"], "no OBS": ["--no-obs"]}.get(mode, []))
    obs = play.ROOT / "OBS/bin/64bit/obs64.exe"
    edge = play.ROOT / "Edge/msedge.exe"
    output, logs = object(), []
    already_running = [(789, [])] if mode == "running OBS" else []
    monkeypatch.setattr(play, "processes", lambda names, **kw: already_running if "obs64.exe" in names else [])
    monkeypatch.setattr(play, "find_obs_executable", lambda: None if mode == "missing OBS" else obs)
    monkeypatch.setattr(play, "find_browser", lambda pref: edge)
    monkeypatch.setattr(play, "probe_health", lambda *a: None)
    monkeypatch.setattr(play, "port_in_use", lambda *a: False)
    advisor, browser = Mock(pid=100), Mock(pid=200)
    advisor.poll.return_value = None
    browser.poll.return_value = 0
    launch = Mock(side_effect=([Mock()] if mode == "live" else []) + [advisor, browser])
    monkeypatch.setattr(subprocess, "Popen", launch)
    # Real supervision, but substitute the shutdown transport so no service is contacted.
    real_supervisor, shutdown = play.Supervisor, Mock()
    monkeypatch.setattr(play, "Supervisor", lambda *a, **kw: real_supervisor(*a, shutdown=shutdown, **kw))
    with play.startup_gate() as startup_done:
        assert play.run_session(args, play.ROOT, logs.append, output, startup_done) == 0
    calls = launch.call_args_list
    if mode == "live":
        (command,), options = calls[0]
        assert command == play.obs_command(obs, True)
        assert options["cwd"] == obs.parent
        assert options["creationflags"] & subprocess.DETACHED_PROCESS
    if mode == "running OBS":
        assert "OBS already running" in logs
    if mode == "missing OBS":
        assert any("not installed" in line for line in logs)
    assert len(calls) == (3 if mode == "live" else 2)
    (command,), options = calls[-2]
    assert command == play.advisor_command(args, sys.executable)
    assert options == dict(cwd=play.ROOT, stdout=output, stderr=subprocess.STDOUT,
                           creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    (command,), options = calls[-1]
    url = play.starting_page_url("http://127.0.0.1:8788/play/", play.ROOT / "advisor.log")
    assert command == play.browser_command(edge, url, args.profile_dir.resolve())
    assert options["creationflags"] == subprocess.CREATE_NEW_PROCESS_GROUP
    media_grant.assert_called_once_with(args.profile_dir.resolve(), "http://127.0.0.1:8788")
    # The launcher owns the recording it starts (cold start) or finds running, and stops it on close.
    assert obs_recording.ensure.call_count == (1 if mode == "running OBS" else 0)
    assert obs_recording.stop.call_count == (1 if mode in ("live", "running OBS") else 0)
    shutdown.assert_called_once_with(args.host, args.port, advisor.pid)


def test_cim_fallback_filters_parent_and_decodes_windows_arguments(monkeypatch):
    argv = ["C:\\Program Files\\node.exe", "C:\\a b\\engine_worker.js"]
    data = [{"ProcessId": 456, "CommandLine": subprocess.list2cmdline(argv)}]
    query = Mock(return_value=json.dumps(data))
    monkeypatch.setattr(play, "psutil", None)
    monkeypatch.setattr(subprocess, "check_output", query)
    assert list(play.processes({"node.exe"}, parent=123)) == [(456, argv)]
    script = query.call_args.args[0][-1]
    assert "Get-CimInstance Win32_Process" in script
    assert "Name='node.exe'" in script and "ParentProcessId=123" in script


def test_grant_media_permissions(tmp_path):
    origin = "http://127.0.0.1:8788"
    prefs = tmp_path / "Default" / "Preferences"
    assert REAL_GRANT(tmp_path, origin)
    exceptions = json.loads(prefs.read_text(encoding="utf-8"))["profile"]["content_settings"]["exceptions"]
    for kind in ("media_stream_camera", "media_stream_mic"):
        assert exceptions[kind][f"{origin},*"]["setting"] == 1
    # Existing settings are kept, a second call changes nothing, other origins are not granted.
    data = json.loads(prefs.read_text(encoding="utf-8"))
    data["browser"] = {"keep": True}
    prefs.write_text(json.dumps(data), encoding="utf-8")
    before = prefs.read_text(encoding="utf-8")
    assert REAL_GRANT(tmp_path, origin)
    assert prefs.read_text(encoding="utf-8") == before
    assert list(exceptions["media_stream_camera"]) == [f"{origin},*"]
    # A damaged file is left alone.
    prefs.write_text("{not json", encoding="utf-8")
    assert not REAL_GRANT(tmp_path, origin)
    assert prefs.read_text(encoding="utf-8") == "{not json"


def test_obs_websocket_settings(tmp_path):
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"server_enabled": False, "server_port": 4455, "auth_required": True,
                               "server_password": "pw"}), encoding="utf-8")
    assert REAL_WS_SETTINGS(cfg) is None
    cfg.write_text(json.dumps({"server_enabled": True, "server_port": 4460, "auth_required": True,
                               "server_password": "pw"}), encoding="utf-8")
    assert REAL_WS_SETTINGS(cfg) == {"port": 4460, "password": "pw"}
    assert REAL_WS_SETTINGS(tmp_path / "missing.json") is None


def test_obs_auth_matches_protocol_example():
    # Worked example from the obs-websocket 5 protocol documentation.
    assert play.obs_auth("supersecretpassword", "lM1GncleQOaCu9lT1yeUZhFYnqhsLLP1G5lAGo3ixaI=",
                         "+IxH4CnCiqpX1rM9scsNynZzbOe4KhDeYcTNS3PDaeY=") == "1Ct943GAT+6YQUUX47Ia/ncufilbe6+oD6lY+5kaCu4="


class FakeObs:
    def __init__(self, active):
        self.active, self.sent = active, []

    def requests(self, *names):
        out = {}
        for name in names:
            self.sent.append(name)
            if name == "StartRecord":
                self.active = True
            elif name == "StopRecord":
                self.active = False
            out[name] = {"ok": True, "code": 100,
                         "data": {"outputActive": self.active, "outputPath": "C:/rec.mkv"}}
        return out


@pytest.mark.parametrize("active", [False, True])
def test_ensure_and_stop_obs_recording(active):
    logs, obs = [], FakeObs(active)
    settings = lambda: {"port": 4455, "password": None}  # noqa: E731
    assert REAL_ENSURE(logs.append, settings, lambda s: obs) is True
    assert obs.sent == (["GetRecordStatus", "StartRecord"] if not active else ["GetRecordStatus"])
    assert REAL_STOP(logs.append, settings, lambda s: obs) is True
    assert obs.sent[-1] == "StopRecord" and not obs.active
    assert any("Stopped OBS recording: C:/rec.mkv" in line for line in logs)
    # Already stopped: nothing is sent.
    assert REAL_STOP(logs.append, settings, lambda s: obs) is False and obs.sent[-1] == "GetRecordStatus"


def test_obs_recording_without_websocket_server():
    logs = []
    assert REAL_ENSURE(logs.append, lambda: None) is False
    assert REAL_STOP(logs.append, lambda: None) is False
    assert any("WebSocket Server Settings" in line for line in logs)



class FakeClock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class RecordingObs:
    def __init__(self, active=False, fail_start=0):
        self.active, self.fail_start, self.calls, self.files = active, fail_start, [], 0

    def requests(self, *names):
        out = {}
        for name in names:
            self.calls.append(name)
            if name == "StartRecord":
                if self.fail_start:
                    self.fail_start -= 1
                    raise OSError("OBS not ready")
                self.active = True
                self.files += 1
            elif name == "StopRecord":
                self.active = False
            out[name] = {"ok": True, "code": 100,
                         "data": {"outputActive": self.active, "outputPath": f"battle{self.files}.mkv"}}
        return out


def drive(recorder, clock, screens, step=0.5):
    for screen in screens:
        recorder.screen_value = screen
        recorder.tick()
        clock.now += step


def make_recorder(obs, clock, logs, **kw):
    holder = {}
    rec = play.BattleRecorder(logs.append, screen=lambda: holder.get("s"), control=obs, clock=clock, **kw)
    type(rec).screen_value = property(lambda self: holder.get("s"), lambda self, v: holder.__setitem__("s", v))
    return rec


def test_battle_recorder_one_file_per_battle():
    clock, logs, obs = FakeClock(), [], RecordingObs()
    rec = make_recorder(obs, clock, logs, tail=20)
    drive(rec, clock, ["UNKNOWN"] * 4)  # menus: nothing recorded
    assert "StartRecord" not in obs.calls
    drive(rec, clock, ["TEAM_PREVIEW"] * 6 + ["ANIMATION", "TURN_DECISION", "MOVE_SELECTION"] + ["RESULTS"] * 4)
    assert obs.active and obs.calls.count("StartRecord") == 1
    drive(rec, clock, ["UNKNOWN"] * 30)  # 15 s: still inside the 20 s tail
    assert obs.active
    drive(rec, clock, ["UNKNOWN"] * 12)
    assert not obs.active and any("Stopped recording (battle over): battle1.mkv" in line for line in logs)
    drive(rec, clock, ["TEAM_PREVIEW"] * 2)  # next battle: new file
    assert obs.active and obs.files == 2


def test_next_preview_during_tail_starts_a_new_file():
    clock, logs, obs = FakeClock(), [], RecordingObs()
    rec = make_recorder(obs, clock, logs, tail=20)
    drive(rec, clock, ["TEAM_PREVIEW", "TURN_DECISION", "RESULTS", "UNKNOWN", "UNKNOWN", "TEAM_PREVIEW", "TEAM_PREVIEW"])
    assert obs.calls.count("StopRecord") == 1 and obs.files == 2 and obs.active
    assert any("next battle's team preview" in line for line in logs)


def test_misread_results_does_not_end_the_recording_and_mid_battle_launch_records():
    clock, logs, obs = FakeClock(), [], RecordingObs()
    rec = make_recorder(obs, clock, logs, tail=5)
    drive(rec, clock, ["TURN_DECISION"])  # launched mid-battle
    assert obs.active
    drive(rec, clock, ["RESULTS", "ANIMATION", "TURN_DECISION"] + ["ANIMATION"] * 20)
    assert obs.active and "StopRecord" not in obs.calls


def test_idle_timeout_and_failed_start_retry():
    clock, logs, obs = FakeClock(), [], RecordingObs(active=True)
    rec = make_recorder(obs, clock, logs, idle=60)
    assert rec.recording  # adopts a recording already running
    drive(rec, clock, ["UNKNOWN"] * 130)
    assert not obs.active and any("no battle screen" in line for line in logs)
    obs2 = RecordingObs(fail_start=1)
    rec2 = make_recorder(obs2, clock, logs, retry=2)
    drive(rec2, clock, ["TEAM_PREVIEW"] * 8)
    assert obs2.active and obs2.calls.count("StartRecord") == 2  # one failure, one retry after 2 s


def test_session_per_battle_mode_starts_obs_without_recording(monkeypatch, media_grant, obs_recording):
    args = play.parse_args([])
    obs = play.ROOT / "OBS/bin/64bit/obs64.exe"
    edge = play.ROOT / "Edge/msedge.exe"
    monkeypatch.setattr(play, "obs_websocket_settings", lambda *a: {"port": 4455, "password": "pw"})
    monkeypatch.setattr(play, "processes", lambda names, **kw: [])
    monkeypatch.setattr(play, "find_obs_executable", lambda: obs)
    monkeypatch.setattr(play, "find_browser", lambda pref: edge)
    monkeypatch.setattr(play, "probe_health", lambda *a: None)
    monkeypatch.setattr(play, "port_in_use", lambda *a: False)
    recorder = Mock()
    monkeypatch.setattr(play, "make_battle_recorder", lambda log, a, s: recorder)
    advisor, browser = Mock(pid=100), Mock(pid=200)
    advisor.poll.return_value = None
    browser.poll.side_effect = [None, 0]
    launch = Mock(side_effect=[Mock(), advisor, browser])
    monkeypatch.setattr(subprocess, "Popen", launch)
    real_supervisor = play.Supervisor
    monkeypatch.setattr(play, "Supervisor", lambda *a, **kw: real_supervisor(*a, shutdown=Mock(), sleep=lambda s: None, **kw))
    logs = []
    with play.startup_gate() as startup_done:
        assert play.run_session(args, play.ROOT, logs.append, object(), startup_done) == 0
    assert launch.call_args_list[0][0][0] == play.obs_command(obs, False)  # OBS starts without recording
    recorder.tick.assert_called()
    obs_recording.stop.assert_called_once()


def test_supervisor_follows_a_browser_handoff():
    logs = []
    args = play.parse_args([])
    first, second = Mock(pid=1), Mock(pid=2)
    first.poll.return_value = 0  # the process we started exits at once (Edge handed the window over)
    second.poll.side_effect = [None, None, 0]
    windows = iter([second, None])
    sup = play.Supervisor(args, logs.append, lambda: None, browser=first, sleep=lambda s: None,
                          find_window=lambda: next(windows))
    assert sup.run() == 0
    assert "Play window moved to browser PID 2" in logs and logs[-1] == "Play window closed"
