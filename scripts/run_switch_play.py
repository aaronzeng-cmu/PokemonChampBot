"""Launch the Windows Switch Play window and supervise its advisor."""

from __future__ import annotations

import argparse
import base64
import hashlib
import ctypes
from ctypes import wintypes
import http.client
import json
import os
import socket
import subprocess
import sys
import time
import webbrowser
import winreg
from contextlib import ExitStack, contextmanager
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode
import _winapi

try:
    import psutil
except ImportError:
    psutil = None

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.regulation import REGULATION

API = "/api/switch_play"


def parse_args(argv):
    local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData/Local"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8788)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--team", type=Path, default=ROOT / "teams" / REGULATION.team_filename)
    parser.add_argument("--source", default="obs")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--no-obs", action="store_true")
    parser.add_argument("--no-record", action="store_true")
    parser.add_argument("--format", choices=("auto", "doubles", "singles"), default="auto",
                        help="Ranked format; auto reads 'Single/Double Battle' at each team preview")
    parser.add_argument("--singles-team", type=Path, default=None,
                        help="your Singles team export (default: the advisor's teams/<regulation>_singles_team.txt)")
    parser.add_argument("--record", choices=("battles", "session"), default="battles",
                        help="battles: one OBS recording per battle (needs OBS's WebSocket server); "
                             "session: record from launch until the window closes")
    parser.add_argument("--attach", action="store_true")
    parser.add_argument("--browser", choices=("auto", "edge", "chrome", "default"), default="auto")
    parser.add_argument("--profile-dir", type=Path, default=local / "PokemonChampBot/switch-play-window")
    parser.add_argument("--startup-timeout", type=float, default=180)
    parser.add_argument("--dry-run", action="store_true")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.extra = argv[split + 1:]
    return args


def _registry_paths(key):
    for hive in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        for view in (winreg.KEY_WOW64_64KEY, winreg.KEY_WOW64_32KEY):
            try:
                with winreg.OpenKey(hive, key, 0, winreg.KEY_READ | view) as handle:
                    value = winreg.QueryValueEx(handle, None)[0]
                yield Path(os.path.expandvars(value.strip('"')))
            except OSError:
                continue


def find_obs_executable():
    locations = list(_registry_paths(r"SOFTWARE\OBS Studio"))
    locations.append(Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "obs-studio")
    for location in locations:
        exe = location / "bin/64bit/obs64.exe"
        if exe.is_file():
            return exe.resolve()
    return None


def obs_command(exe, record: bool):
    command = [str(exe), "--startvirtualcam", "--minimize-to-tray", "--disable-shutdown-check"]
    if record:
        command.append("--startrecording")
    return command


def obs_websocket_settings(config_path=None):
    """Port and password of OBS's own WebSocket server when it is turned on, read from OBS's config.

    The password stays in memory: it is never logged or passed on a command line.
    """
    path = Path(config_path) if config_path else (
        Path(os.environ.get("APPDATA", "")) / "obs-studio/plugin_config/obs-websocket/config.json")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not data.get("server_enabled"):
        return None
    password = data.get("server_password") if data.get("auth_required") else None
    return {"port": int(data.get("server_port") or 4455), "password": password or None}


def obs_auth(password, salt, challenge):
    """obs-websocket 5 authentication string."""
    secret = base64.b64encode(hashlib.sha256((password + salt).encode()).digest()).decode()
    return base64.b64encode(hashlib.sha256((secret + challenge).encode()).digest()).decode()


class ObsControl:
    """Minimal obs-websocket 5 client: one connection per request batch, localhost only."""

    def __init__(self, settings, *, timeout=3.0):
        self.settings = settings
        self.timeout = timeout

    def requests(self, *names):
        from websockets.exceptions import WebSocketException  # optional dependency: only for OBS control

        try:
            return self._requests(names)
        except WebSocketException as exc:  # refused password, dropped connection, protocol error
            raise OSError(f"OBS WebSocket: {exc}") from exc

    def _requests(self, names):
        from websockets.sync.client import connect

        replies = {}
        with connect(f"ws://127.0.0.1:{self.settings['port']}", open_timeout=self.timeout,
                     close_timeout=1, subprotocols=["obswebsocket.json"]) as ws:
            hello = json.loads(ws.recv(timeout=self.timeout))
            identify = {"rpcVersion": 1, "eventSubscriptions": 0}
            auth = (hello.get("d") or {}).get("authentication")
            if auth:
                if not self.settings.get("password"):
                    raise OSError("OBS WebSocket server needs a password")
                identify["authentication"] = obs_auth(self.settings["password"], auth["salt"], auth["challenge"])
            ws.send(json.dumps({"op": 1, "d": identify}))
            if json.loads(ws.recv(timeout=self.timeout)).get("op") != 2:
                raise OSError("OBS WebSocket server refused the connection")
            for index, name in enumerate(names):
                ws.send(json.dumps({"op": 6, "d": {"requestType": name, "requestId": str(index)}}))
                while True:
                    msg = json.loads(ws.recv(timeout=self.timeout))
                    if msg.get("op") == 7 and (msg.get("d") or {}).get("requestId") == str(index):
                        break
                data = msg["d"]
                status = data.get("requestStatus") or {}
                replies[name] = {"ok": bool(status.get("result")), "code": status.get("code"),
                                 "data": data.get("responseData") or {}}
        return replies


def obs_recording_active(control):
    reply = control.requests("GetRecordStatus")["GetRecordStatus"]
    if not reply["ok"]:
        raise OSError(f"GetRecordStatus failed (code {reply['code']})")
    return bool(reply["data"].get("outputActive"))


def ensure_obs_recording(log, settings_reader=obs_websocket_settings, control_factory=ObsControl):
    """Start recording in an OBS that is already running. True when the launcher now owns a recording."""
    settings = settings_reader()
    if settings is None:
        log("OBS was already running; recording is left as it is (OBS's WebSocket server is off)")
        return False
    try:
        control = control_factory(settings)
        if obs_recording_active(control):
            log("OBS is already recording; this session will stop it when the window closes")
            return True
        reply = control.requests("StartRecord")["StartRecord"]
        if not reply["ok"]:
            raise OSError(f"StartRecord failed (code {reply['code']})")
        log("Started OBS recording")
        return True
    except (OSError, ImportError, ValueError, KeyError) as exc:
        log(f"Could not control OBS recording: {exc}")
        return False


def stop_obs_recording(log, settings_reader=obs_websocket_settings, control_factory=ObsControl):
    """Stop the OBS recording when the play window closes, so it does not keep growing."""
    settings = settings_reader()
    if settings is None:
        log("OBS keeps recording: turn on OBS's WebSocket server (Tools > WebSocket Server Settings) "
            "so closing the window can stop it, or stop it in OBS")
        return False
    try:
        control = control_factory(settings)
        if not obs_recording_active(control):
            return False
        reply = control.requests("StopRecord")["StopRecord"]
        if not reply["ok"]:
            raise OSError(f"StopRecord failed (code {reply['code']})")
        log(f"Stopped OBS recording: {reply['data'].get('outputPath') or 'saved'}")
        return True
    except (OSError, ImportError, ValueError, KeyError) as exc:
        log(f"Could not stop OBS recording: {exc}")
        return False


BATTLE_SCREENS = frozenset({"TEAM_PREVIEW", "BATTLE_INTRO", "TURN_DECISION", "MOVE_SELECTION",
                            "TARGET_SELECTION", "PARTY_SCREEN", "FORCE_SWITCH"})
DECISION_SCREENS = frozenset({"TURN_DECISION", "MOVE_SELECTION", "TARGET_SELECTION", "PARTY_SCREEN", "FORCE_SWITCH"})


def fetch_advisor_screen(host, port, timeout=0.4):
    """The advisor's current screen name (physical screen, else UI state), or None when unreachable."""
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", "/api/state")
        response = conn.getresponse()
        if response.status != 200:
            return None
        state = json.loads(response.read())
        return state.get("physical_screen") or state.get("ui_state")
    except (OSError, ValueError, http.client.HTTPException):
        return None
    finally:
        conn.close()


class BattleRecorder:
    """One OBS recording per battle, so menus and matchmaking are not recorded and each battle is a file.

    Starts at team preview (or at any decision screen while nothing records, e.g. launched mid-battle);
    stops ``tail`` seconds after the results screen so the post-battle VP change is kept (a win shows
    +300 VP or more), or at the next team preview if that comes first. A decision screen after a
    "results" reading cancels the stop (misread). With no battle screen for ``idle`` seconds a
    recording is stopped anyway. Driven from the supervisor loop; errors are logged, never raised.
    """

    def __init__(self, log, *, screen, control, clock=time.monotonic, tail=20.0, idle=180.0,
                 poll=0.5, retry=2.0):
        self.log, self.screen, self.control, self.clock = log, screen, control, clock
        self.tail, self.idle, self.poll, self.retry = tail, idle, poll, retry
        self.recording = False
        self.stop_at = None
        self.last_battle = clock()
        self.next_poll = float("-inf")
        self.next_try = float("-inf")
        try:
            self.recording = obs_recording_active(control)
        except (OSError, ImportError, ValueError, KeyError) as exc:
            self.log(f"Could not read OBS recording status: {exc}")
        if self.recording:
            self.log("OBS is already recording; it ends with this battle or after 3 minutes without one")

    def tick(self):
        now = self.clock()
        if now < self.next_poll:
            return
        self.next_poll = now + self.poll
        screen = self.screen()
        if screen in BATTLE_SCREENS:
            self.last_battle = now
        if screen == "TEAM_PREVIEW":
            if self.recording and self.stop_at is not None:
                self._stop("next battle's team preview")  # the previous battle's tail ends here
            if not self.recording:
                self._start("team preview")
            return
        if screen in DECISION_SCREENS:
            if self.recording and self.stop_at is not None:
                self.stop_at = None
                self.log("Battle still on after a results reading; recording continues")
            elif not self.recording:
                self._start("battle in progress")
            return
        if not self.recording:
            return
        if screen == "RESULTS" and self.stop_at is None:
            self.stop_at = now + self.tail
            self.log(f"Battle over; recording stops in {self.tail:.0f} s")
        if self.stop_at is not None and now >= self.stop_at:
            self._stop("battle over")
        elif now - self.last_battle >= self.idle:
            self._stop(f"no battle screen for {self.idle / 60:.0f} minutes")

    def _start(self, why):
        if self.clock() < self.next_try:
            return
        try:
            reply = self.control.requests("StartRecord")["StartRecord"]
            if not reply["ok"]:
                raise OSError(f"StartRecord failed (code {reply['code']})")
            self.recording, self.stop_at = True, None
            self.log(f"Recording battle ({why})")
        except (OSError, ImportError, ValueError, KeyError) as exc:
            self.next_try = self.clock() + self.retry
            self.log(f"Could not start OBS recording: {exc}")

    def _stop(self, why, settle=3.0, sleep=time.sleep):
        try:
            reply = self.control.requests("StopRecord")["StopRecord"]
            path = reply["data"].get("outputPath") if reply["ok"] else None
            self.log(f"Stopped recording ({why}): {path or 'saved'}")
            # OBS refuses a new StartRecord until the old file is closed: wait (briefly) for that,
            # so the next battle's file starts right at its team preview.
            deadline = self.clock() + settle
            while obs_recording_active(self.control) and self.clock() < deadline:
                sleep(0.2)
        except (OSError, ImportError, ValueError, KeyError) as exc:
            self.log(f"Could not stop OBS recording: {exc}")
        self.recording, self.stop_at = False, None


def make_battle_recorder(log, args, settings):
    """Per-battle recorder for this session; OBS may still be starting, so status errors are tolerated."""
    return BattleRecorder(log, screen=lambda: fetch_advisor_screen(args.host, args.port),
                          control=ObsControl(settings))


def find_browser(pref):
    names = {"edge": ("msedge.exe", "Microsoft/Edge"), "chrome": ("chrome.exe", "Google/Chrome")}
    for name in (names if pref == "auto" else [pref]):
        if name == "default":
            return None
        exe, vendor = names[name]
        key = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{exe}"
        candidates = list(_registry_paths(key))
        for var in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA"):
            if os.environ.get(var):
                candidates.append(Path(os.environ[var]) / vendor / "Application" / exe)
        for path in candidates:
            if path.is_file():
                return path.resolve()
    return None


def browser_command(exe, start_url, profile_dir):
    return [str(exe), f"--app={start_url}", f"--user-data-dir={profile_dir}",
            "--no-first-run", "--no-default-browser-check", "--start-maximized",
            "--disable-features=CalculateNativeWinOcclusion", "--disable-background-timer-throttling",
            "--disable-renderer-backgrounding", "--autoplay-policy=no-user-gesture-required",
            # Keep the dedicated profile bare: Edge signs a new profile in to the Windows account, and
            # synced extensions then open their own pages in a second window that outlives the app
            # window (the launcher treats browser exit as "window closed").
            "--disable-sync", "--disable-extensions", "--hide-crash-restore-bubble"]


def grant_media_permissions(profile_dir, origin):
    """Allow camera and microphone for the play page only, in the window's own profile.

    The page reads the OBS Virtual Camera (60 fps video) and the capture card's audio input (game sound).
    An Edge app window has no reliable place to grant these by hand, so the launcher records the grant
    for exactly this origin before Edge opens the profile. Returns False when the preferences file is
    unreadable (it is then left alone and the page falls back to the video relay without sound).
    """
    prefs = Path(profile_dir) / "Default" / "Preferences"
    try:
        data = json.loads(prefs.read_text(encoding="utf-8")) if prefs.exists() else {}
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    exceptions = (data.setdefault("profile", {}).setdefault("content_settings", {})
                  .setdefault("exceptions", {}))
    stamp = str(int((time.time() + 11644473600) * 1_000_000))  # Chromium time: microseconds since 1601
    changed = False
    for kind in ("media_stream_camera", "media_stream_mic"):
        entries = exceptions.setdefault(kind, {})
        key = f"{origin},*"
        if not isinstance(entries.get(key), dict) or entries[key].get("setting") != 1:
            entries[key] = {"last_modified": stamp, "setting": 1}
            changed = True
    if changed:
        prefs.parent.mkdir(parents=True, exist_ok=True)
        temp = prefs.with_name(prefs.name + ".switch-play.tmp")
        temp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        os.replace(temp, prefs)
    return True


def starting_page_url(target, log_path):
    page = (ROOT / "web/switch_play/starting.html").as_uri()
    return page + "?" + urlencode({"target": target, "log": str(Path(log_path).resolve())})


def advisor_command(args, python_exe):
    command = [str(python_exe), "-u", str(ROOT / "scripts/run_switch_live_advisor.py"),
               "--source", args.source, "--team", str(args.team.resolve()),
               "--port", str(args.port), "--host", args.host]
    if args.video:
        command.extend(["--video", str(args.video.resolve()), "--video-realtime"])
    command += ["--format", args.format]
    if args.singles_team:
        command += ["--singles-team", str(args.singles_team.resolve())]
    return command + ["--ui", "play", "--no-browser", *args.extra]


def probe_health(host, port, timeout) -> dict | None:
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    try:
        conn.request("GET", API + "/health")
        response = conn.getresponse()
        if response.status == 200:
            data = json.loads(response.read(65537))
            if isinstance(data, dict) and data.get("ok") is True and data.get("app") == "switch_play":
                return data
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        conn.close()
    return None


def port_in_use(host, port):
    try:
        # Windows retries a refused loopback connection before reporting WSAECONNREFUSED.
        with socket.create_connection((host, port), timeout=3):
            return True
    except ConnectionRefusedError:
        return False


def request_shutdown(host, port, pid):
    health = probe_health(host, port, 1)
    if not health or health.get("pid") != pid:
        raise OSError(f"cannot verify advisor PID {pid} at {host}:{port}")
    conn = http.client.HTTPConnection(host, port, timeout=1)
    try:
        conn.request("POST", API + f"/shutdown?pid={pid}", body=b"")
        response = conn.getresponse()
        if response.status != 202:
            raise OSError(f"shutdown returned HTTP {response.status}")
    finally:
        conn.close()


def _windows_argv(command_line):
    split = ctypes.windll.shell32.CommandLineToArgvW
    split.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(ctypes.c_int)]
    split.restype = ctypes.POINTER(wintypes.LPWSTR)
    count = ctypes.c_int()
    argv = split(command_line, ctypes.byref(count))
    if not argv:
        raise ctypes.WinError()
    try:
        return argv[:count.value]
    finally:
        ctypes.windll.kernel32.LocalFree(ctypes.cast(argv, ctypes.c_void_p))


def processes(names, *, parent=None, command_lines=True):
    """Yield matching (PID, argv) pairs using either installed psutil or Windows CIM."""
    if psutil is not None:
        for proc in psutil.process_iter(["name", "ppid"]):
            if (proc.info["name"] or "").lower() not in names:
                continue
            if parent is not None and proc.info["ppid"] != parent:
                continue
            try:
                yield proc.pid, proc.cmdline() if command_lines else []
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return

    where = "(" + " OR ".join(f"Name='{name}'" for name in names) + ")"
    if parent is not None:
        where += f" AND ParentProcessId={int(parent)}"
    script = ("$ErrorActionPreference='Stop'; [Console]::OutputEncoding=[Text.Encoding]::UTF8; "
              f"$p=@(Get-CimInstance Win32_Process -Filter \"{where}\" | "
              "Select-Object ProcessId,CommandLine); ConvertTo-Json -InputObject $p -Compress")
    output = subprocess.check_output(["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
                                     encoding="utf-8-sig", creationflags=subprocess.CREATE_NO_WINDOW)
    for row in json.loads(output):
        line = row["CommandLine"]
        yield row["ProcessId"], _windows_argv(line) if line and command_lines else []


class ProcessHandle:
    """Keep a Windows process identity pinned even after its PID exits."""

    def __init__(self, pid, *, can_terminate=False):
        self.pid = pid
        synchronize, terminate = 0x100000, 0x0001
        self.handle = _winapi.OpenProcess(synchronize | (terminate if can_terminate else 0), False, pid)

    def poll(self):
        return None if _winapi.WaitForSingleObject(self.handle, 0) == _winapi.WAIT_TIMEOUT else 0

    def kill(self):
        _winapi.TerminateProcess(self.handle, 1)

    def close(self):
        _winapi.CloseHandle(self.handle)


def existing_window(profile):
    for pid, argv in processes({"chrome.exe", "msedge.exe"}):
        if any(arg.startswith("--type=") for arg in argv):
            continue
        for arg in argv:
            flag, _, value = arg.partition("=")
            if flag == "--user-data-dir" and Path(value) == profile:
                try:
                    return ProcessHandle(pid)
                except OSError as exc:
                    if exc.winerror != 87:  # Process exited during discovery.
                        raise
    return None


class WorkerTracker:
    def __init__(self):
        self.workers = {}

    @staticmethod
    def matching_pids(pid):
        return {child for child, argv in processes({"node.exe"}, parent=pid)
                if any("engine_worker.js" in arg.lower() for arg in argv)}

    def collect(self, pid):
        for child in self.matching_pids(pid):
            if child not in self.workers:
                try:
                    self.workers[child] = ProcessHandle(child, can_terminate=True)
                except OSError as exc:
                    if exc.winerror != 87:
                        raise

    def finish(self, pid):
        # Windows retains ParentProcessId after exit. Include late-starting workers.
        with ExitStack() as stack:
            try:
                self.collect(pid)
            finally:
                for worker in self.workers.values():
                    stack.callback(worker.close)
                stack.callback(self.workers.clear)
            # Verify identity once more with the handles pinned across this lookup.
            for child in self.workers.keys() & self.matching_pids(pid):
                worker = self.workers[child]
                if worker.poll() is None:
                    try:
                        worker.kill()
                    except PermissionError:
                        if worker.poll() is None:
                            raise


def kill_tree(pid):
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], check=True)


@contextmanager
def startup_gate():
    """Serialize double-clicks through window creation and the first health check."""
    kernel = ctypes.windll.kernel32
    kernel.CreateMutexW.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.ReleaseMutex.argtypes = [wintypes.HANDLE]
    handle = kernel.CreateMutexW(None, False, r"Local\PokemonChampBot.SwitchPlay.Startup")
    if not handle:
        raise ctypes.WinError()
    with ExitStack() as resources:
        resources.callback(_winapi.CloseHandle, handle)
        while _winapi.WaitForSingleObject(handle, 500) == _winapi.WAIT_TIMEOUT:
            pass
        with ExitStack() as ownership:
            ownership.callback(kernel.ReleaseMutex, handle)
            yield ownership.close


class Supervisor:
    def __init__(self, args, log, start, *, advisor=None, browser=None, clock=time.monotonic,
                 sleep=time.sleep, health=probe_health, shutdown=request_shutdown,
                 kill=kill_tree, workers=None, startup_done=lambda: None, recorder=None,
                 find_window=None):
        self.args, self.log, self.start = args, log, start
        self.advisor, self.browser = advisor, browser
        self.clock, self.sleep = clock, sleep
        self.health, self.shutdown, self.kill = health, shutdown, kill
        self.workers = WorkerTracker() if workers is None else workers
        self.startup_done = startup_done
        self.recorder = recorder
        # Edge can hand its window to a new process and exit the one we started (e.g. after an update):
        # look for the play-profile window before treating an exit as "window closed".
        self.find_window = find_window
        self.started = clock()

    def stop(self):
        proc = self.advisor
        if proc is None:  # An attached advisor is never stored as an owned process.
            return
        try:
            if proc.poll() is None:
                self.log(f"Requesting shutdown of advisor PID {proc.pid}")
                try:
                    self.shutdown(self.args.host, self.args.port, proc.pid)
                except (OSError, http.client.HTTPException) as exc:
                    self.log(f"Shutdown request failed: {exc}")
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.log(f"Shutdown timed out; stopping advisor process tree {proc.pid}")
                    if proc.poll() is None:
                        try:
                            self.kill(proc.pid)
                        except subprocess.CalledProcessError:
                            if proc.poll() is None:
                                raise
        finally:
            self.workers.finish(proc.pid)
            self.advisor = None

    def run(self):
        last_restart = float("-inf")
        checking_health = True
        try:
            while True:
                if self.browser is not None and self.browser.poll() is not None:
                    moved = self.find_window() if self.find_window is not None else None
                    if moved is not None and getattr(moved, "pid", None) != getattr(self.browser, "pid", None):
                        self.log(f"Play window moved to browser PID {moved.pid}")
                        self.browser = moved
                        continue
                    self.log("Play window closed")
                    return 0
                proc = self.advisor
                if proc is not None:
                    code = proc.poll()
                    if code is not None:
                        self.workers.finish(proc.pid)
                        self.advisor = None
                        if code == 0:
                            self.log("Advisor finished (code 0)")
                            if checking_health:
                                self.startup_done()
                            continue
                        if self.clock() - last_restart < 600:
                            self.log(f"Advisor exited again within 10 minutes (code {code}); leaving window open")
                            return 1
                        self.log(f"Advisor exited (code {code}); restarting")
                        last_restart = self.clock()
                        self.advisor = self.start()
                        self.started = self.clock()
                        checking_health = True
                        continue
                    self.workers.collect(proc.pid)
                    if checking_health:
                        data = self.health(self.args.host, self.args.port, 0.25)
                        if data and data.get("pid") == proc.pid:
                            self.log(f"Advisor ready (PID {proc.pid})")
                            checking_health = False
                        elif self.clock() - self.started >= self.args.startup_timeout:
                            self.log("Advisor startup health check timed out; continuing to supervise")
                            checking_health = False
                        if not checking_health:
                            self.startup_done()
                if self.recorder is not None:
                    try:
                        self.recorder.tick()
                    except Exception as exc:  # recording control must never take the session down
                        self.log(f"Recording control error: {exc}")
                self.sleep(0.5)
        except KeyboardInterrupt:
            self.log("Ctrl+C received")
            return 130
        finally:
            self.stop()


def run_session(args, directory, log, advisor_output, startup_done=lambda: None):
    target_host = f"[{args.host}]" if ":" in args.host else args.host
    target = f"http://{target_host}:{args.port}/play/"
    profile = args.profile_dir.resolve()
    command = advisor_command(args, sys.executable)
    start_url = starting_page_url(target, directory / "advisor.log")
    owns_recording = False  # stop OBS's recording when the window closes, so it does not keep growing
    ws_settings = None
    per_battle = False
    if not (args.no_obs or args.video or args.no_record):
        ws_settings = obs_websocket_settings()
        per_battle = args.record == "battles" and ws_settings is not None
        if args.record == "battles" and ws_settings is None:
            log("One recording per battle needs OBS's WebSocket server (Tools > WebSocket Server Settings); "
                "recording the whole session instead")
    if not (args.no_obs or args.video):
        if not args.dry_run and any(processes({"obs64.exe"}, command_lines=False)):
            log("OBS already running")
            if per_battle:
                owns_recording = True
            elif not args.no_record:
                owns_recording = ensure_obs_recording(log)
        elif (obs := find_obs_executable()) is None:
            log("OBS Studio is not installed; continuing without starting OBS")
        else:
            obs_args = obs_command(obs, not args.no_record and not per_battle)
            log("OBS: " + subprocess.list2cmdline(obs_args))
            if not args.dry_run:
                owns_recording = not args.no_record
                subprocess.Popen(obs_args, cwd=obs.parent, stdin=subprocess.DEVNULL,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                 creationflags=subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP)

    exe = find_browser(args.browser)
    window = browser_command(exe, start_url, profile) if exe else None
    if args.dry_run:
        log("Advisor: " + ("attach" if args.attach else subprocess.list2cmdline(command)))
        log("Browser: " + (subprocess.list2cmdline(window) if window else f"webbrowser.open({target!r})"))
        return 0

    def start():
        log("Starting advisor: " + subprocess.list2cmdline(command))
        return subprocess.Popen(command, cwd=ROOT, stdout=advisor_output, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)

    supervisor = Supervisor(args, log, start, startup_done=startup_done)
    with ExitStack() as stack:
        existing = existing_window(profile)
        if existing is not None:
            stack.callback(existing.close)
        data = probe_health(args.host, args.port, 1)
        if data:
            log(f"Attaching to existing Switch Play advisor (PID {data.get('pid')})")
        elif existing is not None:
            log(f"A Switch Play window is already open (PID {existing.pid}); close it or use --attach")
            return 2
        elif port_in_use(args.host, args.port):
            log(f"Port {args.port} is in use without a healthy Switch Play advisor")
            return 2
        elif args.attach:
            log(f"No Switch Play advisor to attach to at {args.host}:{args.port}")
            return 2
        else:
            supervisor.advisor = start()
            supervisor.started = supervisor.clock()
            stack.callback(supervisor.stop)  # Covers errors while opening the window.

        if existing is not None:
            log(f"play window already open (PID {existing.pid})")
            supervisor.browser = existing
        elif window:
            origin = target.rsplit("/play/", 1)[0]
            if not grant_media_permissions(profile, origin):
                log("Could not pre-allow camera and sound for the play window; it will use the video relay")
            log("Opening browser: " + subprocess.list2cmdline(window))
            supervisor.browser = subprocess.Popen(window, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        else:
            log(f"Opening {target} in the default browser; press Ctrl+C to stop")
            if not webbrowser.open(target):
                raise OSError("Windows could not open the default browser")
        if owns_recording:
            stack.callback(stop_obs_recording, log)  # registered only once a window is open
        if per_battle and not args.dry_run:
            supervisor.recorder = make_battle_recorder(log, args, ws_settings)
        if window:
            supervisor.find_window = lambda: existing_window(profile)
        if supervisor.advisor is None:
            startup_done()
        return supervisor.run()


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    base = ROOT / "logs/switch_play"
    try:
        while True:
            directory = base / datetime.now().strftime("%Y%m%d_%H%M%S")
            if args.dry_run:
                return run_session(args, directory, print, None)
            try:
                directory.mkdir(parents=True)
                break
            except FileExistsError:
                time.sleep(0.1)
        with (directory / "launcher.log").open("w", encoding="utf-8") as journal, \
                (directory / "advisor.log").open("ab") as output:
            def log(message):
                line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {message}"
                print(line, file=journal, flush=True)
                print(line, flush=True)

            try:
                log(f"Switch Play logs: {directory}")
                with startup_gate() as startup_done:
                    return run_session(args, directory, log, output, startup_done)
            except (OSError, subprocess.SubprocessError) as exc:
                log(f"Launch failed: {exc}")
                return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
