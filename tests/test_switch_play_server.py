import http.client
import json
import os
import threading
import time
from contextlib import closing, contextmanager
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from scripts.run_switch_live_advisor import start_web_server
from src.switch_play.server import SwitchPlayHooks, live_frame_source


API = "/api/switch_play/"


class Builder:
    def snapshot(self):
        return "a1", b'{"mode":"battle","schema":"test"}'

    def update(self, mem, *, physical_screen):
        self.last_update = mem, physical_screen
        return True


class Shared:
    def __init__(self):
        self.payload = {"ui_state": "STARTING"}

    def update(self, **fields):
        self.payload.update(fields)

    def get_json(self):
        return json.dumps(self.payload).encode()


@pytest.fixture
def serve(tmp_path):
    web = tmp_path / "web"
    icons = tmp_path / "icons"
    web.mkdir()
    icons.mkdir()
    (web / "index.html").write_bytes(b"<html>play</html>")
    (web / ".hidden").write_bytes(b"private")
    (icons / "rillaboom.png").write_bytes(b"icon")
    for name in ("scripts/run_switch_live_advisor.py", "config/regulation.py"):
        outside = tmp_path / name
        outside.parent.mkdir()
        outside.write_bytes(b"outside")
    servers = []

    def start(**kwargs):
        shared = Shared()
        options = dict(builder=Builder(), video_mode="camera", camera_label="OBS Virtual Camera",
                       frame_source=None)
        hooks = SwitchPlayHooks(shared=shared, web_root=web, icon_root=icons, **(options | kwargs))
        server = start_web_server(shared, "127.0.0.1", 0, extra_get=hooks.handle_get,
                                  extra_post=hooks.handle_post, override_handler=lambda obj: obj)
        servers.append(server)
        return hooks, server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@contextmanager
def opened(server, path, method="GET"):
    with closing(http.client.HTTPConnection(*server.server_address, timeout=3)) as conn:
        conn.request(method, path)
        with conn.getresponse() as response:
            yield response


def fetch(server, path, method="GET"):
    with opened(server, path, method) as response:
        return response.status, response.headers, response.read()


def test_play_files_and_redirect(serve):
    hooks, server = serve()
    code, headers, _ = fetch(server, "/play")
    assert (code, headers["Location"]) == (301, "/play/")
    for path in ("/play/", "/play/index.html?v=1"):
        code, headers, body = fetch(server, path)
        assert code == 200 and body == b"<html>play</html>"
        assert headers["Content-Type"].startswith("text/html") and headers["Cache-Control"] == "no-cache"
    for path in ("../scripts/run_switch_live_advisor.py", "%2e%2e/config/regulation.py",
                 ".hidden", "..%5cscripts%5crun_switch_live_advisor.py", "missing", "index.html:stream"):
        assert fetch(server, "/play/" + path)[0] == 404
    assets = hooks.web_root / "assets"
    assets.mkdir()
    for ext, mime in {"js": "javascript", "mjs": "javascript", "css": "text/css", "svg": "image/svg+xml",
                      "png": "image/png", "json": "application/json", "woff2": "font/woff2", "ico": "icon"}.items():
        (assets / f"file.{ext}").write_bytes(b"asset")
        code, headers, body = fetch(server, f"/play/assets/file.{ext}")
        assert code == 200 and body == b"asset" and mime in headers["Content-Type"]


def test_helper_and_publication(serve, caplog):
    builder = Builder()
    hooks, server = serve(builder=builder)
    code, headers, body = fetch(server, API + "helper?since=older")
    assert code == 200 and body == builder.snapshot()[1]
    assert headers["ETag"] == '"a1"' and headers["Cache-Control"] == "no-store"
    code, _, body = fetch(server, API + "helper?since=a1")
    assert (code, body) == (304, b"")
    mem = object()
    hooks.after_update(mem, physical_screen="ANIMATION")
    assert builder.last_update == (mem, "ANIMATION")
    expected = {"advisor_pid": os.getpid(), "helper_mode": "battle", "helper_fingerprint": "a1",
                "video": {"mode": "camera", "camera_label": "OBS Virtual Camera", "relay_url": None,
                          "relay_fps": 30.0}}
    assert json.loads(fetch(server, "/api/state")[2])["switch_play"] == expected
    builder.update = Mock(side_effect=RuntimeError("bad frame"))
    hooks.after_update(mem, physical_screen="RESULTS")
    assert "bad frame" in caplog.text
    assert hooks.shared.payload["switch_play"] == expected


def test_unavailable_sources_and_fallthrough(serve):
    _, server = serve(builder=None)
    code, _, body = fetch(server, API + "helper")
    assert code == 503 and json.loads(body) == {"ok": False, "error": "helper_unavailable"}
    for path in ("video.mjpg", "frame.jpg", "shutdown", "unknown"):
        assert fetch(server, API + path)[0] == 404
    assert fetch(server, API + "health", "POST")[0] == 404
    assert fetch(server, "/api/override", "POST")[0] == 200
    assert fetch(server, "/")[0] == 200


def test_icon_health_and_shutdown(serve, monkeypatch):
    hooks, server = serve()
    code, headers, body = fetch(server, API + "icon/rillaboom.png")
    assert (code, headers["Content-Type"], body) == (200, "image/png", b"icon")
    assert headers["Cache-Control"] == "max-age=86400"
    for path in ("Missing.png", "wo-chien.png", "../rillaboom.png", "rillaboom.svg", "unknown.png"):
        assert fetch(server, API + "icon/" + path)[0] == 404
    hooks.shared.update(ui_state="TURN_DECISION")
    code, headers, body = fetch(server, API + "health")
    assert code == 200 and headers["Access-Control-Allow-Origin"] == "*" and headers["Cache-Control"] == "no-store"
    assert json.loads(body) == {"ok": True, "app": "switch_play", "pid": os.getpid(), "ui_state": "TURN_DECISION"}
    accept = server.get_request
    with monkeypatch.context() as patch:
        patch.setattr(server, "get_request", lambda: (accept()[0], ("192.0.2.20", 1234)))
        assert fetch(server, API + "shutdown", "POST")[0] == 403
        assert not hooks.stop_requested()
    code, _, body = fetch(server, API + "shutdown", "POST")
    assert code == 202 and json.loads(body) == {"ok": True} and hooks.stop_requested()


def test_shutdown_checks_pid_before_stopping(serve):
    hooks, server = serve()
    code, _, body = fetch(server, API + f"shutdown?pid={os.getpid() + 1}", "POST")
    assert code == 409 and json.loads(body) == {"ok": False, "error": "pid_mismatch"}
    assert not hooks.stop_requested()
    code, _, body = fetch(server, API + f"shutdown?pid={os.getpid()}", "POST")
    assert code == 202 and json.loads(body) == {"ok": True} and hooks.stop_requested()


def decode(data):
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)


def part(response):
    assert response.readline() == b"--frame\r\n"
    headers = http.client.parse_headers(response)
    assert headers["Content-Type"] == "image/jpeg"
    data = response.read(int(headers["Content-Length"]))
    assert response.read(2) == b"\r\n"
    return decode(data)


def test_replay_stills_and_relay(serve):
    hooks, server = serve(video_mode="replay", camera_label=None, max_relay_clients=1)
    assert hooks.status()["video"]["relay_url"] == API + "video.mjpg"
    assert fetch(server, API + "frame.jpg")[0] == 204
    hooks.set_replay_frame(np.zeros((1080, 1920, 3), np.uint8))
    code, headers, body = fetch(server, API + "frame.jpg")
    assert code == 200 and headers["Content-Type"] == "image/jpeg"
    assert decode(body).shape == (720, 1280, 3)
    with opened(server, API + "video.mjpg") as response:
        assert response.status == 200
        assert response.getheader("Content-Type") == "multipart/x-mixed-replace; boundary=frame"
        assert part(response).shape == (720, 1280, 3)
        assert fetch(server, API + "video.mjpg")[0] == 503
        time.sleep(0.12)  # The same frame remains available for several poll intervals.
        hooks.set_replay_frame(np.full((24, 40, 3), 255, np.uint8))
        frame = part(response)
        assert frame.shape == (24, 40, 3) and frame.min() == 255
    # No new frame arrives to trigger a broken pipe. A new viewer must still get the slot.
    deadline = time.monotonic() + 2
    while True:
        with opened(server, API + "video.mjpg") as response:
            if response.status == 200:
                assert part(response).shape == (24, 40, 3)
                break
            assert response.status == 503 and time.monotonic() < deadline
        time.sleep(0.02)


def test_live_frame_identity_and_on_demand_encoding(serve, monkeypatch):
    frame = np.zeros((24, 40, 3), np.uint8)
    grabber = Mock()
    grabber.read_latest.side_effect = [(frame.copy(), 1., 1), (frame.copy(), 1., 1), (frame.copy(), 2., 2)]
    source = live_frame_source(grabber)
    first = source()
    assert source() is first and source() is not first
    supplied = threading.Event()

    def read():
        supplied.set()
        return frame

    hooks, server = serve(video_mode="capture_card", camera_label=None, frame_source=read)
    assert not supplied.is_set()
    encode = Mock(wraps=hooks._jpeg)
    monkeypatch.setattr(hooks, "_jpeg", encode)
    with opened(server, API + "video.mjpg") as response:
        assert part(response).shape == frame.shape
        time.sleep(.12)
        assert encode.call_count == 1 and supplied.is_set()
