"""HTTP routes for the Switch Play window, hosted by the advisor."""
from __future__ import annotations

import json
import logging
import os
import re
import select
import socket
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, unquote

import cv2
import numpy as np

if TYPE_CHECKING:
    from src.switch_play.helper_view import HelperViewBuilder


_API = "/api/switch_play/"
_MIME = {
    ".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
    ".js": "text/javascript", ".mjs": "text/javascript", ".json": "application/json",
    ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2", ".ico": "image/x-icon",
}
_LOG = logging.getLogger(__name__)


def live_frame_source(grabber):
    """Preserve frame identity across repeat reads, which return fresh array copies."""
    lock = threading.Lock()
    last_stamp = None
    latest = None

    def read():
        nonlocal last_stamp, latest
        with lock:
            frame, ts, count = grabber.read_latest()
            if (ts, count) != last_stamp:
                last_stamp, latest = (ts, count), frame
            return latest

    return read


def _reply(handler, code, body=b"", content_type=None, cache="no-store", **headers):
    handler.send_response(code)
    if content_type:
        handler.send_header("Content-Type", content_type)
    handler.send_header("Cache-Control", cache)
    if code not in (204, 304):
        handler.send_header("Content-Length", str(len(body)))
    for key, value in headers.items():
        handler.send_header(key, value)
    handler.end_headers()
    if body:
        handler.wfile.write(body)


def _file(handler, root, relative, cache):
    # Reject dot components and Windows device names, streams and aliases before opening.
    parts = relative.split("/")
    if any(not part or part.startswith(".") or part.endswith((" ", ".")) or
           any(c in part for c in "\\:\0") or Path(part).is_reserved() for part in parts):
        _reply(handler, 404)
        return
    try:
        path = root.joinpath(*parts).resolve()
        if not path.is_relative_to(root) or not path.is_file() or any(
            part.startswith(".") for part in path.relative_to(root).parts
        ):
            _reply(handler, 404)
            return
        data = path.read_bytes()
    except (OSError, ValueError, RuntimeError):
        _reply(handler, 404)
        return
    _reply(handler, 200, data, _MIME.get(path.suffix.lower(), "application/octet-stream"), cache)


class SwitchPlayHooks:
    def __init__(
        self, *, builder: HelperViewBuilder | None, shared, web_root: Path, icon_root: Path,
        video_mode: str, camera_label: str | None, frame_source: Callable[[], np.ndarray | None] | None,
        relay_fps: float = 30.0, relay_width: int = 1280, jpeg_quality: int = 80,
        max_relay_clients: int = 2,
    ) -> None:
        self.builder = builder
        self.shared = shared
        self.web_root = web_root.resolve()
        self.icon_root = icon_root.resolve()
        self.video_mode = video_mode
        self.camera_label = camera_label
        self._replay_frame = None
        self._frame_ready = threading.Condition()
        self.frame_source = frame_source
        if video_mode == "replay" and frame_source is None:
            self.frame_source = self._read_replay_frame
        self.relay_fps = relay_fps
        self.relay_width = relay_width
        self.jpeg_quality = jpeg_quality
        self._clients = threading.BoundedSemaphore(max_relay_clients)
        self._stop = threading.Event()
        self._helper = ("", "none")

    def set_replay_frame(self, frame: np.ndarray) -> None:
        with self._frame_ready:
            self._replay_frame = frame
            self._frame_ready.notify_all()

    def _read_replay_frame(self):
        with self._frame_ready:
            return self._replay_frame

    def stop_requested(self) -> bool:
        return self._stop.is_set()

    def wait_for_stop(self, timeout: float) -> bool:
        return self._stop.wait(timeout)

    def after_update(self, mem, *, physical_screen: str) -> None:
        try:
            if self.builder is not None:
                self.builder.update(mem, physical_screen=physical_screen)
        except Exception:
            _LOG.exception("Could not update the Switch Play helper")
        try:
            self.shared.update(switch_play=self.status())
        except Exception:
            _LOG.exception("Could not publish Switch Play status")

    def status(self) -> dict:
        if self.builder is not None:
            fp, body = self.builder.snapshot()
            if fp != self._helper[0]:
                self._helper = (fp, json.loads(body).get("mode", "none"))
        fingerprint, mode = self._helper
        return {
            "helper_fingerprint": fingerprint, "helper_mode": mode, "advisor_pid": os.getpid(),
            "video": {
                "mode": self.video_mode, "camera_label": self.camera_label, "relay_fps": self.relay_fps,
                "relay_url": _API + "video.mjpg" if self.frame_source is not None else None,
            },
        }

    def handle_get(self, handler: BaseHTTPRequestHandler, path: str, query: str) -> bool:
        if path == "/play":
            _reply(handler, 301, Location="/play/")
        elif path.startswith("/play/"):
            _file(handler, self.web_root, unquote(path[len("/play/"):]) or "index.html", "no-cache")
        elif path == _API + "health":
            health = {"ok": True, "app": "switch_play", "pid": os.getpid(),
                      "ui_state": self.shared.payload["ui_state"]}
            _reply(handler, 200, json.dumps(health).encode(), "application/json",
                   **{"Access-Control-Allow-Origin": "*"})
        elif path == _API + "helper":
            if self.builder is None:
                _reply(handler, 503, b'{"ok":false,"error":"helper_unavailable"}', "application/json")
            else:
                fp, body = self.builder.snapshot()
                if fp in parse_qs(query).get("since", ()):
                    _reply(handler, 304, ETag=f'"{fp}"')
                else:
                    _reply(handler, 200, body, "application/json", ETag=f'"{fp}"')
        elif path.startswith(_API + "icon/"):
            name = path[len(_API + "icon/"):]
            if re.fullmatch(r"[a-z0-9]+\.png", name):
                _file(handler, self.icon_root, name, "max-age=86400")
            else:
                _reply(handler, 404)
        elif path in (_API + "frame.jpg", _API + "video.mjpg"):
            if self.frame_source is None:
                _reply(handler, 404)
            elif path.endswith("video.mjpg"):
                self._stream(handler)
            else:
                frame = self.frame_source()
                if frame is None:
                    _reply(handler, 204)
                else:
                    _reply(handler, 200, self._jpeg(frame), "image/jpeg")
        else:
            return False
        return True

    def handle_post(self, handler: BaseHTTPRequestHandler, path: str) -> bool:
        if path != _API + "shutdown":
            return False
        if handler.client_address[0] not in ("127.0.0.1", "::1"):
            _reply(handler, 403)
            return True
        query = handler.path.partition("?")[2]
        pids = parse_qs(query, keep_blank_values=True).get("pid")
        if pids is not None and pids != [str(os.getpid())]:
            _reply(handler, 409, b'{"ok":false,"error":"pid_mismatch"}', "application/json")
        else:
            self._stop.set()
            _reply(handler, 202, b'{"ok":true}', "application/json")
        return True

    def _jpeg(self, frame):
        height, width = frame.shape[:2]
        if width > self.relay_width:
            size = (self.relay_width, max(1, round(height * self.relay_width / width)))
            frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        if not ok:
            raise ValueError("Could not encode relay frame")
        return encoded.tobytes()

    def _stream(self, handler):
        if not self._clients.acquire(blocking=False):
            _reply(handler, 503)
            return
        try:
            handler.send_response(200)
            handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            handler.send_header("Cache-Control", "no-store")
            handler.end_headers()
            previous = None
            while not self.stop_requested():
                started = time.monotonic()
                # A client can disconnect while capture is stalled and there are no writes.
                sock = handler.connection
                if select.select([sock], [], [], 0)[0] and not sock.recv(1, socket.MSG_PEEK):
                    break
                frame = self.frame_source()
                if frame is not None and frame is not previous:
                    jpg = self._jpeg(frame)
                    handler.wfile.write(
                        f"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpg)}\r\n\r\n".encode()
                        + jpg + b"\r\n"
                    )
                    previous = frame
                elif self.frame_source == self._read_replay_frame:
                    # Wake on publication when OCR finishes a slow sampled frame.
                    with self._frame_ready:
                        self._frame_ready.wait_for(lambda: self._replay_frame is not previous, timeout=0.1)
                    continue
                # Pace to the frame interval, not interval + encode time (that capped a 30 fps relay at ~23).
                self._stop.wait(max(0.0, 1 / self.relay_fps - (time.monotonic() - started)))
        except (ConnectionError, TimeoutError):
            pass
        finally:
            self._clients.release()
