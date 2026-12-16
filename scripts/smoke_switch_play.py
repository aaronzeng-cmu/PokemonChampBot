"""Exercise the Play HTTP server and graceful shutdown with a real OCR replay."""
from __future__ import annotations

import http.client
import json
import os
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path
from uuid import uuid4

import psutil


ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "logs/switch_captures/2026-12-06 18-27-08.mkv"
API = "/api/switch_play/"
PORT = 8799


def request(path, method="GET"):
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=3)) as conn:
        conn.request(method, path)
        response = conn.getresponse()
        return response.status, response.getheader("Content-Type", ""), response.read()


def stream_parts():
    with closing(http.client.HTTPConnection("127.0.0.1", PORT, timeout=2)) as conn:
        conn.request("GET", API + "video.mjpg")
        with conn.getresponse() as response:
            if (response.status != 200 or
                    response.getheader("Content-Type") != "multipart/x-mixed-replace; boundary=frame"):
                return 0
            deadline = time.monotonic() + 2
            count = 0
            try:
                while time.monotonic() < deadline and response.readline() == b"--frame\r\n":
                    headers = http.client.parse_headers(response)
                    size = int(headers["Content-Length"])
                    jpeg = response.read(size)
                    if (headers["Content-Type"] != "image/jpeg" or len(jpeg) != size or
                            not jpeg.startswith(b"\xff\xd8") or response.read(2) != b"\r\n"):
                        break
                    if time.monotonic() <= deadline:
                        count += 1
            except TimeoutError:
                pass
            return count


def engine_workers(pid):
    workers = []
    for proc in psutil.process_iter(["pid", "ppid", "name"]):
        if proc.info["ppid"] == pid and (proc.info["name"] or "").lower() in ("node.exe", "node"):
            try:
                if any("engine_worker.js" in arg for arg in proc.cmdline()):
                    workers.append(proc)
            except psutil.NoSuchProcess:
                pass
    return workers


def main():
    log_dir = ROOT / "logs" / "switch_play" / f"smoke-{uuid4().hex[:12]}"
    log_dir.mkdir(parents=True)
    print(f"Logs: {log_dir.relative_to(ROOT)}", flush=True)
    failures = []

    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as exc:
            ok, detail = False, str(exc)
        print(f"{'PASS' if ok else 'FAIL'} {name} ({detail})", flush=True)
        if not ok:
            failures.append(name)
        return ok

    command = [sys.executable, "-u", "scripts/run_switch_live_advisor.py", "--video", str(VIDEO),
               "--video-fps", "2", "--video-realtime", "--ui", "play", "--no-browser",
               "--port", str(PORT), "--log-dir", str(log_dir)]
    child_env = os.environ.copy()
    child_env.setdefault("YOLO_CONFIG_DIR", str(log_dir))
    for setting in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        child_env.setdefault(setting, "1")
    with (log_dir / "advisor.log").open("wb") as output:
        advisor = subprocess.Popen(command, cwd=ROOT, env=child_env, stdout=output, stderr=subprocess.STDOUT)
        ours = False
        health_deadline = time.monotonic() + 180
        battle_deadline = health_deadline + 60
        try:
            def health():
                while advisor.poll() is None and time.monotonic() < health_deadline:
                    try:
                        code, _, body = request(API + "health")
                    except (OSError, http.client.HTTPException):
                        time.sleep(0.25)
                        continue
                    payload = json.loads(body)
                    ok = (code == 200 and payload.get("ok") is True and payload.get("app") == "switch_play"
                          and payload.get("pid") == advisor.pid and isinstance(payload.get("ui_state"), str))
                    return ok, f"HTTP {code}, advisor PID matches={payload.get('pid') == advisor.pid}"
                return False, f"exit={advisor.poll()}, see advisor.log"

            ours = check("health", health)
            if not ours:
                return 1

            def page():
                code, kind, body = request("/play/")
                return code == 200 and kind.startswith("text/html") and b"<html" in body.lower(), f"HTTP {code}, {kind}"

            def state():
                code, _, body = request("/api/state")
                video = json.loads(body)["switch_play"]["video"]
                return code == 200 and video["mode"] == "replay" and video["relay_url"] == API + "video.mjpg", video["mode"]

            def helper():
                detail = "no helper view received"
                while advisor.poll() is None and time.monotonic() < battle_deadline:
                    code, _, body = request(API + "helper")
                    view = json.loads(body)
                    if code != 200 or view["schema"] != "switch-play-helper-v1" or view["error"] is not None:
                        return False, f"HTTP {code}, schema={view.get('schema')}, error={view.get('error')}"
                    damage = view["damage"]
                    detail = f"mode={view['mode']}, available={view['available']}, damage groups={len(damage)}"
                    if view["mode"] == "battle" and view["available"] is True and isinstance(damage, list) and damage:
                        return True, detail
                    time.sleep(0.5)
                return False, detail

            def relay():
                parts = stream_parts()
                return parts >= 10, f"{parts} parts in 2 s"

            def frame():
                code, kind, body = request(API + "frame.jpg")
                return code == 200 and kind == "image/jpeg" and body.startswith(b"\xff\xd8"), f"HTTP {code}"

            def wrong_pid():
                code, _, body = request(API + f"shutdown?pid={advisor.pid + 1}", "POST")
                health_code, _, health_body = request(API + "health")
                alive = health_code == 200 and json.loads(health_body)["pid"] == advisor.pid and advisor.poll() is None
                return code == 409 and json.loads(body) == {"ok": False, "error": "pid_mismatch"} and alive, f"HTTP {code}, alive={alive}"

            def shutdown():
                code, _, body = request(API + f"shutdown?pid={advisor.pid}", "POST")
                return code == 202 and json.loads(body) == {"ok": True}, f"HTTP {code}"

            check("/play/", page)
            check("helper battle view", helper)
            check("state video mode and relay URL", state)
            check("MJPEG relay", relay)
            check("frame.jpg", frame)
            workers = engine_workers(advisor.pid)
            check("engine worker observed", lambda: (bool(workers), f"{len(workers)} before shutdown"))
            check("shutdown rejects wrong PID", wrong_pid)
            start = time.monotonic()
            check("shutdown", shutdown)

            def exited():
                code = advisor.wait(timeout=max(0, 15 - (time.monotonic() - start)))
                return code == 0, f"exit {code} after {time.monotonic() - start:.2f} s"

            def events():
                size = (log_dir / "events.jsonl").stat().st_size
                return size > 0, f"{size} bytes"

            def worker_cleanup():
                remaining = {p.pid for p in workers if p.is_running()}
                remaining.update(p.pid for p in engine_workers(advisor.pid))
                return not remaining, f"{len(remaining)} remaining"

            check("advisor exits within 15 s", exited)
            check("events.jsonl", events)
            check("engine worker cleanup", worker_cleanup)
        finally:
            if advisor.poll() is None:
                if ours:
                    try:
                        request(API + f"shutdown?pid={advisor.pid}", "POST")
                        advisor.wait(timeout=5)
                    except (OSError, http.client.HTTPException, subprocess.TimeoutExpired):
                        pass
                if advisor.poll() is None:
                    advisor.terminate()
                    advisor.wait(timeout=15)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
