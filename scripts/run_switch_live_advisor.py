"""Run the live Nintendo Switch 1.3.0 read-only shadow advisor (Reg M-D).

Examples:
  # List connected cameras (verifies OBS Virtual Camera & UGREEN 25854 indices):
  python scripts/run_switch_live_advisor.py --list-cameras

  # Live Ranked testing while recording in OBS (recommended):
  #   In OBS Studio: click "Start Recording" AND "Start Virtual Camera", then run:
  python scripts/run_switch_live_advisor.py --source obs --team teams/reg_md_team.txt

  # Direct UGREEN 25854 capture (when OBS is NOT open):
  python scripts/run_switch_live_advisor.py --source ugreen --team teams/reg_md_team.txt

  # Offline replay verification on a recorded OBS .mkv battle:
  python scripts/run_switch_live_advisor.py --video "logs/switch_captures/2026-12-03 23-01-38.mkv" --no-web
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.cv_bridge.perception import PerceptionModule  # noqa: E402
from src.cv_bridge.switch_live_advisor import (  # noqa: E402
    DEFAULT_CHECKPOINT,
    DEFAULT_DEX_PATH,
    DEFAULT_LOG_ROOT,
    DEFAULT_TEAM_PATH,
    LatestFrameGrabber,
    SwitchBattleMemory,
    SwitchPolicyAdvisor,
    SwitchSessionLogger,
    list_video_devices,
    load_own_team_from_export,
    read_switch_field_banner,
    read_switch_teampreview_selections,
    resolve_camera_source,
)

WEB_INDEX = ROOT / "web/switch_advisor/index.html"


class SharedAdvisorState:
    def __init__(self, source_name: str, model_label: str, log_dir: Path | None):
        self._lock = threading.Lock()
        self.payload: dict[str, Any] = {
            "source_name": source_name,
            "model_label": model_label,
            "log_dir_short": str(log_dir.relative_to(ROOT)) if (log_dir and log_dir.is_relative_to(ROOT)) else str(log_dir or ""),
            "signal_ok": False,
            "signal_warning": "Starting Switch 1.3.0 advisor...",
            "ui_state": "STARTING",
            "cv_ms": 0.0,
            "frames_processed": 0,
            "recommendation": None,
            "memory": {},
        }
        self._preview_jpeg: bytes | None = None

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self.payload.update(kwargs)

    def set_preview(self, frame: np.ndarray) -> None:
        small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self._lock:
                self._preview_jpeg = buf.tobytes()

    def get_json(self) -> bytes:
        with self._lock:
            return json.dumps(self.payload, default=str).encode("utf-8")

    def get_preview(self) -> bytes | None:
        with self._lock:
            return self._preview_jpeg


def start_web_server(shared: SharedAdvisorState, host: str, port: int) -> ThreadingHTTPServer:
    html_bytes = WEB_INDEX.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
            elif path == "/api/state":
                body = shared.get_json()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif path == "/api/preview.jpg":
                jpg = shared.get_preview()
                if jpg is None:
                    self.send_response(HTTPStatus.NO_CONTENT)
                    self.end_headers()
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(jpg)))
                self.end_headers()
                self.wfile.write(jpg)
            else:
                self.send_response(HTTPStatus.NOT_FOUND)
                self.end_headers()

    server = ThreadingHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, name="switch-advisor-http", daemon=True).start()
    return server


def process_frame(
    frame: np.ndarray,
    elapsed_s: float,
    perc: PerceptionModule,
    mem: SwitchBattleMemory,
    advisor: SwitchPolicyAdvisor,
    packed_team: str,
    logger: SwitchSessionLogger | None,
    last_rec_key: Any,
    last_kf_state: str,
) -> tuple[str, dict[str, Any] | None, Any, str, float]:
    t0 = time.perf_counter()
    res = perc.perceive(frame)
    st = res.state
    rec: dict[str, Any] | None = None

    if st == "TEAM_PREVIEW":
        tp = perc.parse_team_preview(frame)
        changed = mem.update_teampreview(elapsed_s, tp["enemy_team"])
        if changed:
            valid_enemies = [s for s in mem.enemy_team if s != "unknown"]
            perc.set_enemy_team(valid_enemies)
        # Capture user's exact 4 brought Pokémon (1-2-3-4 badges) once 4/4 are picked
        tp_cnt = res.ocr.get("teampreview") if isinstance(res.ocr, dict) else None
        if not isinstance(tp_cnt, dict) or tp_cnt.get("selected") == 4:
            sel_ids = read_switch_teampreview_selections(perc, frame, mem.own_specs)
            if sel_ids:
                mem.update_teampreview_own_selections(elapsed_s, sel_ids)
        if len([s for s in mem.enemy_team if s != "unknown"]) >= 4 and len(mem.tp_votes) >= 2:
            rec_key = ("TEAM_PREVIEW", mem.battle_index, tuple(mem.enemy_team))
            if rec_key != last_rec_key:
                rec = advisor.recommend(mem, packed_team, "TEAM_PREVIEW", top_k=3)
                if rec.get("ok"):
                    last_rec_key = rec_key

    elif st == "TURN_DECISION" and not mem.battle_over:
        mem.update_active_slots(elapsed_s, st, res.ocr)
        banner = read_switch_field_banner(perc, frame)
        mem.update_field_banner(elapsed_s, banner)
        own_key = tuple((sp, mem.own_hp.get(sp, (0, 0))[0]) for sp in mem.own_actives)
        opp_key = tuple(
            (
                sp,
                mem.opp_hp.get(sp, 100)
                if mem.opp_hp_exact.get(sp, True)
                else int(round(mem.opp_hp.get(sp, 100) / 5.0) * 5),
            )
            for sp in mem.opp_actives
        )
        rec_key = (
            "TURN_DECISION",
            mem.battle_index,
            mem.turn,
            own_key,
            opp_key,
            tuple(mem.own_brought),
            tuple(sorted(mem.own_fainted)),
            tuple(sorted(mem.opp_fainted)),
            tuple(sorted(mem.own_choice_locked_move.items())),
            tuple((sp, tuple(sorted(mem.own_boosts.get(sp, {}).items()))) for sp in mem.own_actives),
            tuple((sp, tuple(sorted(mem.opp_boosts.get(sp, {}).items()))) for sp in mem.opp_actives),
            mem.own_mega_used,
            mem.weather,
            mem.terrain,
            tuple(sorted(mem.own_side_conditions)),
            mem.trick_room,
        )
        if rec_key != last_rec_key and len(mem.own_actives) >= 1 and len(mem.opp_actives) >= 1:
            rec = advisor.recommend(mem, packed_team, "TURN_DECISION", top_k=3)
            if rec.get("ok"):
                last_rec_key = rec_key

    elif st in ("MOVE_SELECTION", "TARGET_SELECTION") and not mem.battle_over:
        # During move/target picking, the player is already mid-turn for the current TURN_DECISION:
        # active Pokémon cannot change here, so keep the current recommendation locked steady
        # (prevents mid-turn recommendation jumps from dark target-overlay card crops).
        # Only seed actives if the advisor was started mid-turn before any TURN_DECISION was seen.
        mem._last_decision_t_s = elapsed_s
        if not mem.own_actives or not mem.opp_actives:
            mem.update_active_slots(elapsed_s, st, res.ocr)
            if len(mem.own_actives) >= 1 and len(mem.opp_actives) >= 1:
                rec_key = ("MID_TURN_SEED", mem.battle_index, tuple(mem.own_actives), tuple(mem.opp_actives))
                if rec_key != last_rec_key:
                    rec = advisor.recommend(mem, packed_team, "TURN_DECISION", top_k=3)
                    if rec.get("ok"):
                        last_rec_key = rec_key

    elif st == "FORCE_SWITCH" and not mem.battle_over:
        party_slots = perc.read_party_slots(frame)
        party_species = perc.read_party_species(frame)
        mem.update_party_screen(elapsed_s, party_slots, party_species)
        fnt_key = tuple(sorted(mem.own_fainted))
        rec_key = ("FORCE_SWITCH", mem.battle_index, mem.turn, fnt_key, tuple(mem.own_actives))
        if rec_key != last_rec_key and mem.own_actives and mem.opp_actives:
            rec = advisor.recommend(mem, packed_team, "FORCE_SWITCH", top_k=3)
            if rec.get("ok"):
                last_rec_key = rec_key

    elif st == "ANIMATION" or (
        st == "UNKNOWN" and (mem.in_battle or bool(mem.enemy_team)) and not mem.battle_over
    ):
        log_txt = perc.read_battle_log(frame)
        popups = perc.read_ability_item_popups(frame)
        mem.update_log_and_popups(elapsed_s, log_txt, popups)

    elif st == "RESULTS":
        if mem.in_battle:
            mem.battle_over = True
            if mem.prev_state != "RESULTS":
                mem._add_event(elapsed_s, "results", f"Battle #{mem.battle_index} finished.")

    dt_ms = round(1000.0 * (time.perf_counter() - t0), 1)

    if logger is not None:
        if st != mem.prev_state:
            logger.log_event("state_change", elapsed_s, prev=mem.prev_state, state=st, tpl=res.template_match, conf=round(res.state_confidence, 3), cv_ms=dt_ms)
        if st in ("TEAM_PREVIEW", "TURN_DECISION", "TARGET_SELECTION", "FORCE_SWITCH", "RESULTS") and st != last_kf_state:
            kf_name = f"b{mem.battle_index:02d}_t{int(elapsed_s):05d}s_{st}.jpg"
            logger.save_keyframe(kf_name, frame)
            last_kf_state = st
        if rec is not None and rec.get("ok"):
            logger.log_event("recommendation", elapsed_s, battle=mem.battle_index, turn=mem.turn, state=st, recommendation=rec, memory=mem.to_public_dict())

    mem.prev_state = st
    return st, rec, last_rec_key, last_kf_state, dt_ms


def print_recommendation(elapsed_s: float, mem: SwitchBattleMemory, rec: dict[str, Any]) -> None:
    print(
        f"\n[{elapsed_s:6.1f}s] === Battle #{mem.battle_index} | {rec['phase']} (Turn {mem.turn}) | "
        f"WinEst {rec['win_prob_pct']:.1f}% | {rec['latency_ms']}ms ===",
        flush=True,
    )
    if mem.own_actives or mem.opp_actives:
        own_s = ", ".join(
            f"{mem.own_by_id[s].species} {mem.own_hp[s][0]}/{mem.own_hp[s][1]}"
            for s in mem.own_actives if s in mem.own_by_id
        )
        opp_s = ", ".join(f"{s.title()} {mem.opp_hp.get(s, 100)}%" for s in mem.opp_actives)
        fields = [x for x in (mem.weather, mem.terrain, "Trick Room" if mem.trick_room else None, *sorted(mem.own_side_conditions)) if x]
        print(f"  Board: YOU[{own_s}] vs OPP[{opp_s}]" + (f" | Field: {', '.join(fields)}" if fields else ""), flush=True)
    for idx, cand in enumerate(rec.get("candidates", []), start=1):
        print(f"  #{idx} [{cand['prob']*100:5.1f}%] {cand['human']}   ({cand['command']})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list-cameras", action="store_true", help="List DirectShow cameras and exit.")
    ap.add_argument("--source", default="obs", help="Camera source: obs (OBS Virtual Camera), ugreen, auto, or index.")
    ap.add_argument("--video", type=Path, default=None, help="Replay an offline .mkv/.mp4 recording instead of a live camera.")
    ap.add_argument("--video-fps", type=float, default=1.0, help="Sampling rate (Hz) for --video offline replay.")
    ap.add_argument("--team", type=Path, default=DEFAULT_TEAM_PATH, help="Your Champions Reg M-D team Showdown export (.txt).")
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT, help="NativeSlotPolicyV2 checkpoint (.pt).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    ap.add_argument("--poll-hz", type=float, default=3.0, help="Target live perception frequency (Hz).")
    ap.add_argument("--no-web", action="store_true", help="Disable local web HUD server.")
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab.")
    ap.add_argument("--no-log", action="store_true", help="Do not write session logs/keyframes.")
    ap.add_argument("--log-dir", type=Path, default=None, help="Explicit output directory for session logs.")
    ap.add_argument("--cpu-ocr", action="store_true", help="Force EasyOCR to CPU.")
    args = ap.parse_args()

    if args.list_cameras:
        cams = list_video_devices()
        print("Available DirectShow video devices:")
        for c in cams:
            print(f"  [{c['index']}] {c['name']}")
        return 0

    own_specs, packed_team = load_own_team_from_export(args.team, DEFAULT_DEX_PATH)
    dex = json.loads(DEFAULT_DEX_PATH.read_text(encoding="utf-8"))
    print(
        f"[advisor] Loaded team ({args.team.name}): "
        + ", ".join(f"{m.species} ({m.max_hp} HP)" for m in own_specs),
        flush=True,
    )

    advisor = SwitchPolicyAdvisor(args.checkpoint, DEFAULT_DEX_PATH, device="cpu")
    model_label = f"{args.checkpoint.parent.name} ({advisor.model_sha256[:8]}, pikapro {advisor.pikapro_version})"
    print(f"[advisor] Policy ready: {model_label}", flush=True)

    perc = PerceptionModule(ocr_enabled=True, ocr_gpu=not args.cpu_ocr)
    perc.set_own_team([m.species_id for m in own_specs])
    mem = SwitchBattleMemory(own_specs, dex)

    source_name = str(args.video.name) if args.video else ""
    grabber: LatestFrameGrabber | None = None
    if args.video is None:
        cam_idx, source_name = resolve_camera_source(args.source)
        print(f"[advisor] Opening capture device [{cam_idx}] {source_name!r} @ 1920x1080...", flush=True)
        grabber = LatestFrameGrabber(int(cam_idx), source_name)

    log_dir: Path | None = None
    logger: SwitchSessionLogger | None = None
    if not args.no_log:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = args.log_dir or (DEFAULT_LOG_ROOT / stamp)
        logger = SwitchSessionLogger(log_dir, {
            "source_name": source_name,
            "video_path": str(args.video) if args.video else None,
            "team_path": str(args.team),
            "own_team": [m.species for m in own_specs],
            "checkpoint": str(args.checkpoint),
            "model_sha256": advisor.model_sha256,
            "pikapro_version": advisor.pikapro_version,
        })
        print(f"[advisor] Session journal: {log_dir}", flush=True)

    shared = SharedAdvisorState(source_name, model_label, log_dir)
    shared.update(memory=mem.to_public_dict())

    server: ThreadingHTTPServer | None = None
    if not args.no_web:
        server = start_web_server(shared, args.host, args.port)
        url = f"http://{args.host}:{args.port}"
        print(f"[advisor] Live side-monitor dashboard: {url}", flush=True)
        if not args.no_browser:
            webbrowser.open(url)

    last_rec_key: Any = None
    last_kf_state = ""
    last_rec: dict[str, Any] | None = None
    frames_processed = 0
    recs_emitted = 0

    try:
        if args.video is not None:
            cap = cv2.VideoCapture(str(args.video))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {args.video}")
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 60.0)
            step = max(1, int(round(fps / max(args.video_fps, 0.1))))
            idx = 0
            while cap.grab():
                if idx % step != 0:
                    idx += 1
                    continue
                ok, frame = cap.retrieve()
                if not ok or frame is None:
                    break
                elapsed_s = idx / fps
                st, rec, last_rec_key, last_kf_state, dt_ms = process_frame(
                    frame, elapsed_s, perc, mem, advisor, packed_team, logger, last_rec_key, last_kf_state
                )
                frames_processed += 1
                if rec is not None and rec.get("ok"):
                    last_rec = rec
                    recs_emitted += 1
                    print_recommendation(elapsed_s, mem, rec)
                shared.update(
                    signal_ok=True, signal_warning=None, ui_state=st,
                    cv_ms=dt_ms, frames_processed=frames_processed,
                    recommendation=last_rec, memory=mem.to_public_dict(),
                )
                idx += 1
            cap.release()
            print(
                f"\n[advisor] Offline replay complete: {frames_processed} frames, "
                f"{recs_emitted} recommendations, mega_used={mem.own_mega_used}, "
                f"weather={mem.weather}, terrain={mem.terrain}, opp_moves={mem.opp_revealed_moves}",
                flush=True,
            )
            return 0

        # Live capture loop
        assert grabber is not None
        start_mono = time.monotonic()
        min_interval = 1.0 / max(args.poll_hz, 0.5)
        print("[advisor] Live Switch 1.3.0 shadow loop running (Ctrl+C to stop).", flush=True)
        while True:
            loop_t0 = time.monotonic()
            frame, _ts, _count = grabber.read_latest()
            elapsed_s = loop_t0 - start_mono
            if frame is None:
                shared.update(
                    signal_ok=False,
                    signal_warning=f"Waiting for frames from {source_name!r}...",
                    ui_state="NO_SIGNAL",
                )
                time.sleep(0.25)
                continue

            # Detect blank/idle signal (Switch asleep or OBS Virtual Camera not started yet)
            if float(frame.std()) < 2.5:
                shared.update(
                    signal_ok=False,
                    signal_warning=f"Blank signal on {source_name!r}. Check Switch HDMI / click 'Start Virtual Camera' in OBS.",
                    ui_state="IDLE_SIGNAL",
                )
                shared.set_preview(frame)
                time.sleep(0.35)
                continue

            st, rec, last_rec_key, last_kf_state, dt_ms = process_frame(
                frame, elapsed_s, perc, mem, advisor, packed_team, logger, last_rec_key, last_kf_state
            )
            frames_processed += 1
            if rec is not None and rec.get("ok"):
                last_rec = rec
                recs_emitted += 1
                print_recommendation(elapsed_s, mem, rec)
            shared.update(
                signal_ok=True, signal_warning=None, ui_state=st,
                cv_ms=dt_ms, frames_processed=frames_processed,
                recommendation=last_rec, memory=mem.to_public_dict(),
            )
            shared.set_preview(frame)

            sleep_s = min_interval - (time.monotonic() - loop_t0)
            if sleep_s > 0:
                time.sleep(sleep_s)

    except KeyboardInterrupt:
        print("\n[advisor] Stopped by user.", flush=True)
        return 0
    finally:
        if grabber is not None:
            grabber.close()
        if logger is not None:
            logger.close()
        if server is not None:
            server.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
