"""Bounded, observation-only Frida feasibility probes. Never controls the game.

Kept separate from perception/tracker/policy: extracted text is untrusted evidence,
not an authoritative battle event or proof that the command menu is ready.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import shutil
from pathlib import Path
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from typing import Any
import uuid

from src.cv_bridge.direct_observation import compact_journal_payload
from config.helper_paths import reader_metadata, working_root
from src.battle_helper.version import __version__, READER_PROTOCOL, build_identity
from config.regulation import REGULATION

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "jp.pokemon.pokemonchampions"
FRIDA_VERSION = "17.17.0"
BRIDGE_VERSION = "0.14.0"
AGENT = Path(__file__).with_name("direct_reader_agent.js")
DEFAULT_ADB = Path("C:/LDPlayer/LDPlayer14/adb.exe")
REVIEWED_BUILDS = {
    ("1.1.5", "3191"): "565c9747771e2436995b1b9ef5dd75e4184ace2ec42120396c0578a3cbb5d957",
    ("1.2.0", "3762"): "e3b3d2682b927f30f79e9c0897fff4ade6ddc0efc27c21abb57d580f7253f833",
    ("1.2.1", "3796"): "c2fc7164b5009431940fca93e6bcccca00dbb909de00f7eeb055b75a1608ab57",
}


def validate_build_metadata(version_name: str, version_code: str, digest: str | None = None) -> str:
    expected = REVIEWED_BUILDS.get((version_name, version_code))
    if expected is None:
        raise ValueError("Unreviewed Champions build; inspect metadata before running")
    if digest is not None and digest != expected:
        raise ValueError("Local metadata does not match the installed build; refresh it using the capture wrapper")
    return expected


class EvidenceJournal:
    """Serialize callback evidence; missing agent sequences invalidate the run."""

    def __init__(
        self,
        path: Path,
        battle_log: Any = None,
        *,
        compact_journal: bool = False,
        native_ids: Any = None,
        canary: Any = None,
    ):
        self._file = path.open("x", encoding="utf-8")
        self._lock = threading.Lock()
        self._battle_log = battle_log
        self._compact_journal = compact_journal
        self._native_ids = native_ids
        self._canary = canary
        self.sequence = 0
        self.agent_sequence = 0
        self.failed = False
        self.ready = False
        self.capabilities: dict[str, Any] = {}
        self.ready_sources: dict[str, Any] = {}
        self.bytes_written = 0
        self.counts: dict[str, int] = {}

    def write(self, kind: str, payload: Any = None) -> None:
        with self._lock:
            self._write(kind, payload)

    def _write(self, kind: str, payload: Any) -> None:
        if self._compact_journal:
            payload = compact_journal_payload(kind, payload)
        self.sequence += 1
        self.counts[kind] = self.counts.get(kind, 0) + 1
        now = time.monotonic_ns()
        encoded = json.dumps({
            "schema_version": 1, "sequence": self.sequence,
            "host_monotonic_ns": now,
            "host_utc": datetime.now(timezone.utc).isoformat(),
            "kind": kind, "payload": payload,
        }, ensure_ascii=False) + "\n"
        self._file.write(encoded)
        self.bytes_written += len(encoded.encode('utf-8'))
        self._file.flush()
        if self._battle_log is not None:
            self._battle_log.consume_row({
                "sequence": self.sequence,
                "host_monotonic_ns": now,
                "kind": kind,
                "payload": payload,
            })
        if self._native_ids is not None:
            self._native_ids.consume_row({
                "sequence": self.sequence,
                "host_monotonic_ns": now,
                "kind": kind,
                "payload": payload,
            })
        if self._canary is not None:
            try:
                self._canary.consume_row({
                    "sequence": self.sequence,
                    "host_monotonic_ns": now,
                    "kind": kind,
                    "payload": payload,
                })
            except (ValueError, TypeError, KeyError, AttributeError):
                pass

    def on_message(self, message: dict, data: bytes | None) -> None:
        with self._lock:
            if message.get("type") != "send" or data is not None:
                self.failed = True
                self._write("agent_error", message)
                return
            payload = message.get("payload")
            if not isinstance(payload, dict) or type(payload.get("sequence")) is not int:
                self.failed = True
                self._write("invalid_message", message)
                return
            sequence = payload["sequence"]
            if sequence != self.agent_sequence + 1:
                self.failed = True
                self._write("sequence_gap", {"expected": self.agent_sequence + 1, "actual": sequence})
            self.agent_sequence = sequence
            kind = payload.get("kind")
            if not isinstance(kind, str):
                self.failed = True
                self._write("invalid_message", message)
                return
            if kind in {"error", "overflow"}:
                self.failed = True
            if kind == "ready":
                self.ready = True
                self.capabilities = {key: value for key, value in payload.items()
                                     if key not in {"kind", "sequence", "deviceWallMs"}}
                self.ready_sources[str(payload.get('source', 'probe'))] = self.capabilities
            self._write(kind, payload)

    def close(self) -> None:
        with self._lock:
            self._file.close()
            if self._battle_log is not None:
                self._battle_log.close()
            if self._native_ids is not None:
                self._native_ids.close()
            if self._canary is not None:
                self._canary.close()


def _hidden_run_kwargs() -> dict[str, object]:
    kwargs: dict[str, object] = {
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
    }
    if os.name == "nt":
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = 0
        kwargs["startupinfo"] = startupinfo
    return kwargs


def adb_read(adb: str, serial: str, *args: str) -> str:
    completed = subprocess.run(
        [adb, "-s", serial, *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=20,
        check=True,
        **_hidden_run_kwargs(),
    )
    return completed.stdout.strip()


def bounded_call(frida: Any, seconds: float, function: Any) -> Any:
    """Bound Frida RPCs separately from the observation window."""
    cancellation = frida.Cancellable()
    timer = threading.Timer(seconds, cancellation.cancel)
    timer.daemon = True
    timer.start()
    try:
        with cancellation:
            return function()
    finally:
        timer.cancel()


def build_source(
    mode: str,
    bridge_path: Path,
    max_events: int,
    *,
    compact_text_snapshots: bool = False,
    preview_identities: bool = False,
) -> str:
    config = {
        "mode": mode,
        "maxEvents": max_events,
        "compactTextSnapshots": compact_text_snapshots,
        "previewIdentities": preview_identities,
    }
    prefix = ""
    if mode in {"memory-ui", "memory-signals", "memory-hud", "memory-battle"}:
        from src.cv_bridge.il2cpp_metadata import inspect_metadata
        metadata = inspect_metadata(reader_metadata())
        if metadata["sha256"] not in REVIEWED_BUILDS.values():
            raise ValueError("Unreviewed metadata file; memory layout reader is build-bound")
        config["metadata"] = metadata
        from src.cv_bridge.direct_ui_policy import CAPTURE_FIELDS
        config['uiFields'] = CAPTURE_FIELDS
        preview_source = AGENT.with_name("direct_preview_identity.js").read_text(encoding="utf-8") if preview_identities else ""
        return "const READER_CONFIG = " + json.dumps(config) + ";\n" + preview_source + "\n" + AGENT.with_name("direct_reader_memory.js").read_text(encoding="utf-8")
    if mode in {"discover", "text"}:
        metadata = json.loads((bridge_path.parent.parent / "package.json").read_text(encoding="utf-8"))
        if metadata.get("version") != BRIDGE_VERSION:
            raise ValueError(f"Expected IL2CPP bridge {BRIDGE_VERSION}")
        prefix = bridge_path.read_text(encoding="utf-8") + "\n"
    return prefix + "\nconst READER_CONFIG = " + json.dumps(config) + ";\n" + AGENT.read_text(encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    if getattr(args, "preview_identities", False) and args.mode != "memory-battle":
        raise ValueError("preview-identities requires memory-battle mode")
    helper_only = bool(getattr(args, "helper_only", False))
    owner_pid = getattr(args, "owner_pid", None)
    if owner_pid is not None and owner_pid <= 0:
        raise ValueError("owner-pid must be positive")
    recorded_format = str(getattr(args, "recorded_format", "unknown"))
    if recorded_format not in {"unknown", "singles", "doubles"}:
        raise ValueError("recorded-format must be unknown, singles, or doubles")
    if helper_only and args.mode != "memory-battle":
        raise ValueError("helper-only requires memory-battle mode")
    if helper_only and (args.record_screens or getattr(args, "raw_journal", False)):
        raise ValueError("helper-only cannot be combined with record-screens or raw-journal")
    diagnostics = args.mode == "memory-battle" and not helper_only
    duration_limit = 4 * 60 * 60 if args.mode == 'memory-battle' else 900
    if not math.isfinite(args.seconds) or not 1 <= args.seconds <= duration_limit:
        raise ValueError(f"seconds must be finite and between 1 and {duration_limit}")
    screen_interval = getattr(args, 'screen_interval', 1.0)
    max_recording_mb = getattr(args, 'max_recording_mb', 4096)
    if not math.isfinite(screen_interval) or not 0.5 <= screen_interval <= 10:
        raise ValueError('screen-interval must be between 0.5 and 10 seconds')
    if not 64 <= max_recording_mb <= 20480:
        raise ValueError('max-recording-mb must be between 64 and 20480')
    max_events_limit = 500000 if args.mode == 'memory-battle' else 100000
    if not 1 <= args.max_events <= max_events_limit:
        raise ValueError(f"max-events must be between 1 and {max_events_limit}")
    # Fetch only metadata for the exact target package, not other applications.
    package_dump = adb_read(args.adb, args.serial, "shell", "dumpsys", "package", PACKAGE)
    version_lines = [line.strip() for line in package_dump.splitlines()
                     if "versionName=" in line or "versionCode=" in line or "primaryCpuAbi=" in line]
    version_name = next((line.split('=', 1)[1] for line in version_lines if line.startswith('versionName=')), '')
    version_code = next((line.split()[0].split('=', 1)[1] for line in version_lines if line.startswith('versionCode=')), '')
    validate_build_metadata(version_name, version_code)
    if args.mode in {"memory-ui", "memory-signals", "memory-hud", "memory-battle"}:
        metadata_hash = hashlib.sha256(reader_metadata().read_bytes()).hexdigest()
        validate_build_metadata(version_name, version_code, metadata_hash)
    pids = adb_read(args.adb, args.serial, "shell", "pidof", PACKAGE).split()
    if len(pids) != 1 or not pids[0].isdigit():
        raise ValueError("Champions must already be running with one unambiguous PID")
    compact_journal = (
        args.mode == "memory-battle"
        and not bool(args.record_screens)
        and not bool(getattr(args, "raw_journal", False))
    )
    source = build_source(
        args.mode,
        args.bridge,
        args.max_events,
        compact_text_snapshots=compact_journal,
        preview_identities=bool(getattr(args, "preview_identities", False)),
    )
    sys.path.insert(0, str(ROOT / "vendor" / "direct_reader" / "python"))
    frida = importlib.import_module("frida")
    if frida.__version__ != FRIDA_VERSION:
        raise ValueError(f"Expected Frida {FRIDA_VERSION}; found {frida.__version__}")
    output = args.output or working_root() / "logs" / "direct_reader" / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8])
    output.mkdir(parents=True, exist_ok=False)
    session_id = uuid.uuid4().hex
    capture_started_ns = time.monotonic_ns()
    manifest = {
        "schema_version": 1, "session_id": session_id, "mode": args.mode,
        "package": PACKAGE, "package_metadata": version_lines, "pid": int(pids[0]),
        "serial": args.serial, "realm": args.realm, "seconds": args.seconds,
        "record_screens": args.record_screens, "max_events": args.max_events,
        "adb": str(args.adb), "screen_interval_seconds": screen_interval,
        "max_recording_mb": max_recording_mb, "timestamps_atomic": False,
        "frida_version": FRIDA_VERSION, "bridge_version": BRIDGE_VERSION if args.mode in {"discover", "text"} else None,
        "recorder_version": BRIDGE_VERSION,
        "agent_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "control_enabled": False, "state_authority": False,
        "helper_only": helper_only,
        "preview_identities": bool(getattr(args, "preview_identities", False)),
        "reader_pid": os.getpid(),
        "owner_pid": owner_pid,
        "helper_version": __version__, "helper_build": build_identity(),
        "format_id": (
            REGULATION.singles_format if recorded_format == "singles"
            else REGULATION.doubles_format if recorded_format == "doubles"
            else None
        ),
        "format_basis": "operator_annotation" if recorded_format != "unknown" else "unverified",
        "helper_reader_protocol": READER_PROTOCOL,
        "battle_log": diagnostics,
        "battle_archive": "battle.pcb.jsonl.gz" if diagnostics else None,
        "battle_transcript": "battle.txt" if diagnostics else None,
        "compact_journal": compact_journal,
        "a6_canary": diagnostics,
        "native_ids": diagnostics,
        "taps_enabled": False,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if diagnostics:
        (output / 'capture_source.js').write_text(source, encoding='utf-8')
    print(json.dumps({"status": "initializing", "output": str(output),
                      "stop_file": str(output / "stop.request")}), flush=True)
    if diagnostics:
        from src.cv_bridge.direct_battle_log import DirectBattleLogWriter
        from src.cv_bridge.direct_live_canary import DirectLiveCanary
        from src.cv_bridge.direct_native_ids import DirectNativeIdInventory

    journal = EvidenceJournal(
        output / "events.jsonl",
        battle_log=(
            DirectBattleLogWriter(
                output / "battle.pcb.jsonl",
                output / "battle.txt",
                session_id=session_id,
                source_epoch=session_id,
                recorded_format=recorded_format,
                game_version=version_name,
                build=version_code,
                producer_version=BRIDGE_VERSION,
                producer_revision=None,
                agent_sha256=manifest["agent_sha256"],
                capture_started_ns=capture_started_ns,
                compress_on_close=True,
                remove_uncompressed=True,
            )
            if diagnostics else None
        ),
        compact_journal=compact_journal,
        native_ids=(
            DirectNativeIdInventory(
                output / "native_ids.jsonl",
                output / "native_id_review.json",
                output / "unnamed_volatiles.jsonl",
            )
            if diagnostics else None
        ),
        canary=(
            DirectLiveCanary(output / "a6_canary.jsonl")
            if diagnostics else None
        ),
    )
    stop = threading.Event()
    closing = threading.Event()
    session = script = None
    result = 1
    capture_thread = None
    frame_bytes = 0

    def record_screens():
        nonlocal frame_bytes
        frames = output / "frames"
        frames.mkdir()
        index = 0
        while not stop.is_set():
            started = time.monotonic_ns()
            try:
                captured = subprocess.run(
                    [args.adb, "-s", args.serial, "exec-out", "screencap", "-p"],
                    capture_output=True, timeout=5, check=True,
                    **_hidden_run_kwargs(),
                ).stdout
                if not captured.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Invalid screenshot PNG")
                index += 1
                path = frames / f"{index:06d}.png"
                path.write_bytes(captured)
                frame_bytes += len(captured)
                journal.write("reference_frame", {"file": str(path.relative_to(output)),
                    "capture_started_ns": started, "capture_finished_ns": time.monotonic_ns()})
            except Exception as exc:
                journal.write("reference_frame_error", {"message": str(exc)})
            stop.wait(max(0, screen_interval - (time.monotonic_ns() - started) / 1e9))

    def on_message(message, data):
        journal.on_message(message, data)
        if message.get("type") == "send" and isinstance(message.get("payload"), dict) and message["payload"].get("kind") == "ready":
            print(json.dumps({"status": "ready", "output": str(output), "capabilities": journal.capabilities}), flush=True)

    def detached(reason, crash=None):
        journal.write("detached", {"reason": reason, "crash": str(crash) if crash else None,
                                    "expected": closing.is_set()})
        if not closing.is_set():
            journal.failed = True
        stop.set()

    try:
        device = frida.get_device(args.serial, timeout=5)
        journal.write("attach_requested", {"pid": int(pids[0]), "realm": args.realm})
        session = bounded_call(frida, 20, lambda: device.attach(int(pids[0]), realm=args.realm))
        session.on("detached", detached)
        script = bounded_call(frida, 10, lambda: session.create_script(source, name="champions-observer", runtime="qjs"))
        script.on("message", on_message)
        bounded_call(frida, 10, script.load)
        if args.record_screens:
            capture_thread = threading.Thread(target=record_screens, name="direct-reader-reference", daemon=True)
            capture_thread.start()
        deadline = time.monotonic() + args.seconds
        next_storage_check = 0
        if owner_pid is not None:
            from src.battle_helper.live_session import _pid_is_alive
        while time.monotonic() < deadline and not stop.is_set() and not journal.failed:
            if owner_pid is not None:
                if not _pid_is_alive(owner_pid):
                    journal.write("owner_exited", {"owner_pid": owner_pid})
                    break
            if time.monotonic() >= next_storage_check:
                next_storage_check = time.monotonic() + 2
                recording_bytes = frame_bytes + journal.bytes_written
                recording_limit_bytes = max_recording_mb * 1024 * 1024
                free_bytes = shutil.disk_usage(output).free
                minimum_free_bytes = 256 * 1024 * 1024
                if recording_bytes >= recording_limit_bytes or free_bytes < minimum_free_bytes:
                    journal.write('storage_limit', {
                        'reason': ('recording_size' if recording_bytes >= recording_limit_bytes
                                   else 'low_disk_space'),
                        'frame_bytes': frame_bytes, 'journal_bytes': journal.bytes_written,
                        'free_bytes': free_bytes, 'minimum_free_bytes': minimum_free_bytes,
                        'recording_limit_bytes': recording_limit_bytes,
                    })
                    journal.failed = True
                    break
            if (output / "stop.request").exists():
                journal.write("operator_stop")
                break
            stop.wait(min(0.2, max(0, deadline - time.monotonic())))
        result = 0 if journal.ready and not journal.failed else 1
    except KeyboardInterrupt:
        journal.write("interrupted")
        result = 130
    except Exception as exc:
        journal.failed = True
        journal.write("host_error", {"type": type(exc).__name__, "message": str(exc)})
    finally:
        closing.set()
        stop.set()
        if capture_thread is not None:
            capture_thread.join(timeout=7)
            if capture_thread.is_alive():
                journal.failed = True
                journal.write("cleanup_error", {"operation": "reference_capture_join"})
        for resource, operation in [(script, "unload"), (session, "detach")]:
            if resource is not None:
                try:
                    bounded_call(frida, 5, getattr(resource, operation))
                except Exception as exc:
                    journal.failed = True
                    journal.write("cleanup_error", {"operation": operation, "message": str(exc)})
        if journal.failed:
            result = 1
        summary = {"ready": journal.ready, "failed": journal.failed,
                   "exit_code": result, "counts": dict(journal.counts),
                   "capabilities": journal.capabilities,
                   "ready_sources": journal.ready_sources,
                   "state_authority": False,
                   "note": "Ready means probe initialized, not battle coverage or verified command readiness."}
        journal.write("finished", summary)
        journal.close()
        if helper_only:
            from src.battle_helper.recording_archive import archive_finished_journal
            archive_finished_journal(output)
        (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(output), **summary}, indent=2))
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adb", default=str(DEFAULT_ADB))
    parser.add_argument("--serial", default="emulator-5554")
    parser.add_argument("--mode", choices=["modules", "memory-text", "memory-ui", "memory-signals", "memory-hud", "memory-battle", "discover", "text"], default="modules")
    parser.add_argument('--screen-interval', type=float, default=1.0)
    parser.add_argument('--max-recording-mb', type=int, default=4096)
    parser.add_argument("--realm", choices=["native", "emulated"], default="native")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--max-events", type=int, default=10000)
    parser.add_argument("--owner-pid", type=int, help="Stop this helper-owned reader when its helper exits")
    parser.add_argument("--recorded-format", choices=["unknown", "singles", "doubles"], default="unknown",
                        help="Operator label for the archive only; does not select the live tracker")
    parser.add_argument("--record-screens", action="store_true", help="Optional 1 Hz reference PNGs. Default off; memory-battle already writes battle.pcb.jsonl.gz and battle.txt")
    parser.add_argument(
        "--helper-only", action="store_true",
        help="Lean memory-battle feed: keep the guarded journal; skip archive, native-ID and policy-canary sidecars",
    )
    parser.add_argument(
        "--raw-journal",
        action="store_true",
        help="Keep full Frida graphs and 1 Hz text snapshots. Implied by --record-screens.",
    )
    parser.add_argument("--preview-identities", action="store_true",
                        help="Record guarded preview species/form candidates for review; no unreviewed form promotion")
    parser.add_argument("--bridge", type=Path, default=ROOT / "vendor/direct_reader/package/dist/index.js")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError, subprocess.SubprocessError, ImportError) as exc:
        parser.exit(2, f"Preflight failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
