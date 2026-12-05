"""Persistent local batched Node reference backend, isolated from helper/live.

The pool is trusted orchestration. Give actors ActorView values only. Snapshot
methods are intentionally named *_trusted and are never part of an ActorView.
"""
from __future__ import annotations

import json
import queue
import shutil
import subprocess
import threading
from pathlib import Path

from config.regulation import REGULATION
from src.doubles.selfplay.contracts import ActorView
from src.doubles.selfplay.corpus import verify_engine_manifest


class ReferencePool:
    def __init__(self, engine_root: Path, engine_manifest: Path, *, timeout: float = 60):
        self.engine = verify_engine_manifest(engine_manifest, engine_root)
        node = shutil.which("node")
        if not node:
            raise RuntimeError("Node runtime unavailable")
        bridge = Path(__file__).resolve().parents[3] / "scripts" / "selfplay_reference_bridge.js"
        self.process = subprocess.Popen([node, str(bridge), str(engine_root.resolve())],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        text=True, encoding="utf-8", bufsize=1)
        self.timeout = timeout
        self._lines: queue.Queue = queue.Queue()
        self._stderr: list[str] = []
        self._lock = threading.Lock()
        self.bytes_sent = 0
        self.bytes_received = 0
        self.batch_calls = 0
        def read_output():
            for line in self.process.stdout:
                self._lines.put(line)
            self._lines.put(None)
        def read_errors():
            for line in self.process.stderr:
                self._stderr.append(line)
                self._stderr[:] = self._stderr[-32:]
        threading.Thread(target=read_output, daemon=True).start()
        threading.Thread(target=read_errors, daemon=True).start()

    def batch(self, operations: list[dict]) -> list:
        if not operations or len(operations) > 64:
            raise ValueError("Batch needs 1..64 operations")
        with self._lock:
            raw = json.dumps({"operations": operations}, ensure_ascii=False, separators=(",", ":")) + "\n"
            self.bytes_sent += len(raw.encode())
            self.batch_calls += 1
            self.process.stdin.write(raw)
            self.process.stdin.flush()
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty:
                self.close()
                raise TimeoutError("Reference batch exceeded timeout") from None
            if line is None:
                raise RuntimeError("Reference process ended: " + "".join(self._stderr))
            self.bytes_received += len(line.encode())
            result = json.loads(line)
            if "error" in result:
                raise RuntimeError(result["error"])
            # Return each result, including failures, so successful independent
            # operations in a batch can never be silently discarded/replayed.
            return result["results"]

    def call(self, operation: dict):
        result = self.batch([operation])[0]
        if not result["ok"]:
            raise ValueError(result["error"])
        return result["result"]

    def reset(self, env_id: str, teams: list, seed: list[int], *, information_mode: str = "cts") -> list[ActorView]:
        result = self.call(self.reset_operation(env_id, teams, seed, information_mode=information_mode))
        return [ActorView.from_json(v) for v in result["views"]]

    @staticmethod
    def reset_operation(env_id: str, teams: list, seed: list[int], *, information_mode: str = "cts") -> dict:
        return {"op": "reset", "id": env_id, "config": {"format_id": REGULATION.doubles_format,
                "teams": teams, "seed": seed, "information_mode": information_mode}}

    def view(self, env_id: str, side: int) -> ActorView:
        return ActorView.from_json(self.call({"op": "view", "id": env_id, "side": side}))

    def step(self, env_id: str, choices: list) -> dict:
        return self.call({"op": "step", "id": env_id, "choices": choices})

    def advance_until_decision(self, env_id: str) -> list[ActorView]:
        return [ActorView.from_json(v) for v in self.call({"op": "advance_until_decision", "id": env_id})["views"]]

    def resolve_complete_turn(self, env_id: str, choices: list, continuation_policy, *, policy_id: str, cap: int = 32) -> dict:
        if not policy_id or not callable(continuation_policy) or cap < 1:
            raise ValueError("Explicit bounded continuation policy and identity required")
        views = self.advance_until_decision(env_id)
        if not any(v.request.data["phase"] == "move" for v in views):
            raise ValueError("Complete-turn root must be a move boundary")
        root = self.snapshot_trusted(env_id)
        turn = views[0].observation.data["turn"]
        trace, completed = [], 0
        try:
            result = self.step(env_id, choices)
            completed += result["completed_turns"]
            if not result["accepted"]:
                return {**result, "policy_id": policy_id, "continuation": trace}
            for _ in range(cap):
                views = [ActorView.from_json(v) for v in result["views"]]
                if all(v.request.data["phase"] == "terminal" for v in views) or (
                    views[0].observation.data["turn"] > turn and any(v.request.data["phase"] == "move" for v in views)
                ):
                    return {**result, "completed_turns": completed, "policy_id": policy_id, "continuation": trace}
                choices = [continuation_policy(v, i) if v.request.requires_action else None for i, v in enumerate(views)]
                entry = {"policy_id": policy_id, "choices": choices,
                         "phases": [v.request.data["phase"] for v in views]}
                result = self.step(env_id, choices)
                trace.append({**entry, "accepted": result["accepted"], "rejection": result.get("rejection")})
                completed += result["completed_turns"]
            raise ValueError("Continuation decision cap exceeded")
        except BaseException:
            self.restore_trusted(env_id, root)
            raise

    def snapshot_trusted(self, env_id: str) -> dict:
        return self.call({"op": "snapshot_trusted", "id": env_id})

    def restore_trusted(self, env_id: str, snapshot: dict) -> list[ActorView]:
        return [ActorView.from_json(v) for v in self.call({"op": "restore_trusted", "id": env_id, "snapshot": snapshot})["views"]]

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
