"""Bounded offline P2-to-compact adapter used only for P3 differential evidence."""
from __future__ import annotations

import ctypes
import json
from pathlib import Path
import queue
import subprocess
import threading

from config.regulation import REGULATION
from src.doubles.selfplay.provenance import file_hash

ROOT = Path(__file__).resolve().parents[3]


def native_core(pool, index):
    core = pool.core_trusted(index)
    def convert(value):
        return [convert(v) for v in value] if isinstance(value, ctypes.Array) else value
    return {k: convert(getattr(core, k)) for k, _ in core._fields_ if k != "seed"}


def difference(left, right, path="root"):
    """Return the first concrete mismatch, preserving full evidence separately."""
    if type(left) is not type(right):
        return f"{path}: type {type(left).__name__} != {type(right).__name__}"
    if isinstance(left, dict):
        if left.keys() != right.keys():
            return f"{path}: keys {list(left)} != {list(right)}"
        for k in left:
            found = difference(left[k], right[k], f"{path}.{k}")
            if found:
                return found
    elif isinstance(left, list):
        if len(left) != len(right):
            return f"{path}: length {len(left)} != {len(right)}"
        for k, (a, b) in enumerate(zip(left, right)):
            found = difference(a, b, f"{path}[{k}]")
            if found:
                return found
    elif left != right:
        return f"{path}: {left} != {right}"
    return None


def compare(pool, index, result):
    views = [v.as_json() for v in pool.views(index)]
    expected = result["views"]
    for view in views + expected:
        view["pairs"].sort()
    found = difference(views, expected)
    core = native_core(pool, index)
    oracle = dict(result["core"])
    pending = oracle.pop("queue")
    # Terminal queues cannot execute. Nonterminal pending work is rejected,
    # never silently treated as an empty native queue.
    expected_pending=[{"choice":"start","pokemon":None}] if core["phase"]==0 else []
    if pending != expected_pending and core["phase"] != 3:
        found = found or f"Unsupported pending oracle queue: {pending}"
    return found or difference(core, oracle)


class FastOracle:
    def __init__(self, pool, *, timeout=60):
        self.timeout = timeout
        self.queue = queue.Queue()
        recipe = json.loads(Path(pool.build["artifacts"]["resolved-config.json"]["path"]).read_text())
        self.args = ["node", str(ROOT / "scripts/selfplay_fast_oracle.js"),
                     str(ROOT / recipe["engine_root"]), pool.build["artifacts"]["dex.json"]["path"]]
        self.process = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE, text=True, encoding="utf-8")
        self.errors = []
        def read():
            for line in self.process.stdout:
                self.queue.put(line)
            self.queue.put(None)
        def stderr():
            for line in self.process.stderr:
                self.errors.append(line)
        threading.Thread(target=read, daemon=True).start()
        threading.Thread(target=stderr, daemon=True).start()

    def batch(self, operations):
        if not operations or len(operations) > 64:
            raise ValueError("Oracle batches require 1..64 operations")
        self.process.stdin.write(json.dumps({"operations": operations}) + "\n")
        self.process.stdin.flush()
        try:
            line = self.queue.get(timeout=self.timeout)
        except queue.Empty:
            self.close()
            raise TimeoutError("Bounded P3 oracle call expired") from None
        if line is None:
            raise RuntimeError("P3 oracle exited: " + "".join(self.errors[-10:]))
        response = json.loads(line)
        if "error" in response:
            raise ValueError(response["error"])
        results = response["results"]
        if len(results) != len(operations):
            raise ValueError("Oracle response count mismatch")
        for result in results:
            if not result["ok"]:
                raise RuntimeError(result["error"])
        return [r["result"] for r in results]

    def reset_op(self, index, teams, seed, mode="cts", *, audit=True):
        return {"op": "reset", "id": str(index), "chance_seed": seed, "audit": audit,
                "config": {"format_id": REGULATION.doubles_format, "teams": teams,
                           "seed": [seed & 65535, seed >> 16, 3, 4], "information_mode": mode}}

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
        self.process.wait(timeout=10)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            stream.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
