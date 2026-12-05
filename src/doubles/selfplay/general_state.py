"""Typed Rust roster initialization for admission development, not a battle pool.

The API deliberately has no actor step method. All training reset attempts run
the capability gate before initialization. Diagnostic initialization is named
explicitly and is never counted as a training admission or simulated boundary.
"""
from __future__ import annotations

import ctypes as C
import json
from pathlib import Path

from config.regulation import REGULATION
from .admission import STATS, TrainingCorpus, read_envelope
from .provenance import file_hash

U, I = C.c_uint32, C.c_int32


class SetInput(C.Structure):
    _fields_ = [(k, U) for k in ("species", "item", "ability", "nature", "gender", "level")] + [
        ("points", U * 6), ("ivs", U * 6), ("moves", U * 4)]


class MonState(C.Structure):
    _fields_ = [(k, U) for k in ("species", "base_species", "item", "original_item", "ability", "base_ability",
        "nature", "gender", "level")] + [(k, U * n) for k, n in
        (("points", 6), ("ivs", 6), ("moves", 4), ("pp", 4), ("max_pp", 4), ("stats", 6), ("types", 2))] + [
        ("stages", I * 7)] + [(k, U) for k in ("hp", "max_hp", "status", "status_turns", "sleep_turns", "toxic_turns",
        "protect", "stall_counter", "stall_turn", "active_turns", "attacked_this_turn", "ability_started", "item_started",
        "mega_evolved", "last_move", "damage_this_turn")]


class RosterState(C.Structure):
    _fields_ = [("mons", MonState * 12), ("active", I * 4), ("order", U * 12), ("brought", I * 12)] + [
        (k, U) for k in ("turn", "phase", "revision")] + [("mega_used", U * 2)] + [
        (k, U) for k in ("terrain", "terrain_turns", "weather", "weather_turns")]


def structure_json(value):
    if isinstance(value, C.Structure):
        return {k: structure_json(getattr(value, k)) for k, _ in value._fields_}
    if isinstance(value, C.Array):
        return [structure_json(v) for v in value]
    return value


class GeneralRosterPool:
    def __init__(self, build_path: Path, width=32):
        self.build = read_envelope(build_path, "general-roster-build-v1")
        if self.build["format_id"] != REGULATION.doubles_format:
            raise ValueError("Roster build differs from the regulation switch")
        if not isinstance(width, int) or isinstance(width, bool) or not 1 <= width <= 4096:
            raise ValueError("Invalid roster pool width")
        for row in self.build["artifacts"].values():
            if file_hash(Path(row["path"])) != row["sha256"]:
                raise ValueError("Roster build artifact changed")
        self.dex = json.loads(Path(self.build["artifacts"]["dex.json"]["path"]).read_text(encoding="utf-8"))
        self.ids = {kind: {r["id"]: r["numeric_id"] for r in self.dex[kind]} for kind in
            ("species", "moves", "items", "abilities", "natures", "types")}
        self.lib = C.CDLL(self.build["artifacts"]["roster_state.dll"]["path"])
        signatures = {"pcg_abi": ([], U), "pcg_state_size": ([], C.c_size_t), "pcg_set_size": ([], C.c_size_t),
            "pcg_new": ([C.c_size_t], C.c_void_p), "pcg_free": ([C.c_void_p], None),
            "pcg_reset": ([C.c_void_p, C.c_size_t, C.POINTER(SetInput)], U),
            "pcg_read": ([C.c_void_p, C.c_size_t, C.POINTER(RosterState)], U),
            "pcg_snapshot": ([C.c_void_p, C.c_size_t], C.c_void_p),
            "pcg_restore": ([C.c_void_p, C.c_size_t, C.c_void_p], U), "pcg_snapshot_free": ([C.c_void_p], None)}
        for name, (args, result) in signatures.items():
            fn = getattr(self.lib, name); fn.argtypes = args; fn.restype = result
        if (self.lib.pcg_abi() != 1 or self.lib.pcg_state_size() != C.sizeof(RosterState)
                or self.lib.pcg_set_size() != C.sizeof(SetInput)):
            raise ValueError("General roster ABI mismatch")
        self.width, self.snapshots = width, set()
        self.handle = self.lib.pcg_new(width)
        if not self.handle:
            raise MemoryError("Roster allocation failed")

    def _index(self, index):
        if not self.handle or not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < self.width:
            raise ValueError("Invalid index or closed roster pool")

    def initialize_diagnostic(self, index, corpus: TrainingCorpus, team_ids):
        self._index(index)
        if not isinstance(team_ids, list) or len(team_ids) != 2:
            raise ValueError("Two training team IDs required")
        if corpus.sha256 != self.build["corpus_sha256"]:
            raise ValueError("Roster corpus binding mismatch")
        runtime = [s for team_id in team_ids for s in corpus.runtime_team(team_id)]
        inputs = (SetInput * 12)()
        for out, row in zip(inputs, runtime):
            for field, kind in (("species", "species"), ("item", "items"), ("ability", "abilities"), ("nature", "natures")):
                setattr(out, field, self.ids[kind][row[field]] if row[field] else 0)
            out.gender = {"": 0, "M": 1, "F": 2, "N": 3}[row["gender"]]
            out.level = row["level"]
            out.points[:] = [row["points"][k] for k in STATS]
            out.ivs[:] = [row["ivs"][k] for k in STATS]
            out.moves[:] = [self.ids["moves"][m] for m in row["moves"]] + [0] * (4 - len(row["moves"]))
        error = self.lib.pcg_reset(self.handle, index, inputs)
        if error:
            raise ValueError(f"Atomic native roster initialization error {error}")
        return self.state_trusted(index)

    def reset_training(self, index, corpus, team_ids, gate):
        self._index(index)
        if not isinstance(team_ids, list) or len(team_ids) != 2:
            raise ValueError("Two training team IDs required")
        if corpus.sha256 != self.build["corpus_sha256"] or gate.corpus.sha256 != corpus.sha256:
            raise ValueError("Training corpus binding mismatch")
        gate.require_pool(sorted(set(team_ids)))
        # This build exports no battle transitions. Even a forged/incorrect
        # capability declaration must never reinterpret initialization as play.
        raise ValueError("General roster build has no native battle transition backend")

    def state_trusted(self, index):
        self._index(index); state = RosterState()
        if self.lib.pcg_read(self.handle, index, C.byref(state)):
            raise ValueError("Roster has not been initialized")
        return structure_json(state)

    def snapshot_trusted(self, index):
        self._index(index); snap = self.lib.pcg_snapshot(self.handle, index)
        if not snap:
            raise ValueError("Roster has not been initialized")
        self.snapshots.add(snap)
        return snap

    def restore_trusted(self, index, snapshot):
        self._index(index)
        if snapshot not in self.snapshots:
            raise ValueError("Snapshot is not owned by this roster pool")
        if self.lib.pcg_restore(self.handle, index, snapshot):
            raise ValueError("Native roster restore error")

    def free_snapshot(self, snapshot):
        if snapshot not in self.snapshots:
            raise ValueError("Snapshot is not owned by this roster pool")
        self.snapshots.remove(snapshot); self.lib.pcg_snapshot_free(snapshot)

    def close(self):
        if self.handle:
            for snapshot in list(self.snapshots):
                self.free_snapshot(snapshot)
            self.lib.pcg_free(self.handle); self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
