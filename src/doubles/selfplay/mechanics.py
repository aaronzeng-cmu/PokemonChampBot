"""Trusted, prepared native P3b rules. This API cannot simulate a battle.

Modifiers and eligible redirect handlers are inputs from a future dispatcher.
Status/volatile effects are proposals, requiring lifecycle/event validation.
The independent pinned oracle is used only by verification scripts, never here.
"""
from __future__ import annotations
import ctypes as C
import json
from pathlib import Path

from config.regulation import REGULATION
from .admission import read_envelope
from .general_state import structure_json
from .provenance import file_hash

U, I = C.c_uint32, C.c_int32


class Action(C.Structure):
    _fields_ = [("id", U), ("order", U)] + [(k, I) for k in ("priority", "speed", "sub_order", "effect_order")]


class OrderInput(C.Structure):
    _fields_ = [("count", U), ("actions", Action * 4), ("draws", U * 3)]


class OrderOutput(C.Structure):
    _fields_ = [("ids", U * 4), ("count", U), ("draws_used", U)]


class TargetInput(C.Structure):
    _fields_ = [("source", U), ("kind", U), ("target_loc", I), ("alive", U * 4), ("draw", U),
        ("tracks_target", U), ("original_target", I), ("redirects", I * 4)]


class TargetOutput(C.Structure):
    _fields_ = [("slots", I * 4)] + [(k, U) for k in ("count", "spread", "draws_used", "redirected")]


class DamageInput(C.Structure):
    _fields_ = [(k, U) for k in ("move_id", "level", "attack", "defense")] + [
        ("attack_stage", I), ("defense_stage", I), ("attacker_types", U * 2), ("defender_types", U * 2)] + [
        (k, U) for k in ("weight_hg", "burn", "critical", "roll", "spread", "move_type", "bp_modifier",
            "attack_modifier", "defense_modifier", "weather_modifier", "stab_modifier", "final_modifier",
            "ignore_type_immunity", "ignore_burn", "effect_block")]


class DamageOutput(C.Structure):
    _fields_ = [(k, U) for k in ("damage", "base_power", "attack", "defense")] + [("type_mod", I), ("immune", U)]


class AccuracyInput(C.Structure):
    _fields_ = [("move_id", U), ("accuracy_stage", I), ("evasion_stage", I)] + [
        (k, U) for k in ("draw", "force_hit", "pre_modifier", "post_accuracy", "post_override")]


class AccuracyOutput(C.Structure):
    _fields_ = [(k, U) for k in ("accuracy", "hit", "draws_used")]


class EffectInput(C.Structure):
    _fields_ = [("move_id", U), ("secondary", U), ("draw", U), ("stages", I * 7), ("self_stages", I * 7), ("blocked", U)]


class EffectOutput(C.Structure):
    _fields_ = [("stages", I * 7), ("self_stages", I * 7)] + [(k, U) for k in ("status", "flinch", "triggered", "draws_used")]


class HpInput(C.Structure):
    _fields_ = [(k, U) for k in ("move_id", "healing", "hp", "max_hp", "damage_dealt", "blocked")]


class HpOutput(C.Structure):
    _fields_ = [(k, U) for k in ("hp", "requested", "actual")]


KERNELS = {"order": (OrderInput, OrderOutput), "targets": (TargetInput, TargetOutput), "damage": (DamageInput, DamageOutput),
    "accuracy": (AccuracyInput, AccuracyOutput), "effects": (EffectInput, EffectOutput), "hp": (HpInput, HpOutput)}


def _fill(structure, values):
    """Strict conversion: ctypes silently wraps ints; that is not validation."""
    fields = dict(structure._fields_)
    if not isinstance(values, dict) or set(values) - fields.keys():
        raise ValueError("Unknown input fields")
    for key, value in values.items():
        typ = fields[key]
        if issubclass(typ, C.Array):
            if not isinstance(value, list) or len(value) != typ._length_:
                raise ValueError("Wrong array shape: " + key)
            dest = getattr(structure, key)
            for n, element in enumerate(value):
                if issubclass(typ._type_, C.Structure):
                    _fill(dest[n], element)
                else:
                    dest[n] = _integer(typ._type_, element)
        else:
            setattr(structure, key, _integer(typ, value))
    return structure


def _integer(typ, value):
    lo, hi = (0, 2**32-1) if typ is U else (-2**31, 2**31-1)
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError("Integer outside ABI range")
    return value


class PreparedMechanics:
    def __init__(self, build_path: Path):
        self.build = read_envelope(build_path, "prepared-mechanics-build-v1")
        if self.build["format_id"] != REGULATION.doubles_format or self.build["transition_backend"] != "prepared-kernels-only":
            raise ValueError("Mechanics regulation/backend mismatch")
        for row in self.build["artifacts"].values():
            if file_hash(Path(row["path"])) != row["sha256"]:
                raise ValueError("Mechanics artifact changed")
        self.dex = json.loads(Path(self.build["artifacts"]["dex.json"]["path"]).read_text(encoding="utf-8"))
        self.contract = json.loads(Path(self.build["artifacts"]["mechanics-contract.json"]["path"]).read_text(encoding="utf-8"))
        self.ids = {kind: {r["id"]: r["numeric_id"] for r in self.dex[kind]} for kind in ("moves", "types")}
        self.lib = C.CDLL(self.build["artifacts"]["mechanics.dll"]["path"])
        self.lib.pm_abi.argtypes = []; self.lib.pm_abi.restype = U
        self.lib.pm_size.argtypes = [U]; self.lib.pm_size.restype = C.c_size_t
        if self.lib.pm_abi() != 1:
            raise ValueError("Mechanics ABI mismatch")
        for n, (kind, (source, result)) in enumerate(KERNELS.items()):
            fn = getattr(self.lib, "pm_" + kind); fn.argtypes = [C.POINTER(source), C.POINTER(result)]; fn.restype = U
            if self.lib.pm_size(n*2) != C.sizeof(source) or self.lib.pm_size(n*2+1) != C.sizeof(result):
                raise ValueError("Mechanics structure size mismatch")
        self.lib.pm_chance.argtypes = [U]*6; self.lib.pm_chance.restype = U
        self.lib.pm_critical.argtypes = [U, U]; self.lib.pm_critical.restype = U

    def evaluate(self, kind, values):
        if kind not in KERNELS:
            raise ValueError("Unknown kernel")
        source, result = KERNELS[kind]
        inputs = _fill(source(), values); out = result()
        code = getattr(self.lib, "pm_" + kind)(C.byref(inputs), C.byref(out))
        if code:
            raise ValueError(f"Native {kind} error {code}; output unchanged")
        return structure_json(out)

    def chance(self, seed, turn, source, target, purpose, occurrence):
        return self.lib.pm_chance(*[_integer(U, v) for v in (seed, turn, source, target, purpose, occurrence)])

    def critical(self, word, ratio):
        result = self.lib.pm_critical(_integer(U, word), _integer(U, ratio))
        if result > 1:
            raise ValueError("Invalid critical ratio")
        return result
