"""Trusted diagnostic native turns. No actor observations or training reset."""
from __future__ import annotations
import ctypes as C
import json
from pathlib import Path

from config.regulation import REGULATION
from .admission import STATS,read_envelope
from .general_state import SetInput,RosterState,structure_json
from .provenance import file_hash

U,I=C.c_uint32,C.c_int32


class TurnChoice(C.Structure):
    _fields_=[("slot",U),("target",I),("flags",U)]


class DiagnosticPatch(C.Structure):
    _fields_=[("uid",U),("hp",U),("status",U),("status_time",U),("stages",I*7),("pp",U*4)]+[(k,U) for k in ("active_move_actions","stall_counter","stall_duration")]


class DispatchEvent(C.Structure):
    _fields_=[("kind",U),("source",I),("target",I),("value",I),("detail",U)]


class DispatchState(C.Structure):
    _fields_=[("roster",RosterState),("active_move_actions",U*12),("flinch",U*12),
        ("seed",U),("draw_counter",U),("terrain_source",I),("finished_turns",U),("action_order",I*4),("action_count",U)]


def checked(value,signed=False):
    low,high=(-(1<<31),(1<<31)-1) if signed else (0,(1<<32)-1)
    if type(value) is not int or not low<=value<=high:
        raise ValueError("Expected an exact ABI integer")
    return value


class DiagnosticDispatchPool:
    def __init__(self,build_path:Path,width=1):
        self.build=read_envelope(build_path,"diagnostic-dispatch-build-v1")
        if self.build["format_id"]!=REGULATION.doubles_format or self.build["transition_backend"]!="diagnostic-native-turns" or self.build["native_training_teams_admitted"]!=0:
            raise ValueError("Incompatible diagnostic build")
        for row in self.build["artifacts"].values():
            if file_hash(Path(row["path"]))!=row["sha256"]: raise ValueError("Diagnostic artifact changed")
        self.width=checked(width)
        if not 1<=width<=4096: raise ValueError("Invalid diagnostic pool width")
        self.dex=json.loads(Path(self.build["artifacts"]["dex.json"]["path"]).read_text())
        self.cohort=json.loads(Path(self.build["artifacts"]["cohort.json"]["path"]).read_text())
        self.ids={k:{r["id"]:r["numeric_id"] for r in self.dex[k]} for k in ("species","items","abilities","natures","moves","types")}
        self.lib=C.CDLL(self.build["artifacts"]["dispatch.dll"]["path"])
        signatures={"pd_abi":([],U),"pd_size":([U],C.c_size_t),"pd_new":([C.c_size_t],C.c_void_p),"pd_free":([C.c_void_p],None),
            "pd_reset":([C.c_void_p,C.c_size_t,C.POINTER(SetInput),C.POINTER(U),U],U),"pd_read":([C.c_void_p,C.c_size_t,C.POINTER(DispatchState)],U),
            "pd_patch":([C.c_void_p,C.c_size_t,C.POINTER(DiagnosticPatch)],U),"pd_turn":([C.c_void_p,C.c_size_t,C.POINTER(TurnChoice),U],U),
            "pd_history_len":([C.c_void_p,C.c_size_t],C.c_size_t),"pd_history":([C.c_void_p,C.c_size_t,C.POINTER(DispatchEvent),C.c_size_t],U),
            "pd_snapshot":([C.c_void_p,C.c_size_t],C.c_void_p),"pd_restore":([C.c_void_p,C.c_size_t,C.c_void_p],U),"pd_snapshot_free":([C.c_void_p],None)}
        for name,(args,result) in signatures.items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=result
        if self.lib.pd_abi()!=1 or any(self.lib.pd_size(n)!=C.sizeof(t) for n,t in enumerate((DispatchState,TurnChoice,DiagnosticPatch,DispatchEvent))):
            raise ValueError("Diagnostic ABI mismatch")
        self.handle=self.lib.pd_new(width);self.snapshots=set()
        if not self.handle: raise MemoryError("Diagnostic allocation failed")

    def _index(self,index):
        if not self.handle or type(index) is not int or not 0<=index<self.width: raise ValueError("Invalid or closed diagnostic index")

    @staticmethod
    def _error(code):
        if code: raise ValueError(f"Atomic native diagnostic rejection {code}")

    def reset_diagnostic(self,index,bring,seed):
        self._index(index)
        if not isinstance(bring,list) or len(bring)!=8: raise ValueError("Two ordered bring-four selections required")
        bs=(U*8)(*[checked(v) for v in bring]);inputs=(SetInput*12)()
        for out,row in zip(inputs,[s for t in self.cohort["teams"] for s in t["runtime"]]):
            for field,kind in (("species","species"),("item","items"),("ability","abilities"),("nature","natures")):
                setattr(out,field,self.ids[kind][row[field]] if row[field] else 0)
            out.gender={"":0,"M":1,"F":2,"N":3}[row["gender"]];out.level=row["level"]
            out.points[:]=[row["points"][s] for s in STATS];out.ivs[:]=[row["ivs"][s] for s in STATS]
            out.moves[:]=[self.ids["moves"][m] for m in row["moves"]]
        self._error(self.lib.pd_reset(self.handle,index,inputs,bs,checked(seed)))
        return self.state_trusted(index)

    def patch_diagnostic(self,index,**fields):
        self._index(index)
        if set(fields)!={k for k,_ in DiagnosticPatch._fields_}: raise ValueError("Complete diagnostic patch required")
        patch=DiagnosticPatch()
        for k,_ in DiagnosticPatch._fields_:
            value=fields[k]
            if k in ("stages","pp"):
                n=7 if k=="stages" else 4
                if not isinstance(value,list) or len(value)!=n: raise ValueError("Invalid patch vector")
                getattr(patch,k)[:]=[checked(v,k=="stages") for v in value]
            else: setattr(patch,k,checked(value))
        self._error(self.lib.pd_patch(self.handle,index,C.byref(patch)))

    def turn_diagnostic(self,index,choices,revision):
        self._index(index)
        if not isinstance(choices,list) or len(choices)!=4: raise ValueError("Four complete diagnostic move choices required")
        cs=(TurnChoice*4)()
        for out,row in zip(cs,choices):
            if not isinstance(row,dict) or set(row)!={"slot","target","flags"}: raise ValueError("Invalid diagnostic choice fields")
            out.slot=checked(row["slot"]);out.target=checked(row["target"],True);out.flags=checked(row["flags"])
        self._error(self.lib.pd_turn(self.handle,index,cs,checked(revision)))
        return self.state_trusted(index)

    def state_trusted(self,index):
        self._index(index);state=DispatchState();self._error(self.lib.pd_read(self.handle,index,C.byref(state)))
        return structure_json(state)

    def history_trusted(self,index):
        self._index(index);n=self.lib.pd_history_len(self.handle,index);rows=(DispatchEvent*max(n,1))()
        self._error(self.lib.pd_history(self.handle,index,rows,len(rows)));return [structure_json(row) for row in rows[:n]]

    def snapshot_trusted(self,index):
        self._index(index);snap=self.lib.pd_snapshot(self.handle,index)
        if not snap: raise ValueError("Diagnostic state absent")
        self.snapshots.add(snap);return snap

    def restore_trusted(self,index,snap):
        self._index(index)
        if snap not in self.snapshots: raise ValueError("Snapshot is not owned by this pool")
        self._error(self.lib.pd_restore(self.handle,index,snap))

    def free_snapshot(self,snap):
        if snap not in self.snapshots: raise ValueError("Snapshot is not owned by this pool")
        self.snapshots.remove(snap);self.lib.pd_snapshot_free(snap)

    def reset_training(self,*args,**kwargs):
        raise ValueError("Diagnostic turns provide no training admission or actor API")

    def close(self):
        if self.handle:
            for snap in list(self.snapshots): self.free_snapshot(snap)
            self.lib.pd_free(self.handle);self.handle=None

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
