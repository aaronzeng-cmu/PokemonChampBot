"""Rust batch bindings and detached compact actor DTOs for a restricted P3 slice.

Native transitions never call Python. This compact protocol also has an oracle
adapter; it is versioned separately from the complete P2 JSON observation DTO.
"""
from __future__ import annotations

import ctypes as C
from dataclasses import dataclass
import itertools
import json
from pathlib import Path
import random

import numpy as np

from config.regulation import REGULATION
from src.doubles.selfplay.provenance import file_hash, digest

U = C.c_uint32
P = C.POINTER(U)
NONE = 99
PREVIEW_ORDERS = np.array(list(itertools.permutations(range(6), 4)), dtype=np.int32)


class Core(C.Structure):
    _fields_ = [(x,U) for x in ("seed","turn","revision","phase","winner","mode")] + [
        ("mons",(U*9)*12),("active",U*4),("order",U*12),("seen_map",U*12),("seen_count",U*2),
        ("public",(C.c_int32*5)*12),("protect",U*12),("boundaries",U),("completed_turns",U),("decisions",U)]


@dataclass(frozen=True)
class CompactActorView:
    observation: dict[str, np.ndarray]
    phase: str
    revision: int
    pairs: np.ndarray
    schema: str = "compact-doubles-v1"

    @property
    def requires_action(self):
        return self.phase not in ("wait", "terminal")

    def choose(self, rng: random.Random):
        if not self.requires_action:
            return None
        if self.phase == "preview":
            return {"decision_id": str(self.revision), "order": [f"r{i}" for i in rng.choice(PREVIEW_ORDERS)]}
        a,b = rng.choice(self.pairs)
        return {"decision_id": str(self.revision), "codes": [int(a),int(b)]}

    def as_json(self):
        return {"schema":self.schema,"phase":self.phase,"revision":self.revision,
                "pairs":self.pairs.tolist(),"observation":{k:v.tolist() for k,v in self.observation.items()}}


class FastPool:
    def __init__(self, build_manifest: Path, width=32):
        manifest = json.loads(Path(build_manifest).read_text())
        if digest({k:v for k,v in manifest.items() if k!="manifest_sha256"}) != manifest["manifest_sha256"]:
            raise ValueError("Build envelope changed")
        if manifest["format_id"] != REGULATION.doubles_format:
            raise ValueError("Fast build differs from the regulation switch")
        for row in manifest["artifacts"].values():
            if file_hash(Path(row["path"])) != row["sha256"]:
                raise ValueError("Fast build artifact changed")
        if not isinstance(width,int) or isinstance(width,bool) or not 1 <= width <= 4096:
            raise ValueError("Bad native pool width")
        self.build = manifest
        self.dex = json.loads(Path(manifest["artifacts"]["dex.json"]["path"]).read_text())
        self.lib = C.CDLL(manifest["artifacts"]["selfplay_fast.dll"]["path"])
        signatures = {
            "pcb_abi":([],U),"pcb_core_size":([],C.c_size_t),"pcb_new":([C.c_size_t],C.c_void_p),
            "pcb_free":([C.c_void_p],None),"pcb_reset":([C.c_void_p,C.c_size_t,P,U,U],U),
            "pcb_step_batch":([C.c_void_p,P,P,C.c_size_t,P],U),"pcb_core":([C.c_void_p,C.c_size_t,C.POINTER(Core)],U),
            "pcb_pairs":([C.c_void_p,C.c_size_t,C.c_size_t,P],C.c_int32),
            "pcb_events":([C.c_void_p,C.c_size_t,C.c_size_t,C.c_void_p,C.c_size_t],C.c_size_t),
            "pcb_snapshot":([C.c_void_p,C.c_size_t],C.c_void_p),"pcb_restore":([C.c_void_p,C.c_size_t,C.c_void_p],U),
            "pcb_snapshot_free":([C.c_void_p],None),"pcb_chance":([U,U,U,U],U)}
        for name,(args,result) in signatures.items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=result
        if self.lib.pcb_abi()!=1 or self.lib.pcb_core_size()!=C.sizeof(Core):
            raise ValueError("Native ABI mismatch")
        self.width=width; self.handle=self.lib.pcb_new(width);self.initialized=set();self.snapshots=set()
        if not self.handle:
            raise MemoryError("Native allocation failed")

    def index(self, index):
        if not self.handle or not isinstance(index,int) or isinstance(index,bool) or not 0<=index<self.width:
            raise ValueError("Invalid environment index or closed pool")
        return index

    def reset(self,index,teams,seed,*,information_mode="cts"):
        self.index(index)
        if information_mode not in ("cts","ots") or not isinstance(seed,int) or isinstance(seed,bool) or not 0<=seed<2**32:
            raise ValueError("Unsupported information mode or seed")
        if len(teams)!=2 or any(len(t)!=6 for t in teams):
            raise ValueError("Two six-member teams required")
        ids=[]
        for team in teams:
            for s in team:
                key=lambda x:str(x).lower().replace("-","").replace(" ","")
                found=next((p for p in self.dex["species"] if key(p["set"]["species"])==key(s.get("species"))),None)
                if found is None:raise ValueError("Unsupported species")
                expected=found["set"]
                points=s.get("points",s.get("evs"))
                if points!=expected["evs"] or s.get("ivs")!=expected["ivs"] or any(key(s.get(k))!=key(expected[k]) for k in ("ability","nature","gender","item")) or s.get("level")!=50 or [key(m) for m in s.get("moves",[])]!=["nightshade","protect"]:
                    raise ValueError("Unsupported set: slice requires exact fixed sets, no approximations")
                ids.append(found["numeric_id"])
        data=np.ascontiguousarray(ids,dtype=np.uint32)
        error=self.lib.pcb_reset(self.handle,index,data.ctypes.data_as(P),seed,int(information_mode=="ots"))
        if error:raise ValueError(f"Native reset error {error}")
        self.initialized.add(index);return self.views(index)

    def core_trusted(self,index):
        self.index(index)
        if index not in self.initialized:raise ValueError("Environment not reset")
        core=Core()
        if self.lib.pcb_core(self.handle,index,C.byref(core)):raise ValueError("Native core error")
        return core

    def view(self,index,side):
        if side not in (0,1):raise ValueError("Bad actor side")
        core=self.core_trusted(index);raw=np.ctypeslib.as_array(core.mons).astype(np.int32)
        active=np.ctypeslib.as_array(core.active);seen=np.ctypeslib.as_array(core.seen_map)
        own=np.full((6,8),-1,dtype=np.int32)
        for i in range(6):
            m=raw[side*6+i];slots=np.flatnonzero(active[side*2:side*2+2]==i)
            own[i]=[m[0],m[1],m[2],m[4],m[5],-1 if core.phase==0 else m[8],int(slots[0]) if len(slots) and m[1] else -1,m[3]]
        foe=np.full((6,7),-1,dtype=np.int32);public=np.ctypeslib.as_array(core.public)
        for i in range(core.seen_count[1-side]):
            species,pct,hi,fainted,moves=public[(1-side)*6+i]
            slots=[s for s in range(2) if active[(1-side)*2+s]!=NONE and seen[(1-side)*6+active[(1-side)*2+s]]==i]
            foe[i]=[species,pct,0 if pct==1 else pct,hi,fainted,moves,slots[0] if slots else -1]
        buf=np.zeros((128,2),dtype=np.uint32);n=self.lib.pcb_pairs(self.handle,index,side,buf.ctypes.data_as(P))
        if n<0:raise ValueError("Native pair export error")
        phase=("preview","move","replacement","terminal")[core.phase]
        if phase=="replacement" and not n:phase="wait"
        if phase=="move" and not n:raise ValueError("Unsupported reachable state: PP exhausted; Struggle not implemented")
        count=self.lib.pcb_events(self.handle,index,side,None,0);events=np.empty((count,7),dtype=np.int32)
        self.lib.pcb_events(self.handle,index,side,events.ctypes.data,count)
        outcome=0 if core.winner==NONE else (1 if core.winner==side else -1)
        sheets=np.full((6,5),-1,dtype=np.int32)
        if core.mode:sheets[:]=[[i,i,0,0,50] for i in range(6)]
        observation={"own":own,"foe":foe,"preview":np.arange(6,dtype=np.int32),"sheet":sheets,
                     "field":np.array([core.turn,core.mode,outcome],dtype=np.int32),"events":events}
        pairs=buf[:n].astype(np.int32)
        for a in (*observation.values(),pairs):a.flags.writeable=False
        return CompactActorView(observation,phase,int(core.revision),pairs)

    def views(self,index):return [self.view(index,s) for s in (0,1)]

    def step_batch(self,operations,*,project=True):
        if not operations or len(operations)>self.width:raise ValueError("Invalid batch length")
        indices=[];data=[]
        for index,choices in operations:
            self.index(index)
            if index not in self.initialized or index in indices:raise ValueError("Unset or repeated environment")
            if not isinstance(choices,list) or len(choices)!=2:raise ValueError("Atomic two-side choices required")
            indices.append(index)
            phase=self.core_trusted(index).phase
            for choice in choices:
                if choice is None:data.extend([2**32-1,0,0,0,0]);continue
                key="order" if phase==0 else "codes"
                if not isinstance(choice,dict) or set(choice)!={"decision_id",key}:raise ValueError("Wrong choice kind or fields")
                rev=choice.get("decision_id");values=choice.get(key)
                if not isinstance(rev,str) or not rev.isdecimal() or not isinstance(values,list) or len(values)!=(4 if phase==0 else 2):raise ValueError("Bad choice encoding")
                if phase==0 and any(not isinstance(v,str) or not v.startswith("r") or not v[1:].isdecimal() for v in values):raise ValueError("Roster IDs required")
                values=[int(v[1:]) if isinstance(v,str) and v.startswith("r") and v[1:].isdecimal() else v for v in values]
                if any(not isinstance(v,int) or isinstance(v,bool) or not 0<=v<2**32 for v in [int(rev),*values]):raise ValueError("Invalid action integers")
                data.extend([int(rev),*values,*([0]*(4-len(values)))])
        before=[self.core_trusted(i) for i in indices]
        ids=np.array(indices,dtype=np.uint32);data=np.array(data,dtype=np.uint32);errors=np.zeros(len(indices),dtype=np.uint32)
        if self.lib.pcb_step_batch(self.handle,ids.ctypes.data_as(P),data.ctypes.data_as(P),len(indices),errors.ctypes.data_as(P)):
            raise ValueError("Native batch transport error")
        results=[]
        for i,error,old in zip(indices,errors,before):
            new=self.core_trusted(i)
            value=1 if new.winner==0 else -1
            rewards=[value,-value] if not error and old.phase!=3 and new.phase==3 else [0,0]
            results.append({"ok":not bool(error),"error_code":int(error),
                "error":{1:"transport",2:"illegal_choice",3:"unsupported_struggle_state",4:"terminal",6:"stale_revision"}.get(int(error)),
                "views":self.views(i) if project and not error else None,"rewards":rewards,
                "terminal_reason":"all_brought_fainted" if new.phase==3 else None,
                "completed_turns":int(new.completed_turns-old.completed_turns)})
        return results

    def step(self,index,choices):
        result=self.step_batch([(index,choices)])[0]
        if not result["ok"]:raise ValueError(f"Native step error {result['error_code']}")
        return result["views"]

    def snapshot_trusted(self,index):
        self.core_trusted(index);handle=self.lib.pcb_snapshot(self.handle,index)
        if not handle:raise MemoryError("Snapshot allocation failed")
        self.snapshots.add(handle);return handle

    def restore_trusted(self,index,snapshot):
        self.core_trusted(index)
        if snapshot not in self.snapshots:raise ValueError("Foreign or released snapshot")
        if self.lib.pcb_restore(self.handle,index,snapshot):raise ValueError("Native restore error")
        return self.views(index)

    def advance_until_decision(self,index):
        return self.views(index)

    def release_snapshot(self,snapshot):
        if snapshot not in self.snapshots:raise ValueError("Foreign or released snapshot")
        self.lib.pcb_snapshot_free(snapshot);self.snapshots.remove(snapshot)

    def close(self):
        for snapshot in list(self.snapshots):self.release_snapshot(snapshot)
        if self.handle:self.lib.pcb_free(self.handle);self.handle=None
    def __enter__(self):return self
    def __exit__(self,*_):self.close()
