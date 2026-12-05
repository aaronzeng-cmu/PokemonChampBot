"""Native public callback journal and side-local boundaries; no admission.

Actor output comes directly from a side-scoped Rust JSON export. Encoding does
not call the reference environment or either general observation adapter.
Full actor exports reject after entry until persistent public knowledge is ready.
"""
from __future__ import annotations
import ctypes as C
import json
from pathlib import Path

import numpy as np
from config.regulation import REGULATION
from .admission import STATS, read_envelope
from .battle import BattleChoice, BattleState, NativeBattlePool, checked
from .dispatch import DispatchEvent, DiagnosticPatch
from .general_observation import GeneralActorView
from .general_state import SetInput, structure_json
from .provenance import file_hash

U,I=C.c_uint32,C.c_int32


class PreviewState(C.Structure):
    _fields_=[('sets',SetInput*12),('genders',U*12),('seed',U*4),('construction_rng',U*4)]+[
        (k,U) for k in ('gender_draws','coupling_seed','mode','phase','revision')]+[('selected',I*8)]


class NativeJournalPool:
    def __init__(self,build_path:Path,width=2):
        self.build=read_envelope(build_path,'native-journal-build-v1')
        if self.build['format_id']!=REGULATION.doubles_format or self.build['native_training_teams_admitted']!=0 or self.build['transition_backend']!='native-journal-lifecycle-unadmitted':
            raise ValueError('Unadmitted native preview build required')
        for row in self.build['artifacts'].values():
            if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Native preview artifact changed')
        self.width=checked(width)
        if not 1<=width<=4096:raise ValueError('Invalid pool width')
        self.dex=json.loads(Path(self.build['artifacts']['dex.json']['path']).read_text())
        self.cohort=json.loads(Path(self.build['artifacts']['cohort.json']['path']).read_text())
        self.ids={k:{r['id']:r['numeric_id'] for r in self.dex[k]} for k in ('species','items','abilities','natures','moves','types')}
        self.flags={m['numeric_id']:m for m in json.loads(Path(self.build['artifacts']['dispatch-data.json']['path']).read_text())['moves']}
        self.lib=C.CDLL(self.build['artifacts']['preview.dll']['path'])
        signatures={'ppv_abi':([],U),'ppv_size':([],C.c_size_t),'ppv_new':([C.c_size_t],C.c_void_p),'ppv_free':([C.c_void_p],None),
            'ppv_reset':([C.c_void_p,C.c_size_t,C.POINTER(SetInput),C.POINTER(U),U,U],U),
            'ppv_read':([C.c_void_p,C.c_size_t,C.POINTER(PreviewState)],U),
            'ppv_json':([C.c_void_p,C.c_size_t,U,U,C.POINTER(C.c_uint8),C.c_size_t,C.POINTER(C.c_size_t)],U),
            'ppv_select':([C.c_void_p,C.c_size_t,C.POINTER(U),U],U),
            'ppv_battle_read':([C.c_void_p,C.c_size_t,C.POINTER(BattleState)],U),
            'ppv_step':([C.c_void_p,C.c_size_t,C.POINTER(BattleChoice),U],U),
            'ppv_reward':([C.c_void_p,C.c_size_t,C.POINTER(I)],U),
            'ppv_history_len':([C.c_void_p,C.c_size_t],C.c_size_t),'ppv_history':([C.c_void_p,C.c_size_t,C.POINTER(DispatchEvent),C.c_size_t],U),
            'ppv_snapshot':([C.c_void_p,C.c_size_t],C.c_void_p),'ppv_restore':([C.c_void_p,C.c_size_t,C.c_void_p],U),'ppv_snapshot_free':([C.c_void_p],None)}
        signatures['pbd_patch']=([C.c_void_p,C.c_size_t,C.POINTER(DiagnosticPatch)],U)
        for name,(args,result) in signatures.items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=result
        if self.lib.ppv_abi()!=1 or self.lib.ppv_size()!=C.sizeof(PreviewState):raise ValueError('Native preview ABI mismatch')
        self.handle=self.lib.ppv_new(width);self.snapshots=set()
        if not self.handle:raise MemoryError('Native preview allocation failed')

    _index=NativeBattlePool._index
    _error=staticmethod(NativeBattlePool._error)
    menus_diagnostic=NativeBattlePool.menus_diagnostic

    def reset_preview_diagnostic(self,index,seed,coupling_seed,teams=(0,1),permutations=None,mode='cts'):
        self._index(index)
        if not isinstance(seed,list) or len(seed)!=4 or any(type(v) is not int or not 0<=v<65536 for v in seed):raise ValueError('Four 16-bit construction seed words required')
        if mode not in ('cts','ots'):raise ValueError('CTS or OTS required')
        if len(teams)!=2 or any(type(v) is not int or v not in (0,1) for v in teams):raise ValueError('Frozen team selectors required')
        orders=permutations if permutations is not None else [list(range(6)),list(range(6))]
        if len(orders)!=2 or any(not isinstance(xs,list) or any(type(v) is not int for v in xs) or sorted(xs)!=list(range(6)) for xs in orders):raise ValueError('Complete roster permutations required')
        inputs=(SetInput*12)()
        for side in range(2):
            for slot,original in enumerate(orders[side]):
                row=self.cohort['teams'][teams[side]]['runtime'][original];out=inputs[side*6+slot]
                for field,kind in (('species','species'),('item','items'),('ability','abilities'),('nature','natures')):setattr(out,field,self.ids[kind][row[field]] if row[field] else 0)
                out.gender={'':0,'M':1,'F':2,'N':3}[row['gender']];out.level=row['level']
                out.points[:]=[row['points'][s] for s in STATS];out.ivs[:]=[row['ivs'][s] for s in STATS];out.moves[:]=[self.ids['moves'][m] for m in row['moves']]
        self._error(self.lib.ppv_reset(self.handle,index,inputs,(U*4)(*seed),checked(coupling_seed),int(mode=='ots')))
        return self.preview_state_trusted(index)

    def preview_state_trusted(self,index):
        self._index(index);out=PreviewState();self._error(self.lib.ppv_read(self.handle,index,C.byref(out)));return structure_json(out)

    def _json(self,index,side,kind):
        self._index(index)
        if type(side) is not int or side not in (0,1):raise ValueError('Actor side must be 0 or 1')
        n=C.c_size_t();self._error(self.lib.ppv_json(self.handle,index,side,kind,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.ppv_json(self.handle,index,side,kind,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))

    def preview_view(self,index,side):
        """Detached complete P2 DTO through entry, rejecting later boundaries."""
        return self._json(index,side,0)

    def preview_actor(self,index,side):
        """Independent native numeric encoding, including lossless context bytes."""
        data=self._json(index,side,1)
        arrays={k:np.array(v,dtype=np.uint8 if k=='context' else np.int32) for k,v in data['observation'].items()}
        pairs=np.array(data['pairs'],dtype=np.int32);orders=np.array(data['preview_orders'],dtype=np.int32)
        for a in (*arrays.values(),pairs,orders):a.flags.writeable=False
        return GeneralActorView(arrays,data['phase'],data['revision'],pairs,orders)

    def side_components(self,index,side):
        """Own roster, menu and request only; not a complete battle actor."""
        return self._json(index,side,2)

    def public_journal(self,index,side):
        """Detached perspective-relative events; rejects preview and patched states."""
        return self._json(index,side,3)

    def patch_trusted(self,index,patch):
        """Curated diagnostics invalidate the full public actor prefix."""
        self._index(index);out=DiagnosticPatch()
        fields={name for name,_ in out._fields_}
        if not isinstance(patch,dict) or set(patch)!=fields:raise ValueError('Complete diagnostic patch required')
        for name,kind in out._fields_:
            value=patch[name]
            if name in ('stages','pp'):
                if not isinstance(value,list) or len(value)!=len(getattr(out,name)):raise ValueError('Invalid patch array')
                getattr(out,name)[:]=[checked(v,name=='stages') for v in value]
            else:setattr(out,name,checked(value))
        self._error(self.lib.pbd_patch(self.handle,index,C.byref(out)))

    def submit_preview_diagnostic(self,index,orders,revision):
        self._index(index)
        if not isinstance(orders,list) or len(orders)!=2 or any(not isinstance(xs,list) or len(xs)!=4 for xs in orders):raise ValueError('Two ordered bring-four choices required')
        values=[checked(v) for xs in orders for v in xs]
        self._error(self.lib.ppv_select(self.handle,index,(U*8)(*values),checked(revision)))
        return self.state_trusted(index)

    def state_trusted(self,index):
        self._index(index);out=BattleState();self._error(self.lib.ppv_battle_read(self.handle,index,C.byref(out)));return structure_json(out)

    def step_diagnostic(self,index,choices,revision):
        self._index(index)
        if not isinstance(choices,list) or len(choices)!=4:raise ValueError('Four explicit choices required')
        out=(BattleChoice*4)()
        for a,row in zip(out,choices):
            if not isinstance(row,dict) or set(row)!={'kind','slot','target','mega'}:raise ValueError('Invalid choice fields')
            for k in row:setattr(a,k,checked(row[k],k=='target'))
        self._error(self.lib.ppv_step(self.handle,index,out,checked(revision)));return self.state_trusted(index)

    def rewards_diagnostic(self,index):
        self._index(index);out=(I*2)();self._error(self.lib.ppv_reward(self.handle,index,out));return list(out)

    def history_trusted(self,index):
        self._index(index);n=self.lib.ppv_history_len(self.handle,index);out=(DispatchEvent*max(n,1))()
        self._error(self.lib.ppv_history(self.handle,index,out,len(out)));return [structure_json(a) for a in out[:n]]

    def snapshot_trusted(self,index):
        self._index(index);snap=self.lib.ppv_snapshot(self.handle,index)
        if not snap:raise ValueError('State absent')
        self.snapshots.add(snap);return snap

    def restore_trusted(self,index,snap):
        self._index(index)
        if snap not in self.snapshots:raise ValueError('Snapshot not owned by this pool')
        self._error(self.lib.ppv_restore(self.handle,index,snap))

    def free_snapshot(self,snap):
        if snap not in self.snapshots:raise ValueError('Snapshot not owned by this pool')
        self.snapshots.remove(snap);self.lib.ppv_snapshot_free(snap)

    def reset_training(self,*args,**kwargs):raise ValueError('Public events do not complete knowledge/actor/canonical admission gates')

    def close(self):
        if self.handle:
            for snap in list(self.snapshots):self.free_snapshot(snap)
            self.lib.ppv_free(self.handle);self.handle=None

    def __enter__(self):return self
    def __exit__(self,*args):self.close()
