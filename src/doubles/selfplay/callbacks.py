"""Trusted native future-state diagnostics; never a learner observation."""
from __future__ import annotations
import ctypes as C
import json
from pathlib import Path
from config.regulation import REGULATION
from .admission import read_envelope
from .battle import BattleChoice, BattleState, checked
from .dispatch import DispatchEvent, DiagnosticPatch
from .general_state import SetInput
from .journal import NativeJournalPool, PreviewState, U, I
from .provenance import file_hash

class NativeCallbackPool(NativeJournalPool):
    def __init__(self,build_path:Path,width=2):
        self.build=read_envelope(build_path,'native-callback-build-v1')
        if self.build['format_id']!=REGULATION.doubles_format or self.build['native_training_teams_admitted']!=0 or self.build['transition_backend']!='native-callback-lifecycle-unadmitted':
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
        self.lib.pfs_json.argtypes=[C.c_void_p,C.c_size_t,U,C.POINTER(C.c_uint8),C.c_size_t,C.POINTER(C.c_size_t)]
        self.lib.pfs_json.restype=U

    def future_trusted(self,index,kind=0):
        """0 canonical extension, 1 raw complete native debug state, 2 chance trace.

        Diagnostic truth only. It must never feed an actor or policy.
        """
        self._index(index)
        if type(kind) is not int or kind not in (0,1,2,3):raise ValueError('Invalid trusted future export')
        n=C.c_size_t();self._error(self.lib.pfs_json(self.handle,index,kind,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfs_json(self.handle,index,kind,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))

    def callbacks_trusted(self,index):
        """Owned callback/effect and queue metadata; patched histories reject."""
        return self.future_trusted(index,3)

    def preview_view(self,index,side):
        """Detached complete P2 DTO, preview through terminal; patches reject."""
        return self._json(index,side,0)

    observation_view = preview_view
    actor_view = NativeJournalPool.preview_actor

    def reset_training(self,*args,**kwargs):
        raise ValueError('Canonical future state, complete chance and team admission gates remain open')
