"""Trusted native future-state diagnostics; never a learner observation."""
from __future__ import annotations
import ctypes as C
import json
import re
from pathlib import Path
from config.regulation import REGULATION
from .admission import read_envelope
from .battle import BattleChoice, BattleState, checked
from .dispatch import DispatchEvent, DiagnosticPatch
from .general_state import SetInput
from .journal import NativeJournalPool, PreviewState, U, I
from .provenance import file_hash

def audit_contract(build,contract):
    """Fail on persistent type/field drift; emit lexical evidence, not a read proof.

    This deliberately bounded Rust declaration grammar covers the frozen build.
    Balanced nested declarations/generics would require a parser before admission.
    Exact declaration binding prevents silently accepting such a source change.
    """
    sources={name:Path(row['path']).read_text(encoding='utf-8-sig')
             for name,row in build['artifacts'].items() if '/' not in name and name.endswith('.rs')}
    included=set();pending_sources=['combined.rs']
    while pending_sources:
        name=pending_sources.pop()
        if name in included:raise ValueError('Repeated native include: '+name)
        if name not in sources:raise ValueError('Missing native include: '+name)
        included.add(name)
        pending_sources.extend(re.findall(r'include!\("([^"/]+\.rs)"\)',sources[name]))
    sources={name:sources[name] for name in sorted(included)}
    declarations={}
    for name,source in sources.items():
        for match in re.finditer(r'\b(struct|enum)\s+(\w+)\s*\{([^}]+)\}',source,re.S):
            if match[2] in declarations:raise ValueError('Duplicate native declaration: '+match[2])
            declarations[match[2]]=(name,match[1],match[3].strip())
    reached=set();pending=[contract['root']]
    while pending:
        name=pending.pop()
        if name in reached:continue
        reached.add(name)
        if name not in declarations:raise ValueError('Missing retained type: '+name)
        pending.extend(t for t in re.findall(r'\b\w+\b',declarations[name][2]) if t in declarations and t not in reached)
    if reached!=set(contract['types']):raise ValueError('Retained type closure changed')
    rows=[]
    for name,row in contract['types'].items():
        source,kind,body=declarations[name]
        if (source,kind,body)!=(row['source'],row['kind'],row['declaration']):raise ValueError('Retained declaration changed: '+name)
        fields=set(re.findall(r'\b(\w+)\s*:',body)) if kind=='struct' else set()
        if fields!=set(row['fields']):raise ValueError('Unclassified retained fields: '+name)
        for field,classification in row['fields'].items():
            if not classification.get('comparison') or not classification.get('evidence'):raise ValueError('Missing retained field evidence')
            occurrences=[{'file':f,'line':i,'text':line.strip()} for f,text in sources.items()
                         for i,line in enumerate(text.splitlines(),1) if re.search(r'\b'+re.escape(field)+r'\b',line)]
            rows.append({'type':name,'field':field,**classification,'lexical_occurrences':occurrences})
    return {'schema':'native-retention-inventory-v1','types':len(reached),'fields':len(rows),'rows':rows,
            'reference_keys':sum(len(v) for v in contract['reference_keys'].values()),
            'status':'partial_future_contract_not_admission','remaining':contract['remaining']}

class NativeRetentionPool(NativeJournalPool):
    def __init__(self,build_path:Path,width=2):
        self.build=read_envelope(build_path,'native-retention-build-v1')
        if self.build['format_id']!=REGULATION.doubles_format or self.build['native_training_teams_admitted']!=0 or self.build['transition_backend']!='native-retention-lifecycle-unadmitted':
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
        if type(kind) is not int or kind not in (0,1,2,3,4):raise ValueError('Invalid trusted future export')
        n=C.c_size_t();self._error(self.lib.pfs_json(self.handle,index,kind,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfs_json(self.handle,index,kind,out,len(out),C.byref(n)))
        return json.loads(bytes(out).decode('utf-8'))

    def callbacks_trusted(self,index):
        """Owned callback/effect and queue metadata; patched histories reject."""
        return self.future_trusted(index,3)

    def retention_trusted(self,index):
        """Independent retention projection and native consistency guards."""
        return self.future_trusted(index,4)

    def preview_view(self,index,side):
        """Detached complete P2 DTO, preview through terminal; patches reject."""
        return self._json(index,side,0)

    observation_view = preview_view
    actor_view = NativeJournalPool.preview_actor

    def reset_training(self,*args,**kwargs):
        raise ValueError('Canonical future state, complete chance and team admission gates remain open')
