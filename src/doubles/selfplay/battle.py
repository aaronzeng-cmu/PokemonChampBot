"""Offline native lifecycle integration. Diagnostic only; admission stays closed."""
from __future__ import annotations
import ctypes as C
import itertools
import json
from pathlib import Path
from config.regulation import REGULATION
from .admission import STATS,read_envelope
from .dispatch import DispatchState,DiagnosticPatch,DispatchEvent,checked,U,I
from .general_state import SetInput,structure_json
from .provenance import file_hash


class BattleChoice(C.Structure):
    _fields_=[('kind',U),('slot',U),('target',I),('mega',U)]


class Pending(C.Structure):
    _fields_=[('kind',U),('slot',U),('uid',U),('choice',BattleChoice),('speed',I),('priority',I)]


class BattleState(C.Structure):
    _fields_=[('core',DispatchState),('pending',Pending*12),('pending_count',U),('force_switch',U*4),
              ('queue_draws',U),('residual_draws',U),('winner',I),('residual_done',U),('reward_delivered',U)]


class NativeBattlePool:
    def __init__(self,build_path:Path,width=1):
        self.build=read_envelope(build_path,'native-lifecycle-build-v1')
        if self.build['format_id']!=REGULATION.doubles_format or self.build['native_training_teams_admitted']!=0 or self.build['transition_backend']!='native-lifecycle-unadmitted': raise ValueError('Wrong native lifecycle build')
        for row in self.build['artifacts'].values():
            if file_hash(Path(row['path']))!=row['sha256']: raise ValueError('Native artifact changed')
        self.width=checked(width)
        if not 1<=width<=4096: raise ValueError('Invalid pool width')
        self.dex=json.loads(Path(self.build['artifacts']['dex.json']['path']).read_text())
        self.cohort=json.loads(Path(self.build['artifacts']['cohort.json']['path']).read_text())
        self.ids={k:{r['id']:r['numeric_id'] for r in self.dex[k]} for k in ('species','items','abilities','natures','moves','types')}
        self.flags={m['numeric_id']:m for m in json.loads(Path(self.build['artifacts']['dispatch-data.json']['path']).read_text())['moves']}
        self.lib=C.CDLL(self.build['artifacts']['battle.dll']['path'])
        signatures={'pb_abi':([],U),'pb_size':([U],C.c_size_t),'pb_new':([C.c_size_t],C.c_void_p),'pb_free':([C.c_void_p],None),
          'pb_reset':([C.c_void_p,C.c_size_t,C.POINTER(SetInput),C.POINTER(U),U],U),'pb_read':([C.c_void_p,C.c_size_t,C.POINTER(BattleState)],U),
          'pb_step':([C.c_void_p,C.c_size_t,C.POINTER(BattleChoice),U],U),'pb_snapshot':([C.c_void_p,C.c_size_t],C.c_void_p),
          'pb_restore':([C.c_void_p,C.c_size_t,C.c_void_p],U),'pb_snapshot_free':([C.c_void_p],None),
          'pb_patch':([C.c_void_p,C.c_size_t,C.POINTER(DiagnosticPatch)],U),'pb_reward':([C.c_void_p,C.c_size_t,C.POINTER(I)],U),
          'pb_history_len':([C.c_void_p,C.c_size_t],C.c_size_t),'pb_history':([C.c_void_p,C.c_size_t,C.POINTER(DispatchEvent),C.c_size_t],U)}
        for name,(args,result) in signatures.items():
            fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=result
        if self.lib.pb_abi()!=1 or any(self.lib.pb_size(n)!=C.sizeof(t) for n,t in enumerate((BattleState,BattleChoice))): raise ValueError('ABI mismatch')
        self.handle=self.lib.pb_new(width);self.snapshots=set()
        if not self.handle: raise MemoryError('Native allocation failed')

    def _index(self,i):
        if not self.handle or type(i) is not int or not 0<=i<self.width: raise ValueError('Invalid or closed index')

    @staticmethod
    def _error(code):
        if code: raise ValueError(f'Atomic native lifecycle rejection {code}')

    def reset_diagnostic(self,index,bring,seed,teams=(0,1),permutations=None):
        self._index(index)
        if not isinstance(bring,list) or len(bring)!=8: raise ValueError('Two ordered bring-four selections required')
        if len(teams)!=2 or any(type(v) is not int or v not in (0,1) for v in teams): raise ValueError('Frozen team selectors required')
        orders=permutations if permutations is not None else [list(range(6)),list(range(6))]
        if len(orders)!=2 or any(not isinstance(xs,list) or any(type(n) is not int for n in xs) or sorted(xs)!=list(range(6)) for xs in orders): raise ValueError('Complete roster permutations required')
        inputs=(SetInput*12)()
        for side in range(2):
            for slot,original in enumerate(orders[side]):
                row=self.cohort['teams'][teams[side]]['runtime'][original];out=inputs[side*6+slot]
                for field,kind in (('species','species'),('item','items'),('ability','abilities'),('nature','natures')): setattr(out,field,self.ids[kind][row[field]] if row[field] else 0)
                out.gender={'':0,'M':1,'F':2,'N':3}[row['gender']];out.level=row['level']
                out.points[:]=[row['points'][s] for s in STATS];out.ivs[:]=[row['ivs'][s] for s in STATS];out.moves[:]=[self.ids['moves'][m] for m in row['moves']]
        self._error(self.lib.pb_reset(self.handle,index,inputs,(U*8)(*[checked(n) for n in bring]),checked(seed)))
        return self.state_trusted(index)

    def state_trusted(self,index):
        self._index(index);s=BattleState();self._error(self.lib.pb_read(self.handle,index,C.byref(s)));return structure_json(s)

    def patch_diagnostic(self,index,**fields):
        self._index(index)
        if set(fields)!={k for k,_ in DiagnosticPatch._fields_}: raise ValueError('Complete diagnostic patch required')
        patch=DiagnosticPatch()
        for key,_ in DiagnosticPatch._fields_:
            value=fields[key]
            if key in ('stages','pp'):
                n=7 if key=='stages' else 4
                if not isinstance(value,list) or len(value)!=n: raise ValueError('Invalid patch vector')
                getattr(patch,key)[:]=[checked(v,key=='stages') for v in value]
            else: setattr(patch,key,checked(value))
        self._error(self.lib.pb_patch(self.handle,index,C.byref(patch)))

    def rewards_diagnostic(self,index):
        self._index(index);out=(I*2)();self._error(self.lib.pb_reward(self.handle,index,out));return list(out)

    def history_trusted(self,index):
        self._index(index);n=self.lib.pb_history_len(self.handle,index);out=(DispatchEvent*max(n,1))()
        self._error(self.lib.pb_history(self.handle,index,out,len(out)));return [structure_json(a) for a in out[:n]]

    def step_diagnostic(self,index,choices,revision):
        self._index(index)
        if not isinstance(choices,list) or len(choices)!=4: raise ValueError('Four explicit choices required')
        out=(BattleChoice*4)()
        for a,row in zip(out,choices):
            if not isinstance(row,dict) or set(row)!={'kind','slot','target','mega'}: raise ValueError('Invalid choice fields')
            for key in row: setattr(a,key,checked(row[key],key=='target'))
        self._error(self.lib.pb_step(self.handle,index,out,checked(revision)))
        return self.state_trusted(index)

    def menus_diagnostic(self,index):
        """Own-side semantic menus, not the complete actor/journal DTO."""
        state=self.state_trusted(index);r=state['core']['roster'];result=[];fake=self.ids['moves']['fakeout']
        for side in range(2):
            if r['phase']==4: result.append({'phase':'terminal','pairs':[]});continue
            bench=[u for u in r['brought'][side*6:side*6+4] if u>=0 and r['mons'][u]['hp']>0 and u not in r['active']]
            forced=state['force_switch'][side*2:side*2+2];count=sum(forced);required=min(count,len(bench));slots=[]
            for local in range(2):
                slot=side*2+local;u=r['active'][slot];p=r['mons'][u];rows=[]
                def add(kind=0,move=0,target=0,mega=0): rows.append({'kind':kind,'slot':move,'target':target,'mega':mega})
                if r['phase']!=1:
                    if not forced[local] or count>len(bench): add()
                    if forced[local]:
                        for b in bench: add(2,b%6)
                elif p['hp']==0: add()
                else:
                    for b in bench: add(2,b%6)
                    available=[n for n,m in enumerate(p['moves']) if p['pp'][n]>0 and not (m==fake and state['core']['active_move_actions'][u]>0)]
                    if not available: available=[4]
                    can_mega=available!=[4] and r['mega_used'][side]==0 and p['mega_evolved']==0 and p['item'] in (self.ids['items']['raichunitey'],self.ids['items']['garchompitez'])
                    for n in available:
                        target_type=self.flags[p['moves'][n]]['target'] if n<4 else 'randomNormal'
                        targets=[t for t in (-2,-1,1,2) if t!=-(local+1)] if target_type in ('normal','any') else [0]
                        for mega in range(2 if can_mega else 1):
                            for t in targets: add(1,n,t,mega)
                slots.append(rows)
            pairs=[]
            for a,b in itertools.product(*slots):
                if a['kind']==b['kind']==2 and a['slot']==b['slot']: continue
                if a['mega']+b['mega']>1: continue
                if r['phase']!=1 and sum(x['kind']==2 for x in (a,b))!=required: continue
                pairs.append([a,b])
            if r['phase']!=1 and count==0: pairs=[]
            result.append({'phase':'move' if r['phase']==1 else ('pivot' if any(forced[n] and r['mons'][r['active'][side*2+n]]['hp']>0 for n in range(2)) else 'replacement') if count else 'wait','pairs':pairs})
        return result

    def snapshot_trusted(self,index):
        self._index(index);snap=self.lib.pb_snapshot(self.handle,index)
        if not snap: raise ValueError('State absent')
        self.snapshots.add(snap);return snap

    def restore_trusted(self,index,snap):
        self._index(index)
        if snap not in self.snapshots: raise ValueError('Snapshot not owned by this pool')
        self._error(self.lib.pb_restore(self.handle,index,snap))

    def free_snapshot(self,snap):
        if snap not in self.snapshots: raise ValueError('Snapshot not owned by this pool')
        self.snapshots.remove(snap);self.lib.pb_snapshot_free(snap)

    def reset_training(self,*args,**kwargs): raise ValueError('Native lifecycle has no training admission certificate or full actor API')

    def close(self):
        if self.handle:
            for s in list(self.snapshots): self.free_snapshot(s)
            self.lib.pb_free(self.handle);self.handle=None

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
