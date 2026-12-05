"""Three-team diagnostics; deliberately cannot reuse the admitted capability."""
from __future__ import annotations
from .admission import STATS
from .boundary import U,checked
from .general_state import SetInput
from .gen5 import NativeGen5Pool

class NativeDiversityPool(NativeGen5Pool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if (self.build.get('diversity_extension')!='native-diversity-diagnostic-v1'
            or self.build.get('complete_supported_domain_contract') is not False
            or len(self.cohort['teams'])!=3):
            self.close();raise ValueError('Unadmitted three-team diagnostic build required')

    def reset_preview_diagnostic(self,index,seed,coupling_seed,teams=(0,1),permutations=None,mode='cts'):
        self._index(index)
        if not isinstance(seed,list) or len(seed)!=4 or any(type(v) is not int or not 0<=v<65536 for v in seed):raise ValueError('Four 16-bit construction seed words required')
        if mode not in ('cts','ots'):raise ValueError('CTS or OTS required')
        if len(teams)!=2 or any(type(v) is not int or v not in (0,1,2) for v in teams):raise ValueError('Exact diagnostic team selectors required')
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

    def effects_trusted(self,index):return self._trusted_json(index,16)
    def _trusted_json(self,index,kind):
        if kind not in (1,3,15,16):raise ValueError('Historical two-team proof does not cover the diversity extension')
        return super()._trusted_json(index,kind)
    def future_trusted(self,index,kind=0):
        if kind not in (1,3):raise ValueError('Complete historical future-state proof is not applicable to the new domain')
        return super().future_trusted(index,kind)
    def reset_training(self,*args,**kwargs):raise ValueError('Diversity extension is diagnostic; new domain admission remains closed')
    def _uncertified(self,*args,**kwargs):raise ValueError('Historical two-team proof does not cover the diversity extension')
    dependencies_trusted=_uncertified
    logging_trusted=_uncertified
    control_trusted=_uncertified
    transport_trusted=_uncertified
    constructor_trusted=_uncertified
    payload_trusted=_uncertified
    forward_trusted=_uncertified
    queue_trusted=_uncertified
