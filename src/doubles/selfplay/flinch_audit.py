"""Trusted opt-in transient flinch output; never actor/policy input."""
import ctypes as C
import json
from .gen5 import NativeGen5Pool
from .closed_driver import strict_json,validate_schedule as base_validate
from .coverage_driver import specification
from .provenance import file_hash
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]

def contract():
    c=strict_json(ROOT/'config/selfplay/flinch_driver.json');old=specification()
    rejected=[x.replace('reseed/eval/restart/source restore','arbitrary external eval/reseed/restart/source restore') for x in old['rejected']]
    if c!={**old,'schema':'flinch-gen5-driver-v1','foundation_build_sha256':c['foundation_build_sha256'],'rejected':rejected,'argument':'Same accepted coverage operations; opt-in native flinch trace and fixed read-only V8 evaluations with throwOnSideEffect=true. No caller-provided code, state/RNG patch or admission.'}:raise ValueError('Closed flinch contract drift')
    return c
def validate_schedule(s):return base_validate(s,contract=contract(),design_sha=file_hash(ROOT/'config/selfplay/flinch_audit.json'))
def preflight(build,schedule):
    s=validate_schedule(strict_json(schedule));c=contract()
    if file_hash(build)!=c['foundation_build_sha256']:raise ValueError('Exact flinch build required')
    from scripts.audit_selfplay_admission import verify_manifest
    from .corpus import verify_engine_manifest
    from config.regulation import REGULATION
    b=verify_manifest(build)
    if b['format_id']!=REGULATION.doubles_format or b.get('flinch_audit_extension')!='native-flinch-application-audit-v1' or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Wrong regulation or admission state')
    for n,r in b['artifacts'].items():
        if n.startswith('source/') and file_hash(ROOT/n.removeprefix('source/'))!=r['sha256']:raise ValueError('Native source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']));return s,b

class NativeFlinchPool(NativeGen5Pool):
    def __init__(self,build_path,width=2):
        super().__init__(build_path,width)
        if self.build.get('flinch_audit_extension')!='native-flinch-application-audit-v1':self.close();raise ValueError('Flinch diagnostic build required')
        self.lib.pfa_enable.argtypes=[C.c_void_p,C.c_size_t];self.lib.pfa_enable.restype=C.c_uint32
        self.lib.pfa_json.argtypes=[C.c_void_p,C.c_size_t,C.POINTER(C.c_uint8),C.c_size_t,C.POINTER(C.c_size_t)];self.lib.pfa_json.restype=C.c_uint32
    def submit_preview_diagnostic(self,index,orders,revision):
        value=super().submit_preview_diagnostic(index,orders,revision);self._error(self.lib.pfa_enable(self.handle,index));return value
    def flinch_trusted(self,index):
        self._index(index);n=C.c_size_t();self._error(self.lib.pfa_json(self.handle,index,None,0,C.byref(n)))
        out=(C.c_uint8*n.value)();self._error(self.lib.pfa_json(self.handle,index,out,len(out),C.byref(n)));return json.loads(bytes(out).decode('utf-8'))

def verify_events(events):
    for event in events:
        p=event['after'];before=event['before']
        if p['flinch']!=p['volatile']:raise ValueError('Native flinch/volatile disagreement')
        if event['kind']=='apply':
            if event['move']!='fakeout' or before is None or before['uid']!=p['uid'] or before['pp']!=p['pp'] or before['hp']!=p['hp']:raise ValueError('Unsupported flinch application')
            if p['flinch']!=(before['flinch'] or p['hp']>0):raise ValueError('Wrong deterministic flinch application')
        elif event['kind']=='block':
            if not p['flinch'] or p['hp']<=0 or p['status']=='frz' and event['move'] not in ('flareblitz','scald'):raise ValueError('Wrong flinch action block')
        elif event['kind']=='expire':
            if p['flinch'] or before is not None:raise ValueError('Wrong flinch expiry')
        else:raise ValueError('Unknown transient flinch event')
    return events
