"""Check channel-10 callback consumption on a sealed journal campaign.

This is a boundary counter check under the project's diagnostic coupling, not
a complete RNG trace, canonical future-state certificate or training admission.
"""
from __future__ import annotations
import argparse,ctypes as C,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from src.doubles.selfplay.journal import NativeJournalPool
from src.doubles.selfplay.provenance import digest,file_hash,write_json

def check(campaign,out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    run=verify_manifest(campaign);build_path=Path(run['build']['path'])
    if run['schema']!='native-journal-run-v1' or run['errors'] or file_hash(build_path)!=run['build']['sha256']:raise ValueError('Clean bound journal campaign required')
    rows=json.loads(Path(run['artifacts']['schedule.json']['path']).read_text())['games']
    refs=json.loads(Path(run['artifacts']['reference.json']['path']).read_text())
    errors=[];boundaries=0;games=0;counter_values=[]
    with NativeJournalPool(build_path,2) as pool:
        counter=pool.lib.pjr_inert_draws;counter.argtypes=[C.c_void_p,C.c_size_t];counter.restype=C.c_uint32
        if counter(None,0)!=2**32-1 or counter(pool.handle,2)!=2**32-1:raise ValueError('Invalid diagnostic handle accepted')
        for row,ref in zip(rows,refs,strict=True):
            reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
            for patch in row.get('patches',[]):pool.patch_trusted(0,patch)
            state=pool.state_trusted(0)
            for n,step in enumerate(ref['boundaries']):
                snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
                revision=state['core']['roster']['revision'];state=pool.step_diagnostic(0,step['choices'],revision)
                pool.step_diagnostic(1,step['choices'],revision)
                expected=max((t['occurrence']+1 for t in step['trace'] if t.get('channel')==10),default=0)
                actual=[counter(pool.handle,i) for i in range(2)]
                if actual!=[expected,expected]:errors.append({'case':row['id'],'boundary':n,'native_and_clone':actual,'reference':expected})
                counter_values.append([row['id'],n,*actual,expected]);boundaries+=1
            if row['cap']:games+=1
    out.mkdir(parents=True);write_json(out/'errors.json',errors);write_json(out/'counter-values.json',counter_values)
    shutil.copyfile(Path(__file__),out/'checker.py')
    payload={'schema':'native-journal-callbacks-run-v1','campaign':{'path':str(campaign.resolve()),'sha256':file_hash(campaign)},
        'build':{'path':str(build_path),'sha256':file_hash(build_path)},'complete_diagnostic_games':games,'boundaries':boundaries,
        'snapshot_counter_checks':boundaries,'errors':len(errors),'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,
        'scope':'Channel 10 boundary consumption totals and owned snapshots; unchanged reference coupling; no complete within-boundary RNG trace or canonical future-state certificate',
        'artifacts':{p.name:{'path':str(p),'sha256':file_hash(p)} for p in out.iterdir() if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
    if errors:print(json.dumps(errors[:6]));raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--campaign',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();check(a.campaign,a.out)
