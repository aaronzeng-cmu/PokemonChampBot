"""Reject/restore complete queue ownership/callback/reference mutations with continuations."""
from __future__ import annotations
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.check_selfplay_queue import check,references
from scripts.check_selfplay_forward_witnesses import semantic_reference as forward_semantic_reference
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json
PROFILES=('root','methods','actions','moves','combined')

def semantic_reference(ref):
    r=forward_semantic_reference(ref)
    for step in [r['preview'],r['initial'],*r['boundaries']]:step['queue'].pop('witness')
    return r

def witnesses(out,build,schedule):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    rows=json.loads(schedule.read_text())['games'][:8]
    if len(rows)!=8 or any(r.get('patches') or r.get('queue_profile') or r.get('control_profile') or not r['cap'] for r in rows):raise ValueError('Eight unpatched full games required')
    pivot=json.loads((ROOT/'tests/fixtures/selfplay_control/pivot.json').read_text())['games']
    if len(pivot)!=1 or pivot[0].get('patches') or not pivot[0]['cap']:raise ValueError('One unchanged sealed pivot game required')
    rows=rows+[{**pivot[0],'id':'sealed-pivot'}];full_count=len(rows)
    prefixes=json.loads((ROOT/'tests/fixtures/selfplay_journal/repairs.json').read_text())['games']
    cases=[{**r,'id':f'basis-{i}'} for i,r in enumerate(rows)]+[{**r,'id':f'prefix-{i}','diagnostic_prefix':True} for i,r in enumerate(prefixes)]
    out.mkdir(parents=True);write_json(out/'basis-schedule.json',{'games':cases,'admission':False})
    write_json(out/'mutant-schedule.json',{'games':[{**r,'id':f"{p}-{r['id']}",'queue_profile':p} for p in PROFILES for r in cases],'admission':False})
    check(out/'basis',build,schedule_path=out/'basis-schedule.json')
    check(out/'mutants',build,schedule_path=out/'mutant-schedule.json')
    base=verify_manifest(out/'basis/run-manifest.json');mutant=verify_manifest(out/'mutants/run-manifest.json')
    bases=list(references(out/'basis/reference.jsonl'));mutants=references(out/'mutants/reference.jsonl');profiles=[]
    for profile in PROFILES:
        changes=boundaries=0
        for i,ref in enumerate(bases):
            actual=next(mutants)
            if semantic_reference(actual)!=semantic_reference(ref):raise ValueError('Queue rejection/restore reference changed: '+actual['id'])
            index=PROFILES.index(profile)*len(bases)+i
            if mutant['per_game_sequence_sha256'][index]!=base['per_game_sequence_sha256'][i]:raise ValueError('Queue rejection/restore native sequence changed')
            changes+=sum(s['queue']['witness']['changed'] for s in [actual['initial'],*actual['boundaries']]);boundaries+=len(actual['boundaries'])
        if changes<=0:raise ValueError('Vacuous queue profile')
        profiles.append({'profile':profile,'complete_games':full_count,'legal_prefixes':len(prefixes),'checked_boundaries':boundaries,'mutations':changes,'reference_equal':True,'native_equal':True})
    try:next(mutants)
    except StopIteration:pass
    else:raise ValueError('Extra transport witnesses')
    write_json(out/'witnesses.json',profiles)
    if not base['control_pivot_states'] or not base['move_cursor_attribute_reads']:raise ValueError('Pivot/annotation witness missing')
    sources=('scripts/check_selfplay_queue_witnesses.py','scripts/check_selfplay_forward_witnesses.py','scripts/check_selfplay_payload_witnesses.py','scripts/check_selfplay_constructor_witnesses.py','scripts/check_selfplay_transport_witnesses.py','scripts/check_selfplay_control_witnesses.py','scripts/check_selfplay_omission_witnesses.py','tests/fixtures/selfplay_journal/repairs.json','tests/fixtures/selfplay_control/pivot.json')
    for name in sources:
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={'schema':'native-queue-witnesses-v1','build':{'path':str(build.resolve()),'sha256':file_hash(build)},'profiles':profiles,'errors':0,
      'complete_diagnostic_games':base['complete_diagnostic_games']+mutant['complete_diagnostic_games'],'legal_prefixes':base['legal_prefixes']+mutant['legal_prefixes'],
      'boundaries':base['projected_boundaries']+mutant['projected_boundaries'],'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,
      'scope':'Focused queue root/method/foreign-reference/Move alias or callback tampering rejects, restores exact descriptors/references and continues; complete typed queue and all previous actor/journal/state/chance comparisons retained; not exhaustive reachability',
      'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,default=ROOT/'tmp/selfplay-p3r-build-final-02/build-manifest.json');p.add_argument('--schedule',type=Path,default=ROOT/'tmp/selfplay-p3r-start-01/fresh-schedule.json');a=p.parse_args();witnesses(a.out,a.build,a.schedule)
