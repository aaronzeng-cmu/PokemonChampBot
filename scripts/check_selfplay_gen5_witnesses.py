"""Reject/restore static dependencies and raw logging mutations with continuations."""
from __future__ import annotations
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.check_selfplay_gen5 import check,references
from scripts.check_selfplay_dependencies_witnesses import semantic_reference as dependencies_semantic_reference
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json
PROFILES=tuple([('domain-'+p,p,None) for p in ('owners','values','caches','storage','methods','timestamp','combined')]+[('chance-'+p,None,p) for p in ('owners','seed','methods','combined')]+[('all-combined','combined','combined')])

def semantic_reference(ref):
    r=dependencies_semantic_reference(ref)
    for step in [r['preview'],r['initial'],*r['boundaries']]:step['chance'].pop('witness')
    return r


def witnesses(out,build,schedule):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    rows=json.loads(schedule.read_text())['games'][:8]
    if len(rows)!=8 or any(r.get('patches') or r.get('domain_profile') or r.get('control_profile') or not r['cap'] for r in rows):raise ValueError('Eight unpatched full games required')
    pivot=json.loads((ROOT/'tests/fixtures/selfplay_control/pivot.json').read_text())['games']
    if len(pivot)!=1 or pivot[0].get('patches') or not pivot[0]['cap']:raise ValueError('One unchanged sealed pivot game required')
    rows=rows+[{**pivot[0],'id':'sealed-pivot'}];full_count=len(rows)
    prefixes=json.loads((ROOT/'tests/fixtures/selfplay_journal/repairs.json').read_text())['games']
    cases=[{**r,'id':f'basis-{i}'} for i,r in enumerate(rows)]+[{**r,'id':f'prefix-{i}','diagnostic_prefix':True} for i,r in enumerate(prefixes)]
    cases=[{**r,'chance_mode':'gen5'} for r in cases]+[{**r,'id':'legacy-'+r['id'],'chance_mode':'legacy'} for r in cases]
    full_count*=2;prefixes=prefixes+prefixes
    # Historical scripts were constructed against coupled draws. Every Gen5
    # prefix uniformly uses current legal menus; all seven legacy scripts stay.
    cases=[({**{k:v for k,v in r.items() if k!='scripted'},'id':'legal-gen5-'+r['id']} if r.get('chance_mode')=='gen5' and r.get('diagnostic_prefix') else r) for r in cases]
    out.mkdir(parents=True);write_json(out/'basis-schedule.json',{'games':cases,'admission':False})
    write_json(out/'mutant-schedule.json',{'games':[{**r,'id':f"{p}-{r['id']}",'domain_profile':domain,'chance_profile':chance} for p,domain,chance in PROFILES for r in cases],'admission':False})
    check(out/'basis',build,schedule_path=out/'basis-schedule.json')
    check(out/'mutants',build,schedule_path=out/'mutant-schedule.json')
    base=verify_manifest(out/'basis/run-manifest.json');mutant=verify_manifest(out/'mutants/run-manifest.json')
    bases=list(references(out/'basis/reference.jsonl'));mutants=references(out/'mutants/reference.jsonl');profiles=[]
    for label,domain_profile,chance_profile in PROFILES:
        changes=timestamps=boundaries=0
        for i,ref in enumerate(bases):
            actual=next(mutants)
            if semantic_reference(actual)!=semantic_reference(ref):raise ValueError('Dependency/logging counterfactual reference changed: '+actual['id'])
            index=next(i for i,p in enumerate(PROFILES) if p[0]==label)*len(bases)+i
            if mutant['per_game_sequence_sha256'][index]!=base['per_game_sequence_sha256'][i]:raise ValueError('Dependency/logging counterfactual native sequence changed')
            changes+=sum(s['dependencies']['witness']['changed']+s['logging']['witness']['rejected']+s['chance']['witness']['rejected'] for s in [actual['initial'],*actual['boundaries']]);timestamps+=sum(s['logging']['witness']['timestamps'] for s in [actual['initial'],*actual['boundaries']]);boundaries+=len(actual['boundaries'])
        if (label=='domain-timestamp' and (changes or not timestamps)) or (label!='domain-timestamp' and not changes):raise ValueError('Vacuous dependency/logging profile')
        profiles.append({'profile':label,'complete_games':full_count,'legal_prefixes':len(prefixes),'checked_boundaries':boundaries,'mutations':changes,'timestamp_mutations':timestamps,'reference_equal':True,'native_equal':True})
    try:next(mutants)
    except StopIteration:pass
    else:raise ValueError('Extra dependency/logging witnesses')
    write_json(out/'witnesses.json',profiles)
    if not base['control_pivot_states'] or not base['move_cursor_attribute_reads']:raise ValueError('Pivot/annotation witness missing')
    sources=('scripts/check_selfplay_gen5_witnesses.py','scripts/check_selfplay_dependencies_witnesses.py','scripts/check_selfplay_queue_witnesses.py','scripts/check_selfplay_forward_witnesses.py','scripts/check_selfplay_payload_witnesses.py','scripts/check_selfplay_constructor_witnesses.py','scripts/check_selfplay_transport_witnesses.py','scripts/check_selfplay_control_witnesses.py','scripts/check_selfplay_omission_witnesses.py','tests/fixtures/selfplay_journal/repairs.json','tests/fixtures/selfplay_control/pivot.json')
    for name in sources:
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={'schema':'native-continuous-gen5-witnesses-v1','build':{'path':str(build.resolve()),'sha256':file_hash(build)},'profiles':profiles,'errors':0,
      'complete_diagnostic_games':base['complete_diagnostic_games']+mutant['complete_diagnostic_games'],'legal_prefixes':base['legal_prefixes']+mutant['legal_prefixes'],
      'boundaries':base['projected_boundaries']+mutant['projected_boundaries'],'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,
      'scope':'All previous static/logging profiles, four RNG owner/seed/method profiles and their combined interaction reject/restore; numeric timestamps remain a positive omission witness; complete raw logs/queue and all previous actor/journal/state/chance comparisons retained; not exhaustive reachability',
      'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,default=ROOT/'tmp/selfplay-p3u-build-final-02/build-manifest.json');p.add_argument('--schedule',type=Path,default=ROOT/'tmp/selfplay-p3u-start-01/fresh-schedule.json');a=p.parse_args();witnesses(a.out,a.build,a.schedule)
