"""Compare baseline and counterfactual history continuations, with full native checks."""
from __future__ import annotations
import argparse,copy,json,re,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.check_selfplay_omissions import check,references
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json
PROFILES=('moves','results','boosts','damage','attacked','items','slot_used','bench_disable','combined')

def semantic_reference(ref):
    """Remove witness labels, diagnostic stacks and numeric wall-clock log stamps."""
    r=copy.deepcopy(ref);r.pop('id')
    for step in [r['initial'],*r['boundaries']]:
        step.pop('omissions')
        for word in step.get('trace',[]):word.pop('stack',None)
        if 'log' in step:step['log']=[line for line in step['log'] if not re.fullmatch(r'\|t:\|\d+',line)]
    return r

def witnesses(out,build,certificate,schedule):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    rows=json.loads(schedule.read_text())['games'][:8]
    if len(rows)!=8 or any(r.get('patches') or r.get('omission_profile') or not r['cap'] for r in rows):raise ValueError('Eight unpatched full basis games required')
    prefixes=json.loads((ROOT/'tests/fixtures/selfplay_journal/repairs.json').read_text())['games']
    cases=[{**r,'id':f'basis-{i}'} for i,r in enumerate(rows)]+[{**r,'id':f'prefix-{i}','diagnostic_prefix':True} for i,r in enumerate(prefixes)]
    out.mkdir(parents=True);write_json(out/'basis-schedule.json',{'games':cases,'admission':False})
    write_json(out/'mutant-schedule.json',{'games':[{**r,'id':f"{p}-{r['id']}",'omission_profile':p} for p in PROFILES for r in cases],'admission':False})
    check(out/'basis',build,schedule_path=out/'basis-schedule.json',certificate_path=certificate)
    check(out/'mutants',build,schedule_path=out/'mutant-schedule.json',certificate_path=certificate)
    base=verify_manifest(out/'basis/run-manifest.json');mutant=verify_manifest(out/'mutants/run-manifest.json')
    bases=list(references(out/'basis/reference.jsonl'));mutants=references(out/'mutants/reference.jsonl');rows_out=[]
    for profile in PROFILES:
        changes=boundaries=0
        for i,ref in enumerate(bases):
            actual=next(mutants)
            if semantic_reference(actual)!=semantic_reference(ref):raise ValueError('Counterfactual reference continuation changed: '+actual['id'])
            index=PROFILES.index(profile)*len(bases)+i
            if mutant['per_game_sequence_sha256'][index]!=base['per_game_sequence_sha256'][i]:raise ValueError('Counterfactual native sequence changed')
            changes+=sum(s['omissions']['changed'] for s in [actual['initial'],*actual['boundaries']]);boundaries+=len(actual['boundaries'])
        if changes<=0:raise ValueError('Vacuous witness profile: '+profile)
        rows_out.append({'profile':profile,'complete_games':8,'legal_prefixes':len(prefixes),'checked_boundaries':boundaries,'mutations':changes,'reference_equal':True,'native_equal':True})
    try:next(mutants)
    except StopIteration:pass
    else:raise ValueError('Unexpected witness rows')
    write_json(out/'witnesses.json',rows_out)
    for name in ('scripts/check_selfplay_omission_witnesses.py','tests/fixtures/selfplay_journal/repairs.json'):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={'schema':'history-omission-witnesses-v1','build':{'path':str(build.resolve()),'sha256':file_hash(build)},'certificate':{'path':str(certificate.resolve()),'sha256':file_hash(certificate)},
        'profiles':rows_out,'errors':0,'complete_diagnostic_games':base['complete_diagnostic_games']+mutant['complete_diagnostic_games'],
        'legal_prefixes':base['legal_prefixes']+mutant['legal_prefixes'],'boundaries':base['projected_boundaries']+mutant['projected_boundaries'],
        'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,
        'scope':'Source arguments supported by focused individual-group and combined counterfactual witnesses; not an exhaustive reachability proof',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,default=ROOT/'tmp/selfplay-p3l-build-final-01/build-manifest.json');p.add_argument('--certificate',type=Path,default=ROOT/'tmp/selfplay-p3l-proof-final-02/run-manifest.json');p.add_argument('--schedule',type=Path,default=ROOT/'tmp/selfplay-p3l-start-01/fresh-schedule.json');a=p.parse_args();witnesses(a.out,a.build,a.certificate,a.schedule)
