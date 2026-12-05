"""Replay compact legal review prefixes against a new journal build."""
from __future__ import annotations
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset,run_oracle
from scripts.check_selfplay_battle import compare_state,projection,difference
from src.doubles.selfplay.journal import NativeJournalPool
from src.doubles.selfplay.provenance import digest,file_hash,write_json

def check(out,build_path):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    build=verify_manifest(build_path);out.mkdir(parents=True)
    schedule=ROOT/'tests/fixtures/selfplay_journal/repairs.json';shutil.copyfile(schedule,out/'schedule.json')
    rows=json.loads(schedule.read_text())['games'];refs=run_oracle(out,build,'scripts/selfplay_journal_oracle.js',out/'schedule.json',out/'reference.json')
    counts={'legal_prefixes':0,'boundaries':0,'journal_sides':0};errors=[]
    with NativeJournalPool(build_path,2) as pool:
        for row,ref in zip(rows,refs,strict=True):
            reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
            for n,step in enumerate(ref['boundaries']):
                snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
                rev=state['core']['roster']['revision'];state=pool.step_diagnostic(0,step['choices'],rev)
                clone=pool.step_diagnostic(1,step['choices'],rev)
                checks=[('snapshot',difference(state,clone)),('state',compare_state(projection(state,pool.ids['moves']['struggle']),step['state']))]
                for side in range(2):
                    checks.extend([('journal',difference(pool.public_journal(0,side),step['journals'][side])),('clone-journal',difference(pool.public_journal(1,side),step['journals'][side])),('components',difference(pool.side_components(0,side),step['components'][side]))])
                    counts['journal_sides']+=1
                checks.append(('rewards',difference(pool.rewards_diagnostic(0),step['rewards'])))
                for where,diff in checks:
                    if diff:errors.append({'case':row['id'],'label':row['label'],'boundary':n,'where':where,'difference':diff})
                counts['boundaries']+=1
            counts['legal_prefixes']+=1
    write_json(out/'errors.json',errors)
    for name in ('scripts/check_selfplay_journal_repairs.py','scripts/selfplay_journal_oracle.js','tests/fixtures/selfplay_journal/repairs.json'):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-journal-repairs-run-v1','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},**counts,'errors':len(errors),
        'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured',
        'scope':'Legal review prefixes, not complete games or admission evidence',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}));print(json.dumps(errors[:4]))
    if errors:raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();check(a.out,a.build)
