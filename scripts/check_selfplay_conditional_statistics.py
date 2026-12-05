"""Seal the fixed eight-cell conditional startup family after full comparison."""
from pathlib import Path
import argparse,sys,json,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_gen5 import references
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.coverage_driver import validate_schedule
from src.doubles.selfplay.conditional_chance import game_sample,evaluate
from src.doubles.selfplay.provenance import write_json,file_hash,digest

def check(out,schedule_path,runs):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    d=strict_json(ROOT/'config/selfplay/conditional_chance.json');schedule=validate_schedule(strict_json(schedule_path));expected={r['id']:r for r in schedule['games']}
    if len(expected)!=d['games']:raise ValueError('Complete conditional schedule required')
    samples=[];seen=set();bindings=[]
    for path in runs:
        m=verify_manifest(path)
        if m['errors'] or m['complete_diagnostic_games']!=m['gen5_previews'] or m['native_training_teams_admitted'] or m['build']['sha256']!=d['build_sha256']:raise ValueError('Clean exact-build comparison required')
        for name,row in m['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Comparison source drift')
        rows=strict_json(Path(m['artifacts']['schedule.json']['path']))['games'];bindings.append({'path':str(path.resolve()),'sha256':file_hash(path)})
        for row,game in zip(rows,references(Path(m['artifacts']['reference.jsonl']['path'])),strict=True):
            if row!=expected.get(row['id']) or row['id'] in seen or row['id']!=game['id'] or not game['complete']:raise ValueError('Missing, substituted or duplicate case')
            seen.add(row['id']);samples.append(game_sample(game,d))
    if seen!=set(expected):raise ValueError('Incomplete fixed family')
    result=evaluate(samples,d);out.mkdir(parents=True);write_json(out/'samples.json',samples);write_json(out/'statistics.json',result);shutil.copyfile(schedule_path,out/'schedule.json')
    for name in ('scripts/check_selfplay_conditional_statistics.py','src/doubles/selfplay/conditional_chance.py','config/selfplay/conditional_chance.json'):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={'schema':'conditional-startup-statistics-v1','runs':bindings,**result,'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','runs','tests')}))
    if result['distribution_rejections']:raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);p.add_argument('--runs',type=Path,nargs='+',required=True);a=p.parse_args();check(a.out,a.schedule,a.runs)
