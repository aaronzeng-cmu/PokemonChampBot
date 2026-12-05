"""Seal the separate predeclared Moonblast family after full native comparison."""
from pathlib import Path
import argparse,sys,shutil,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_gen5 import references
from src.doubles.selfplay.moonblast_driver import validate_schedule
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.effects_statistics import game_sample
from src.doubles.selfplay.moonblast_statistics import evaluate
from src.doubles.selfplay.provenance import file_hash,digest,write_json

def check(out,run,schedule_path):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    d=strict_json(ROOT/'config/selfplay/moonblast_statistics.json');s=validate_schedule(strict_json(schedule_path));m=verify_manifest(run)
    if len(s['games'])!=d['games'] or m['errors'] or m['complete_diagnostic_games']!=d['games'] or m['native_training_teams_admitted']:raise ValueError('Full fixed clean campaign required')
    for name,row in m['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Comparison source drift')
    rows=strict_json(Path(m['artifacts']['schedule.json']['path']))['games']
    if rows!=s['games']:raise ValueError('Schedule substitution')
    samples=[]
    for row,game in zip(rows,references(Path(m['artifacts']['reference.jsonl']['path'])),strict=True):
        if row['id']!=game['id'] or not game['complete']:raise ValueError('Missing or incomplete game')
        samples.append(game_sample(game,d))
    result=evaluate(samples,d)
    if result['boundaries']!=m['projected_boundaries'] or result['unique_words']!=m['unique_post_entry_words']:raise ValueError('Denominator mismatch')
    out.mkdir(parents=True);write_json(out/'samples.json',samples);write_json(out/'statistics.json',result);shutil.copyfile(schedule_path,out/'schedule.json')
    for name in ('scripts/check_selfplay_moonblast_statistics.py','src/doubles/selfplay/moonblast_statistics.py','src/doubles/selfplay/moonblast_driver.py','src/doubles/selfplay/effects_statistics.py','src/doubles/selfplay/mechanics_statistics.py','config/selfplay/moonblast_statistics.json','config/selfplay/moonblast_driver.json'):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'moonblast-effect-statistics-v1','run':{'path':str(run.resolve()),'sha256':file_hash(run)},**result,'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
    if result['tests'][0]['distribution_rejected']:raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);a=p.parse_args();check(a.out,a.run,a.schedule)
