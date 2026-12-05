"""Seal actual-effect checks with fixed coverage, uncertainty and precision gates."""
from __future__ import annotations
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_gen5 import references
from src.doubles.selfplay.closed_driver import strict_json,validate_schedule
from src.doubles.selfplay.effects_statistics import game_sample,evaluate,cells,nominal_trials
from src.doubles.selfplay.mechanics_statistics import game_samples,evaluate as old_evaluate
from src.doubles.selfplay.provenance import write_json,file_hash,digest

def check(out,schedule_path,runs):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    d=strict_json(ROOT/'config/selfplay/effects_statistics.json');schedule=validate_schedule(strict_json(schedule_path));expected={r['id']:r for r in schedule['games']}
    if len(expected)!=d['games']:raise ValueError('Complete prospective schedule required')
    out.mkdir(parents=True);samples=[];previous=[];bindings=[];seen=set();words=0;builds=set()
    previous_design=strict_json(ROOT/'config/selfplay/mechanics_statistics.json')
    for path in runs:
        m=verify_manifest(path)
        if m['errors'] or m['native_training_teams_admitted'] or m['complete_diagnostic_games']!=m['gen5_previews']:raise ValueError('Clean full Gen5 comparison required')
        builds.add(m['build']['sha256']);words+=m['unique_post_entry_words'];bindings.append({'path':str(path.resolve()),'sha256':file_hash(path),'manifest_sha256':m['manifest_sha256']})
        rows=strict_json(Path(m['artifacts']['schedule.json']['path']))['games']
        for row,game in zip(rows,references(Path(m['artifacts']['reference.jsonl']['path'])),strict=True):
            if row!=expected.get(row['id']) or row['id'] in seen or game['id']!=row['id']:raise ValueError('Seed/row substitution or duplication')
            seen.add(row['id']);samples.append(game_sample(game,d));previous.append(game_samples(game,previous_design))
    if seen!=set(expected) or len(builds)!=1 or words!=sum(s['unique_words'] for s in samples):raise ValueError('Missing cases/words or mixed native builds')
    result=evaluate(samples,d);old=old_evaluate(previous,previous_design)
    write_json(out/'samples.json',samples);write_json(out/'statistics.json',result);write_json(out/'previous-opportunities.json',old)
    shutil.copyfile(ROOT/'config/selfplay/effects_statistics.json',out/'design.json');shutil.copyfile(schedule_path,out/'schedule.json')
    for name in ('scripts/check_selfplay_effects_statistics.py','src/doubles/selfplay/effects_statistics.py'):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'applied-effect-statistics-v1','runs':bindings,'build_sha256':next(iter(builds)),**{k:v for k,v in result.items() if k!='tests'},'previous_opportunity_rejections':old['distribution_rejections'],'previous_opportunity_coverage_missing':old['coverage_missing'],
     'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','runs')}))
    if result['distribution_rejections'] or old['distribution_rejections']:raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);p.add_argument('--runs',type=Path,nargs='+',required=True);a=p.parse_args();check(a.out,a.schedule,a.runs)
