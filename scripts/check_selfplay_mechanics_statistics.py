"""Seal prospective conditional-mechanic diagnostics without opening admission."""
from __future__ import annotations
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_gen5 import references
from src.doubles.selfplay.mechanics_statistics import validate_design,validate_observations,game_samples,evaluate
from src.doubles.selfplay.provenance import file_hash,write_json,digest

def check(out,design_path,schedule_path,runs):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    d=json.loads(design_path.read_text());validate_design(d);schedule=json.loads(schedule_path.read_text());out.mkdir(parents=True)
    if schedule['design_sha256']!=file_hash(design_path) or len(schedule['games'])!=d['games']:raise ValueError('Prospective design binding changed')
    expected={r['id']:r for r in schedule['games']};seen={};samples=[];bindings=[];builds=set();observed=0;native_words=0
    for path in runs:
        m=verify_manifest(path)
        if m['errors'] or m['native_training_teams_admitted'] or m['complete_diagnostic_games']!=m['gen5_previews']:raise ValueError('Clean complete Gen5 comparison required')
        builds.add(m['build']['sha256']);native_words+=m['unique_post_entry_words'];binding={'path':str(path.resolve()),'sha256':file_hash(path),'manifest_sha256':m['manifest_sha256']};bindings.append(binding)
        actual=json.loads(Path(m['artifacts']['schedule.json']['path']).read_text())['games']
        games=references(Path(m['artifacts']['reference.jsonl']['path']))
        for row,game in zip(actual,games,strict=True):
            if row['id'] in seen or row!=expected.get(row['id']) or game['id']!=row['id']:raise ValueError('Schedule duplication/substitution')
            seen[row['id']]=True;observed+=validate_observations(game);samples.append(game_samples(game,d))
    if set(seen)!=set(expected) or len(builds)!=1 or observed!=native_words:raise ValueError('Missing cases/words or mixed native builds')
    result=evaluate(samples,d);write_json(out/'samples.json',samples);write_json(out/'statistics.json',result)
    for name,path in [('design.json',design_path),('schedule.json',schedule_path)]:shutil.copyfile(path,out/name)
    for name in ('scripts/check_selfplay_mechanics_statistics.py','src/doubles/selfplay/mechanics_statistics.py'):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'mechanic-opportunity-statistics-v1','runs':bindings,'build_sha256':next(iter(builds)),**{k:v for k,v in result.items() if k!='tests'},'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
    if result['distribution_rejections']:raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--design',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);p.add_argument('--runs',type=Path,nargs='+',required=True);a=p.parse_args();check(a.out,a.design,a.schedule,a.runs)
