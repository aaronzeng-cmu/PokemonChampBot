"""Bind the separate counter-729 success to a complete unpatched witness game."""
from pathlib import Path
import argparse,json,sys,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import bound,read,source_check
from scripts.check_selfplay_gen5 import references
from src.doubles.selfplay.rare_protect_success import candidate,passes,design
from src.doubles.selfplay.rare_protect import validate_schedule
from src.doubles.selfplay.provenance import file_hash,digest,write_json
SOURCES=('scripts/check_selfplay_rare_protect_success.py','scripts/check_selfplay_rare_protect_evidence.py','src/doubles/selfplay/rare_protect_success.py','config/selfplay/rare_protect_success.json')
def verify_success_prefix(row,game,index):
    path=ROOT/'scripts/check_selfplay_rare_protect_evidence.py';text=path.read_text(encoding='utf-8')
    old='from src.doubles.selfplay.rare_protect import design,candidate,passes,validate_schedule'
    if text.count(old)!=1:raise ValueError('Success prefix adapter drift')
    scope={'__file__':str(path),'__name__':'separate_success_prefix'};exec(compile(text.replace(old,'from src.doubles.selfplay.rare_protect_success import design,candidate,passes,validate_schedule'),str(path),'exec'),scope)
    events=scope['verify_prefix'](row,game,index);p=game['boundaries'][6]['state']['mons'][0]
    if not events[-1]['success'] or events[-1]['counter']!=729 or p['stall_counter']!=729 or p['pp'][3]!=1 or game['boundaries'][6]['gen5']['position']!=23:raise ValueError('No actual successful counter-729 transition')
    return events
def check(out,run_path,search_path):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    m=verify_manifest(run_path);s=verify_manifest(search_path);source_check(m);source_check(s)
    if m['errors'] or m['complete_diagnostic_games']!=1 or s['selected_seeds']!=1 or m['build']!=s['build'] or m['native_training_teams_admitted']:raise ValueError('Clean separate selected game required')
    d=design();freeze=read(Path(s['artifacts']['search-freeze.json']['path']))
    if freeze['design']!=d:raise ValueError('Separate prospective search changed')
    schedule=validate_schedule(read(Path(s['artifacts']['selected-schedule.json']['path'])))
    if schedule!=read(Path(m['artifacts']['schedule.json']['path'])):raise ValueError('Selected success schedule changed')
    result=read(Path(s['artifacts']['search-result.json']['path']));index=result['indices'][0]
    if result['trials']!=index+1 or not 0<=index<d['maximum_trials'] or result['limit']!=d['maximum_trials']:raise ValueError('Success bound/stop rule changed')
    row=schedule['games'][0];games=list(references(Path(m['artifacts']['reference.jsonl']['path'])))
    if len(games)!=1 or row['construction_seed']!=candidate(index) or not passes(row['construction_seed']):raise ValueError('Success candidate changed')
    # Same exact prefix verifier, with only the separate initial-seed selection
    # function replaced. The public game driver/design and comparator are shared.
    game=games[0];events=verify_success_prefix(row,game,index)
    p=game['boundaries'][6]['state']['mons'][0]
    out.mkdir(parents=True);write_json(out/'witness.json',{'id':row['id'],'index':index,'construction_seed':row['construction_seed'],'events':events,'after_success':{'stall_counter':p['stall_counter'],'protect_pp':p['pp'][3],'position':23}})
    for n in SOURCES:
        q=out/'source'/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    payload={'schema':'rare-protect-counter-729-success-evidence-v1','campaign':bound(run_path),'search':bound(search_path),'selected_games':1,'boundaries':len(game['boundaries']),'counter_729_successes':1,'outcome_selected':True,'natural_frequency_samples':0,'independent_games_credit':0,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'errors':[],'artifacts':{q.relative_to(out).as_posix():bound(q) for q in out.rglob('*') if q.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--search',type=Path,required=True);a=p.parse_args();check(a.out,a.run,a.search)
