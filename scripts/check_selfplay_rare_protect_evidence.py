"""Bind selected seeds to actual original/native complete Protect trajectories."""
from pathlib import Path
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import source_check,bound
from scripts.check_selfplay_gen5 import references
from scripts.check_selfplay_protect_reachability import protect_events
from src.doubles.selfplay.rare_protect import design,candidate,passes,validate_schedule
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.protect_transitions import words
from src.doubles.selfplay.provenance import file_hash,digest,write_json
SOURCES=('scripts/check_selfplay_rare_protect_evidence.py','scripts/check_selfplay_protect_reachability.py','src/doubles/selfplay/mechanics_statistics.py','src/doubles/selfplay/effects_statistics.py','config/selfplay/coverage_statistics.json')
def verify_prefix(row,game,index):
    d=design();seed=candidate(index)
    if row['construction_seed']!=seed or not passes(seed) or game['id']!=row['id'] or not game['complete']:raise ValueError('Selected complete trajectory changed')
    if game['initial']['gen5']['position']!=10 or game['initial']['gen5']['post_entry_words'] or len(game['preview']['chance']['state']['startup']['draws'])!=10:raise ValueError('Constructor/entry consumption changed')
    all_words=words(seed,game['boundaries'][-1]['gen5']['position'])
    if game['boundaries'][-1]['gen5']['post_entry_words']!=all_words[10:]:raise ValueError('Actual unpatched initial-seed words changed')
    events=list(protect_events(game,strict_json(ROOT/'config/selfplay/coverage_statistics.json')))
    if [e['counter'] for e in events[:6]]!=[3,9,27,81,243,729] or len(events)<6:raise ValueError('Rare counters not actually reached')
    for j,(frame,counter) in enumerate(zip(game['boundaries'][:6],[3,9,27,81,243,729],strict=True)):
        p=frame['state']['mons'][0]
        if frame['state']['turn']!=j+2 or p['stall_counter']!=counter or p['pp'][3]!=7-j or p['hp']!=game['initial']['state']['mons'][0]['hp'] or frame['gen5']['position']!=11+2*j:raise ValueError('Safe all-success prefix changed')
        if any(c['kind']!=1 or c['mega'] for c in frame['choices']):raise ValueError('Prefix switched or used Mega')
        if [c['slot'] for c in frame['choices']]!=[3,2,2,2] or any(c['target'] for c in frame['choices']):raise ValueError('Prefix departed from Protect/self boosts')
    for j,e in enumerate(events[:6]):
        if e['boundary']!=j+1 or e['ordinal']!=2*j+1 or e['word']!=all_words[e['ordinal']+10] or e['result']!=(e['word']*e['counter'])>>32 or (j<5 and not e['success']):raise ValueError('Protect ordinal/application mismatch')
    # A witness proves existence, regardless of the selected counter-729 result.
    return events[:6]
def check(out,run_path,search_path):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    m=verify_manifest(run_path);source_check(m);search=verify_manifest(search_path);source_check(search)
    if m['errors'] or search['selected_seeds']!=8 or m['complete_diagnostic_games']!=8 or m['native_training_teams_admitted'] or m['build']!=search['build']:raise ValueError('Clean exact selected campaign required')
    schedule=validate_schedule(strict_json(Path(m['artifacts']['schedule.json']['path'])));selected=strict_json(Path(search['artifacts']['search-result.json']['path']))
    if schedule!=strict_json(Path(search['artifacts']['selected-schedule.json']['path'])):raise ValueError('Search schedule replaced')
    results=[];hist={}
    for row,game,index in zip(schedule['games'],references(Path(m['artifacts']['reference.jsonl']['path'])),selected['indices'],strict=True):
        events=verify_prefix(row,game,index);results.append({'id':row['id'],'index':index,'construction_seed':row['construction_seed'],'boundaries':len(game['boundaries']),'events':events})
        for e in events:
            cell=hist.setdefault(str(e['counter']),{'attempts':0,'successes':0,'failures':0});cell['attempts']+=1;cell['successes']+=int(e['success']);cell['failures']+=int(not e['success'])
    out.mkdir(parents=True);write_json(out/'witnesses.json',results)
    for n in SOURCES:
        q=out/'source'/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    payload={'schema':'rare-protect-complete-witness-evidence-v1','campaign':bound(run_path),'search':bound(search_path),'games':8,'boundaries':sum(r['boundaries'] for r in results),'counter_contexts':hist,'all_six_counters_have_supported_driver_witnesses':True,'source_general_reachability_proof':False,'outcome_selected':True,'natural_frequency_samples':0,'independent_games_credit':0,'admission_games':0,'admission_boundaries':0,'native_training_teams_admitted':0,'complete_supported_domain_contract':False,'errors':[],'artifacts':{q.relative_to(out).as_posix():bound(q) for q in out.rglob('*') if q.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--run',type=Path,required=True);p.add_argument('--search',type=Path,required=True);a=p.parse_args();check(a.out,a.run,a.search)
