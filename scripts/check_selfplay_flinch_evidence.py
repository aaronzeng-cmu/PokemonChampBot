"""Verify complete normal-game transient trace ownership and PP blocking."""
from pathlib import Path
import sys,argparse,json,shutil,collections,re
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_gen5 import references
from src.doubles.selfplay.flinch_audit import verify_events,validate_schedule
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import file_hash,write_json,digest

def uid(ident):
    m=re.fullmatch(r'p([12])[ab]: r([0-5])',ident)
    if not m:raise ValueError('Unsupported flinch source identity')
    return (int(m[1])-1)*6+int(m[2])
def game_evidence(game):
    counts=collections.Counter();last={};contexts=collections.Counter()
    if game['initial']['flinch']:raise ValueError('Unexpected entry flinch')
    for step in game['boundaries']:
        events=verify_events(step['flinch']);rolls=[x for x in step['mechanics'] if x['role']=='secondary' and x['move']['id']=='fakeout'];applies=[x for x in events if x['kind']=='apply']
        if len(rolls)!=len(applies):raise ValueError('Missing or duplicated eligible flinch draw')
        for roll,event in zip(rolls,applies,strict=True):
            t=roll['application']['before']['target'];p=event['before']
            if roll['ordinal']+1!=event['position'] or uid(t['ident'])!=p['uid'] or t['hp']!=p['hp'] or t['status']!=p['status'] or roll['from']!=0 or roll['to']!=100 or not 0<=roll['result']<100 or roll['move']['secondaries']!=[{'chance':100}]:raise ValueError('Wrong original word/context ownership')
        blocks=[x for x in events if x['kind']=='block'];lines=[x for x in step['log'] if x.startswith('|cant|') and x.endswith('|flinch')]
        if len(blocks)!=len(lines):raise ValueError('Missing or duplicated flinch-block trace')
        for event in events:
            p=event['after'];counts[event['kind']]+=1
            if event['kind']=='apply':
                last[p['uid']]=p;contexts['apply-ko' if p['hp']==0 else 'apply-living']+=1
                contexts['apply-preexisting' if event['before']['flinch'] else 'apply-new-or-ko']+=1
            elif event['kind']=='block':
                prior=last.get(p['uid'])
                if prior is None or p['pp']!=prior['pp'] or p['actions']!=prior['actions']+1:raise ValueError('Flinch block spent PP or lost application history')
                contexts['block-status-'+p['status']]+=1
            else:last.pop(p['uid'],None)
    return {'id':game['id'],'complete':game['complete'],'boundaries':len(game['boundaries']),'events':dict(counts),'contexts':dict(contexts)}

def check(out,schedule,runs):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    scheduled=validate_schedule(strict_json(schedule));expected={r['id']:r for r in scheduled['games']};seen=set();results=[];bindings=[]
    for path in runs:
        m=verify_manifest(path)
        if m['errors'] or m['native_training_teams_admitted'] or m['complete_diagnostic_games']!=m['gen5_previews'] or m['flinch_boundary']!=m['projected_boundaries'] or m['flinch_restored_boundaries']!=m['projected_boundaries']:raise ValueError('Clean full normal-game trace required')
        rows=strict_json(Path(m['artifacts']['schedule.json']['path']))['games'];bindings.append({'path':str(path.resolve()),'sha256':file_hash(path)})
        for row,game in zip(rows,references(Path(m['artifacts']['reference.jsonl']['path'])),strict=True):
            if row!=expected.get(game['id']) or game['id'] in seen or not game['complete']:raise ValueError('Substituted, duplicate or incomplete game')
            seen.add(game['id']);results.append(game_evidence(game))
    if seen!=set(expected):raise ValueError('Missing scheduled games')
    counts=collections.Counter();contexts=collections.Counter()
    for result in results:counts.update(result['events']);contexts.update(result['contexts'])
    out.mkdir(parents=True);write_json(out/'games.json',results);shutil.copyfile(schedule,out/'schedule.json')
    for name in ('scripts/check_selfplay_flinch_evidence.py','src/doubles/selfplay/flinch_audit.py','config/selfplay/flinch_audit.json'):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={'schema':'normal-flinch-evidence-v1','games':len(results),'boundaries':sum(r['boundaries'] for r in results),'events':dict(counts),'contexts':dict(contexts),'errors':[],'runs':bindings,'statistical_frequency_claim':False,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k not in ('artifacts','runs')}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);p.add_argument('--runs',type=Path,nargs='+',required=True);a=p.parse_args();check(a.out,a.schedule,a.runs)
