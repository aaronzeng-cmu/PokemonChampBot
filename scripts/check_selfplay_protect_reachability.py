"""Bounded outcome-selected natural witnesses; never stochastic/admission credit."""
from pathlib import Path
import argparse,json,shutil,sys,subprocess,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_gen5 import references
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.mechanics_statistics import validate_observations
from src.doubles.selfplay.effects_statistics import application
from src.doubles.selfplay.provenance import file_hash,digest,write_json
SOURCES=('scripts/check_selfplay_protect_reachability.py','config/selfplay/protect_reachability.json')

def protect_events(game,design):
    validate_observations(game)
    for index,frame in enumerate(game['boundaries']):
        for e in frame['mechanics']:
            if e['role']!='protect':continue
            counter=e['to']-e['from'];a=application(e,design)
            if e['from']!=0 or e['application']['before']['source']['stall']!=counter or a['label']!='protect-'+str(counter):raise ValueError('Unbound Protect context')
            yield {'boundary':index,'counter':counter,'ordinal':e['ordinal'],'word':e['word'],'result':e['result'],'success':bool(a['success'])}

def check(out):
    out=out.resolve();spec_path=ROOT/'config/selfplay/protect_reachability.json';spec=strict_json(spec_path)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    if spec['schema']!='bounded-protect-witness-design-v1' or spec['maximum_games']!=1280 or spec['counters']!=[3,9,27,81,243,729] or spec['frequency_credit'] or spec['admission'] or spec['complete_supported_domain_contract'] or not spec['prior_frequency_verdicts_unchanged']:raise ValueError('Bounded witness scope changed')
    d=strict_json(ROOT/'config/selfplay/coverage_statistics.json');selected={};witnesses={};scanned=0;bindings=[];base=None
    for row in spec['runs']:
        path=ROOT/row['path']
        if file_hash(path)!=row['sha256']:raise ValueError('Historical run changed')
        m=verify_manifest(path)
        if m['errors'] or m['complete_diagnostic_games']!=256 or m['native_training_teams_admitted']:raise ValueError('Clean unadmitted historical campaign required')
        for name,r in m['artifacts'].items():
            if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=r['sha256']:raise ValueError('Historical runtime source changed')
        if base is not None and base!=m['build']:raise ValueError('Mixed builds')
        base=m['build'];bindings.append({'path':str(path),'sha256':file_hash(path)})
        schedule=strict_json(Path(m['artifacts']['schedule.json']['path']))
        for source,game in zip(schedule['games'],references(Path(m['artifacts']['reference.jsonl']['path'])),strict=True):
            scanned+=1
            if scanned>spec['maximum_games'] or source['id']!=game['id'] or not game['complete']:raise ValueError('Bounded complete case mismatch')
            for event in protect_events(game,d):
                if event['counter'] not in selected:
                    selected[event['counter']]={'id':game['id'],'historical_run':str(path),**event};witnesses[game['id']]=(source,game)
    if scanned!=spec['maximum_games']:raise ValueError('Incomplete bounded scan')
    out.mkdir(parents=True)
    missing=[n for n in spec['counters'] if n not in selected]
    write_json(out/'reachability.json',{'scanned_games':scanned,'found':[selected[n] for n in spec['counters'] if n in selected],'missing':missing,'all_counter_reachability_proved':False,'scope':'Actual unpatched P3x-driver witnesses only; absent witnesses are not an impossibility proof; no claim for every driver, context or future continuation','frequency_credit':0})
    template=strict_json(ROOT/'tmp/selfplay-p3x-start-01/schedule.json');write_json(out/'witness-schedule.json',{**template,'games':[r for r,g in witnesses.values()]})
    with (out/'historical-witnesses.jsonl').open('w',encoding='utf-8') as f:
        for r,g in witnesses.values():f.write(json.dumps(g,separators=(',',':'))+'\n')
    def run(label,args):
        start=time.perf_counter();r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=3600)
        write_json(out/(label+'-command.json'),{'args':args,'cwd':str(ROOT),'seconds':time.perf_counter()-start,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(label+': '+r.stderr[-1500:])
    run('fresh-witnesses',[sys.executable,'-u','scripts/check_selfplay_coverage.py','--build',base['path'],'--schedule',str(out/'witness-schedule.json'),'--out',str(out/'fresh')])
    fresh=verify_manifest(out/'fresh/run-manifest.json')
    if fresh['errors'] or fresh['complete_diagnostic_games']!=len(witnesses):raise ValueError('Fresh witness comparison failed')
    run('uninstrumented',['node','scripts/check_selfplay_stochastic_reference.js',base['path'],str(out/'witness-schedule.json'),str(out/'fresh/reference.jsonl'),str(out/'uninstrumented.json'),str(len(witnesses))])
    # Check the same selected actual draw in each fresh full transcript.
    repeats={g['id']:g for g in references(out/'fresh/reference.jsonl')}
    for counter,witness in selected.items():
        found=[e for e in protect_events(repeats[witness['id']],d) if e['ordinal']==witness['ordinal']]
        if found!=[{k:witness[k] for k in ('boundary','counter','ordinal','word','result','success')}]:raise ValueError('Natural witness was not reproduced')
    for name in SOURCES:
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={'schema':'bounded-protect-witness-run-v1','historical_runs':bindings,'scanned_historical_games':scanned,'found_counters':sorted(selected),'missing_counters':missing,'selected_witness_games':len(witnesses),'fresh_witness_boundaries':fresh['projected_boundaries'],'outcome_selected':True,'natural_frequency_samples':0,'independent_games_credit':0,'all_counter_reachability_proved':False,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();check(a.out)
