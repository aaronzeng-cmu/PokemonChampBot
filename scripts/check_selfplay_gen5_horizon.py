"""Two unchanged legal all-switch games through the pinned turn-1000 tie."""
from __future__ import annotations
import argparse,base64,hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import projection,compare_state,difference
from src.doubles.selfplay.gen5 import reset
from scripts.check_selfplay_gen5 import SOURCES,verify_reference_inputs
from src.doubles.selfplay.gen5 import NativeGen5Pool
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.provenance import digest,file_hash,write_json

def js_digest(value):
    # Match stable() + ECMAScript own-key order, including integer property keys.
    # Values remain complete; this only canonicalizes JSON storage spelling.
    def numbers(v):
        if isinstance(v,float) and v.is_integer():return int(v)
        if isinstance(v,list):return [numbers(x) for x in v]
        if isinstance(v,dict):
            index=lambda k:k.isascii() and k.isdecimal() and str(int(k))==k and int(k)<4294967295
            order=sorted((k for k in v if index(k)),key=int)+sorted((k for k in v if not index(k)),key=lambda k:k.encode('utf-16-be'))
            return {k:numbers(v[k]) for k in order}
        return v
    return hashlib.sha256(json.dumps(numbers(value),ensure_ascii=False,allow_nan=False,separators=(',',':')).encode('utf-8')).hexdigest()

def stored_actor(actor):
    return {'schema':actor.schema,'phase':actor.phase,'revision':actor.revision,'pairs':actor.pairs.tolist(),'preview_orders':actor.preview_orders.tolist(),
        'observation':{k:base64.b64encode(v.tobytes()).decode('ascii') if k=='context' else v.tolist() for k,v in actor.observation.items()}}

def check(out,build_path,schedule,reference_certificate=None):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh tmp output required')
    build=verify_manifest(build_path);rows=json.loads(schedule.read_text(encoding='utf-8'))['games']
    if len(rows)!=2 or any(r.get('patches') or r['cap']!=1002 for r in rows):raise ValueError('Two unchanged 1002-cap full games required')
    out.mkdir(parents=True);shutil.copyfile(schedule,out/'schedule.json')
    sources=tuple(dict.fromkeys((*SOURCES,'scripts/check_selfplay_gen5_horizon.py','scripts/selfplay_gen5_horizon.js')))
    source_hashes={name:file_hash(ROOT/name) for name in sources}
    for name in sources:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    import concurrent.futures
    def oracle(i,row):
        sub=out/str(i);sub.mkdir();write_json(sub/'schedule.json',{'games':[row],'admission':False});env=dict(os.environ);env['SELFPLAY_HORIZON_EDITS']=str(sub/'source-edits.json')
        args=['node',str(ROOT/'scripts/selfplay_gen5_horizon.js'),build['engine_root'],build['artifacts']['cohort.json']['path'],build['artifacts']['dex.json']['path'],str(sub/'schedule.json'),str(sub/'reference.jsonl'),build['history_certificate']['path'],str(build_path.resolve())]
        start=time.perf_counter();r=subprocess.run(args,env=env,capture_output=True,text=True,encoding='utf-8',timeout=1800)
        write_json(sub/'reference-command.json',{'args':args,'environment':{'SELFPLAY_HORIZON_EDITS':env['SELFPLAY_HORIZON_EDITS']},'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr,'seconds':time.perf_counter()-start})
        if r.returncode:raise RuntimeError(r.stderr)
        return sub/'reference.jsonl'
    if reference_certificate:raise ValueError('Fresh continuous source horizon required')
    if reference_certificate:
        cert=verify_manifest(reference_certificate)
        if cert['schema']!='logging-horizon-reference-v1' or cert['schedule_sha256']!=file_hash(schedule) or cert['complete_reference_games']!=2 or cert['boundaries']!=2000:raise ValueError('Incompatible reference certificate')
        equal_inputs=verify_reference_inputs(build,verify_manifest(Path(cert['build']['path'])))
        for name,sha in cert['reference_sources'].items():
            if name=='scripts/check_selfplay_dependencies.py':continue
            if file_hash(ROOT/name)!=sha:raise ValueError('Reference source changed: '+name)
        paths=[Path(cert['reference'])];write_json(out/'reference-certificate.json',{'path':str(reference_certificate.resolve()),'sha256':file_hash(reference_certificate),'equal_reference_metadata':equal_inputs,'comparison_only_revisions':['scripts/check_selfplay_gen5_horizon.py','scripts/check_selfplay_dependencies.py']})
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as workers:
            paths=list(workers.map(lambda xs:oracle(*xs),enumerate(rows)))
    with (out/'reference.jsonl').open('wb') as f:
        for path in paths:
            with path.open('rb') as source:shutil.copyfileobj(source,f)
    boundaries=games=actors=snapshots=flushes=max_backlog=max_lines=0;sequences=[];state=None
    with NativeGen5Pool(build_path,2) as pool:
        def equal(actual,expected,label):
            if actual!=expected:raise ValueError('Horizon mismatch '+label)
        def exports(frame,index,certified=None):
            values={'stream':pool.stream_trusted(index),'chance_state':{'startup':pool.startup_chance_trusted(index),'semantic':None if frame['stage']=='preview' else pool.semantic_chance_trusted(index)}}
            values.update({k:getattr(pool,k+'_trusted')(index) for k in ('dependencies','queue','forward','payload','constructor','transport')})
            if frame['stage']!='preview':
                values.update({k:getattr(pool,k+'_trusted')(index) for k in ('control','retention','callbacks')});values['future']=pool.future_trusted(index)
                values['components']=[pool.side_components(index,s) for s in range(2)];values['journals']=[pool.public_journal(index,s) for s in range(2)]
            values['views']=[pool.preview_view(index,s) for s in range(2)];values['actors']=[stored_actor(pool.preview_actor(index,s)) for s in range(2)]
            if certified is None:
                for k,v in values.items():equal(js_digest(v),frame['hashes'][k],k)
            else:equal(difference(values,certified[0]),None,'complete-restored-export-values')
            if index==0:
                for s in range(2):equal(stored_actor(project_actor(values['views'][s],pool.dex)),values['actors'][s],'independent-python-actor')
            log=pool.logging_trusted(index)
            if certified is None:equal(js_digest(log),frame['logging']['fingerprint'],'complete-raw-log-and-cursor')
            else:equal(difference(log,certified[1]),None,'complete-restored-raw-log-and-cursor')
            return values,log
        with (out/'reference.jsonl').open(encoding='utf-8') as f:
            for line in f:
                frame=json.loads(line);row=next(r for r in rows if r['id']==frame['id']);stage=frame['stage']
                if stage=='preview':reset(pool,row);exports(frame,0);actors+=2
                elif stage=='initial':state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0);exports(frame,0);actors+=2
                elif stage=='boundary':
                    snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
                    equal(pool.future_trusted(0,1),pool.future_trusted(1,1),'complete-snapshot-before')
                    revision=state['core']['roster']['revision'];state=pool.step_diagnostic(0,frame['choices'],revision);clone=pool.step_diagnostic(1,frame['choices'],revision)
                    equal(state,clone,'snapshot-state');equal(compare_state(projection(state,pool.ids['moves']['struggle']),frame['state']),None,'projected-state')
                    certified=None
                    for index in (0,1):
                        equal(pool.rewards_diagnostic(index),frame['rewards'],'reward');certified=exports(frame,index,certified);equal(pool.future_trusted(index,2),frame['chance'],'ordered-chance')
                    equal(pool.rewards_diagnostic(0),[0,0],'duplicate-reward');equal(pool.future_trusted(0,1),pool.future_trusted(1,1),'complete-snapshot-after')
                    boundaries+=1;actors+=4;snapshots+=1;sequences.append(digest({'state':state,'hashes':frame['hashes'],'log':frame['logging']['fingerprint']}))
                elif stage=='end':
                    equal((frame['complete'],frame['turn'],frame['winner']),(True,1001,None),'full-turn-limit-terminal')
                    equal(pool.logging_trusted(0),frame['final'],'final-raw-values');equal(pool.state_trusted(0)['winner'],2,'native-tie')
                    write_json(out/('final-'+row['id']+'.json'),frame);games+=1;flushes+=frame['audit']['flushes'];max_backlog=max(max_backlog,frame['audit']['max_backlog']);max_lines=max(max_lines,frame['audit']['max_submission_lines'])
                else:raise ValueError('Unknown horizon frame')
    if games!=2 or boundaries!=2000 or not flushes or max_backlog>950 or max_lines>450:raise ValueError('Incomplete horizon campaign')
    if any(file_hash(ROOT/name)!=old for name,old in source_hashes.items()):raise ValueError('Horizon source changed during execution')
    external={'reference-certificate':{'path':str(reference_certificate.resolve()),'sha256':file_hash(reference_certificate)}} if reference_certificate else {}
    payload={'schema':'continuous-gen5-horizon-run-v1','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},'complete_diagnostic_games':games,'projected_boundaries':boundaries,'actor_perspectives':actors,'snapshots':snapshots,'flushes':flushes,'maximum_backlog_observed':max_backlog,'maximum_submission_lines_observed':max_lines,'native_sequence_sha256':digest(sequences),'errors':0,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,
     'scope':'Full legal all-switch games without state patches through source turn>1000 tie; all prior exports, full raw protocol/cursor, actors, chance, rewards and snapshots checked; streaming exact fingerprints preserve complete values; not probability/admission evidence',
     'artifacts':{**{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()},**external}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);p.add_argument('--reference-certificate',type=Path);a=p.parse_args();check(a.out,a.build,a.schedule,a.reference_certificate)
