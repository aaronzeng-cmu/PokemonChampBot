"""Bounded three-team differential diagnostics; never issue a capability or admission."""
from __future__ import annotations
import argparse
import base64
from collections import Counter
import itertools
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import difference,compare_state,projection
from src.doubles.selfplay.diversity_mechanics import NativeDiversityMechanicsPool as NativeDiversityPool
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.diversity_historical import collect
from src.doubles.selfplay.diversity_profile import Measurements
from src.doubles.selfplay.provenance import digest,file_hash,write_json

SOURCES=('scripts/check_selfplay_diversity_coverage.py','scripts/selfplay_sparse_coverage_policy.js','scripts/check_selfplay_diversity_integration.py','scripts/selfplay_diversity_historical_state.js','scripts/selfplay_diversity_integration_policy.js','src/doubles/selfplay/diversity_historical.py','scripts/check_selfplay_diversity_mechanics.py','src/doubles/selfplay/diversity_mechanics.py','scripts/selfplay_diversity_mechanics_state.js','src/doubles/selfplay/diversity_connected.py','scripts/selfplay_diversity_connected_state.js','scripts/selfplay_diversity_connected_payload.js','scripts/selfplay_diversity_connected_future.js','scripts/selfplay_diversity_connected_omissions.js','scripts/check_selfplay_diversity_connected.py','scripts/selfplay_diversity_coverage_oracle.js','src/doubles/selfplay/diversity.py','src/doubles/selfplay/diversity_certification.py','scripts/selfplay_diversity_certification_dependencies.js',
    'scripts/selfplay_chance_state.js','scripts/selfplay_callback_state.js','scripts/selfplay_constructor_state.js','scripts/selfplay_retention_state.js','scripts/selfplay_logging_state.js',
    'scripts/selfplay_reference_env.js','scripts/selfplay_actions.js','scripts/selfplay_knowledge.js',
    'scripts/selfplay_general_observation.js','src/doubles/selfplay/general_observation.py','scripts/check_selfplay_battle.py')

def prospective(repeats=4,schedule_seed=320261021):
    if type(repeats) is not int or not 1<=repeats<=8:raise ValueError('Bounded positive repeats required')
    if type(schedule_seed) is not int or not 0<=schedule_seed<1<<32:raise ValueError('Explicit unsigned schedule seed required')
    rng=random.Random(schedule_seed);rows=[]
    for repeat,mode,teams in itertools.product(range(repeats),('cts','ots'),itertools.product(range(3),repeat=2)):
        perms=[rng.sample(list(range(6)),6) for _ in range(2)];bring=[]
        for side,team in enumerate(teams):
            original=[0,3,1,4] if team==2 and repeat%2==0 else [3,0,2,5] if team==2 else rng.sample(list(range(6)),4)
            bring.extend(perms[side].index(i) for i in original)
        rows.append({'id':len(rows),'construction_seed':[rng.randrange(65536) for _ in range(4)],'seed':rng.randrange(1<<32),
            'policy_seed':rng.randrange(1<<32),'teams':list(teams),'permutations':perms,'bring':bring,'mode':mode,
            'cap':512,'policy':'coverage' if repeat%2==0 else 'uniform','audit_rng':True})
    return {'schema':'native-diversity-schedule-v1','origin':'Prospective project diagnostic defaults; not disclosed author settings',
        'schedule_seed':schedule_seed,'games':rows,'admission':False}

def actor(ref):
    return {**ref,'observation':{**ref['observation'],'context':list(base64.b64decode(ref['observation']['context'],validate=True))}}

def projected(state,struggle):
    p=projection(state,struggle)
    # This oracle observes the unmodified stream; it does not classify draws
    # by the old two-team channel/stack contract. Complete words compare below.
    for k in ('draws','queue_draws','residual_draws'):p.pop(k)
    return p

def check(out,build_path,schedule_path):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    build=verify_manifest(build_path);schedule=json.loads(schedule_path.read_text(encoding='utf-8'))
    from scripts.build_selfplay_diversity_coverage import verify_runtime_build
    verify_runtime_build(build)
    from scripts.build_selfplay_diversity_integration import SOURCES as INTEGRATION_SOURCES
    if build.get('diversity_integration_extension')!='three-team-historical-application-diagnostic-v1':raise ValueError('Integrated diagnostic build required')
    for name in INTEGRATION_SOURCES:
        if file_hash(ROOT/name)!=build['artifacts']['source/'+name]['sha256']:raise ValueError('Integrated source drift: '+name)
    if schedule['admission'] is not False or schedule['schema']!='native-diversity-schedule-v1':raise ValueError('Diagnostic schedule required')
    if not schedule['games'] or len({r['id'] for r in schedule['games']})!=len(schedule['games']):raise ValueError('Unique explicit cases required')
    out.mkdir(parents=True);shutil.copyfile(schedule_path,out/'schedule.json');start=time.perf_counter()
    source_hashes={n:file_hash(ROOT/n) for n in SOURCES}
    args=['node',str(ROOT/'scripts/selfplay_diversity_coverage_oracle.js'),build['engine_root'],build['artifacts']['cohort.json']['path'],
        build['artifacts']['dex.json']['path'],str(out/'schedule.json'),str(out/'reference.jsonl'),str(build_path.resolve())]
    t=time.perf_counter();r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',timeout=1200)
    reference_seconds=time.perf_counter()-t
    write_json(out/'reference-command.json',{'args':args,'exit_code':r.returncode,'seconds':reference_seconds,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stderr)
    errors=[];counts=Counter();coverage=Counter();hashes=[];historical_samples=[];t=time.perf_counter()
    timing=Measurements(schedule.get('timing_audit') is True)
    original_difference,original_compare=difference,compare_state
    def strict_difference(*a,**kw):return timing.call('strict.general-comparison',original_difference,*a,**kw)
    def strict_state(*a,**kw):return timing.call('strict.projected-state',original_compare,*a,**kw)
    def compare(a,b,where):
        if d:=strict_difference(a,b):raise ValueError(json.dumps({'where':where,'difference':d}))
    with timing.pool(NativeDiversityPool,build_path,2) as pool,(out/'reference.jsonl').open(encoding='utf-8') as refs,(out/'receipts.jsonl').open('x',encoding='utf-8') as receipts:
        for row in schedule['games']:
            ref=json.loads(next(refs));n=-2
            try:
                compare(ref['id'],row['id'],'case-id')
                pool.reset_preview_diagnostic(0,row['construction_seed'],row['seed'],row['teams'],row['permutations'],row['mode'])
                pool.enable_gen5_diagnostic(0)
                def actors(ref,index=0):
                    for side in range(2):
                        compare(pool.preview_view(index,side),ref['views'][side],'complete-actor-dto')
                        native=pool.actor_view(index,side).as_json()
                        compare(native,actor(ref['actors'][side]),'independent-js-actor')
                        compare(native,project_actor(ref['views'][side],pool.dex).as_json(),'independent-python-actor')
                        counts['actor_sides']+=1
                def proof(expected,index=0,entry=True):
                    if expected is None:return
                    native=pool.certification_protocol_trusted(index);compare(native,expected['protocol'],'independent-dependencies-raw-log-startup')
                    if entry:
                        compare(pool.certification_state_trusted(index),expected['state'],'independent-retained-callback-constructor-state')
                        compare(pool.connected_state_trusted(index),expected['connected'],'expanded-six-layer-state')
                        compare(pool.mechanic_events_trusted(index),expected['mechanic_events'],'actual-mechanic-events')
                        compare(pool.certification_semantic_trusted(index),expected['semantic'],'independent-semantic-draw-role-range-result')
                    audit=expected['logging_audit'];counts['logging_max_backlog']=max(counts['logging_max_backlog'],audit['max_backlog'])
                    counts['logging_max_submission_lines']=max(counts['logging_max_submission_lines'],audit['max_submission_lines'])
                    counts['proof_states']+=1
                    if not entry and index==0:counts['dependency_mutation_rejections']+=expected['guard_rejections']
                actors(ref['preview']);proof(ref['preview']['proof'],entry=False);counts['previews']+=1
                state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
                if schedule.get('certification') is not False and row.get('mechanic_audit') is not False:pool.enable_mechanic_audit(0)
                def boundary(expected,index=0):
                    state=pool.state_trusted(index)
                    if d:=strict_state(projected(state,pool.ids['moves']['struggle']),expected['state']):raise ValueError(json.dumps({'where':'projected-state','difference':d}))
                    compare(pool.effects_trusted(index),expected['effects'],'side-state-and-effective-speeds')
                    stream=pool.stream_trusted(index);compare(stream['cursor'],expected['cursor'],'gen5-cursor')
                    compare(stream['entry_seed'],ref['entry'],'gen5-entry')
                    if row['audit_rng']:compare(stream['post_entry_words'],expected['words'],'complete-post-entry-words')
                    actors(expected,index);proof(expected['proof'],index)
                    return state
                n=-1;boundary(ref['initial']);counts['entries']+=1
                for n,b in enumerate(ref['boundaries']):
                    snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
                    revision=state['core']['roster']['revision']
                    state=pool.step_diagnostic(0,b['choices'],revision);clone=pool.step_diagnostic(1,b['choices'],revision)
                    compare(state,clone,'snapshot-owned-state');compare(pool.rewards_diagnostic(0),b['rewards'],'reward');compare(pool.rewards_diagnostic(1),b['rewards'],'restored-reward');boundary(b);boundary(b,1)
                    compare(pool.preview_state_trusted(0),pool.preview_state_trusted(1),'snapshot-owned-preview')
                    compare(pool.history_trusted(0),pool.history_trusted(1),'snapshot-owned-history')
                    
                    compare(pool.rewards_diagnostic(0),[0,0],'reward-once')
                    counts['boundaries']+=1;counts['restored_boundaries']+=1
                    receipts.write(json.dumps({'game':row['id'],'boundary':n,'reference_sha256':digest(b),'native_state_sha256':digest(state),
                        'effects_sha256':digest(pool.effects_trusted(0)),'stream_sha256':digest(pool.stream_trusted(0))})+'\n')
                if not ref['complete'] or state['core']['roster']['phase']!=4:raise ValueError('Game cutoff is not completion')
                if row.get('historical_audit') is True:
                    historical_samples.append(collect(ref,row));counts['historical_events']+=historical_samples[-1]['unique_words']
                counts['complete_games']+=1
                for ev in pool.history_trusted(0):
                    if ev['kind']==2:coverage['move:'+str(ev['detail'])]+=1
                events=ref['boundaries'][-1]['views'][0]['observation']['public']['events']
                for event in events:
                    if event['type'] in ('-sidestart','-sideend','-mega','-fail'):coverage[event['type']]+=1
                hashes.append(digest({'id':row['id'],'reference':ref,'final':state}))
                print(json.dumps({'game':row['id'],'complete':True,'boundaries':len(ref['boundaries'])}),flush=True)
            except (ValueError,RuntimeError) as exc:
                errors.append({'game':row['id'],'boundary':n,'error':str(exc)})
                evidence={'case':row,'error':errors[-1],'reference':ref}
                try:evidence['native']={'state':pool.state_trusted(0),'effects':pool.effects_trusted(0),'views':[pool.preview_view(0,s) for s in range(2)],'stream':pool.stream_trusted(0)}
                except ValueError as capture_error:evidence['native_capture_error']=str(capture_error)
                write_json(out/f"failure-{row['id']}.json",evidence)
                print(json.dumps(errors[-1]),flush=True)
        if next(refs,None) is not None:raise ValueError('Extra reference games')
    native_seconds=time.perf_counter()-t;write_json(out/'errors.json',errors);write_json(out/'historical-samples.json',historical_samples);write_json(out/'timings.json',timing.report())
    for name,sha in source_hashes.items():
        if file_hash(ROOT/name)!=sha:raise ValueError('Diagnostic source changed during run')
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-diversity-certification-run-v1','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},
        'schedule_sha256':file_hash(schedule_path),'counts':dict(counts),'coverage':dict(coverage),'errors':len(errors),
        'reference_seconds':reference_seconds,'native_audit_seconds':native_seconds,'seconds':time.perf_counter()-start,
        'native_training_teams_admitted':0,'strength':'unmeasured','complete_supported_domain_contract':False,
        'trajectory_sha256':digest(hashes),'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
    if errors or counts['complete_games']!=len(schedule['games']):raise SystemExit(1)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path);p.add_argument('--build',type=Path)
    p.add_argument('--schedule',type=Path,required=True);p.add_argument('--prepare',action='store_true');p.add_argument('--repeats',type=int,default=4)
    p.add_argument('--schedule-seed',type=int,default=320261021)
    a=p.parse_args()
    if a.prepare:
        if a.schedule.exists():raise ValueError('Do not replace a frozen schedule')
        write_json(a.schedule,prospective(a.repeats,a.schedule_seed))
    else:
        if not a.out or not a.build:p.error('--out and --build required')
        check(a.out,a.build,a.schedule)
