"""Reviewed native repair, balanced frozen allocation and real execution path.

The legacy preparation/acceptance remains historical. Bounded integration runs
use the real single-writer controller and unchanged admission/statistical floors.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,shutil,threading,time
from config.regulation import REGULATION
from . import campaign_execution as execution
from .reviewed_validation import SPEC,read_basis,preflight,source_names
from .campaign_preparation import binding,fresh_output,seal,validate_schedule
from .admission_campaign import (historical_schedules,collect_seeds,new_schedule,
    seal_freeze,copy_sources,ordered_single_attempts,check_lane_events,decision)
from .closed_driver import strict_json
from .provenance import write_json,file_hash

ROOT=Path(__file__).resolve().parents[3]
PLAN=ROOT/'config/selfplay/production_campaign.json'

def plan():
    p=strict_json(PLAN)
    if (p['schema']!='balanced-reviewed-validation-plan-v1' or p['games']!=6144
            or p['diagnostic_games']!=64 or p['lanes']!=4 or p['shard_size']!=16
            or p['allocation']!='policy-round-robin-v1' or p['training_admitted'] is not False
            or p['minimum_free_bytes']<2**35):raise ValueError('Production plan drift')
    return p

def allocate(rows,lanes):
    """Spread each policy's rows across every lane, preserving global row order."""
    if type(lanes) is not int or lanes not in (2,4):raise ValueError('Two or four fixed lanes required')
    counts={};out=[[] for _ in range(lanes)]
    for r in rows:
        policy=r['mechanics_policy'];i=counts.get(policy,0);out[i%lanes].append(r);counts[policy]=i+1
    return out

def prepare(out,build,schedule):
    out=fresh_output(out);s,b=preflight(build,schedule);d,_=read_basis();out.mkdir()
    shutil.copyfile(schedule,out/'schedule.json');shards=[]
    for offset in range(0,len(s['games']),16):
        name=f'shard-{len(shards):04d}.json';rows=s['games'][offset:offset+16]
        write_json(out/name,{**s,'games':rows});shards.append({'schedule':name,'ids':[r['id'] for r in rows]})
    copy_sources(out,source_names())
    return seal(out,{'schema':'reviewed-campaign-preparation-v1','basis':binding(SPEC),
        'format_id':REGULATION.doubles_format,'build':binding(build),'source':d['sources'],
        'shards':shards,'scheduled_games':len(s['games']),'training_admitted':False})

def read_preparation(path):
    from scripts.audit_selfplay_admission import verify_manifest
    m=verify_manifest(path);d,_=read_basis()
    if (m['schema']!='reviewed-campaign-preparation-v1' or m['basis']!=binding(SPEC)
            or m['source']!=d['sources'] or m['training_admitted'] is not False
            or m['format_id']!=REGULATION.doubles_format):raise ValueError('Reviewed preparation drift')
    schedule=Path(m['artifacts']['schedule.json']['path']);s,b=preflight(Path(m['build']['path']),schedule)
    flat=[]
    for r in m['shards']:
        rows=validate_schedule(strict_json(Path(m['artifacts'][r['schedule']]['path'])))['games']
        if [g['id'] for g in rows]!=r['ids'] or not 1<=len(rows)<=16:raise ValueError('Prepared shard changed')
        flat.extend(rows)
    if flat!=s['games'] or len(flat)!=m['scheduled_games']:raise ValueError('Prepared partition changed')
    return m,s

def freeze(out,diagnostic=False,lanes=None,replay_schedule=None):
    out=fresh_output(out);d,_=read_basis();p=plan();p={**p,'lanes':lanes or p['lanes']}
    if not diagnostic and not d.get('integration_review_accepted'):raise ValueError('Current integration requires independent milestone review before a long campaign')
    if replay_schedule and not diagnostic:raise ValueError('Admission validation cannot replay diagnostic seeds')
    p['games']=p['diagnostic_games'] if diagnostic else p['games']
    p['purpose']='integration-diagnostic' if diagnostic else 'admission-validation'
    template=ROOT/p['template'];t=validate_schedule(strict_json(template))
    history=historical_schedules();constructors,policies=collect_seeds(history)
    if replay_schedule:
        s=validate_schedule(strict_json(replay_schedule))
        if len(s['games'])!=64:raise ValueError('Benchmark replay must contain all 64 templates')
        for row,prior in zip(s['games'],t['games'],strict=True):
            if {k:v for k,v in row.items() if k not in ('id','seed','construction_seed')}!={k:v for k,v in prior.items() if k not in ('id','seed','construction_seed')}:raise ValueError('Benchmark template substitution')
        replay=binding(replay_schedule)
    else:
        s=new_schedule(t,p,constructors,policies);replay=None
    out.mkdir();write_json(out/'schedule.json',s);write_json(out/'basis.json',d)
    write_json(out/'historical-seeds.json',{'schedules':[binding(q) for q,_ in history],
        'constructor_seeds':sorted(map(list,constructors)),'policy_seeds':sorted(policies)})
    paths=[];build=ROOT/d['inputs']['build']['path']
    for i,rows in enumerate(allocate(s['games'],p['lanes'])):
        q=out/f'lane-{i}-schedule.json';write_json(q,{**s,'games':rows})
        prep=prepare(out/f'lane-{i}-preparation',build,q)
        paths.append(binding(execution.create(out/f'lane-{i}-session',prep)))
    copy_sources(out,source_names())
    return seal_freeze(out,{'schema':'frozen-reviewed-production-campaign-v1','plan':p,'basis':binding(SPEC),
        'build':binding(build),'requirements':d['requirements'],'template':binding(template),'replay_schedule':replay,
        'lanes':paths,'scheduled_games':p['games'],'format_id':REGULATION.doubles_format,'source':d['sources'],
        'historical_admission_credit':0,'training_admitted':False,'complete_admission_certificate':False,
        'frozen_at_unix_ns':time.time_ns()})

def read_freeze(path):
    from scripts.audit_selfplay_admission import verify_manifest
    path=path.resolve();m=verify_manifest(path);d,_=read_basis();p=plan()
    purpose=m['plan']['purpose']
    if purpose not in ('integration-diagnostic','admission-validation'):raise ValueError('Unknown campaign purpose')
    if purpose=='admission-validation' and not d['integration_review_accepted']:raise ValueError('Long campaign requires current integration review')
    expected={**p,'lanes':m['plan']['lanes'],'games':64 if purpose=='integration-diagnostic' else p['games'],'purpose':purpose}
    if (m['schema']!='frozen-reviewed-production-campaign-v1' or m['basis']!=binding(SPEC)
            or m['plan']!=expected or m['requirements']!=d['requirements'] or m['source']!=d['sources']
            or m['format_id']!=REGULATION.doubles_format or m['scheduled_games']!=expected['games']
            or m['build']!=binding(ROOT/d['inputs']['build']['path'])
            or m['training_admitted'] is not False or m['complete_admission_certificate'] is not False
            or m['historical_admission_credit']!=0):raise ValueError('Production freeze drift/promotion')
    if strict_json(path.parent/'basis.json')!=d or m['template']!=binding(ROOT/p['template']):raise ValueError('Frozen basis/template changed')
    s=validate_schedule(strict_json(path.parent/'schedule.json'));h=strict_json(path.parent/'historical-seeds.json')
    if m['replay_schedule']:
        q=Path(m['replay_schedule']['path'])
        if binding(q)!=m['replay_schedule'] or s!=strict_json(q):raise ValueError('Diagnostic replay changed')
    elif s!=new_schedule(strict_json(ROOT/p['template']),m['plan'],{tuple(c) for c in h['constructor_seeds']},set(h['policy_seeds'])):
        raise ValueError('Prospective diagnostic schedule changed')
    allocated=allocate(s['games'],m['plan']['lanes'])
    if len(m['lanes'])!=len(allocated):raise ValueError('Lane count changed')
    for i,(r,expected_rows) in enumerate(zip(m['lanes'],allocated,strict=True)):
        q=path.parent/f'lane-{i}-session/run-manifest.json'
        if binding(q)!=r:raise ValueError('Frozen session changed')
        head,catalog=execution.read_header(q)
        rows=[g for c in catalog for g in strict_json(Path(c['schedule']['path']))['games']]
        if rows!=expected_rows or head['build']!=m['build']:raise ValueError('Balanced lane allocation changed')
    return m,s

def run(path):
    path=path.resolve()
    with execution.writer_lock(path.parent):
        m,_=read_freeze(path);stopped=threading.Event()
        def lane(r):
            q=Path(r['path']);head,catalog=execution.read_header(q)
            events=execution.read_events(q.parent/'events.jsonl',head['manifest_sha256'])
            if events:raise ValueError('Production diagnostic already started; no reentry')
            for i in range(len(catalog)):
                if stopped.is_set():return
                if shutil.disk_usage(ROOT).free<m['plan']['minimum_free_bytes']:raise ValueError('Free-disk reserve reached')
                read_basis()
                result=execution.run(q,i)
                print(json.dumps({'lane':q.parent.name,'shard':i,**result}),flush=True)
                if result.get('outcome')!='succeeded':stopped.set();return
        def worker(r):
            try:lane(r)
            except BaseException:stopped.set();raise
        with ThreadPoolExecutor(max_workers=m['plan']['lanes']) as pool:
            futures=[pool.submit(worker,r) for r in m['lanes']]
            for f in futures:f.result()
        if stopped.is_set():raise ValueError('Frozen execution stopped after retained failure')

def assess(path,out):
    from scripts.audit_selfplay_admission import verify_manifest
    from scripts.check_selfplay_campaign_statistics import validate_run
    from scripts.check_selfplay_gen5 import references
    from .campaign_statistics import evaluate,sample
    from .archive_statistics_contract import pinned_dependencies
    out=fresh_output(out);path=path.resolve()
    with execution.writer_lock(path.parent):
        m,s=read_freeze(path);statuses=[]
        for r in m['lanes']:
            q=Path(r['path']);status=execution.status(q);head,_=execution.read_header(q)
            status['ordered_single_attempts']=ordered_single_attempts(execution.read_events(q.parent/'events.jsonl',head['manifest_sha256']));statuses.append(status)
        bindings=[binding(Path(r['path']).parent/'events.jsonl') for r in m['lanes']]
        runs=[r['result'] for status in statuses for r in status['completed_shards']];stat=None;samples=[];guard=None
        if all(t['all_shards_complete'] and t['clean_execution'] for t in statuses):
            manifests=[verify_manifest(Path(r['path'])) for r in runs];guard=pinned_dependencies(manifests)
            for result in manifests:
                rows=strict_json(Path(result['artifacts']['schedule.json']['path']))['games'];validate_run(result,rows,m['build'])
                for row,game in zip(rows,references(Path(result['artifacts']['reference.jsonl']['path'])),strict=True):
                    if row['id']!=game['id']:raise ValueError('Reference identity changed')
                    samples.append(sample(game))
            order={r['id']:i for i,r in enumerate(s['games'])}
            if len(samples)!=len(order) or {r['id'] for r in samples}!=set(order):raise ValueError('Missing/duplicate campaign samples')
            samples.sort(key=lambda r:order[r['id']]);stat=evaluate(samples)
            if pinned_dependencies(manifests)!=guard:raise ValueError('Statistical sources changed during assessment')
        verdict=decision(m['requirements'],statuses,stat)
        if stat and (stat['games'],stat['boundaries'])!=(verdict['validation_games'],verdict['validation_boundaries']):raise ValueError('Statistical/full comparison totals disagree')
        if m['plan']['purpose']=='integration-diagnostic':
            verdict['campaign_pass']=False;verdict['failure_reasons'].append('diagnostic-only-no-admission')
        read_freeze(path)
        if [binding(Path(r['path']).parent/'events.jsonl') for r in m['lanes']]!=bindings:raise ValueError('Execution changed during assessment')
        out.mkdir();write_json(out/'execution-status.json',statuses);write_json(out/'samples.json',samples);write_json(out/'statistics.json',stat);write_json(out/'statistical-provenance.json',guard)
        copy_sources(out,source_names())
        return seal(out,{'schema':'reviewed-production-assessment-v1','campaign':binding(path),'basis':binding(SPEC),
            'requirements':m['requirements'],**verdict,'runs':runs,'journals':bindings,'complete_admission_certificate':verdict['campaign_pass'],
            'native_training_teams_admitted':0,'training_admitted':False,'historical_admission_credit':0,'strength':'unmeasured'})
