"""Prepare the missing workload strata; execution needs separate exact acceptance.

128 fresh fixed cases, repeated for two/four CPU lanes, with actual eight-game
shards. Original controllers, native code, comparator and statistics stay intact.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,os,shutil,sys,time
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.benchmark_selfplay_diversity_coverage import run_host
from scripts.prepare_selfplay_diversity_coverage import prepare as prepare_bounded
from scripts.review_gated_selfplay_four_lane_timing import TIMING_PROTOCOL as PARENT_TIMING_PROTOCOL
from src.doubles.selfplay.diversity_allocation_repair import read_contract
from src.doubles.selfplay.diversity_sampling import schedule,block_allocation,policy_counts
from src.doubles.selfplay.diversity_coverage_execution import create,source_guard
from src.doubles.selfplay.campaign_execution import write_once,writer_lock
from src.doubles.selfplay.campaign_preparation import binding,fresh_output,seal
from src.doubles.selfplay.provenance import digest,file_hash
from src.doubles.selfplay.validation_sources import import_closure
from src.doubles.selfplay.campaign_statistics import evaluate as historical_evaluate
from src.doubles.selfplay.diversity_mechanics_statistics import evaluate

PROPOSAL_SCHEMA='pending-representative-eight-game-benchmark-scopes-v2'
ACCEPTANCE_SCHEMA='independent-representative-eight-game-benchmark-scopes-acceptance-v2'
TIMING_PROTOCOL={**PARENT_TIMING_PROTOCOL,
    'preparation':'start of EACH configuration through its job preparation; excludes shared outer review/input checks',
    'orchestration_through_verification':'start of EACH configuration through its final source_guard; excludes shared outer preflight, final JSON writing and sealing',
    'shared_outer_preflight':'authority/input checks and output creation before the first configuration; covered by the complete external CLI receipt, not per-configuration phase fields',
    'complete_command':'external durable outer command receipt including shared preflight, BOTH configurations, all serialization and final sealing',
    'comparison_metric':'per-configuration common host_group_seconds only; both configurations use identical start/end boundaries',
}
WEIGHTS={'protect-streak':24,'parprotect':8,'deepfreeze':16,'burn-long':8,'moonblast':8,
    'terrain':8,'hh-direct':16,'interaction':18,'suffix':4,'uniform':18}
SEED=320261238
EXTRA={'scripts/review_gated_selfplay_representative_benchmark.py','tests/selfplay/test_representative_benchmark.py',
    'src/doubles/selfplay/strict_difference_candidate.py','scripts/profile_selfplay_comparison_candidate.py',
    'tests/selfplay/test_strict_difference_candidate.py'}
EXTRA|={'scripts/review_gated_selfplay_representative_scopes.py','tests/selfplay/test_representative_scopes.py'}
DENIALS=('long_campaign_allowed','third_team_admission_allowed','learner_scaling_allowed')


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def require_binding(record):
    path=Path(record['path'])
    if binding(path)!=record:raise ValueError('Changed representative input binding')
    return path


def coverage(rows):
    result={}
    for policy in ('interaction','uniform'):
        cells={(r['mode'],*r['teams']) for r in rows if r['policy']==policy}
        expected={(mode,i,j) for mode in ('cts','ots') for i in range(3) for j in range(3)}
        if cells!=expected or sum(r['policy']==policy for r in rows)!=18:
            raise ValueError('Every omitted policy/mode/ordered-pair stratum required exactly once')
        result[policy]=[list(c) for c in sorted(cells)]
    if policy_counts(rows)!=WEIGHTS or len({r['id'] for r in rows})!=128:
        raise ValueError('Exact representative weights and 128 identities required')
    if len({tuple(r['construction_seed']) for r in rows})!=128:
        raise ValueError('Unique representative construction seeds required')
    return result


def prepare(out,parent,measured):
    out=fresh_output(out);p=verify_manifest(parent);source_guard(p)
    if p['schema']!='review-required-timed-four-lane-benchmark-proposal-v1' or len(p['sources'])!=302:
        raise ValueError('Preserved 302-source parent required')
    b=verify_manifest(measured)
    if (b['schema']!='accepted-four-lane-benchmark-release-v1' or b['proposal']!=binding(parent)
            or b['strict_parity_pass'] is not True or b['all_actual_exits_zero'] is not True
            or b['all_temporary_power_requests_released'] is not True or b['long_campaign_started'] is not False):
        raise ValueError('Complete measured parent benchmark required, still pending verdict review')
    contract=require_binding(p['contract']);c=read_contract(contract)
    sources={n:file_hash(ROOT/n) for n in sorted(import_closure(ROOT,set(p['sources'])|EXTRA))}
    exclusions=read(require_binding(c['artifacts']['seed-exclusions.json']))
    inputs=list(exclusions['schedules'])+[c['artifacts'][name] for name in ('diagnostic.json','benchmark.json','long-proposal.json')]
    seen=set()
    for record in inputs:
        s=read(require_binding(record));seen.update(tuple(r['construction_seed']) for r in s['games'])
    s=schedule(WEIGHTS,SEED,seen);cells=coverage(s['games'])
    costs=read(require_binding(c['artifacts']['policy-costs.json']))
    out.mkdir();write_once(out/'schedule.json',s);write_once(out/'coverage.json',cells)
    write_once(out/'seed-exclusions.json',{'inputs':inputs,'unique_excluded':len(seen),'excluded_digest':digest(sorted(seen)),
        'fresh_seed_digest':digest([r['construction_seed'] for r in s['games']]),'sample_credit':False})
    for lanes in (2,4):
        parts,loads,ordered=block_allocation(s['games'],lanes,costs['values'],8)
        write_once(out/f'allocation-{lanes}.json',{'lanes':lanes,'size':8,'loads':loads,
            'lane_ids':[[r['id'] for block in part for r in block] for part in parts],
            'interleaved_ids':[r['id'] for r in ordered]})
    for n in sources:
        target=out/'source'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,target)
    return seal(out,{'schema':PROPOSAL_SCHEMA,'parent':binding(parent),'measured_basis':binding(measured),'contract':binding(contract),
        'build':c['build'],'sources':sources,'source_digest':digest(sources),'timing_protocol':TIMING_PROTOCOL,
        'timing_protocol_digest':digest(TIMING_PROTOCOL),'unique_games':128,'maximum_executions':256,'configurations':[2,4],
        'shard_size':8,'maximum_attempts_per_shard':1,'weights':WEIGHTS,'schedule_seed':SEED,
        'origin':'Project coverage/performance challenge defaults, not disclosed author settings or long-weight frequency estimates',
        'execution_allowed':False,'review_status':'pending_exact_independent_bounded_acceptance',
        **{k:False for k in DENIALS},'validation_credit':False,'admission':False,'strength':'unmeasured',
        'comparator_candidate_used_by_runtime':False})


def require_review(proposal,review):
    p=verify_manifest(proposal);source_guard(p)
    if (p['schema']!=PROPOSAL_SCHEMA or p['execution_allowed'] is not False or p['weights']!=WEIGHTS or p['schedule_seed']!=SEED
            or (p['unique_games'],p['maximum_executions'],p['shard_size'],p['maximum_attempts_per_shard'])!=(128,256,8,1)
            or any(type(p[k]) is not int for k in ('unique_games','maximum_executions','shard_size','maximum_attempts_per_shard'))
            or p['configurations']!=[2,4] or p.get('comparator_candidate_used_by_runtime') is not False
            or p['timing_protocol']!=TIMING_PROTOCOL or p['timing_protocol_digest']!=digest(TIMING_PROTOCOL)
            or any(p.get(k) is not False for k in (*DENIALS,'validation_credit','admission'))):
        raise ValueError('Exact closed representative proposal required')
    if review is None:raise ValueError('Separate representative benchmark acceptance required before any job or process')
    r=verify_manifest(review)
    required={'schema':ACCEPTANCE_SCHEMA,'accepted':True,'proposal':binding(proposal),'source_digest':p['source_digest'],
        'timing_protocol_digest':p['timing_protocol_digest'],'reviewed_measured_basis':p['measured_basis'],
        'unique_games':128,'maximum_executions':256,'maximum_lanes':4,'shard_size':8,'maximum_attempts_per_shard':1,
        'configurations':[2,4],'only_bounded_benchmark':True,**{k:False for k in DENIALS},'validation_credit':False,'admission':False}
    if any(r.get(k)!=v or type(r.get(k)) is not type(v) for k,v in required.items()):
        raise ValueError('Review does not authorize this exact representative benchmark')
    return p


def audit_case(folder,count):
    if count not in (32,128):raise ValueError('Only declared complete representative case counts allowed')
    path=ROOT/'scripts/benchmark_selfplay_diversity_coverage.py';text=path.read_text(encoding='utf-8')
    anchor="if len(games)!=32:raise ValueError('Complete representative benchmark required')"
    if text.count(anchor)!=1:raise ValueError('Strict baseline audit anchor changed')
    text=text.replace(anchor,f"if len(games)!={count}:raise ValueError('Complete representative benchmark required')")
    ns={'__name__':'representative_count_adapter','__file__':str(path)};exec(compile(text,str(path),'exec'),ns)
    return ns['audit_case'](folder)


def execute_group(jobs):
    started=time.perf_counter();peak=0
    with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures=[pool.submit(run_host,folder,job) for folder,job in jobs]
        while not all(f.done() for f in futures):
            rss=0
            for process in psutil.Process(os.getpid()).children(recursive=True):
                try:rss+=process.memory_info().rss
                except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            peak=max(peak,rss);time.sleep(.2)
        commands=[future.result() for future in futures]
    finished=time.perf_counter()  # before audits, includes launch skew for both configurations
    if any(type(c.get('exit_code')) is not int or c['exit_code']!=0 for c in commands):
        raise ValueError('Representative host failed; preserve without retry')
    return {'host_group_seconds':finished-started,'maximum_sampled_aggregate_child_rss_bytes':peak,
        'sampling_interval_seconds':.2,'commands':commands}


def run(out,proposal,review):
    p=require_review(proposal,review)  # no output, power request or process before exact acceptance
    require_binding(p['parent']);require_binding(p['measured_basis']);require_binding(p['build'])
    out=fresh_output(out);s=read(require_binding(p['artifacts']['schedule.json']));coverage(s['games'])
    by_id={r['id']:r for r in s['games']};out.mkdir();cases={};reference=None
    with writer_lock(out):
        write_once(out/'started.json',{'pid':os.getpid(),'at_unix_ns':time.time_ns(),'review':binding(review)})
        for lanes in (2,4):
            started=time.perf_counter();case=out/f'lanes-{lanes}';case.mkdir()
            allocation=read(require_binding(p['artifacts'][f'allocation-{lanes}.json']))
            parts=allocation['lane_ids']
            if (len(parts)!=lanes or any(len(part)!=128//lanes for part in parts)
                    or sorted(i for part in parts for i in part)!=sorted(by_id)
                    or sorted(allocation['interleaved_ids'])!=sorted(by_id)):
                raise ValueError('Complete disjoint representative allocation required')
            jobs=[]
            ids_by_job=[allocation['interleaved_ids']] if lanes==2 else parts
            for i,ids in enumerate(ids_by_job):
                folder=case/f'job-{i}';folder.mkdir();rows=[by_id[j] for j in ids]
                write_once(folder/'schedule.json',{**s,'games':rows,'purpose':'representative-eight-game-benchmark-no-credit'})
                freeze=prepare_bounded(folder/'freeze',Path(p['build']['path']),folder/'schedule.json',8,2 if lanes==2 else 1)
                jobs.append((folder,create(folder/'job',freeze)))
            prepared=time.perf_counter();timing=execute_group(jobs);host_finished=time.perf_counter()
            audits=[audit_case(folder,128 if lanes==2 else 32) for folder,job in jobs]
            games={};hs=[];xs=[]
            for (folder,job),audit in zip(jobs,audits,strict=True):
                for ident,sha in audit['games'].items():
                    if str(ident) in games:raise ValueError('Duplicate representative case')
                    games[str(ident)]=sha
                hs.extend(read(folder/'job/assessment/historical-samples.json'));xs.extend(read(folder/'job/assessment/extension-samples.json'))
            hs.sort(key=lambda row:row['id']);xs.sort(key=lambda row:row['id'])
            if sorted(int(i) for i in games)!=sorted(by_id) or (len(hs),len(xs))!=(128,128):
                raise ValueError('Incomplete representative audit union')
            summary={'games':games,'historical':historical_evaluate(hs),'extension':evaluate(xs),
                'historical_samples_sha256':digest(hs),'extension_samples_sha256':digest(xs),
                'boundaries':sum(a['boundaries'] for a in audits)}
            if reference is not None and summary!=reference:raise ValueError('Paired representative trajectories/statistics differ')
            reference=summary;audited=time.perf_counter();source_guard(p);verified=time.perf_counter()
            timing.update(preparation_seconds=prepared-started,post_run_audit_seconds=audited-host_finished,
                post_run_source_verification_seconds=verified-audited,orchestration_through_verification_seconds=verified-started,
                timing_protocol=TIMING_PROTOCOL)
            write_once(case/'audit.json',summary);write_once(case/'timing.json',timing)
            cases[str(lanes)]={'audit':binding(case/'audit.json'),'timing':binding(case/'timing.json'),
                'host_group_seconds':timing['host_group_seconds'],'jobs':[binding(job) for folder,job in jobs]}
    return seal(out,{'schema':'reviewed-representative-eight-game-benchmark-result-v1','proposal':binding(proposal),
        'independent_review':binding(review),'cases':cases,'strict_trajectory_and_statistics_parity':True,
        'unique_games':128,'executions':256,'speedup_two_over_four':cases['2']['host_group_seconds']/cases['4']['host_group_seconds'],
        'validation_credit':False,'admission':False,'long_campaign_started':False,'strength':'unmeasured'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('phase',choices=['prepare','run'])
    parser.add_argument('--out',required=True,type=Path);parser.add_argument('--parent',type=Path);parser.add_argument('--measured',type=Path)
    parser.add_argument('--proposal',type=Path);parser.add_argument('--review',type=Path);a=parser.parse_args()
    result=prepare(a.out,a.parent,a.measured) if a.phase=='prepare' else run(a.out,a.proposal,a.review)
    print(json.dumps(binding(result)))
