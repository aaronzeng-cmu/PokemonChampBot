"""Timing-corrected four-lane bridge; requires its own exact bounded acceptance.

The existing diagnostic controller keeps its one/two-lane guard. A future exact
review may authorize four independent one-lane benchmark jobs, never a long run.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse,json,sys,shutil,time,os
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.diversity_allocation_repair import read_contract
from scripts.benchmark_selfplay_diversity_coverage import run_host
from scripts.prepare_selfplay_diversity_coverage import prepare as prepare_bounded
from src.doubles.selfplay.diversity_coverage_execution import source_guard,create
from src.doubles.selfplay.campaign_execution import write_once,writer_lock
from src.doubles.selfplay.campaign_preparation import binding,fresh_output,seal
from src.doubles.selfplay.campaign_statistics import evaluate as historical_evaluate
from src.doubles.selfplay.diversity_mechanics_statistics import evaluate
from src.doubles.selfplay.provenance import digest,file_hash

SELF='scripts/review_gated_selfplay_four_lane_timing.py'
TEST='tests/selfplay/test_four_lane_benchmark_timing.py'
PROPOSAL_SCHEMA='review-required-timed-four-lane-benchmark-proposal-v1'
ACCEPTANCE_SCHEMA='independent-timed-four-lane-benchmark-acceptance-v1'
TIMING_PROTOCOL={
    'clock':'time.perf_counter; common parent clock, seconds',
    'preparation':'run entry through review/input checks and all job preparation, before executor creation',
    'host_group':'immediately before executor creation through all host futures and executor exit; includes launch skew, automatic host assessments, sampling and host log flushes',
    'post_run_audit':'host group end through all strict lane audits and aggregate trajectory/sample/statistic parity checks',
    'post_run_source_verification':'audit end through final source_guard',
    'orchestration_through_verification':'run entry through final source_guard; excludes final resource JSON and result sealing',
    'complete_command':'external durable outer command receipt, including final serialization and sealing',
    'comparison_metric':'host_group_seconds only; paired case seconds are host execution before its serial audit',
}


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def prepare(out,parent,evidence):
    out=fresh_output(out);old=verify_manifest(parent);source_guard(old)
    if (old['schema']!='review-required-four-lane-benchmark-proposal-v1'
            or old['execution_allowed'] is not False
            or any(old.get(k) is not False for k in ('long_campaign_allowed','third_team_admission_allowed','learner_scaling_allowed'))
            or (old['games'],old['lanes'],old['shard_size'],old['maximum_attempts_per_shard'])!=(32,4,4,1)):
        raise ValueError('Exact preserved closed parent bridge required')
    review=verify_manifest(evidence)
    if (review.get('schema')!='independent-p3ay-package-review-v1' or review.get('review_completed') is not True
            or review.get('diagnostic_evidence_reproduced') is not True or review.get('four_lane_benchmark_accepted') is not False):
        raise ValueError('Completed diagnostic review with benchmark acceptance pending required')
    contract=Path(old['contract']['path']);paired=Path(old['paired_benchmark']['path'])
    if binding(contract)!=old['contract'] or binding(paired)!=old['paired_benchmark']:
        raise ValueError('Preserved parent input changed')
    c=read_contract(contract);b=verify_manifest(paired)
    if b['contract']!=binding(contract) or b['strict_trajectory_and_statistics_parity'] is not True or b['four_lane_execution_performed'] is not False:
        raise ValueError('Complete exact two-lane paired benchmark required first')
    from src.doubles.selfplay.validation_sources import import_closure
    from scripts.run_selfplay_allocation_repair import EXTRA
    sources={n:file_hash(ROOT/n) for n in sorted(import_closure(ROOT,set(old['sources'])|{SELF,TEST}|EXTRA))}
    out.mkdir();allocation=read(c['artifacts']['benchmark-4-lanes.json']['path'])
    write_once(out/'allocation.json',allocation)
    for n in sources:
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    return seal(out,{'schema':PROPOSAL_SCHEMA,'parent_proposal':binding(parent),'repair_review_evidence':binding(evidence),
        'contract':binding(contract),'paired_benchmark':binding(paired),'timing_protocol':TIMING_PROTOCOL,'timing_protocol_digest':digest(TIMING_PROTOCOL),
        'sources':sources,'source_digest':digest(sources),'games':32,'lanes':4,'shard_size':4,'maximum_attempts_per_shard':1,
        'execution_allowed':False,'long_campaign_allowed':False,'third_team_admission_allowed':False,'learner_scaling_allowed':False,
        'review_required':'A separate exact source-bound independent four-lane benchmark acceptance. Existing P3AX diagnostic approval is insufficient.'})


def require_review(proposal,review):
    m=verify_manifest(proposal);source_guard(m)
    if (m['schema']!=PROPOSAL_SCHEMA or m['execution_allowed'] is not False
            or m.get('timing_protocol')!=TIMING_PROTOCOL or m.get('timing_protocol_digest')!=digest(TIMING_PROTOCOL)
            or any(m.get(k) is not False for k in ('long_campaign_allowed','third_team_admission_allowed','learner_scaling_allowed'))
            or (m['games'],m['lanes'],m['shard_size'],m['maximum_attempts_per_shard'])!=(32,4,4,1)):
        raise ValueError('Exact closed four-lane proposal required')
    if review is None:raise ValueError('Separate independent review required before any four-lane process starts')
    r=verify_manifest(review)
    if (r.get('schema')!=ACCEPTANCE_SCHEMA or r.get('accepted') is not True
            or r.get('proposal')!=binding(proposal) or r.get('source_digest')!=m['source_digest']
            or r.get('timing_protocol_digest')!=m['timing_protocol_digest']
            or r.get('only_bounded_benchmark') is not True or r.get('maximum_games')!=32 or r.get('maximum_lanes')!=4
            or any(r.get(k) is not False for k in ('long_campaign_allowed','third_team_admission_allowed','learner_scaling_allowed'))):
        raise ValueError('Review does not authorize this exact bounded four-lane bridge')
    return m


def audit_eight(folder):
    # Retain the exact already-frozen strict audit, changing only its local
    # expected case count. The union below still requires every one of32 cases.
    p=ROOT/'scripts/benchmark_selfplay_diversity_coverage.py';text=p.read_text(encoding='utf-8')
    anchor="if len(games)!=32:raise ValueError('Complete representative benchmark required')"
    if text.count(anchor)!=1:raise ValueError('Frozen strict audit anchor changed')
    text=text.replace(anchor,"if len(games)!=8:raise ValueError('Complete representative benchmark required')")
    ns={'__name__':'four_lane_audit_adapter','__file__':str(p)};exec(compile(text,str(p),'exec'),ns)
    return ns['audit_case'](folder)


def run(out,proposal,review):
    entered=time.perf_counter()
    m=require_review(proposal,review)  # before mkdir, jobs, power requests or subprocesses
    for key in ('contract','paired_benchmark'):
        if binding(Path(m[key]['path']))!=m[key]:raise ValueError('Reviewed bridge input changed: '+key)
    out=fresh_output(out);c=read_contract(Path(m['contract']['path']));paired=verify_manifest(Path(m['paired_benchmark']['path']))
    rows=read(c['artifacts']['benchmark.json']['path'])['games'];by_id={r['id']:r for r in rows}
    allocation=read(proposal.parent/'allocation.json')['lane_ids']
    if len(allocation)!=4 or any(len(ids)!=8 for ids in allocation) or sorted(i for ids in allocation for i in ids)!=sorted(by_id):
        raise ValueError('Exact32-case disjoint four-lane allocation required')
    out.mkdir()
    with writer_lock(out):
        write_once(out/'started.json',{'pid':os.getpid(),'review':binding(review),'at_unix_ns':time.time_ns()})
        jobs=[]
        for i,ids in enumerate(allocation):
            folder=out/f'lane-{i}';folder.mkdir();s=read(c['artifacts']['benchmark.json']['path'])
            s.update(games=[by_id[j] for j in ids],origin_kind='prospective-diagnostic',purpose='reviewed-four-lane-benchmark-no-credit')
            write_once(folder/'schedule.json',s);f=prepare_bounded(folder/'freeze',Path(c['build']['path']),folder/'schedule.json',4,1)
            jobs.append((folder,create(folder/'job',f)))
        peak=0;started=time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures=[pool.submit(run_host,folder,job) for folder,job in jobs]
            while not all(f.done() for f in futures):
                processes=psutil.Process(os.getpid()).children(recursive=True);rss=0
                for p in processes:
                    try:rss+=p.memory_info().rss
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                peak=max(peak,rss);time.sleep(.2)
            commands=[f.result() for f in futures]
        host_finished=time.perf_counter()  # common group boundary, before ANY serial audit
        if any(type(c.get('exit_code')) is not int or c['exit_code']!=0 for c in commands):
            raise ValueError('Benchmark host failed; preserve without retry')
        audits=[audit_eight(folder) for folder,job in jobs];games={};hs=[];xs=[]
        for (folder,job),a in zip(jobs,audits,strict=True):
            for ident,sha in a['games'].items():
                if str(ident) in games:raise ValueError('Duplicate benchmark case')
                games[str(ident)]=sha
            hs.extend(read(folder/'job/assessment/historical-samples.json'));xs.extend(read(folder/'job/assessment/extension-samples.json'))
        hs.sort(key=lambda s:s['id']);xs.sort(key=lambda s:s['id'])
        baseline=read(Path(paired['cases']['balanced-two']['audit']['path']))
        if (games!=baseline['games'] or historical_evaluate(hs)!=baseline['historical'] or evaluate(xs)!=baseline['extension']
                or digest(hs)!=baseline['historical_samples_sha256'] or digest(xs)!=baseline['extension_samples_sha256']):
            raise ValueError('Four-lane strict trajectories/statistics differ from paired two-lane benchmark')
        audit_finished=time.perf_counter()
        source_guard(m)
        verification_finished=time.perf_counter()
        group_seconds=host_finished-started
        baselines={name:paired['cases'][name]['seconds'] for name in ('strided-two','balanced-two')}
        if any(type(t) not in (int,float) or not 0<t<float('inf') for t in baselines.values()) or group_seconds<=0:
            raise ValueError('Positive finite host durations required for comparison')
        write_once(out/'resource-and-parity.json',{
            'host_group_seconds':group_seconds,'preparation_seconds':started-entered,
            'post_run_audit_seconds':audit_finished-host_finished,
            'post_run_source_verification_seconds':verification_finished-audit_finished,
            'orchestration_through_verification_seconds':verification_finished-entered,
            'phase_offsets_seconds':{'entered':0.,'host_started':started-entered,'host_finished':host_finished-entered,
                'audit_finished':audit_finished-entered,'source_verification_finished':verification_finished-entered},
            'timing_protocol':TIMING_PROTOCOL,'timing_protocol_digest':digest(TIMING_PROTOCOL),
            'host_execution_comparison':{'four_lane_seconds':group_seconds,'two_lane_seconds':baselines,
                'speedup_two_over_four':{name:t/group_seconds for name,t in baselines.items()},
                'metric':'common host execution; excludes preparation and post-run verification',
                'long_campaign_runtime_established':False},
            'maximum_sampled_aggregate_child_rss_bytes':peak,'sampling_interval_seconds':.2,'strict_parity':True,'commands':commands})
    return seal(out,{'schema':'reviewed-timed-four-lane-benchmark-result-v1','proposal':binding(proposal),'independent_review':binding(review),
        'timing_protocol_digest':digest(TIMING_PROTOCOL),
        'strict_trajectory_and_statistics_parity':True,'four_lane_execution_performed':True,'unique_games':32,
        'validation_credit':False,'admission':False,'long_campaign_started':False})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['prepare','run']);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--parent',type=Path);p.add_argument('--evidence',type=Path);p.add_argument('--proposal',type=Path);p.add_argument('--review',type=Path)
    a=p.parse_args();result=prepare(a.out,a.parent,a.evidence) if a.phase=='prepare' else run(a.out,a.proposal,a.review)
    print(json.dumps(binding(result)))
