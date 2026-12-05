"""Freeze a complete unlaunched campaign proposal and bounded coverage evidence.

No command runs a long campaign, four CPU lanes, admission or learner scaling.
"""
from pathlib import Path
from collections import defaultdict
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_diversity_coverage import SOURCES as BUILD_SOURCES
from scripts.check_selfplay_diversity_coverage import SOURCES as CHECK_SOURCES
from scripts.prepare_selfplay_diversity_coverage import prepare as bounded_prepare
from src.doubles.selfplay.diversity_sampling import schedule,allocate,block_allocation,LONG_WEIGHTS,DIAGNOSTIC_WEIGHTS,BENCHMARK_WEIGHTS,seed_digest
from src.doubles.selfplay.diversity_campaign_gates import SPEC,specification,source_evidence
from src.doubles.selfplay.validation_sources import import_closure
from src.doubles.selfplay.provenance import digest,file_hash,write_json
from src.doubles.selfplay.campaign_preparation import fresh_output,binding,seal

EXTRA={'scripts/prepare_selfplay_diversity_campaign.py','src/doubles/selfplay/diversity_sampling.py',
 'src/doubles/selfplay/diversity_campaign_gates.py','config/selfplay/diversity_campaign_gates.json',
 'src/doubles/selfplay/diversity_coverage_execution.py','scripts/prepare_selfplay_diversity_coverage.py',
 'scripts/run_selfplay_diversity_coverage.py','tests/selfplay/test_diversity_coverage.py',
 'scripts/assess_selfplay_diversity_campaign.py','scripts/benchmark_selfplay_diversity_coverage.py'}
EXCLUSIONS=(
 'tmp/selfplay-p3at-schedule-probe-01.json','tmp/selfplay-p3at-schedule-fresh-01.json',
 'tmp/selfplay-p3au-freeze-01/fresh-schedule.json','tmp/selfplay-p3av-freeze-01/fresh.json',
 'tmp/selfplay-p3av-freeze-01/none.json','tmp/selfplay-p3av-probe-schedule-01.json',
 'tmp/selfplay-p3aw-probe-schedule-01.json','tmp/selfplay-p3aw-freeze-01/fresh-0.json','tmp/selfplay-p3aw-freeze-01/fresh-1.json',
 'tmp/selfplay-p3ax-probe-schedule-01.json','tmp/selfplay-p3ax-suffix-probe-schedule-01.json',
 'tmp/selfplay-p3ax-sampling-plan-01/schedule.json','tmp/selfplay-p3ax-readiness-rebind-01/schedule.json',
 'tmp/p3ax-independent-review-01/independent-smoke-schedule.json',
 'tmp/selfplay-p3ay-probe-schedule-01.json','tmp/selfplay-p3ay-probe-schedule-02.json')


def names():
    f=verify_manifest(ROOT/'tmp/selfplay-p3ax-freeze-02/run-manifest.json')
    return import_closure(ROOT,set(f['sources'])|set(BUILD_SOURCES)|set(CHECK_SOURCES)|EXTRA)


def exclusions():
    rows=[];seeds=set()
    for name in EXCLUSIONS:
        p=ROOT/name;s=json.loads(p.read_text(encoding='utf-8'));rows.append(binding(p))
        seeds|={tuple(r['construction_seed']) for r in s['games']}
    return rows,seeds


def costs():
    """Prior uncredited probe/preserved diagnostic boundary-work estimates."""
    cases=defaultdict(list);sources=[]
    for name in ('tmp/selfplay-p3ay-probe-01/run-manifest.json','tmp/selfplay-p3ay-probe-02/run-manifest.json'):
        p=ROOT/name;m=verify_manifest(p);sources.append(binding(p));s=json.loads(Path(m['artifacts']['schedule.json']['path']).read_text())
        with Path(m['artifacts']['reference.jsonl']['path']).open(encoding='utf-8') as f:
            for row,line in zip(s['games'],f,strict=True):cases[row['policy']].append(len(json.loads(line)['boundaries']))
    old=json.loads((ROOT/'tmp/selfplay-p3ax-sampling-plan-01/schedule.json').read_text())
    samples=json.loads((ROOT/'tmp/selfplay-p3ax-job-01/assessment/historical-samples.json').read_text())
    sources.extend([binding(ROOT/'tmp/selfplay-p3ax-sampling-plan-01/run-manifest.json'),binding(ROOT/'tmp/p3ax-independent-review-01/acceptance/run-manifest.json')])
    for row,s in zip(old['games'],samples,strict=True):
        if row['policy'] in ('uniform','interaction','suffix'):cases[row['policy']].append(s['boundaries'])
    values={k:sum(b*(b+1) for b in v)/len(v) for k,v in cases.items()}
    if set(values)!=set(LONG_WEIGHTS):raise ValueError('All fixed policies need a prior work estimate')
    return {'unit':'prior mean boundary*(boundary+1), a scheduling heuristic, not measured seconds or a resource bound',
            'sources':sources,'values':values,'probe_games_per_policy':{k:len(v) for k,v in cases.items()}}


def copy_sources(out,sources):
    for n in sources:
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)


def prepare(out,build):
    out=fresh_output(out);d=specification();b=verify_manifest(build);source=source_evidence(build)
    prior=verify_manifest(ROOT/'tmp/selfplay-p3ax-freeze-02/run-manifest.json')
    sources={n:file_hash(ROOT/n) for n in sorted(names())}
    if any(sources.get(n)!=h for n,h in prior['sources'].items()):raise ValueError('Accepted source drift')
    bindings,seeds=exclusions();cost=costs()
    diag=schedule(DIAGNOSTIC_WEIGHTS,320261234,seeds);seeds|={tuple(r['construction_seed']) for r in diag['games']}
    bench=schedule(BENCHMARK_WEIGHTS,320261235,seeds,origin='paired-benchmark-no-statistical-credit');seeds|={tuple(r['construction_seed']) for r in bench['games']}
    long=schedule(LONG_WEIGHTS,320261236,seeds,origin='unlaunched-full-validation-proposal')
    out.mkdir(parents=True);write_json(out/'diagnostic.json',diag);write_json(out/'benchmark.json',bench);write_json(out/'long-proposal.json',long)
    write_json(out/'seed-exclusions.json',{'schedules':bindings,'unique_excluded_construction_seeds':len(seeds),
        'diagnostic_unique':len(diag['games']),'benchmark_unique':len(bench['games']),'long_unique':len(long['games']),
        'diagnostic_seed_digest':seed_digest(diag['games']),'benchmark_seed_digest':seed_digest(bench['games']),
        'long_seed_digest':seed_digest(long['games']),'sets_disjoint':True,'prior_sample_credit':0})
    write_json(out/'policy-costs.json',cost);write_json(out/'source-obligations.json',source)
    allocations={}
    for label,s in [('diagnostic',diag),('benchmark',bench),('long',long)]:
        allocations[label]={}
        for lanes in (2,4):
            size=4 if label=='benchmark' else 8
            parts,loads,ordered=block_allocation(s['games'],lanes,cost['values'],size);key=f'{label}-{lanes}-lanes.json'
            write_json(out/key,{'lane_ids':[[r['id'] for block in p for r in block] for p in parts],
                'shard_size':size,'execution_order':[r['id'] for r in ordered],'estimated_work':loads})
            allocations[label][str(lanes)]={'artifact':key,'estimated_work':loads,'execution_allowed':label=='diagnostic' and lanes==2}
    # Interleave the two precomputed diagnostic lanes into adjacent eight-game
    # shards. The unchanged single-attempt controller's stride then implements
    # exactly this frozen allocation, without changing its two-lane guard.
    parts,loads,interleaved=block_allocation(diag['games'],2,cost['values'],8)
    write_json(out/'diagnostic-execution.json',{**diag,'games':interleaved})
    copy_sources(out,sources)
    frozen=bounded_prepare(out/'bounded-freeze',build,out/'diagnostic-execution.json',8,2)
    path=seal(out,{'schema':'exact-three-team-complete-campaign-proposal-v1','format_id':REGULATION.doubles_format,
        'diagnostic_acceptance':binding(ROOT/'tmp/p3ax-independent-review-01/acceptance/run-manifest.json'),
        'build':binding(build),'requirements':binding(SPEC),'historical_design':binding(ROOT/'config/selfplay/campaign_statistics.json'),
        'extension_design':binding(ROOT/'config/selfplay/diversity_mechanics_statistics.json'),'source_obligations':source,
        'sources':sources,'source_digest':digest(sources),'allocations':allocations,'planned_games':8192,
        'bounded_freeze':binding(frozen),'planned_shard_size':8,'maximum_attempts_per_shard':1,'candidate_lanes':[2,4],
        'review_status':'pending_independent_complete_contract_review','long_campaign_allowed':False,
        'four_lane_execution_allowed':False,'third_team_admission_allowed':False,'learner_scaling_allowed':False,
        'complete_admission_certificate':False,'strength':'unmeasured'})
    # No 8192-game session/job is created. Only the separate bounded schedule
    # may enter the accepted diagnostic controller.
    return path,frozen


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True)
    a=p.parse_args();contract,frozen=prepare(a.out,a.build);print(json.dumps({'contract':binding(contract),'bounded_freeze':binding(frozen)}))
