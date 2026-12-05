"""Audit bounded evidence against every proposed full gate; never grant admission."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.prepare_selfplay_diversity_campaign import names,exclusions,costs
from src.doubles.selfplay.diversity_sampling import schedule,LONG_WEIGHTS,DIAGNOSTIC_WEIGHTS,BENCHMARK_WEIGHTS,block_allocation
from src.doubles.selfplay.diversity_campaign_gates import SPEC,source_evidence,decision,COMPARISONS,specification
from src.doubles.selfplay.diversity_coverage_execution import source_guard,read_job,audit_command,shard_args
from src.doubles.selfplay.diversity_historical import collect
from src.doubles.selfplay.diversity_mechanics_statistics import sample,evaluate
from src.doubles.selfplay.campaign_statistics import evaluate as historical_evaluate
from src.doubles.selfplay.campaign_preparation import fresh_output,binding,seal
from src.doubles.selfplay.provenance import digest,file_hash,write_json


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def read_contract(path):
    c=verify_manifest(path);source_guard(c);specification()
    if (c['schema']!='exact-three-team-complete-campaign-proposal-v1' or c['review_status']!='pending_independent_complete_contract_review'
            or c['requirements']!=binding(SPEC) or set(c['sources'])!=names()
            or any(c[k] is not False for k in ('long_campaign_allowed','four_lane_execution_allowed','third_team_admission_allowed','learner_scaling_allowed','complete_admission_certificate'))):
        raise ValueError('Pending full contract cannot self-authorize')
    for key in ('build','diagnostic_acceptance','historical_design','extension_design','bounded_freeze'):
        if binding(Path(c[key]['path']))!=c[key]:raise ValueError('Contract binding changed: '+key)
    if c['source_obligations']!=source_evidence(Path(c['build']['path'])):raise ValueError('Source/rare transfer evidence changed')
    bindings,seeds=exclusions();saved=read(c['artifacts']['seed-exclusions.json']['path'])
    if saved['schedules']!=bindings:raise ValueError('Seed exclusion provenance changed')
    diag=schedule(DIAGNOSTIC_WEIGHTS,320261234,seeds);seeds|={tuple(r['construction_seed']) for r in diag['games']}
    bench=schedule(BENCHMARK_WEIGHTS,320261235,seeds,origin='paired-benchmark-no-statistical-credit');seeds|={tuple(r['construction_seed']) for r in bench['games']}
    long=schedule(LONG_WEIGHTS,320261236,seeds,origin='unlaunched-full-validation-proposal')
    work=costs()
    if work!=read(c['artifacts']['policy-costs.json']['path']):raise ValueError('Prospective policy work estimate changed')
    for label,s in [('diagnostic',diag),('benchmark',bench),('long',long)]:
        key='long-proposal.json' if label=='long' else label+'.json'
        if read(c['artifacts'][key]['path'])!=s:raise ValueError('Fixed sampling mixture/seed plan changed')
        for lanes in (2,4):
            size=4 if label=='benchmark' else 8
            parts,loads,ordered=block_allocation(s['games'],lanes,work['values']);data=read(c['artifacts'][f'{label}-{lanes}-lanes.json']['path'])
            if data!={'lane_ids':[[r['id'] for block in p for r in block] for p in parts],'shard_size':size,
                      'execution_order':[r['id'] for r in ordered],'estimated_work':loads}:raise ValueError('Frozen balanced allocation changed')
    if c['planned_games']!=8192 or len(long['games'])!=8192 or c['maximum_attempts_per_shard']!=1 or c['planned_shard_size']!=8:
        raise ValueError('Complete proposed workload changed')
    return c


def assess(contract,job,outer,out):
    out=fresh_output(out);c=read_contract(contract);m,f,b=read_job(job);folder=job.parent
    if c['bounded_freeze']!=m['freeze'] or c['build']!=f['build']:raise ValueError('Bounded evidence is not this contract')
    host=verify_manifest(folder/'run-manifest.json');a=verify_manifest(folder/'assessment/run-manifest.json')
    cmd=read(outer);args=cmd['args'];actual=type(cmd['exit_code']) is int and cmd['exit_code']==0
    if (len(args)!=6 or Path(args[0]).resolve()!=Path(m['runtime']['python']['path']).resolve()
            or args[1]!='-u' or Path(args[2]).resolve()!=ROOT/'scripts/run_selfplay_diversity_coverage.py'
            or args[3:5]!=['host','--job'] or Path(args[5]).resolve()!=job.resolve()):raise ValueError('Unbound actual outer host invocation')
    for key in ('stdout','stderr'):
        if cmd[key]!=binding(Path(cmd[key]['path'])):raise ValueError('Actual outer log changed')
    if read(outer.with_name(outer.name.replace('-command.json','-process.json')))['pid']!=read(folder/'host-started.json')['pid']:
        raise ValueError('Actual outer host PID mismatch')
    for phase in ('run','assess'):
        record=read(folder/(phase+'-command.json'))
        actual=actual and type(record['exit_code']) is int and record['exit_code']==0
        if record['invocation']!=binding(folder/(phase+'-invocation.json')) or record['pid']!=read(folder/(phase+'-child.json'))['pid']:
            raise ValueError('Host child invocation/PID changed')
        for key in ('stdout','stderr'):
            if record[key]!=binding(folder/(phase+'-'+key+'.txt')):raise ValueError('Child command log changed')
    if host['collection_integrity_pass'] is not True or a['collection_integrity_pass'] is not True or not actual:
        raise ValueError('Incomplete actual host completion')
    if not read(folder/'power-released.json')['release_succeeded']:raise ValueError('Temporary power hold not released')
    abilities={r['id']:r['numeric_id'] for r in read(b['artifacts']['dex.json']['path'])['abilities']}
    historical=[];extension=[];boundaries=0;seeds=set();actors=proofs=0;profiles={};global_ids=[]
    for s in f['shards']:
        p=folder/'shards'/f"{s['index']:04d}";audit_command(p,shard_args(m,f,folder,s));r=verify_manifest(p/'result/run-manifest.json')
        if r['errors'] or r['build']!=c['build'] or r['schedule_sha256']!=f['artifacts'][s['schedule']]['sha256']:raise ValueError('Differential shard mismatch')
        rows=read(f['artifacts'][s['schedule']]['path'])['games'];local=[];count=0
        with Path(r['artifacts']['reference.jsonl']['path']).open(encoding='utf-8') as refs,Path(r['artifacts']['receipts.jsonl']['path']).open(encoding='utf-8') as receipts:
            for row,line in zip(rows,refs,strict=True):
                g=json.loads(line);seed=tuple(row['construction_seed'])
                if seed in seeds:raise ValueError('Duplicate complete seed')
                seeds.add(seed);global_ids.append(row['id']);local.append(collect(g,row));extension.append(sample(g,row,abilities))
                for n,frame in enumerate(g['boundaries']):
                    receipt=json.loads(next(receipts))
                    if receipt['game']!=row['id'] or receipt['boundary']!=n or receipt['reference_sha256']!=digest(frame):raise ValueError('Detached differential receipt')
                    count+=1
                profile=profiles.setdefault(row['policy'],{'games':0,'boundaries':0,'eligible':{}});profile['games']+=1;profile['boundaries']+=len(g['boundaries'])
                for label in local[-1]['selected']:profile['eligible'][label]=profile['eligible'].get(label,0)+1
            if next(receipts,None) is not None:raise ValueError('Extra differential receipt')
        if (r['counts']['complete_games']!=len(rows) or r['counts']['boundaries']!=count or r['counts']['restored_boundaries']!=count
                or r['counts']['actor_sides']!=4*(len(rows)+count) or r['counts']['proof_states']!=2*(len(rows)+count)
                or local!=read(r['artifacts']['historical-samples.json']['path'])):raise ValueError('Complete comparison reconciliation failed')
        historical.extend(local);boundaries+=count;actors+=r['counts']['actor_sides'];proofs+=r['counts']['proof_states']
    if len(global_ids)!=len(set(global_ids)) or len(seeds)!=192:raise ValueError('Wrong complete bounded workload')
    h=historical_evaluate(historical);x=evaluate(extension)
    if (historical!=read(folder/'assessment/historical-samples.json') or extension!=read(folder/'assessment/extension-samples.json')
            or h!=read(folder/'assessment/historical-statistics.json') or x!=read(folder/'assessment/extension-statistics.json')):
        raise ValueError('Both complete statistical results must reproduce')
    execution={'scheduled_games':c['planned_games'],'complete_games':len(seeds),'unique_games':len(seeds),'boundaries':boundaries,
        'mismatches':0,'unexplained_exits':0,'all_actual_exits_zero':actual,'all_single_attempts':True,
        'receipts_reconciled':True,'all_complete_comparisons':dict.fromkeys(COMPARISONS,True)}
    verdict=decision(execution,h,x,c['source_obligations'])
    out.mkdir();write_json(out/'execution.json',execution);write_json(out/'policy-coverage.json',profiles)
    write_json(out/'historical-statistics.json',h);write_json(out/'extension-statistics.json',x);write_json(out/'verdict.json',verdict)
    p=seal(out,{'schema':'complete-three-team-gate-bounded-assessment-v1','contract':binding(contract),'host':binding(folder/'run-manifest.json'),
        'actual_outer_command':binding(outer),'games':192,'boundaries':boundaries,'actor_comparisons':actors,'proof_comparisons':proofs,
        'collection_integrity_pass':True,'validation_evidence_pass':verdict['validation_evidence_pass'],
        'failure_reasons':verdict['failure_reasons'],'long_campaign_started':False,'new_admission':0,'strength':'unmeasured'})
    return p


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--contract',type=Path,required=True);p.add_argument('--job',type=Path,required=True)
    p.add_argument('--outer',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print(json.dumps(binding(assess(a.contract.resolve(),a.job.resolve(),a.outer.resolve(),a.out))))
