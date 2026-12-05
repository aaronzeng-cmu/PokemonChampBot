"""Paired strict-path two-lane benchmark; four-lane execution stays review-gated."""
from pathlib import Path
import argparse,json,sys,subprocess,time,os,re
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.assess_selfplay_diversity_campaign import read_contract
from scripts.prepare_selfplay_diversity_coverage import prepare
from src.doubles.selfplay.diversity_coverage_execution import create,source_guard
from src.doubles.selfplay.diversity_sampling import block_allocation
from src.doubles.selfplay.campaign_execution import write_once
from src.doubles.selfplay.campaign_preparation import binding,fresh_output,seal
from src.doubles.selfplay.provenance import digest
from src.doubles.selfplay.campaign_statistics import evaluate as historical_evaluate
from src.doubles.selfplay.diversity_mechanics_statistics import sample,evaluate
from src.doubles.selfplay.diversity_historical import collect


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))


def normalized(value):
    if isinstance(value,dict):return {k:normalized(v) for k,v in value.items()}
    if isinstance(value,list):return [normalized(v) for v in value]
    if isinstance(value,str) and re.fullmatch(r'\|t:\|\d+',value):return '|t:|<wall-clock>'
    return value


def run_host(folder,job):
    args=[sys.executable,'-u',str(ROOT/'scripts/run_selfplay_diversity_coverage.py'),'host','--job',str(job)]
    write_once(folder/'outer-invocation.json',{'args':args,'cwd':str(ROOT),'started_at_unix_ns':time.time_ns()})
    started=time.perf_counter();peak=0;cpu={};free=psutil.disk_usage(str(ROOT)).free
    with (folder/'outer-stdout.txt').open('xb') as so,(folder/'outer-stderr.txt').open('xb') as se:
        child=subprocess.Popen(args,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=so,stderr=se)
        write_once(folder/'outer-process.json',{'pid':child.pid})
        while child.poll() is None:
            try:
                processes=[psutil.Process(child.pid)];processes+=processes[0].children(recursive=True);rss=0
                for p in processes:
                    try:
                        t=p.cpu_times();cpu[p.pid]=max(cpu.get(p.pid,0),t.user+t.system);rss+=p.memory_info().rss
                    except (psutil.NoSuchProcess,psutil.AccessDenied):pass
                peak=max(peak,rss)
            except (psutil.NoSuchProcess,psutil.AccessDenied):pass
            time.sleep(.2)
        code=child.wait();so.flush();os.fsync(so.fileno());se.flush();os.fsync(se.fileno())
    result={'args':args,'exit_code':code,'seconds':time.perf_counter()-started,'maximum_sampled_aggregate_rss_bytes':peak,
        'sampled_descendant_cpu_seconds':sum(cpu.values()),'sampling_interval_seconds':.2,'free_disk_before_bytes':free,
        'free_disk_after_bytes':psutil.disk_usage(str(ROOT)).free,'stdout':binding(folder/'outer-stdout.txt'),'stderr':binding(folder/'outer-stderr.txt')}
    write_once(folder/'outer-command.json',result)
    if type(code) is not int or code!=0:raise ValueError('Benchmark host failed; preserve without retry')
    return result


def audit_case(folder):
    host=verify_manifest(folder/'job/run-manifest.json');assessment=verify_manifest(folder/'job/assessment/run-manifest.json')
    if not host['collection_integrity_pass'] or not assessment['collection_integrity_pass']:raise ValueError('Benchmark collection failure')
    freeze=verify_manifest(folder/'freeze/run-manifest.json');build=verify_manifest(Path(freeze['build']['path']))
    abilities={r['id']:r['numeric_id'] for r in read(build['artifacts']['dex.json']['path'])['abilities']}
    games={};extension=[];historical=[];timings={};boundaries=0
    for s in freeze['shards']:
        p=folder/'job/shards'/f"{s['index']:04d}"/'result/run-manifest.json';m=verify_manifest(p)
        if m['errors'] or m['counts']['restored_boundaries']!=m['counts']['boundaries']:raise ValueError('Benchmark differential failure')
        rows=read(m['artifacts']['schedule.json']['path'])['games']
        with Path(m['artifacts']['reference.jsonl']['path']).open(encoding='utf-8') as refs,Path(m['artifacts']['receipts.jsonl']['path']).open(encoding='utf-8') as receipts:
            for row,line in zip(rows,refs,strict=True):
                g=json.loads(line)
                if g['id']!=row['id'] or not g['complete'] or g['id'] in games:raise ValueError('Benchmark identity/completion failure')
                games[g['id']]=digest(normalized(g));extension.append(sample(g,row,abilities));historical.append(collect(g,row))
                for i,frame in enumerate(g['boundaries']):
                    receipt=json.loads(next(receipts))
                    if receipt['game']!=row['id'] or receipt['boundary']!=i or receipt['reference_sha256']!=digest(frame):raise ValueError('Benchmark receipt mismatch')
                    boundaries+=1
            if next(receipts,None) is not None:raise ValueError('Extra benchmark receipt')
        t=read(m['artifacts']['timings.json']['path'])
        if not t['enabled']:raise ValueError('Required strict-path profiling disabled')
        for k,v in t['rows'].items():
            total=timings.setdefault(k,{'calls':0,'seconds':0.});total['calls']+=v['calls'];total['seconds']+=v['seconds']
    if len(games)!=32:raise ValueError('Complete representative benchmark required')
    hs=read(folder/'job/assessment/historical-samples.json');xs=read(folder/'job/assessment/extension-samples.json')
    if historical!=hs or extension!=xs:raise ValueError('Benchmark samples do not reproduce')
    if evaluate(extension)!=read(folder/'job/assessment/extension-statistics.json'):raise ValueError('Benchmark extension results changed')
    hs.sort(key=lambda x:x['id']);xs.sort(key=lambda x:x['id'])
    return {'games':games,'boundaries':boundaries,'historical':historical_evaluate(hs),'extension':evaluate(xs),
            'historical_samples_sha256':digest(hs),'extension_samples_sha256':digest(xs),'timings':timings}


def benchmark(out,contract,lanes=2):
    if type(lanes) is not int or lanes!=2:raise ValueError('P3AX review retains the two-lane guard; four-lane execution requires separately bound review')
    out=fresh_output(out);c=read_contract(contract);schedule=read(c['artifacts']['benchmark.json']['path']);cost=read(c['artifacts']['policy-costs.json']['path'])
    if len(schedule['games'])!=32:raise ValueError('Exact prospective benchmark required')
    out.mkdir();cases={};reference=None
    for name in ('strided-two','balanced-two'):
        folder=out/name;folder.mkdir();rows=schedule['games']
        if name=='balanced-two':parts,loads,rows=block_allocation(rows,2,cost['values'],4)
        s={**schedule,'games':rows,'origin_kind':'prospective-diagnostic','purpose':'paired-benchmark-no-statistical-credit'}
        write_once(folder/'schedule.json',s)
        f=prepare(folder/'freeze',Path(c['build']['path']),folder/'schedule.json',4,2)
        job=create(folder/'job',f);command=run_host(folder,job);audit=audit_case(folder)
        if reference is None:reference=audit
        elif any(audit[k]!=reference[k] for k in ('games','boundaries','historical','extension','historical_samples_sha256','extension_samples_sha256')):
            raise ValueError('Paired allocations changed strict trajectories/statistics')
        write_once(folder/'audit.json',audit);source_guard(c)
        cases[name]={'outer_command':binding(folder/'outer-command.json'),'host':binding(folder/'job/run-manifest.json'),
            'audit':binding(folder/'audit.json'),'seconds':command['seconds'],'boundaries':audit['boundaries'],
            'maximum_sampled_aggregate_rss_bytes':command['maximum_sampled_aggregate_rss_bytes']}
    p=seal(out,{'schema':'paired-two-lane-full-comparison-benchmark-v1','contract':binding(contract),'cases':cases,
        'speed_ratio_strided_over_balanced':cases['strided-two']['seconds']/cases['balanced-two']['seconds'],
        'unique_games':32,'reference_executions':64,'reference_boundaries':sum(v['boundaries'] for v in cases.values()),
        'strict_trajectory_and_statistics_parity':True,'four_lane_execution_performed':False,'four_lane_review_required':True,
        'validation_credit':False,'admission':False,'strength':'unmeasured'})
    return p


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--contract',type=Path,required=True);p.add_argument('--lanes',type=int,default=2)
    a=p.parse_args();print(json.dumps(binding(benchmark(a.out,a.contract,a.lanes))))
