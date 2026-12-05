"""Bounded CPU-lane comparison on the same sealed diagnostic games; no admission."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,json,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_campaign_statistics import validate_run
from src.doubles.selfplay.campaign_preparation import binding,fresh_output,seal,validate_schedule
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import write_json,file_hash


def benchmark(run_path,out,workers=(2,4)):
    out=fresh_output(out);run=verify_manifest(run_path)
    schedule=validate_schedule(strict_json(Path(run['artifacts']['schedule.json']['path'])))
    rows=schedule['games'];validate_run(run,rows,run['build'])
    build=Path(run['build']['path']);b=verify_manifest(build)
    if b.get('flinch_move_identity_repair')!='canonical-struggle-v1':raise ValueError('Repaired diagnostic build required')
    if len(rows)>32 or tuple(workers)!=(2,4):raise ValueError('Bounded two/four-lane comparison required')
    if len(rows)<4:raise ValueError('At least four fixed diagnostic games required')
    expected=dict(zip((r['id'] for r in rows),run['per_game_sequence_sha256'],strict=True))
    pinned={n:file_hash(ROOT/n) for n in ('scripts/benchmark_selfplay_validation.py','scripts/check_selfplay_flinch_repair.py')}
    out.mkdir();timings=[]
    def worker(index,subset,phase):
        folder=phase/f'lane-{index}';folder.mkdir();write_json(folder/'schedule.json',{**schedule,'games':subset})
        args=[sys.executable,'-u',str(ROOT/'scripts/check_selfplay_flinch_repair.py'),'--out',str(folder/'result'),'--build',str(build),'--schedule',str(folder/'schedule.json')]
        write_json(folder/'invocation.json',{'args':args,'cwd':str(ROOT),'timeout_seconds':600})
        start=time.perf_counter();stdout=folder/'stdout.txt';stderr=folder/'stderr.txt'
        with stdout.open('xb') as so,stderr.open('xb') as se:
            child=subprocess.run(args,cwd=ROOT,stdout=so,stderr=se,timeout=600)
        write_json(folder/'command.json',{'args':args,'cwd':str(ROOT),'exit_code':child.returncode,'seconds':time.perf_counter()-start,'stdout':binding(stdout),'stderr':binding(stderr)})
        if child.returncode:raise ValueError('Benchmark lane failed; evidence retained, no retry')
        path=folder/'result/run-manifest.json';result=verify_manifest(path);validate_run(result,subset,run['build'])
        if strict_json(folder/'result/schedule.json')['games']!=subset:raise ValueError('Benchmark partition changed')
        hashes=dict(zip((r['id'] for r in subset),result['per_game_sequence_sha256'],strict=True))
        if any(expected[k]!=v for k,v in hashes.items()):raise ValueError('Worker count changed trajectory')
        return {'run':binding(path),'games':len(subset),'boundaries':result['projected_boundaries'],'hashes':hashes}
    for count in workers:
        phase=out/f'workers-{count}';phase.mkdir();start=time.perf_counter()
        with ThreadPoolExecutor(max_workers=count) as pool:
            futures=[pool.submit(worker,i,rows[i::count],phase) for i in range(count)]
            results=[f.result() for f in futures]
        seconds=time.perf_counter()-start
        observed={k:v for r in results for k,v in r['hashes'].items()}
        if observed!=expected or sum(r['games'] for r in results)!=len(rows):raise ValueError('Missing/duplicate benchmark games')
        timings.append({'workers':count,'seconds':seconds,'games':len(rows),'boundaries':sum(r['boundaries'] for r in results),'games_per_second':len(rows)/seconds,'runs':[r['run'] for r in results]})
    for n,sha in pinned.items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Benchmark source changed')
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/n).read_bytes())
    payload={'schema':'bounded-validation-cpu-comparison-v1','input':binding(run_path),'build':binding(build),'timings':timings,'speedup_four_vs_two':timings[0]['seconds']/timings[1]['seconds'],'all_trajectories_identical':True,'unique_diagnostic_games':len(rows),'benchmark_game_executions':2*len(rows),'admission_games':0,'training_admitted':False,'strength':'unmeasured','limitations':'One fixed small workload, two then four lanes, no confidence interval; includes reference/native/full/restored checks and IO; no extrapolated campaign guarantee'}
    path=seal(out,payload);verify_manifest(path);print(json.dumps(payload));return path

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();benchmark(a.run,a.out)
