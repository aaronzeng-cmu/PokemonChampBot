"""Fixed 64-template, balanced CPU benchmark through real host and assessment."""
from pathlib import Path
import argparse,json,os,shutil,subprocess,sys,time
import psutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.production_campaign import freeze
from src.doubles.selfplay.execution_host import create,inspect_job
from src.doubles.selfplay.campaign_preparation import binding,fresh_output,seal
from src.doubles.selfplay.provenance import write_json
from scripts.audit_selfplay_admission import verify_manifest

def run_case(folder,lanes,replay=None):
    folder.mkdir();start=time.perf_counter();free_before=shutil.disk_usage(ROOT).free
    campaign=freeze(folder/'campaign',diagnostic=True,lanes=lanes,replay_schedule=replay)
    job=create(folder/'job',campaign)
    args=[sys.executable,'-u',str(ROOT/'scripts/host_selfplay_campaign.py'),'run','--job',str(job)]
    write_json(folder/'host-invocation.json',{'args':args,'cwd':str(ROOT),'outer_stdout_inside_job_tree':False})
    peak=0;resource_errors=[];host_start=time.perf_counter()
    with (folder/'host-stdout.txt').open('xb') as so,(folder/'host-stderr.txt').open('xb') as se:
        child=subprocess.Popen(args,cwd=ROOT,stdout=so,stderr=se,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
        while child.poll() is None:
            try:
                parent=psutil.Process(child.pid);processes=[parent,*parent.children(recursive=True)]
                total=0
                for process in processes:
                    try:total+=process.memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,total)
            except (psutil.Error,OSError) as exc:
                if len(resource_errors)<4:resource_errors.append(str(exc))
            try:child.wait(timeout=.25)
            except subprocess.TimeoutExpired:pass
        code=child.returncode
    write_json(folder/'host-command.json',{'args':args,'exit_code':code,'seconds':time.perf_counter()-host_start,
        'stdout':binding(folder/'host-stdout.txt'),'stderr':binding(folder/'host-stderr.txt'),
        'sampled_peak_tree_rss_bytes':peak,'sampling_seconds':.25,'resource_errors':resource_errors})
    # A completed diagnostic correctly exits 1 because admission floors fail.
    h=verify_manifest(folder/'job/run-manifest.json');a=verify_manifest(folder/'job/assessment/run-manifest.json')
    statuses=json.loads((folder/'job/assessment/execution-status.json').read_text());trajectories={}
    if (code!=1 or h['run_exit_code']!=0 or h['assessment_exit_code']!=0 or h['campaign_pass']
            or not h['power_request_released'] or a['validation_games']!=64 or a['campaign_pass']
            or any(not s['all_shards_complete'] or not s['clean_execution'] or not s['ordered_single_attempts']
                   or s['failed_attempts'] or s['recovered_attempts'] or s['unfinished_attempt'] for s in statuses)):
        raise ValueError('Actual production diagnostic failed; preserve all evidence, no retry')
    if not {'full-game-floor','boundary-floor','diagnostic-only-no-admission'}<=set(a['failure_reasons']):
        raise ValueError('Diagnostic unexpectedly bypassed admission floors')
    for status in statuses:
        for r in status['completed_shards']:
            m=verify_manifest(Path(r['result']['path']));rows=json.loads(Path(m['artifacts']['schedule.json']['path']).read_text())['games']
            for row,d in zip(rows,m['per_game_sequence_sha256'],strict=True):
                if row['id'] in trajectories:raise ValueError('Duplicate diagnostic game')
                trajectories[row['id']]=d
    if len(trajectories)!=64:raise ValueError('Incomplete trajectory ledger')
    inspect_args=[sys.executable,str(ROOT/'scripts/host_selfplay_campaign.py'),'inspect','--job',str(job)]
    inspected=subprocess.run(inspect_args,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=60)
    write_json(folder/'inspect-command.json',{'args':inspect_args,'exit_code':inspected.returncode,'stdout':inspected.stdout,'stderr':inspected.stderr})
    if inspected.returncode:raise ValueError('Production host inspection failed')
    write_json(folder/'inspection.json',json.loads(inspected.stdout))
    seconds=time.perf_counter()-start
    row={'lanes':lanes,'seconds_including_prepare_host_assess_audit':seconds,
         'run_seconds':json.loads((folder/'job/run-command.json').read_text())['seconds'],
         'assessment_seconds':json.loads((folder/'job/assess-command.json').read_text())['seconds'],
         'sampled_peak_tree_rss_bytes':peak,'result_tree_bytes':sum(p.stat().st_size for p in folder.rglob('*') if p.is_file()),
         'observed_free_disk_decrease_bytes':free_before-shutil.disk_usage(ROOT).free,
         'games':64,'boundaries':a['validation_boundaries'],'host':binding(folder/'job/run-manifest.json'),
         'assessment':binding(folder/'job/assessment/run-manifest.json'),'trajectories':trajectories}
    write_json(folder/'case-result.json',row);return row

def benchmark(out):
    out=fresh_output(out);out.mkdir();results=[];replay=None;baseline=None
    for i,lanes in enumerate((2,4,4,2)):
        row=run_case(out/f'case-{i:02d}-lanes-{lanes}',lanes,replay)
        if baseline is None:
            baseline=row['trajectories'];replay=out/f'case-{i:02d}-lanes-{lanes}/campaign/schedule.json'
        elif baseline!=row['trajectories']:raise ValueError('Concurrency changed complete trajectories')
        results.append(row);print(json.dumps({k:v for k,v in row.items() if k!='trajectories'}),flush=True)
    payload={'schema':'actual-production-balanced-concurrency-benchmark-v1','order':[2,4,4,2],
        'cases':[{k:v for k,v in r.items() if k!='trajectories'} for r in results],
        'all_trajectories_identical':True,'unique_diagnostic_games':64,'game_executions':256,
        'admission_games':0,'training_admitted':False,'strength':'unmeasured',
        'resource_measurement':'Sum of sampled process-tree RSS every 250ms; shared pages may be counted more than once; external disk activity can affect free-space delta'}
    path=seal(out,payload);verify_manifest(path);print(json.dumps({'benchmark':str(path),'complete':True}));return path

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    benchmark(p.parse_args().out)
