"""Single-attempt bounded diagnostic host, controller and dual assessment.

Reuse the production durable-write, exclusion, subprocess and temporary-power
primitives. The reviewed two-team production contract is never changed. This
separate path always refuses admission, including when statistical gates pass.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,os,subprocess,sys,time
from scripts.audit_selfplay_admission import verify_manifest
from .campaign_execution import write_once,writer_lock,runtime,execute
from .campaign_preparation import binding,fresh_output,seal
from .execution_host import AwakeRequest,seal_host
from .provenance import digest,file_hash
from .engine_validation import verify_engine_manifest
from .diversity_historical import collect
from .campaign_statistics import evaluate as historical_evaluate
from .diversity_mechanics_statistics import sample as extension_sample,evaluate as extension_evaluate
from .validation_sources import import_closure

ROOT=Path(__file__).resolve().parents[3]
CLI=ROOT/'scripts/run_selfplay_diversity_coverage.py'


def source_guard(freeze):
    if not freeze['sources'] or digest(freeze['sources'])!=freeze['source_digest']:
        raise ValueError('Frozen source set changed')
    for name,h in freeze['sources'].items():
        p=(ROOT/name).resolve()
        if not p.is_relative_to(ROOT) or file_hash(p)!=h:raise ValueError('Frozen source drift: '+name)


def read_freeze(path):
    f=verify_manifest(path)
    if (f['schema']!='three-team-coverage-diagnostic-freeze-v1' or f['admission'] is not False
            or f['complete_supported_domain_contract'] is not False or type(f['maximum_attempts_per_shard']) is not int or f['maximum_attempts_per_shard']!=1
            or type(f['lanes']) is not int or not 1<=f['lanes']<=2):
        raise ValueError('Bounded diagnostic freeze required')
    source_guard(f)
    approval=ROOT/'tmp/p3ax-independent-review-01/acceptance/run-manifest.json'
    if f['diagnostic_acceptance']!=binding(approval) or file_hash(approval)!='b21eb3c3679607b5aa7fc5116e7a536f32382a26913d92d6c42690582b204b7d':raise ValueError('Exact independent diagnostic acceptance required')
    review=verify_manifest(approval)
    if review['accepted'] is not True or review['long_campaign_allowed'] is not False:raise ValueError('Diagnostic approval scope changed')
    if any(f['artifacts'].get('source/'+n,{}).get('sha256')!=h for n,h in f['sources'].items()):
        raise ValueError('Frozen source capsule incomplete')
    required={'scripts/run_selfplay_diversity_coverage.py','src/doubles/selfplay/diversity_coverage_execution.py',
        'src/doubles/selfplay/diversity_historical.py','src/doubles/selfplay/campaign_execution.py',
        'src/doubles/selfplay/execution_host.py','src/doubles/selfplay/campaign_statistics.py',
        'src/doubles/selfplay/diversity_mechanics_statistics.py','scripts/check_selfplay_diversity_coverage.py',
        'scripts/selfplay_diversity_integration_policy.js','scripts/selfplay_diversity_historical_state.js'}
    if not required<=set(f['sources']):raise ValueError('Runtime acceptance source missing')
    if not import_closure(ROOT, required)<=set(f['sources']):raise ValueError('Runtime import dependency missing')
    prior=ROOT/'tmp/selfplay-p3ax-freeze-02/run-manifest.json'
    if f['prior_contract']!=binding(prior) or file_hash(prior)!='43a697d73adc21ce2d0e48147c613f13d7206930c186bd4b25ffb1e4fb095ca0':
        raise ValueError('Exact preserved foundation required')
    if any(f['sources'].get(n)!=h for n,h in verify_manifest(prior)['sources'].items()):raise ValueError('Prior source binding omitted or changed')
    required.update({'scripts/selfplay_sparse_coverage_policy.js','scripts/build_selfplay_diversity_coverage.py'})
    if not import_closure(ROOT,required)<=set(f['sources']):raise ValueError('Coverage runtime dependency missing')
    build=Path(f['build']['path'])
    if binding(build)!=f['build']:raise ValueError('Frozen build changed')
    b=verify_manifest(build)
    from scripts.build_selfplay_diversity_coverage import verify_runtime_build
    verify_runtime_build(b)
    if b.get('diversity_integration_extension')!='three-team-historical-application-diagnostic-v1':raise ValueError('Wrong diagnostic build')
    rows=[];indices=[]
    for i,s in enumerate(f['shards']):
        if s['index']!=i or s['schedule'] not in f['artifacts']:raise ValueError('Shard catalog changed')
        schedule=json.loads(Path(f['artifacts'][s['schedule']]['path']).read_text())
        if (schedule.get('admission') is not False or schedule.get('certification') is not True
                or schedule.get('origin_kind')!='prospective-diagnostic'
                or [r['id'] for r in schedule['games']]!=s['ids']):raise ValueError('Shard scope changed')
        for r in schedule['games']:
            if (r.get('historical_audit') is not True or r.get('mechanic_audit') is not True
                    or r.get('audit_rng') is not True or r.get('perturb','none')!='none'
                    or type(r['cap']) is not int or not 1<=r['cap']<=512
                    or r['policy'] not in ('uniform', 'coverage', 'interaction', 'suffix', 'protect-streak', 'parprotect', 'deepfreeze', 'burn-long', 'moonblast', 'terrain', 'hh-direct')):raise ValueError('Unclassified diagnostic row')
        rows.extend(schedule['games']);indices.append(s['index'])
    if (not 1<=len(rows)<=288 or len(rows)!=f['games'] or len({r['id'] for r in rows})!=len(rows)
            or len({tuple(r['construction_seed']) for r in rows})!=len(rows)):
        raise ValueError('Duplicate or excessive prospective games')
    return f,b


def create(out,freeze):
    out=fresh_output(out);f,_=read_freeze(freeze);out.mkdir()
    p={'schema':'three-team-coverage-diagnostic-job-v1','freeze':binding(freeze),'runtime':runtime(),
       'automatic_assessment':True,'retry_allowed':False,'admission':False,'lanes':f['lanes']}
    write_once(out/'job.json',{**p,'manifest_sha256':digest(p)});return out/'job.json'


def read_job(path):
    path=path.resolve();m=json.loads(path.read_text())
    if (path.name!='job.json' or not path.is_relative_to(ROOT/'tmp')
            or digest({k:v for k,v in m.items() if k!='manifest_sha256'})!=m['manifest_sha256']
            or m['schema']!='three-team-coverage-diagnostic-job-v1' or m['runtime']!=runtime()
            or m['automatic_assessment'] is not True or m['retry_allowed'] is not False or m['admission'] is not False
            or binding(Path(m['freeze']['path']))!=m['freeze']):raise ValueError('Diagnostic job changed')
    f,b=read_freeze(Path(m['freeze']['path']))
    if m['lanes']!=f['lanes']:raise ValueError('Host lane count changed')
    return m,f,b


def shard_args(m,f,folder,s):
    return [m['runtime']['python']['path'],'-u',str(ROOT/'scripts/check_selfplay_diversity_coverage.py'),
            '--out',str(folder/'shards'/f"{s['index']:04d}"/'result'),'--build',f['build']['path'],
            '--schedule',f['artifacts'][s['schedule']]['path']]


def controller(path):
    folder=path.parent
    lock=folder/'controller-lock';lock.mkdir(exist_ok=True)
    with writer_lock(lock):
        m,f,b=read_job(path)
        if (folder/'controller-started.json').exists():raise ValueError('Single controller attempt; no restart or retry')
        write_once(folder/'controller-started.json',{'pid':os.getpid(),'at_unix_ns':time.time_ns()})
        verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
        def lane(shards):
            results=[]
            for s in shards:
                source_guard(f);p=folder/'shards'/f"{s['index']:04d}";p.mkdir(parents=True)
                args=shard_args(m,f,folder,s)
                write_once(p/'invocation.json',{'args':args,'cwd':str(ROOT),'started_at_unix_ns':time.time_ns(),'attempt':1})
                execute(args,p);source_guard(f)
                c=json.loads((p/'command.json').read_text());ok=type(c['exit_code']) is int and c['exit_code']==0 and c['launch_error'] is None
                results.append({'index':s['index'],'command':binding(p/'command.json'),'exit_code':c['exit_code']})
                if not ok:break
            return results
        with ThreadPoolExecutor(max_workers=m['lanes']) as pool:
            futures=[pool.submit(lane,f['shards'][i::m['lanes']]) for i in range(m['lanes'])]
            results=sorted([r for future in futures for r in future.result()],key=lambda r:r['index'])
        ok=len(results)==len(f['shards']) and all(type(r['exit_code']) is int and r['exit_code']==0 for r in results)
        write_once(folder/'controller-result.json',{'schema':'three-team-diagnostic-controller-result-v1','results':results,'execution_pass':ok})
        return ok


def audit_command(folder,args):
    inv=json.loads((folder/'invocation.json').read_text());c=json.loads((folder/'command.json').read_text())
    if (inv['args']!=args or inv['cwd']!=str(ROOT) or inv.get('attempt')!=1
            or c['invocation']!=binding(folder/'invocation.json') or type(c['exit_code']) is not int
            or c['exit_code']!=0 or c['launch_error'] is not None):raise ValueError('Shard invocation/actual exit mismatch')
    for key in ('stdout','stderr'):
        if binding(folder/(key+'.txt'))!=c[key]:raise ValueError('Shard command log changed')
    return c


def assess(path):
    m,f,b=read_job(path);folder=path.parent;out=fresh_output(folder/'assessment')
    result=json.loads((folder/'controller-result.json').read_text())
    if result['execution_pass'] is not True or [r['index'] for r in result['results']]!=list(range(len(f['shards']))):
        raise ValueError('Complete single-attempt execution required')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    abilities={r['id']:r['numeric_id'] for r in json.loads(Path(b['artifacts']['dex.json']['path']).read_text())['abilities']}
    historical=[];extension=[];runs=[];boundaries=0
    for s,rec in zip(f['shards'],result['results'],strict=True):
        p=folder/'shards'/f"{s['index']:04d}";audit_command(p,shard_args(m,f,folder,s))
        if rec['command']!=binding(p/'command.json') or rec['exit_code']!=0:raise ValueError('Controller command binding changed')
        run=p/'result/run-manifest.json';r=verify_manifest(run)
        schedule=json.loads(Path(f['artifacts'][s['schedule']]['path']).read_text());local=[]
        if (r['schema']!='native-diversity-certification-run-v1' or r['build']!=f['build'] or r['errors']!=0
                or r['native_training_teams_admitted']!=0 or r['complete_supported_domain_contract'] is not False
                or r['schedule_sha256']!=f['artifacts'][s['schedule']]['sha256']):raise ValueError('Run scope changed')
        for name,h in f['sources'].items():
            artifact=r['artifacts'].get('source/'+name)
            if artifact is not None and artifact['sha256']!=h:raise ValueError('Run source capsule changed')
        count=0
        with Path(r['artifacts']['reference.jsonl']['path']).open(encoding='utf-8') as refs,Path(r['artifacts']['receipts.jsonl']['path']).open(encoding='utf-8') as receipts:
            for row,line in zip(schedule['games'],refs,strict=True):
                game=json.loads(line);local.append(collect(game,row));extension.append(extension_sample(game,row,abilities))
                for n,frame in enumerate(game['boundaries']):
                    receipt=json.loads(next(receipts))
                    if receipt['game']!=row['id'] or receipt['boundary']!=n or receipt['reference_sha256']!=digest(frame):
                        raise ValueError('Detached differential receipt')
                    count+=1
            if next(receipts,None) is not None:raise ValueError('Extra differential receipts')
        if local!=json.loads(Path(r['artifacts']['historical-samples.json']['path']).read_text()):raise ValueError('Recomputed application samples differ')
        if (r['counts']['complete_games']!=len(local) or r['counts']['boundaries']!=count
                or r['counts']['restored_boundaries']!=count or r['counts']['historical_events']!=sum(x['unique_words'] for x in local)):
            raise ValueError('Run reconciliation failed')
        historical.extend(local);boundaries+=count;runs.append(binding(run))
    if len(historical)!=f['games']:raise ValueError('Missing complete game')
    h=historical_evaluate(historical);x=extension_evaluate(extension)
    out.mkdir();write_once(out/'historical-samples.json',historical);write_once(out/'historical-statistics.json',h)
    write_once(out/'extension-samples.json',extension);write_once(out/'extension-statistics.json',x)
    source_guard(f)
    return seal(out,{'schema':'three-team-coverage-diagnostic-assessment-v1','job':binding(path),'freeze':m['freeze'],
        'runs':runs,'collection_integrity_pass':True,'games':len(historical),'boundaries':boundaries,
        'historical_family_pass':h['ordinary_family_pass'],'extension_validation_pass':x['extension_validation_pass'],
        'complete_supported_domain_contract':False,'complete_admission_certificate':False,'native_training_teams_admitted':0,
        'historical_validation_credit':False,'admission':False,'strength':'unmeasured'})


def invoke(phase,path,m):
    folder=path.parent;p=folder/(phase+'-invocation.json')
    args=[m['runtime']['python']['path'],'-u',str(CLI),phase,'--job',str(path)]
    write_once(p,{'args':args,'cwd':str(ROOT),'started_at_unix_ns':time.time_ns()});start=time.perf_counter()
    with (folder/(phase+'-stdout.txt')).open('xb') as so,(folder/(phase+'-stderr.txt')).open('xb') as se:
        child=subprocess.Popen(args,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=so,stderr=se)
        write_once(folder/(phase+'-child.json'),{'pid':child.pid,'invocation':binding(p)});code=child.wait()
        so.flush();os.fsync(so.fileno());se.flush();os.fsync(se.fileno())
    c={'invocation':binding(p),'pid':child.pid,'exit_code':code,'seconds':time.perf_counter()-start,
       'stdout':binding(folder/(phase+'-stdout.txt')),'stderr':binding(folder/(phase+'-stderr.txt'))}
    write_once(folder/(phase+'-command.json'),c);return c


def host(path):
    folder=path.parent
    # The host owns the root lock through sealing; the controller owns a distinct
    # subordinate lock and releases it before the host hashes nested artifacts.
    with writer_lock(folder):
        m,_,_=read_job(path)
        if (folder/'host-started.json').exists():raise ValueError('Single host attempt; no restart')
        write_once(folder/'host-started.json',{'pid':os.getpid(),'at_unix_ns':time.time_ns()})
        try:
            with AwakeRequest(record=lambda v:write_once(folder/('power-acquired.json' if v['active'] else 'power-released.json'),v)):
                run=invoke('run',path,m);assessment=invoke('assess',path,m)
            passed=type(run['exit_code']) is int and run['exit_code']==0 and type(assessment['exit_code']) is int and assessment['exit_code']==0
            a=None
            if passed:
                p=folder/'assessment/run-manifest.json';a=verify_manifest(p)
                passed=a['collection_integrity_pass'] is True and a['job']==binding(path)
            write_once(folder/'host-result.json',{'collection_integrity_pass':passed,'run_exit':run['exit_code'],
                'assessment_exit':assessment['exit_code'],'assessment':binding(folder/'assessment/run-manifest.json') if a else None,
                'statistical_validation_pass':bool(a and a['historical_family_pass'] and a['extension_validation_pass']),
                'admission':False,'complete_admission_certificate':False})
            seal_host(folder,{'schema':'three-team-coverage-diagnostic-host-v1','job':binding(path),
                             'collection_integrity_pass':passed,'admission':False,'complete_admission_certificate':False})
            return passed
        except BaseException as exc:
            write_once(folder/'host-error.json',{'error':type(exc).__name__+': '+str(exc),'at_unix_ns':time.time_ns()})
            raise
