"""Source-only sparse coverage overlay over the accepted diagnostic package."""
from pathlib import Path
import argparse,json,sys,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from src.doubles.selfplay.engine_validation import verify_engine_manifest
BASE=ROOT/'tmp/selfplay-p3ax-build-03/build-manifest.json'
ACCEPTANCE=ROOT/'tmp/p3ax-independent-review-01/acceptance/run-manifest.json'
POLICIES=('uniform','coverage','interaction','suffix','protect-streak','parprotect','deepfreeze','burn-long','moonblast','terrain','hh-direct')
SOURCES=('scripts/build_selfplay_diversity_coverage.py','scripts/selfplay_sparse_coverage_policy.js','src/doubles/selfplay/diversity_profile.py',
 'scripts/selfplay_diversity_coverage_oracle.js','scripts/check_selfplay_diversity_coverage.py')


def verify_runtime_build(build):
    if build.get('diversity_coverage_extension')!='three-team-sparse-policy-diagnostic-v1':raise ValueError('Coverage build required')
    for name in SOURCES:
        if file_hash(ROOT/name)!=build['artifacts'].get('source/'+name,{}).get('sha256'):
            raise ValueError('Coverage source drift or missing binding: '+name)


def driver_sources():
    text=(ROOT/'scripts/selfplay_diversity_integration_oracle.js').read_text()
    text=replace_once(text,"const Policy=require('./selfplay_diversity_integration_policy');",
        "const Policy=require('./selfplay_diversity_integration_policy');\nconst Sparse=require('./selfplay_sparse_coverage_policy');")
    text=replace_once(text,"if(row.policy==='suffix')return Policy.choose(v,s,row.policy_seed,n);",
        "if(Sparse.names.includes(row.policy))return Sparse.choose(v,s,row.policy_seed,n,row.policy);\n     if(row.policy==='suffix')return Policy.choose(v,s,row.policy_seed,n);")
    oracle=text
    text=(ROOT/'scripts/check_selfplay_diversity_integration.py').read_text().replace('selfplay_diversity_integration_oracle.js','selfplay_diversity_coverage_oracle.js')
    text=replace_once(text,"SOURCES=('scripts/check_selfplay_diversity_integration.py'", "SOURCES=('scripts/check_selfplay_diversity_coverage.py','scripts/selfplay_sparse_coverage_policy.js','scripts/check_selfplay_diversity_integration.py'")
    text=replace_once(text,"from src.doubles.selfplay.diversity_historical import collect", "from src.doubles.selfplay.diversity_historical import collect\nfrom src.doubles.selfplay.diversity_profile import Measurements")
    text=replace_once(text,"errors=[];counts=Counter();coverage=Counter();hashes=[];historical_samples=[];t=time.perf_counter()",
        "errors=[];counts=Counter();coverage=Counter();hashes=[];historical_samples=[];t=time.perf_counter()\n    timing=Measurements(schedule.get('timing_audit') is True)\n    original_difference,original_compare=difference,compare_state\n    def strict_difference(*a,**kw):return timing.call('strict.general-comparison',original_difference,*a,**kw)\n    def strict_state(*a,**kw):return timing.call('strict.projected-state',original_compare,*a,**kw)")
    text=replace_once(text,"if d:=difference(a,b):raise", "if d:=strict_difference(a,b):raise")
    text=replace_once(text,"if d:=compare_state(projected(state,pool.ids['moves']['struggle']),expected['state']):raise", "if d:=strict_state(projected(state,pool.ids['moves']['struggle']),expected['state']):raise")
    text=replace_once(text,"with NativeDiversityPool(build_path,2) as pool,", "with timing.pool(NativeDiversityPool,build_path,2) as pool,")
    text=replace_once(text,"native_seconds=time.perf_counter()-t;write_json(out/'errors.json',errors);write_json(out/'historical-samples.json',historical_samples)",
        "native_seconds=time.perf_counter()-t;write_json(out/'errors.json',errors);write_json(out/'historical-samples.json',historical_samples);write_json(out/'timings.json',timing.report())")
    text=replace_once(text,"build=verify_manifest(build_path);schedule=json.loads(schedule_path.read_text(encoding='utf-8'))",
        "build=verify_manifest(build_path);schedule=json.loads(schedule_path.read_text(encoding='utf-8'))\n    from scripts.build_selfplay_diversity_coverage import verify_runtime_build\n    verify_runtime_build(build)")
    checker=text
    text=(ROOT/'src/doubles/selfplay/diversity_integration_execution.py').read_text()
    text=text.replace('run_selfplay_diversity_integration.py','run_selfplay_diversity_coverage.py').replace('check_selfplay_diversity_integration.py','check_selfplay_diversity_coverage.py')
    text=text.replace('diversity_integration_execution.py','diversity_coverage_execution.py').replace('three-team-integrated-','three-team-coverage-')
    text=replace_once(text,"prior=ROOT/'tmp/selfplay-p3aw-freeze-01/run-manifest.json'", "prior=ROOT/'tmp/selfplay-p3ax-freeze-02/run-manifest.json'")
    text=replace_once(text,'2d85f30f847b927d6814790faac943acb153928980f0d0e190669a10a78606fe','43a697d73adc21ce2d0e48147c613f13d7206930c186bd4b25ffb1e4fb095ca0')
    text=replace_once(text,"('uniform','coverage','interaction','suffix')",repr(POLICIES))
    # replace_once counts occurrence exactly; anchor only the header guard.
    text=replace_once(text,"    source_guard(f)\n    if any(f['artifacts']", "    source_guard(f)\n    approval=ROOT/'tmp/p3ax-independent-review-01/acceptance/run-manifest.json'\n    if f['diagnostic_acceptance']!=binding(approval) or file_hash(approval)!='b21eb3c3679607b5aa7fc5116e7a536f32382a26913d92d6c42690582b204b7d':raise ValueError('Exact independent diagnostic acceptance required')\n    review=verify_manifest(approval)\n    if review['accepted'] is not True or review['long_campaign_allowed'] is not False:raise ValueError('Diagnostic approval scope changed')\n    if any(f['artifacts']")
    text=replace_once(text,"    build=Path(f['build']['path'])", "    required.update({'scripts/selfplay_sparse_coverage_policy.js','scripts/build_selfplay_diversity_coverage.py'})\n    if not import_closure(ROOT,required)<=set(f['sources']):raise ValueError('Coverage runtime dependency missing')\n    build=Path(f['build']['path'])")
    text=replace_once(text,'    b=verify_manifest(build)',
        '    b=verify_manifest(build)\n    from scripts.build_selfplay_diversity_coverage import verify_runtime_build\n    verify_runtime_build(b)')
    execution=text
    text=(ROOT/'scripts/prepare_selfplay_diversity_integration.py').read_text()
    text=text.replace('build_selfplay_diversity_integration','build_selfplay_diversity_coverage').replace('check_selfplay_diversity_integration','check_selfplay_diversity_coverage')
    text=text.replace('diversity_integration_execution','diversity_coverage_execution').replace('prepare_selfplay_diversity_integration.py','prepare_selfplay_diversity_coverage.py').replace('run_selfplay_diversity_integration.py','run_selfplay_diversity_coverage.py')
    text=text.replace('test_diversity_integration.py','test_diversity_coverage.py').replace('three-team-integrated-','three-team-coverage-')
    text=replace_once(text,"prior=ROOT/'tmp/selfplay-p3aw-freeze-01/run-manifest.json'", "prior=ROOT/'tmp/selfplay-p3ax-freeze-02/run-manifest.json'")
    text=replace_once(text,"'maximum_attempts_per_shard':1", "'diagnostic_acceptance':binding(ROOT/'tmp/p3ax-independent-review-01/acceptance/run-manifest.json'),'maximum_attempts_per_shard':1")
    text=replace_once(text,"'src/doubles/selfplay/diversity_coverage_execution.py','tests/selfplay/test_diversity_coverage.py'})",
        "'src/doubles/selfplay/diversity_coverage_execution.py','tests/selfplay/test_diversity_coverage.py',\n        'scripts/prepare_selfplay_diversity_campaign.py','scripts/assess_selfplay_diversity_campaign.py',\n        'scripts/benchmark_selfplay_diversity_coverage.py',\n        'src/doubles/selfplay/diversity_sampling.py','src/doubles/selfplay/diversity_campaign_gates.py',\n        'config/selfplay/diversity_campaign_gates.json'})")
    preparation=text
    cli=(ROOT/'scripts/run_selfplay_diversity_integration.py').read_text().replace('diversity_integration_execution','diversity_coverage_execution')
    return {'scripts/selfplay_diversity_coverage_oracle.js':oracle,'scripts/check_selfplay_diversity_coverage.py':checker,
        'src/doubles/selfplay/diversity_coverage_execution.py':execution,'scripts/prepare_selfplay_diversity_coverage.py':preparation,
        'scripts/run_selfplay_diversity_coverage.py':cli}


def build(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp build required')
    if file_hash(BASE)!='905869594a45f083f02b5dd2452fb9a1454d6a3dcea4813f2633bd45f622dc78':raise ValueError('Exact P3AX native/source foundation required')
    if file_hash(ACCEPTANCE)!='b21eb3c3679607b5aa7fc5116e7a536f32382a26913d92d6c42690582b204b7d':raise ValueError('Independent diagnostic acceptance changed')
    b=verify_manifest(BASE);a=verify_manifest(ACCEPTANCE);assert a['accepted'] and not a['long_campaign_allowed']
    f=verify_manifest(ROOT/'tmp/selfplay-p3ax-freeze-02/run-manifest.json')
    if any(file_hash(ROOT/n)!=h for n,h in f['sources'].items()):raise ValueError('Accepted source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    for n,text in driver_sources().items():
        if (ROOT/n).read_text()!=text:raise ValueError('Generated source drift: '+n)
    out.mkdir(parents=True)
    for n in SOURCES:
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    artifacts={**b['artifacts'],**{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    m={**{k:v for k,v in b.items() if k not in ('artifacts','manifest_sha256')},'artifacts':artifacts,
       'diversity_coverage_extension':'three-team-sparse-policy-diagnostic-v1','coverage_foundation':{'path':str(BASE),'sha256':file_hash(BASE)},
       'diagnostic_implementation_acceptance':{'path':str(ACCEPTANCE),'sha256':file_hash(ACCEPTANCE)},'independent_review_accepted':False}
    write_json(out/'build-manifest.json',{**m,'manifest_sha256':digest(m)});verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':str(out/'build-manifest.json'),'native_rebuilt':False,'admission':False}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.out)
