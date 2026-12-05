"""Compile exact native sources into a separate isolated transition executable."""
from pathlib import Path
import argparse,json,sys,subprocess,shutil,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import difference
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.protect_transitions import fixtures,validate,csv,words
from src.doubles.selfplay.provenance import file_hash,digest,write_json
SOURCES=('scripts/check_selfplay_protect_transitions.py','scripts/selfplay_protect_transitions.js','src/doubles/selfplay/protect_transitions.py','tools/selfplay_general/protect_fixtures.rs','config/selfplay/protect_transitions.json')

def check(out,build):
    out=out.resolve();spec=strict_json(ROOT/'config/selfplay/protect_transitions.json');rows=fixtures()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    if spec['schema']!='isolated-protect-transitions-v1' or spec['admission'] is not False or spec['complete_supported_domain_contract'] is not False or spec['normal_battle_games'] or file_hash(build)!=spec['build_sha256'] or len(rows)!=spec['fixture_count'] or digest(rows)!=spec['fixtures_sha256']:raise ValueError('Isolated fixture scope changed')
    for row in rows:validate(row)
    b=verify_manifest(build)
    if b['format_id']!=REGULATION.doubles_format or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Wrong regulation or admission state')
    for name,row in b['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Native source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    hashes={n:file_hash(ROOT/n) for n in SOURCES};out.mkdir(parents=True)
    copied=[]
    for name,row in b['artifacts'].items():
        if '/' not in name and name.endswith('.rs'):
            shutil.copyfile(row['path'],out/name);copied.append({'path':name,'sha256':row['sha256']})
    # Every copied runtime/test source is byte-identical; one new top-level include
    # wraps combined.rs rather than modifying it or generating a new native DLL.
    shutil.copyfile(ROOT/'tools/selfplay_general/protect_fixtures.rs',out/'protect_fixtures.rs')
    (out/'fixture_main.rs').write_text('include!("combined.rs");\ninclude!("protect_fixtures.rs");\n',encoding='utf-8')
    write_json(out/'native-source-bindings.json',copied);write_json(out/'fixtures.json',rows)
    (out/'fixtures.csv').write_text('\n'.join(csv(r) for r in rows)+'\n',encoding='utf-8')
    def run(label,args,input=None):
        start=time.perf_counter();r=subprocess.run(args,cwd=ROOT,input=input,capture_output=True,text=True,encoding='utf-8',timeout=300)
        write_json(out/(label+'-command.json'),{'args':args,'cwd':str(ROOT),'stdin_artifact':'fixtures.csv' if input else None,'exit_code':r.returncode,'seconds':time.perf_counter()-start,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(label+': '+r.stderr[-2500:]+r.stdout[-500:])
        return r
    recipe=strict_json(ROOT/'config/selfplay/p3b.json');tc=ROOT/recipe['toolchain']
    common=[str(tc/'bin/rustc.exe'),str(out/'fixture_main.rs'),'--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes','-C','link-arg=--entry=mainCRTStartup']
    run('compile',common+['-o',str(out/'fixture.exe')]);run('test-compile',common+['--test','-o',str(out/'fixture-tests.exe')]);tests=run('native-tests',[str(out/'fixture-tests.exe')])
    native=[json.loads(line) for line in run('native-fixtures',[str(out/'fixture.exe')],(out/'fixtures.csv').read_text()).stdout.splitlines()]
    write_json(out/'native.json',native)
    run('original',['node','scripts/selfplay_protect_transitions.js',str(build),str(out/'fixtures.json'),str(out/'original.json')]);original=strict_json(out/'original.json')
    error=difference(native,original);write_json(out/'comparison.json',{'errors':[] if error is None else [error]})
    if len(native)!=len(rows):raise ValueError('Missing native rows')
    summaries=[]
    for row,result in zip(rows,native,strict=True):
        if result['id']!=row['id'] or len(result['stages'])!=3:raise ValueError('Substituted fixture')
        for stage in result['stages']:
            if words(row['seed'],len(stage['words']))!=stage['words']:raise ValueError('Supplied seed/original words disagree')
        first=result['stages'][0];summaries.append({'id':row['id'],'counter':row['counter'],'status':row['status'],'will_act':row['will_act'],'protect':first['protect'],'words_after_move':len(first['words']),'words_after_residuals':len(result['stages'][2]['words'])})
    write_json(out/'summary.json',summaries)
    for row in copied:
        if file_hash(out/row['path'])!=row['sha256']:raise ValueError('Native source edited')
    for name in SOURCES:
        if file_hash(ROOT/name)!=hashes[name]:raise ValueError('Fixture source changed')
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'isolated-protect-transitions-run-v1','build':{'path':str(build.resolve()),'sha256':file_hash(build)},'fixture_count':len(rows),'compared_stages':3*len(rows),'restored_native_residuals':len(rows),'errors':[] if error is None else [error],'normal_battle_games':0,'natural_frequency_samples':0,'native_runtime_sources_edited':0,'supported_driver_reachability_proved':False,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
    if error is not None:raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();check(a.out,a.build)
