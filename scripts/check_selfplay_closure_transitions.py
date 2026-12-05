"""Current-build Protect and targeted BeforeMove matrices; zero normal credit."""
from pathlib import Path
import argparse,json,sys,subprocess,shutil,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import difference
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.protect_transitions import fixtures as protect_rows,csv as protect_csv,words
from src.doubles.selfplay.flinch_before_move import fixtures as before_rows,csv as before_csv,expected
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from config.regulation import REGULATION
SOURCES=('scripts/check_selfplay_closure_transitions.py','src/doubles/selfplay/flinch_before_move.py','src/doubles/selfplay/flinch_flow.py','src/doubles/selfplay/protect_transitions.py','tools/selfplay_general/flinch_before_move_fixtures.rs','tools/selfplay_general/protect_fixtures.rs','scripts/selfplay_flinch_before_move.js','scripts/selfplay_protect_transitions.js','config/selfplay/connected_contract.json')
def check(out,build,kind):
    out=out.resolve();spec=strict_json(ROOT/'config/selfplay/connected_contract.json')
    if out.exists() or not out.is_relative_to(ROOT/'tmp') or file_hash(build)!=spec['build_sha256']:raise ValueError('Fresh tmp/exact source-argument build required')
    b=verify_manifest(build)
    if b['format_id']!=REGULATION.doubles_format or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Wrong regulation/admission state')
    for n,r in b['artifacts'].items():
        if n.startswith('source/') and file_hash(ROOT/n.removeprefix('source/'))!=r['sha256']:raise ValueError('Native source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    if kind=='protect':rows=protect_rows();csv=protect_csv;tool='protect_fixtures.rs';oracle='selfplay_protect_transitions.js'
    elif kind=='before_move':rows=before_rows();csv=before_csv;tool='flinch_before_move_fixtures.rs';oracle='selfplay_flinch_before_move.js'
    else:raise ValueError('Unsupported unit kind')
    out.mkdir(parents=True);hashes={n:file_hash(ROOT/n) for n in SOURCES};write_json(out/'fixtures.json',rows);(out/'fixtures.csv').write_text('\n'.join(csv(r) for r in rows)+'\n');copied=[]
    for n,r in b['artifacts'].items():
        if '/' not in n and n.endswith('.rs'):shutil.copyfile(r['path'],out/n);copied.append({'path':n,'sha256':r['sha256']})
    shutil.copyfile(ROOT/'tools/selfplay_general'/tool,out/tool);(out/'fixture_main.rs').write_text(f'include!("combined.rs");\ninclude!("{tool}");\n');write_json(out/'native-source-bindings.json',copied)
    def run(label,args,input=None):
        t=time.perf_counter();r=subprocess.run(args,cwd=ROOT,input=input,capture_output=True,text=True,encoding='utf-8',timeout=300)
        write_json(out/(label+'-command.json'),{'args':args,'cwd':str(ROOT),'stdin_artifact':'fixtures.csv' if input else None,'timeout_seconds':300,'exit_code':r.returncode,'seconds':time.perf_counter()-t,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(label+': '+r.stderr[-2500:]+r.stdout[-500:])
        return r
    tc=ROOT/strict_json(ROOT/'config/selfplay/p3b.json')['toolchain'];common=[str(tc/'bin/rustc.exe'),str(out/'fixture_main.rs'),'--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes','-C','link-arg=--entry=mainCRTStartup']
    run('compile',common+['-o',str(out/'fixture.exe')]);run('test-compile',common+['--test','-o',str(out/'fixture-tests.exe')]);run('rust-tests',[str(out/'fixture-tests.exe')])
    native=[json.loads(s) for s in run('native',[str(out/'fixture.exe')],(out/'fixtures.csv').read_text()).stdout.splitlines()];write_json(out/'native.json',native)
    run('original',['node',str(ROOT/'scripts'/oracle),str(build),str(out/'fixtures.json'),str(out/'original.json')]);original=strict_json(out/'original.json');error=difference(native,original);write_json(out/'comparison.json',{'errors':[] if error is None else [error]})
    if error is not None:raise ValueError('Unit transition mismatch: '+str(error))
    stages=3 if kind=='protect' else 2
    if len(native)!=len(rows):raise ValueError('Missing contexts')
    for row,r in zip(rows,native,strict=True):
        if row['id']!=r['id'] or len(r['stages'])!=stages:raise ValueError('Substituted context')
        for step in r['stages']:
            if words(row['seed'],len(step['words']))!=step['words']:raise ValueError('Supplied unit words changed')
        if kind=='before_move':
            before,after=r['stages'];want=expected(row)
            if after['status']!=want['status'] or after['time']!=want['time'] or len(after['words'])!=want['word_count'] or after['pp']!=before['pp'] or after['actions']!=1 or not after['flinch'] or not after['volatile'] or not any('|'+want['cant'] in s for s in after['lines'] if s.startswith('|cant|')):raise ValueError('BeforeMove source argument disagrees with actual kernel')
    for row in copied:
        if file_hash(out/row['path'])!=row['sha256']:raise ValueError('Native runtime copy edited')
    for n,sha in hashes.items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Unit sources changed')
        q=out/'source'/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    payload={'schema':'connected-closure-transition-matrix-v1','kind':kind,'build':{'path':str(build.resolve()),'sha256':file_hash(build)},'fixtures':len(rows),'compared_stages':stages*len(rows),'private_clone_continuations':len(rows),'native_runtime_sources_edited':0,'normal_games':0,'natural_frequency_samples':0,'admission_games':0,'admission_boundaries':0,'native_training_teams_admitted':0,'complete_supported_domain_contract':False,'errors':[],'artifacts':{q.relative_to(out).as_posix():{'path':str(q),'sha256':file_hash(q)} for q in out.rglob('*') if q.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--kind',choices=('protect','before_move'),required=True);a=p.parse_args();check(a.out,a.build,a.kind)
