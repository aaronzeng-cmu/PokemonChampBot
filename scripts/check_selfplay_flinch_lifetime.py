"""Compare supplied native/original clear kernels and bind their normal call sites."""
from pathlib import Path
import argparse,json,sys,subprocess,shutil,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import difference
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.flinch_lifetime import fixtures,csv,source_sites
from src.doubles.selfplay.rare_protect import design
from src.doubles.selfplay.provenance import file_hash,digest,write_json
SOURCES=('scripts/check_selfplay_flinch_lifetime.py','scripts/selfplay_flinch_lifetime.js','src/doubles/selfplay/flinch_lifetime.py','tools/selfplay_general/flinch_lifetime_fixtures.rs')
def check(out,build):
    out=out.resolve();rows=fixtures()
    if out.exists() or not out.is_relative_to(ROOT/'tmp') or file_hash(build)!=design()['build_sha256']:raise ValueError('Fresh tmp/exact frozen build required')
    b=verify_manifest(build)
    if b['format_id']!=REGULATION.doubles_format or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Wrong regulation/admission state')
    for n,r in b['artifacts'].items():
        if n.startswith('source/') and file_hash(ROOT/n.removeprefix('source/'))!=r['sha256']:raise ValueError('Native source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    hashes={n:file_hash(ROOT/n) for n in SOURCES};sites=source_sites(b);out.mkdir(parents=True);write_json(out/'source-sites.json',sites);write_json(out/'fixtures.json',rows);(out/'fixtures.csv').write_text('\n'.join(csv(r) for r in rows)+'\n')
    copied=[]
    for n,r in b['artifacts'].items():
        if '/' not in n and n.endswith('.rs'):shutil.copyfile(r['path'],out/n);copied.append({'path':n,'sha256':r['sha256']})
    shutil.copyfile(ROOT/'tools/selfplay_general/flinch_lifetime_fixtures.rs',out/'flinch_lifetime_fixtures.rs');(out/'fixture_main.rs').write_text('include!("combined.rs");\ninclude!("flinch_lifetime_fixtures.rs");\n')
    write_json(out/'native-source-bindings.json',copied)
    def run(label,args,input=None):
        t=time.perf_counter();r=subprocess.run(args,cwd=ROOT,input=input,capture_output=True,text=True,encoding='utf-8',timeout=300)
        write_json(out/(label+'-command.json'),{'args':args,'cwd':str(ROOT),'stdin_artifact':'fixtures.csv' if input else None,'timeout_seconds':300,'exit_code':r.returncode,'seconds':time.perf_counter()-t,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(label+': '+r.stderr[-2500:]+r.stdout[-500:])
        return r
    tc=ROOT/strict_json(ROOT/'config/selfplay/p3b.json')['toolchain'];common=[str(tc/'bin/rustc.exe'),str(out/'fixture_main.rs'),'--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes','-C','link-arg=--entry=mainCRTStartup']
    run('compile',common+['-o',str(out/'fixture.exe')]);run('test-compile',common+['--test','-o',str(out/'fixture-tests.exe')]);run('rust-tests',[str(out/'fixture-tests.exe')])
    native=[json.loads(s) for s in run('native',[str(out/'fixture.exe')],(out/'fixtures.csv').read_text()).stdout.splitlines()];write_json(out/'native.json',native)
    run('original',['node','scripts/selfplay_flinch_lifetime.js',str(build),str(out/'fixtures.json'),str(out/'original.json')]);original=strict_json(out/'original.json');error=difference(native,original);write_json(out/'comparison.json',{'errors':[] if error is None else [error]})
    if error is not None:raise ValueError('Supplied clear-kernel mismatch: '+str(error))
    if len(native)!=len(rows):raise ValueError('Missing clear kernels')
    for row,r in zip(rows,native,strict=True):
        if row['id']!=r['id'] or len(r['stages'])!=2:raise ValueError('Substituted context')
        before,after=r['stages']
        if after['flinch'] or after['flinch_volatile'] or after['volatile_count'] or after['stages']!=[0]*7 or after['words'] or after['cursor']!=[1,2,3,4] or any(before[k]!=after[k] for k in ('hp','status','pp','actions')):raise ValueError('Wrong clear postcondition')
    for row in copied:
        if file_hash(out/row['path'])!=row['sha256']:raise ValueError('Native runtime copy changed')
    for n,sha in hashes.items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Lifetime source changed')
        q=out/'source'/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    payload={'schema':'isolated-flinch-clear-kernels-v1','build':{'path':str(build.resolve()),'sha256':file_hash(build)},'fixture_count':len(rows),'compared_stages':2*len(rows),'private_clone_continuations':len(rows),'normal_complete_games':0,'natural_frequency_samples':0,'native_runtime_sources_edited':0,'normal_faint_switch_internal_points_exported':False,'source_general_lifetime_proof':False,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'errors':[],'artifacts':{q.relative_to(out).as_posix():{'path':str(q),'sha256':file_hash(q)} for q in out.rglob('*') if q.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();check(a.out,a.build)
