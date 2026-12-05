"""Build an unadmitted flinch-export-only repair of the sealed P3aa engine."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.campaign_preparation import binding,fresh_output
from src.doubles.selfplay.provenance import file_hash,digest,write_json
FOUNDATION=ROOT/'tmp/selfplay-p3aa-build-02/build-manifest.json'
SHA='388044c3c07dd3f8fe823f2a52f5e174562210f41b8808bfd4232efa61c53358'
SOURCES=('tools/selfplay_general/flinch_audit.rs','scripts/build_selfplay_flinch_repair.py')

def build(out):
    out=fresh_output(out);base=verify_manifest(FOUNDATION)
    if file_hash(FOUNDATION)!=SHA or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']:
        raise ValueError('Exact unadmitted flinch foundation required')
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and name!='source/tools/selfplay_general/flinch_audit.rs' and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:
            raise ValueError('Unrelated native foundation source drift: '+name)
    hashes={n:file_hash(ROOT/n) for n in SOURCES};out.mkdir()
    for n,row in base['artifacts'].items():
        if n.startswith('source/') or '/' not in n and Path(n).suffix in ('.rs','.json') and not n.endswith('-command.json'):
            p=out/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(row['path'],p)
    shutil.copyfile(ROOT/SOURCES[0],out/'flinch_audit.rs')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text());tc=ROOT/recipe['toolchain']
    common=[str(tc/'bin/rustc.exe'),str(out/'combined.rs'),'--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes']
    for label,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        start=time.perf_counter();r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=300)
        write_json(out/(label+'-command.json'),{'args':args,'cwd':str(ROOT),'seconds':time.perf_counter()-start,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    unchanged=[]
    for p in out.glob('*.rs'):
        if p.name!='flinch_audit.rs':
            if file_hash(p)!=base['artifacts'][p.name]['sha256']:raise ValueError('Native transition source changed')
            unchanged.append(p.name)
    for n in SOURCES:
        if file_hash(ROOT/n)!=hashes[n]:raise ValueError('Repair source changed during build')
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    write_json(out/'repair.json',{'scope':'Diagnostic move-ID serialization plus Rust regression only','foundation':binding(FOUNDATION),'changed_runtime_file':'flinch_audit.rs','unchanged_rust_files':sorted(unchanged),'training_admitted':False,'review_required':True})
    payload={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},'flinch_move_identity_repair':'canonical-struggle-v1','repair_foundation':binding(FOUNDATION),'scope':'Unreviewed diagnostic output repair; no admission or strength claim','artifacts':{p.relative_to(out).as_posix():binding(p) for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':binding(out/'build-manifest.json'),'unchanged_rust_files':len(unchanged),'training_admitted':0}))
    return out/'build-manifest.json'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.out)
