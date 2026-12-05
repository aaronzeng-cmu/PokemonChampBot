"""Build an independent raw request/identity export over immutable P3m."""
from __future__ import annotations
import argparse,copy,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.transport_contract import core_read_sites,validate_transport_arguments
from src.doubles.selfplay.provenance import digest,file_hash,write_json
FOUNDATION=ROOT/'tmp/selfplay-p3m-build-final-01/build-manifest.json'
CONTRACT=ROOT/'config/selfplay/transport_contract.json'
SOURCES=('scripts/build_selfplay_transport.py','tools/selfplay_general/transport.rs','src/doubles/selfplay/transport.py',
 'src/doubles/selfplay/transport_contract.py','scripts/selfplay_transport_state.js','config/selfplay/transport_contract.json','config/regulation.py','config/selfplay/p3b.json')
def transforms():
    return {'future.rs':[
      ('kind>5{return 1;}','kind>6{return 1;}'),
      ('4=>e.retention(),_=>e.control()','4=>e.retention(),5=>e.control(),_=>e.transport()')
    ]}
def build(out,optimization=3):
    out=out.resolve();base=verify_manifest(FOUNDATION);contract=json.loads(CONTRACT.read_text())
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if file_hash(FOUNDATION)!=contract['foundation_sha256'] or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted'] or base['diagnostic_extension']!='native-control-v1':raise ValueError('Exact unadmitted P3m foundation required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text())
    if recipe['training_steps'] or recipe['paid_compute_budget'] is not None:raise ValueError('Offline scope required')
    engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],Path(base['engine_root']))
    if engine['tree_sha256']!=base['engine']['tree_sha256']:raise ValueError('Pinned engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('P3m source changed')
    out.mkdir(parents=True)
    for name,row in base['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and not name.endswith('-command.json'):shutil.copyfile(row['path'],out/name)
    edits=transforms()
    for name,rows in edits.items():
        source=(out/name).read_text(encoding='utf-8-sig')
        for old,new in rows:source=replace_once(source,old,new)
        (out/name).write_text(source,encoding='utf-8')
    write_json(out/'transport-source-edits.json',edits);shutil.copyfile(ROOT/'tools/selfplay_general/transport.rs',out/'transport.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("transport.rs");\n')
    args=['node',str(ROOT/'scripts/selfplay_transport_state.js'),base['engine_root'],base['artifacts']['cohort.json']['path'],str(out/'transport-domain.json')]
    r=subprocess.run(args,capture_output=True,text=True,timeout=60);write_json(out/'transport-domain-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stderr)
    domain=json.loads((out/'transport-domain.json').read_text(encoding='utf-8'));sites=core_read_sites(Path(base['engine_root']),contract['reviewed_core_methods'])
    overlay=copy.deepcopy(json.loads(Path(base['artifacts']['reference-decisions.json']['path']).read_text()))
    decision=validate_transport_arguments(domain,contract,sites,json.loads(Path(base['artifacts']['control-domain.json']['path']).read_text()),overlay)
    for p in contract['proofs']:
        for f in p['fields']:
            group,key=f.split('.');overlay['keys'][group][key]=p['kind']+':'+p['id']
    overlay['remaining_unresolved']=sum('unresolved' in s for g in overlay['keys'].values() for s in g.values())
    write_json(out/'transport-read-paths.json',sites);write_json(out/'transport-decisions.json',decision);write_json(out/'reference-decisions.json',overlay)
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        r=subprocess.run(args,capture_output=True,text=True,timeout=90);write_json(out/(name+'-command.json'),{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    for name in SOURCES:
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},'transport_extension':'native-transport-v1',
      'transport_foundation':{'path':str(FOUNDATION),'sha256':file_hash(FOUNDATION)},'transport_decisions':decision,'remaining_unresolved_reference_keys':overlay['remaining_unresolved'],
      'scope':'Complete raw requests/identities, guarded constructors, source-bound output and move-cursor arguments; logging backlog/chance/admission remain partial',
      'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':str(out/'build-manifest.json'),'transport_decisions':len(decision['fields']),'remaining':overlay['remaining_unresolved'],'admitted':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--optimization',type=int,choices=range(4),default=3);a=p.parse_args();build(a.out,a.optimization)
