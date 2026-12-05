"""Build complete typed pending actions and Move payloads over immutable P3q."""
from __future__ import annotations
import argparse,copy,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.queue_contract import core_read_sites,validate_queue_arguments
from src.doubles.selfplay.provenance import digest,file_hash,write_json
FOUNDATION=ROOT/'tmp/selfplay-p3q-build-final-01/build-manifest.json'
CONTRACT=ROOT/'config/selfplay/queue_contract.json'
SOURCES=('scripts/build_selfplay_queue.py','tools/selfplay_general/queue.rs','src/doubles/selfplay/queue.py',
 'src/doubles/selfplay/queue_contract.py','scripts/selfplay_queue_state.js','config/selfplay/queue_contract.json','config/regulation.py','config/selfplay/p3b.json')
def transforms():
    return {'future.rs':[
      ('kind>9{return 1;}','kind>10{return 1;}'),
      ('8=>e.payload(),_=>e.forward_state()','8=>e.payload(),9=>e.forward_state(),_=>e.queue_state()')
    ]}
def build(out,optimization=3):
    out=out.resolve();base=verify_manifest(FOUNDATION);contract=json.loads(CONTRACT.read_text())
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if file_hash(FOUNDATION)!=contract['foundation_sha256'] or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted'] or base.get('forward_extension')!='native-forward-v1':raise ValueError('Exact unadmitted P3q foundation required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text())
    if recipe['training_steps'] or recipe['paid_compute_budget'] is not None:raise ValueError('Offline scope required')
    engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],Path(base['engine_root']))
    if engine['tree_sha256']!=base['engine']['tree_sha256']:raise ValueError('Pinned engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('P3q source changed')
    out.mkdir(parents=True)
    for name,row in base['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and not name.endswith('-command.json'):shutil.copyfile(row['path'],out/name)
    edits=transforms()
    for name,rows in edits.items():
        source=(out/name).read_text(encoding='utf-8-sig')
        for old,new in rows:source=replace_once(source,old,new)
        (out/name).write_text(source,encoding='utf-8')
    write_json(out/'queue-source-edits.json',edits);shutil.copyfile(ROOT/'tools/selfplay_general/queue.rs',out/'queue.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("queue.rs");\n')
    args=['node',str(ROOT/'scripts/selfplay_queue_state.js'),base['engine_root'],base['artifacts']['cohort.json']['path'],str(out/'queue-domain.json')]
    r=subprocess.run(args,capture_output=True,text=True,timeout=60);write_json(out/'queue-domain-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stderr)
    domain=json.loads((out/'queue-domain.json').read_text(encoding='utf-8'));sites=core_read_sites(Path(base['engine_root']),contract['reviewed_core_methods'])
    overlay=copy.deepcopy(json.loads(Path(base['artifacts']['reference-decisions.json']['path']).read_text()))
    decision=validate_queue_arguments(domain,contract,sites,json.loads(Path(base['artifacts']['forward-domain.json']['path']).read_text()),overlay)
    for p in contract['proofs']:
        for f in p['fields']:
            group,key=f.split('.');overlay['keys'][group][key]=p['kind']+':'+p['id']
    overlay['remaining_unresolved']=sum('unresolved' in s for g in overlay['keys'].values() for s in g.values())
    dex=json.loads(Path(base['artifacts']['dex.json']['path']).read_text());ids={r['id']:r['numeric_id'] for r in dex['moves']}
    def rust(v):
        if v is None:return 'J::Null'
        if isinstance(v,bool):return 'J::Bool('+str(v).lower()+')'
        if isinstance(v,str):return 'js('+json.dumps(v,ensure_ascii=False)+')'
        if isinstance(v,int):return 'ji('+str(v)+')'
        if isinstance(v,list):return 'ja(['+','.join(rust(x) for x in v)+'])'
        if isinstance(v,dict):return 'jo(['+','.join('('+json.dumps(k)+','+rust(x)+')' for k,x in v.items())+'])'
        raise ValueError('Unexpected queue metadata type')
    rows=[str(ids[k])+'=>Ok('+rust(v)+')' for k,v in domain['moves'].items()]
    (out/'queue_dex.rs').write_text('fn q_move(id:u32)->Result<J,u32>{match id{'+','.join(rows)+',_=>Err(3)}}\n',encoding='utf-8')
    write_json(out/'queue-read-paths.json',sites);write_json(out/'queue-decisions.json',decision);write_json(out/'reference-decisions.json',overlay)
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        r=subprocess.run(args,capture_output=True,text=True,timeout=90);write_json(out/(name+'-command.json'),{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    for name in SOURCES:
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    queue={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},'queue_extension':'native-queue-v1',
      'queue_foundation':{'path':str(FOUNDATION),'sha256':file_hash(FOUNDATION)},'queue_decisions':decision,'remaining_unresolved_reference_keys':overlay['remaining_unresolved'],
      'scope':'Complete typed accepted-boundary queue actions/full Move payloads, owned mutable data and captured methods/callbacks; Dex/format/rules/logging/chance/admission remain partial',
      'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**queue,'manifest_sha256':digest(queue)});verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':str(out/'build-manifest.json'),'queue_decisions':len(decision['fields']),'remaining':overlay['remaining_unresolved'],'admitted':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--optimization',type=int,choices=range(4),default=3);a=p.parse_args();build(a.out,a.optimization)
