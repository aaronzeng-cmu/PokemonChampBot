"""Fork sealed P3k with the reproduced Intimidate cap journal repair."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json
FOUNDATION=ROOT/'tmp/selfplay-p3k-build-final-01/build-manifest.json'
SOURCES=('scripts/build_selfplay_history.py','tools/selfplay_general/history_repairs.rs','config/regulation.py','config/selfplay/p3b.json')

def transforms():
    return {'journal_repairs.rs':[
        ('matches!(cause,BoostMessage::Primary|BoostMessage::SelfAbility)',
         'matches!(cause,BoostMessage::Primary|BoostMessage::SelfAbility|BoostMessage::Ability)'),
        ('[BoostMessage::Secondary,BoostMessage::SelfMove,BoostMessage::Ability]',
         '[BoostMessage::Secondary,BoostMessage::SelfMove]'),
    ]}

def build(out,optimization=3):
    out=out.resolve();base=verify_manifest(FOUNDATION)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if file_hash(FOUNDATION)!='6e692aec4f089e904fe87398adc06853c1f243561c3ae1b6558e4211e8d0f700' or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']:raise ValueError('Exact unadmitted foundation required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text())
    if recipe['training_steps'] or recipe['paid_compute_budget'] is not None:raise ValueError('Offline scope required')
    engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],Path(base['engine_root']))
    if engine['tree_sha256']!=base['engine']['tree_sha256']:raise ValueError('Pinned engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('P3k source changed')
    out.mkdir(parents=True)
    for name,row in base['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and not name.endswith('-command.json'):shutil.copyfile(row['path'],out/name)
    changes=transforms()
    for name,rows in changes.items():
        text=(out/name).read_text()
        for old,new in rows:text=replace_once(text,old,new)
        (out/name).write_text(text,encoding='utf-8')
    write_json(out/'history-source-edits.json',changes)
    shutil.copyfile(ROOT/'tools/selfplay_general/history_repairs.rs',out/'history_repairs.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("history_repairs.rs");\n')
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        r=subprocess.run(args,capture_output=True,text=True,timeout=90);write_json(out/(name+'-command.json'),{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-retention-build-v1','format_id':REGULATION.doubles_format,'transition_backend':'native-retention-lifecycle-unadmitted',
      'foundation':{'path':str(FOUNDATION),'sha256':file_hash(FOUNDATION)},'engine':engine,'engine_root':base['engine_root'],'reference_release':base['reference_release'],'chance':base['chance'],
      'native_training_teams_admitted':0,'scope':'P3k state layout with native primary ability zero-change boost journal repair; partial future contract, no admission',
      'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'manifest_sha256':digest(payload),'admitted':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--optimization',type=int,choices=range(4),default=3);a=p.parse_args();build(a.out,a.optimization)
