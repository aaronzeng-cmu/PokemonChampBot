"""Build the offline native lifecycle fork without changing sealed dispatch builds."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json

SOURCES=("scripts/build_selfplay_battle.py","tools/selfplay_general/battle_core.rs",
    "tools/selfplay_general/battle_loop.rs","scripts/selfplay_battle_metadata.js","src/doubles/selfplay/battle.py","config/regulation.py","config/selfplay/p3b.json")


def build(out,dispatch):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'): raise ValueError('Fresh workspace tmp output required')
    base=verify_manifest(dispatch)
    if base['schema']!='diagnostic-dispatch-build-v1' or base['format_id']!=REGULATION.doubles_format: raise ValueError('Wrong foundation')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text())
    if recipe['training_steps']!=0 or recipe['paid_compute_budget'] is not None: raise ValueError('Offline scope required')
    engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],ROOT/recipe['engine_root'])
    if engine['tree_sha256']!=base['engine']['tree_sha256']: raise ValueError('Engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']: raise ValueError('Oracle source changed')
    out.mkdir(parents=True)
    for name in ('combined.rs','mechanics.rs','mechanics_dex.rs','dex.rs','dex.json','cohort.json','dispatch_dex.rs','dispatch-data.json'):
        shutil.copyfile(base['artifacts'][name]['path'],out/name)
    root=(out/'combined.rs').read_text().replace('include!("dispatch.rs");','include!("battle_loop.rs");')
    (out/'combined.rs').write_text(root,encoding='utf-8')
    for name in ('battle_core.rs','battle_loop.rs'): shutil.copyfile(ROOT/'tools/selfplay_general'/name,out/name)
    dex=json.loads((out/'dex.json').read_text());ids={k:{r['id']:r['numeric_id'] for r in dex[k]} for k in ('species','moves','items','abilities')}
    args=['node',str(ROOT/'scripts/selfplay_battle_metadata.js'),base['engine_root'],str(out/'cohort.json'),str(out/'lifecycle-metadata.json')]
    run=subprocess.run(args,capture_output=True,text=True,timeout=60)
    write_json(out/'metadata-command.json',{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
    if run.returncode: raise RuntimeError(run.stderr)
    metadata=json.loads((out/'lifecycle-metadata.json').read_text())
    struggle=ids['moves']['struggle']
    header=f'const M_STRUGGLE:u32={struggle};\nfn mega_form(species:u32,item:u32)->Option<(u32,u32)>{{match (species,item){{\n'
    if len(metadata['mega'])!=2: raise ValueError('Unreviewed selected Mega forms')
    for entry in metadata['mega']:
        species,item,form,ability=[entry[k] for k in ('species','item','form','ability')]
        header+=f"({ids['species'][species]},{ids['items'][item]})=>Some(({ids['species'][form]},{ids['abilities'][ability]})),\n"
    header+='_=>None,}}\n';(out/'battle_dex.rs').write_text(header,encoding='utf-8')
    flags=(out/'dispatch_dex.rs').read_text().replace('_=>return None,})}',f'{struggle}=>DispatchMove{{target:13,priority:0,status:false,contact:true,sound:false,protect:true,thaws:false,defrost:false}},\n_=>return None,}})}}')
    (out/'dispatch_dex.rs').write_text(flags,encoding='utf-8')
    primitive=(out/'mechanics_dex.rs').read_text()
    row=f'{struggle}=>Move{{power:50,physical:true,ignore_defensive:false,low_kick:false,accuracy:0,always:true,ignore_evasion:false,recoil:[0,0],heal:[0,0],primary:[0;7],self_boosts:[0;7],secondary_chance:-1,secondary_status:0,secondary_flinch:0,secondary_boosts:[0;7],move_type:0}},\n'
    primitive=primitive.replace('_=>return None,})}',row+'_=>return None,})}')
    (out/'mechanics_dex.rs').write_text(primitive,encoding='utf-8')
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'battle.dll')]),
                      ('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        run=subprocess.run(args,capture_output=True,text=True,timeout=60)
        write_json(out/(name+'-command.json'),{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        if run.returncode: raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-lifecycle-build-v1','format_id':REGULATION.doubles_format,'transition_backend':'native-lifecycle-unadmitted',
        'foundation':{'path':str(dispatch.resolve()),'sha256':file_hash(dispatch)},'engine':engine,'engine_root':base['engine_root'],
        'reference_release':base['reference_release'],'native_training_teams_admitted':0,
        'chance':{'schema':'partitioned-chance-v3','gameplay':7,'queue_ties':8,'residual_ties':9,'reference_inert_event_ties':10,
                  'origin':'Project coupling default; reference event-only draws isolated, not a complete canonical RNG certificate'},
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)})
    print(json.dumps({'build':str(out/'build-manifest.json'),'admitted':0}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--dispatch-build',type=Path,default=ROOT/'tmp/selfplay-p3b-dispatch-build-07/build-manifest.json')
    a=p.parse_args();build(a.out,a.dispatch_build)
