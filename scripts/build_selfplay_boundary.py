"""Freeze side-local battle exports and entry actors over the sealed P3d build."""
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

SOURCES=('tools/selfplay_general/boundary.rs','src/doubles/selfplay/boundary.py',
    'scripts/build_selfplay_boundary.py','config/regulation.py','config/selfplay/p3b.json')


def replace_once(text,old,new):
    if text.count(old)!=1:raise ValueError('Frozen source anchor changed: '+old)
    return text.replace(old,new)


def build(out,foundation,optimization=3):
    out=out.resolve();base=verify_manifest(foundation)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if base['schema']!='native-preview-build-v1' or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']!=0:
        raise ValueError('Sealed unadmitted preview foundation required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text())
    if recipe['training_steps']!=0 or recipe['paid_compute_budget'] is not None:raise ValueError('Offline scope required')
    engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],ROOT/recipe['engine_root'])
    if engine['tree_sha256']!=base['engine']['tree_sha256']:raise ValueError('Pinned engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:
            raise ValueError('Preview foundation changed')
    out.mkdir(parents=True)
    names=('combined.rs','mechanics.rs','mechanics_dex.rs','dex.rs','dex.json','cohort.json',
        'dispatch_dex.rs','dispatch-data.json','battle_dex.rs','battle_core.rs','battle_loop.rs','preview.rs','preview_dex.rs','preview-metadata.json')
    for name in names:shutil.copyfile(base['artifacts'][name]['path'],out/name)
    edits=[
        ('state:PreviewState,battle:Option<NativeBattle>','state:PreviewState,battle:Option<NativeBattle>,entry_public:[Option<J>;2]'),
        ('PreviewEnv{state,battle:None}','PreviewEnv{state,battle:None,entry_public:[None,None]}'),
        ('if self.state.phase!=0{return Err(3);}\n        let own=', 'if self.state.phase!=0{return self.entry_view(side);}\n        let own='),
        ('if self.state.phase!=0{return Err(3);}\n        let us=', 'if self.state.phase!=0{return self.entry_actor(side);}\n        let us='),
        ('self.battle=Some(battle);Ok(())','self.battle=Some(battle);self.establish_entry();Ok(())'),
        ('side>1||kind>1','side>1||kind>2'),
        ('if kind==0{e.view(side as usize)}else{e.actor(side as usize)}',
         'if kind==0{e.view(side as usize)}else if kind==1{e.actor(side as usize)}else{e.components(side as usize).map(|v|v.encode())}'),
    ]
    text=(out/'preview.rs').read_text()
    for old,new in edits:text=replace_once(text,old,new)
    (out/'preview.rs').write_text(text,encoding='utf-8');write_json(out/'frozen-source-edits.json',edits)
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("boundary.rs");\n')
    shutil.copyfile(ROOT/'tools/selfplay_general/boundary.rs',out/'boundary.rs')
    # Extend static labels from the already sealed dex, never reference actors.
    dex=json.loads((out/'dex.json').read_text());metadata=json.loads((out/'preview-metadata.json').read_text())
    selected={kind:set(names) for kind,names in metadata['names'].items()}
    selected['abilities'].update(('levitate','noguard'));selected['moves'].add('struggle');selected['types']={r['id'] for r in dex['types']}
    header='fn bd_label(kind:u32,id:u32)->&\'static str{match (kind,id){\n'
    for k,kind in enumerate(('species','items','abilities','natures','moves','types')):
        for row in dex[kind]:
            if row['id'] not in selected[kind]:continue
            label=row.get('name',row['id'])
            header+=f'({k},{row["numeric_id"]})=>{json.dumps(label)},\n'
    header+='_=>"",}}\nfn bd_id(kind:u32,id:u32)->&\'static str{match (kind,id){\n'
    for k,kind in enumerate(('species','items','abilities','natures','moves','types')):
        for row in dex[kind]:
            if row['id'] in selected[kind]:header+=f'({k},{row["numeric_id"]})=>{json.dumps(row["id"])},\n'
    header+='_=>"",}}\nfn bd_number(kind:u32,id:&str)->u32{match (kind,id){\n'
    for k,kind in enumerate(('species','items','abilities','natures','moves','types')):
        for row in dex[kind]:
            if row['id'] in selected[kind]:header+=f'({k},{json.dumps(row["id"])})=>{row["numeric_id"]},\n'
    header+='_=>0,}}\nfn bd_entry_species(name:&str)->u32{match name{\n'
    metadata=json.loads((out/'preview-metadata.json').read_text())
    species_ids={r['id']:r['numeric_id'] for r in dex['species']}
    for ident,name in metadata['names']['species'].items():header+=f'{json.dumps(name)}=>{species_ids[ident]},\n'
    header+='_=>0,}}\n';(out/'boundary_dex.rs').write_text(header,encoding='utf-8')
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),
        ('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        run=subprocess.run(args,capture_output=True,text=True,timeout=60)
        write_json(out/(name+'-command.json'),{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-boundary-build-v1','format_id':REGULATION.doubles_format,'transition_backend':'native-boundary-lifecycle-unadmitted',
        'foundation':{'path':str(foundation.resolve()),'sha256':file_hash(foundation)},'engine':engine,'engine_root':base['engine_root'],
        'reference_release':base['reference_release'],'native_training_teams_admitted':0,
        'actor_scope':'Full preview/entry actors; own/request components through terminal; later public actors reject',
        'chance':{'entry':'Pinned Gen5 team-queue ties, runSwitch insertion and all-active order',
                  'battle':base['chance'],'origin':'Project diagnostic coupling after entry; not author disclosure or admission'},
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':str(out/'build-manifest.json'),'manifest_sha256':digest(payload),'admitted':0}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--foundation',type=Path,default=ROOT/'tmp/selfplay-p3d-build-02/build-manifest.json')
    p.add_argument('--optimization',type=int,choices=range(4),default=3)
    a=p.parse_args();build(a.out,a.foundation,a.optimization)
