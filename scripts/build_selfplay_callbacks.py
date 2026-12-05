"""Build the callback/effect and pending-action metadata over sealed P3i."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json
SOURCES=('scripts/build_selfplay_callbacks.py','tools/selfplay_general/callbacks.rs','src/doubles/selfplay/callbacks.py','config/regulation.py','config/selfplay/p3b.json','config/selfplay/callback_contract.json')

def transforms(core=None):
    return {'battle_core.rs':[
        ('chance_trace:Vec<FutureDraw>}', 'chance_trace:Vec<FutureDraw>,callbacks:CallbackState}'),
        ('self.history.push(DispatchEvent', 'self.callback_event(kind,source,target,value,detail);self.history.push(DispatchEvent'),
        ('self.state.flinch[u]=0;', 'self.state.flinch[u]=0;self.callbacks.clear(u);'),
        ('self.state.roster.mons[u].stall_counter=0;self.state.roster.mons[u].stall_turn=0;',
         'self.callbacks.mons[u].volatiles.remove("stall");self.state.roster.mons[u].stall_counter=0;self.state.roster.mons[u].stall_turn=0;'),
        ('if data.secondary_flinch>0 {self.state.flinch[t]=1;}',
         'if data.secondary_flinch>0 {self.state.flinch[t]=1;self.callback_volatile(u,t,"flinch",m);}'),
        ('if !self.before_move(u,m){return Ok(());}',
         'self.callbacks.move_source=self.callback_before_target(slot,md.target,c.target,public_target_word);if !self.before_move(u,m){return Ok(());}'),
        ('let target_slot=if md.target==5{slot}',
         'self.callbacks.move_source=Some(u);let target_slot=if md.target==5{slot}'),
    ],'battle_loop.rs':[
        ('a.priority=self.core.priority(u,m);Ok(())',
         'a.priority=self.core.priority(u,m);if initial{self.core.callback_original(a);}Ok(())'),
        ('self.core.state.flinch[u]=0;', 'self.core.state.flinch[u]=0;self.core.callbacks.clear(u);'),
        ('self.core.state.roster.active[slot]=target as i32;',
         'self.core.state.roster.active[slot]=target as i32;self.core.callback_switch(target);'),
        ('self.core.state.roster.mons[u].item_started=1;',
         'self.core.state.roster.mons[u].item_started=1;self.core.callbacks.mons[u].started=true;'),
        ('4=>self.core.state.roster.mons[u].protect=0,',
         '4=>{self.core.state.roster.mons[u].protect=0;self.core.callbacks.mons[u].volatiles.remove("protect");},'),
        ('if self.core.mon(u).stall_turn==0 {self.core.state.roster.mons[u].stall_counter=0;}',
         'if self.core.mon(u).stall_turn==0 {self.core.state.roster.mons[u].stall_counter=0;self.core.callbacks.mons[u].volatiles.remove("stall");}'),
        ('6=>self.core.state.flinch[u]=0,',
         '6=>{self.core.state.flinch[u]=0;self.core.callbacks.mons[u].volatiles.remove("flinch");},'),
        ('self.core.state.terrain_source=-1;self.core.je("-fieldend"',
         'self.core.state.terrain_source=-1;self.core.callbacks.terrain=cb_empty();self.core.je("-fieldend"'),
        ('chance_trace:Vec::new()}', 'chance_trace:Vec::new(),callbacks:CallbackState::new(&roster)}'),
    ],'boundary.rs':[
        ('let native=self.battle.as_mut().unwrap();native.core.history.clear();',
         'let native=self.battle.as_mut().unwrap();native.core.history.clear();native.core.callbacks=CallbackState::new(&native.core.state.roster);'),
    ],'future.rs':[
        ('kind>2{return 1;}', 'kind>3{return 1;}'),
        ('_=>e.chance_json()', '2=>e.chance_json(),_=>e.callback_json()'),
    ]}


def build(out,foundation,optimization=3):
    out=out.resolve();base=verify_manifest(foundation)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if base['schema']!='native-future-build-v1' or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']!=0:raise ValueError('Sealed unadmitted journal foundation required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text())
    if recipe['training_steps']!=0 or recipe['paid_compute_budget'] is not None:raise ValueError('Offline scope required')
    engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],ROOT/recipe['engine_root'])
    if engine['tree_sha256']!=base['engine']['tree_sha256']:raise ValueError('Pinned engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Journal foundation changed')
    out.mkdir(parents=True)
    for name,row in base['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and not name.endswith('-command.json') and name!='frozen-source-edits.json':shutil.copyfile(row['path'],out/name)
    changes=transforms()
    for name,rows in changes.items():
        text=(out/name).read_text()
        for old,new in rows:text=replace_once(text,old,new)
        (out/name).write_text(text,encoding='utf-8')
    write_json(out/'callback-source-edits.json',changes)
    shutil.copyfile(ROOT/'tools/selfplay_general/callbacks.rs',out/'callbacks.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("callbacks.rs");\n')
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        run=subprocess.run(args,capture_output=True,text=True,timeout=90);write_json(out/(name+'-command.json'),{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-callback-build-v1','format_id':REGULATION.doubles_format,'transition_backend':'native-callback-lifecycle-unadmitted',
        'foundation':{'path':str(foundation.resolve()),'sha256':file_hash(foundation)},'engine':engine,'engine_root':base['engine_root'],'reference_release':base['reference_release'],'chance':base['chance'],
        'native_training_teams_admitted':0,'scope':'Native callback/effect origins and pending-action metadata; no training admission',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'manifest_sha256':digest(payload),'admitted':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--foundation',type=Path,default=ROOT/'tmp/selfplay-p3i-build-final-01/build-manifest.json');p.add_argument('--optimization',type=int,choices=range(4),default=3)
    a=p.parse_args();build(a.out,a.foundation,a.optimization)
