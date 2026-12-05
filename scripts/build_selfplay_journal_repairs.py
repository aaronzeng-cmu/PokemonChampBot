"""Build the four reviewed callback repairs without modifying sealed P3f."""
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
SOURCES=('scripts/build_selfplay_journal_repairs.py','tools/selfplay_general/journal_repairs.rs','tools/selfplay_general/journal_order.rs','config/regulation.py','config/selfplay/p3b.json')

def transforms(core):
    boost=core[core.index('    fn boost('):core.index('    fn set_status(')]
    update=core[core.index('    fn update('):core.index('    fn faint_cleanup(')]
    target_loop=core[core.index('        for n in 0..ts.count as usize {'):core.index('        if ts.spread!=0')]
    phased=target_loop.replace('        for n in 0..ts.count as usize {\n            let t=self.state.roster.active[ts.slots[n] as usize] as usize;',
        '        let targets:Vec<_>=(0..ts.count as usize).map(|n|self.state.roster.active[ts.slots[n] as usize] as usize).collect();\n        let mut tried=Vec::new();\n        for t in targets {')
    phased=phased.replace('            let immune=', '            tried.push(t);\n        }\n        let mut susceptible=Vec::new();\n        for t in tried {\n            let immune=')
    phased=phased.replace('            let acc=accuracy(', '            susceptible.push(t);\n        }\n        for t in susceptible {\n            let acc=accuracy(')
    phased=phased.replace('            let acc=accuracy(', '            if !(md.status&&md.target==5){self.accuracy_callbacks();}\n            let acc=accuracy(')
    return {'battle_core.rs':[
        (boost,''),
        (update,''),
        (target_loop,phased),
        ('public_fainted:[bool;12]}','public_fainted:[bool;12],inert_draws:u32,cached_speed:[i32;12]}'),
        ('p.stages=[0;7];p.protect=0;p.stall_counter=0;p.stall_turn=0;', 'p.stages=[0;7];p.protect=0;p.stall_counter=0;p.stall_turn=0;self.cached_speed[u]=p.stats[5] as i32;'),
        ('ts.spread!=0&&!hit.is_empty()','ts.spread!=0'),
        ('fn cure(&mut self,u:usize,detail:u32) {','fn cure(&mut self,u:usize,detail:u32,reason:&str) {\n        if self.mon(u).hp==0||self.mon(u).status==0{return;}'),
        ('jt("frz"),jt("[msg]")','jt("frz"),jt(reason)'),
        ('self.cure(u,6);','self.cure(u,6,"[msg]");'),
        ('self.cure(u,m);','self.cure(u,m,&format!("[from] move: {}",jr_name(4,m)));'),
        ('self.mon(t).status==6 && (mt==T_FIRE||md.thaws)','self.mon(t).hp>0 && self.mon(t).status==6 && mt==T_FIRE'),
        ('self.cure(t,m);','self.cure(t,m,"[msg]");'),
        ('self.boost(u,t,changes,m)','self.boost(u,t,changes,m,BoostMessage::Primary)'),
        ('self.boost(u,u,data.primary,m)','self.boost(u,u,data.primary,m,BoostMessage::Primary)'),
        ('self.boost(u,u,data.self_boosts,m)','self.boost(u,u,data.self_boosts,m,BoostMessage::SelfMove)'),
        ('self.boost(u,t,data.secondary_boosts,m)','self.boost(u,t,data.secondary_boosts,m,BoostMessage::Secondary)'),
        ('self.update();\n        if self.mon(u).item==I_LIFE_ORB','self.update();\n        if md.thaws{for &t in &hit{if self.mon(t).hp>0&&self.mon(t).status==6{self.cure(t,m,"[msg]");}}}\n        if self.mon(u).item==I_LIFE_ORB'),
        ('if md.status {\n            if data.heal', 'if md.status {\n            let mut success=!(data.heal[1]>0&&self.mon(u).hp==self.mon(u).max_hp);\n            if data.heal'),
        ('if self.boost(u,t,changes,m,BoostMessage::Primary) {self.event(18,u,u,slot as i32,m);}', 'success=self.boost(u,t,changes,m,BoostMessage::Primary);if success {self.event(18,u,u,slot as i32,m);}'),
        ('}else{self.boost(u,u,data.primary,m,BoostMessage::Primary);}return Ok(());','}else{let boosted=self.boost(u,u,data.primary,m,BoostMessage::Primary);if data.primary.iter().any(|&n|n!=0){success=boosted;}}if success{self.update();self.update();}return Ok(());'),
        ('self.je("-singleturn",vec![self.jp(u),jt("Protect")]);return Ok(());','self.je("-singleturn",vec![self.jp(u),jt("Protect")]);self.update();self.update();return Ok(());'),
    ],'battle_loop.rs':[
        ('self.core.boost(u,t,c,A_INTIMIDATE)','self.core.boost(u,t,c,A_INTIMIDATE,BoostMessage::Ability)'),
        ('self.core.jof(u)]);\n                },','self.core.jof(u)]);self.core.inert_order(false); // TerrainChange\n                },'),
        ('self.core.je("-fieldend",vec![jt("move: Grassy Terrain")]);','self.core.je("-fieldend",vec![jt("move: Grassy Terrain")]);self.core.inert_order(false);'),
        ('self.core.state.roster.mega_used[u/6]=1;', 'self.core.cached_speed[u]=transformed.stats[5] as i32;\n        self.core.state.roster.mega_used[u/6]=1;'),
        ('}self.core.update();\n    }\n    fn insert','}\n    }\n    fn insert'),
        ('self.core.update();self.residual_done=true;', 'self.residual_done=true;'),
        ('fn refresh(&mut self)->Result<(),u32>{','fn refresh(&mut self)->Result<(),u32>{\n        self.core.cache_speed();'),
        ('fn residual(&mut self){','fn residual(&mut self){\n        self.core.cache_speed();'),
        ('self.entry(&entrants);','let order=self.core.inert_order(true);\n                    let entrants:Vec<_>=order.into_iter().filter(|u|entrants.contains(u)).collect();self.entry(&entrants);'),
        ('self.core.state.draw_counter=0;self.queue_draws=0;', 'self.core.inert_draws=0;self.core.state.draw_counter=0;self.queue_draws=0;'),
        ('let old=std::mem::take(&mut self.queue);let mut new=Vec::new();','self.core.cache_speed();\n        let old=std::mem::take(&mut self.queue);let mut new=Vec::new();'),
        ('self.queue.push(Pending{kind:5,..Default::default()});\n            self.core.update();','self.queue.push(Pending{kind:5,..Default::default()});\n            self.core.inert_order(false); // BeforeTurn\n            self.core.update();'),
        ('self.clear_out(u);self.queue.retain','if self.core.mon(u).hp>0&&a.kind==2{self.core.update();}\n        self.clear_out(u);self.queue.retain'),
        ('            self.core.update();\n            if self.force', '            if !self.queue.first().map(|a|a.kind==6).unwrap_or(false){self.core.update();}\n            if self.force'),
        ('p.last_move=0;p.damage_this_turn=0;p.ability_started=0;p.item_started=0;', 'p.last_move=0;p.damage_this_turn=0;p.ability_started=0;p.item_started=0;self.core.cached_speed[u]=p.stats[5] as i32;'),
        ('self.insert(Pending{kind:4,slot:a.slot','self.core.cached_speed[target]=self.core.speed(target);\n        self.insert(Pending{kind:4,slot:a.slot'),
        ('public_fainted:[false;12]}','public_fainted:[false;12],inert_draws:0,cached_speed:[0;12]}'),
        ('env.entry(&env.core.living());','env.core.cache_speed();env.entry(&env.core.living());'),
    ]}

def build(out,foundation,optimization=3):
    out=out.resolve();base=verify_manifest(foundation)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if base['schema']!='native-journal-build-v1' or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']!=0:raise ValueError('Sealed unadmitted journal foundation required')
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
    changes=transforms((out/'battle_core.rs').read_text())
    for name,rows in changes.items():
        text=(out/name).read_text()
        for old,new in rows:text=replace_once(text,old,new)
        (out/name).write_text(text,encoding='utf-8')
    write_json(out/'repair-source-edits.json',changes)
    shutil.copyfile(ROOT/'tools/selfplay_general/journal_repairs.rs',out/'journal_repairs.rs')
    shutil.copyfile(ROOT/'tools/selfplay_general/journal_order.rs',out/'journal_order.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("journal_repairs.rs");\ninclude!("journal_order.rs");\n')
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        run=subprocess.run(args,capture_output=True,text=True,timeout=90);write_json(out/(name+'-command.json'),{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-journal-build-v1','format_id':REGULATION.doubles_format,'transition_backend':'native-journal-lifecycle-unadmitted',
        'foundation':{'path':str(foundation.resolve()),'sha256':file_hash(foundation)},'engine':engine,'engine_root':base['engine_root'],'reference_release':base['reference_release'],'chance':base['chance'],
        'native_training_teams_admitted':0,'scope':'Reviewed callback repairs; later knowledge/full actors still reject; no admission',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'manifest_sha256':digest(payload),'admitted':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--foundation',type=Path,default=ROOT/'tmp/selfplay-p3f-build-final-02/build-manifest.json');p.add_argument('--optimization',type=int,choices=range(4),default=3)
    a=p.parse_args();build(a.out,a.foundation,a.optimization)
