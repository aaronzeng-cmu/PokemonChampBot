"""Freeze a callback journal fork of the sealed native boundary build."""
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
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json

SOURCES=('tools/selfplay_general/journal.rs','src/doubles/selfplay/journal.py','scripts/selfplay_journal_names.js',
    'scripts/build_selfplay_journal.py','config/regulation.py','config/selfplay/p3b.json')

def edits():
    core=[
        ('history:Vec<DispatchEvent>}','history:Vec<DispatchEvent>,journal:Vec<JournalEvent>,faint_queue:Vec<usize>,public_fainted:[bool;12]}'),
        ('fn heal(&mut self,u:usize,n:u32,detail:u32)', 'fn heal(&mut self,u:usize,n:u32,detail:u32,reason:&str)'),
        ('self.event(4,u,u,actual as i32,detail);','self.event(4,u,u,actual as i32,detail);let mut fields=vec![self.jp(u),self.jhealth(u)];if !reason.is_empty(){fields.push(jt(reason));}self.je("-heal",fields);'),
        ('fn hurt(&mut self,s:usize,t:usize,n:u32,detail:u32,is_move:bool)', 'fn hurt(&mut self,s:usize,t:usize,n:u32,detail:u32,is_move:bool,reason:&str)'),
        ('self.event(7,t,t,0,I_FOCUS_SASH);amount=', 'self.event(7,t,t,0,I_FOCUS_SASH);self.je("-enditem",vec![self.jp(t),jt("Focus Sash")]);amount='),
        ('self.event(3,s,t,actual as i32,detail);','self.event(3,s,t,actual as i32,detail);let mut fields=vec![self.jp(t),self.jhealth(t)];if !reason.is_empty(){fields.push(jt(reason));}self.je("-damage",fields);'),
        ('self.event(13,s,t,0,detail);','self.event(13,s,t,0,detail);self.faint_queue.push(t);'),
        ('self.boost(t,t,c,A_COMPETITIVE);','let old=self.mon(t).stages[2];if old<6{self.je("-ability",vec![self.jp(t),jt("Competitive"),jt("boost")]);}self.boost(t,t,c,A_COMPETITIVE);if old==6{self.je("-boost",vec![self.jp(t),jt("spa"),jt("0")]);}'),
        ('self.event(6,s,t,delta,(n as u32)<<24|detail);','self.event(6,s,t,delta,(n as u32)<<24|detail);self.je(if delta>0{"-boost"}else{"-unboost"},vec![self.jp(t),jt(["atk","def","spa","spd","spe","accuracy","evasion"][n]),jt(&delta.abs().to_string())]);'),
        ('self.event(5,s,t,status as i32,detail);','self.event(5,s,t,status as i32,detail);let mut fields=vec![self.jp(t),jt(match status{1=>"brn",2=>"par",6=>"frz",_=>unreachable!()})];if detail==A_STATIC&&s!=t&&self.mon(s).ability==A_STATIC{fields.push(jt("[from] ability: Static"));fields.push(self.jof(s));}self.je("-status",fields);'),
        ('self.event(5,u,u,0,detail);','self.event(5,u,u,0,detail);self.je("-curestatus",vec![self.jp(u),jt("frz"),jt("[msg]")]);'),
        ('self.event(7,u,u,0,I_SITRUS_BERRY);','self.event(7,u,u,0,I_SITRUS_BERRY);self.je("-enditem",vec![self.jp(u),jt("Sitrus Berry"),jt("[eat]")]);'),
        ('self.heal(u,p.max_hp/4,I_SITRUS_BERRY);','self.heal(u,p.max_hp/4,I_SITRUS_BERRY,"[from] item: Sitrus Berry");'),
        ('self.event(8,u,u,6,m);','self.event(8,u,u,6,m);self.je("cant",vec![self.jp(u),jt("frz")]);'),
        ('self.event(8,u,u,8,m);','self.event(8,u,u,8,m);self.je("cant",vec![self.jp(u),jt("flinch")]);'),
        ('self.event(8,u,u,2,m);','self.event(8,u,u,2,m);self.je("cant",vec![self.jp(u),jt("par")]);'),
        ('let ts=targets(&TargetInput','let public_target_word=self.word(0);let ts=targets(&TargetInput'),
        ('if m==M_FAKE_OUT && self.state.active_move_actions[u]>1 {return Ok(());}', '''let target_slot=if md.target==5{slot}else if [0,1,2,3,4,13].contains(&md.target)&&ts.count>0{ts.slots[0] as usize}else if c.target>0{(1-slot/2)*2+c.target as usize-1}else if c.target<0{slot/2*2+(-c.target) as usize-1}else{(1-slot/2)*2};
        let target_slot=if [6,7].contains(&md.target){let foes:Vec<_>=(0..4).filter(|&s|s/2!=slot/2&&alive[s]!=0).collect();if foes.is_empty(){target_slot}else{foes[uniform(public_target_word,foes.len() as u32) as usize]}}else{target_slot};
        let target_slot=if ts.count==0&&c.target>=0{(1-slot/2)*2}else{target_slot};
        let target=self.state.roster.active[target_slot] as usize;
        if m==M_STRUGGLE{self.je("-activate",vec![self.jp(u),jt("move: Struggle")]);}
        let move_index=self.journal.len();self.je("move",vec![self.jp(u),jt(jr_name(4,m)),self.jp(target)]);
        if ts.count==0{self.jmove_attr(move_index,"[notarget]");self.je("-fail",vec![self.jp(u)]);return Ok(());}
        if m==M_FAKE_OUT && self.state.active_move_actions[u]>1 {self.jmove_attr(move_index,"[still]");self.je("-fail",vec![self.jp(u)]);return Ok(());}'''),
        ('if !will_act {return Ok(());}','if !will_act {self.jmove_attr(move_index,"[still]");self.je("-fail",vec![self.jp(u)]);return Ok(());}'),
        ('self.state.roster.mons[u].stall_turn=0;return Ok(());','self.state.roster.mons[u].stall_turn=0;self.jmove_attr(move_index,"[still]");self.je("-fail",vec![self.jp(u)]);return Ok(());'),
        ('self.event(11,u,u,1,m);return Ok(());','self.event(11,u,u,1,m);self.je("-singleturn",vec![self.jp(u),jt("Protect")]);return Ok(());'),
        ('                self.event(10,u,t,0,m);continue;', '''                self.event(10,u,t,0,m);
                if md.protect&&self.mon(t).protect!=0{self.je("-activate",vec![self.jp(t),jt("move: Protect")]);}
                else{self.je("-immune",vec![self.jp(t),jt("[from] ability: Good as Gold")]);}continue;'''),
        ('if immune {self.event(10,u,t,0,m);continue;}','if immune {self.event(10,u,t,0,m);let mut f=vec![self.jp(t)];if mt==T_GROUND&&self.mon(t).ability==A_LEVITATE{f.push(jt("[from] ability: Levitate"));}self.je("-immune",f);continue;}'),
        ('else{self.event(9,u,t,0,m);}','else{self.event(9,u,t,0,m);if ts.spread==0{self.jmove_attr(move_index,"[miss]");}self.je("-miss",vec![self.jp(u),self.jp(t)]);}'),
        ('if hit.is_empty(){return Ok(());}', '''if ts.spread!=0&&!hit.is_empty(){let slots=hit.iter().map(|&t|{let s=self.jslot(t).unwrap();format!("p{}{}",s/2+1,if s%2==0{'a'}else{'b'})}).collect::<Vec<_>>().join(",");self.jmove_attr(move_index,&format!("[spread] {}",slots));}
        if hit.is_empty(){return Ok(());}'''),
        ('self.heal(u,out.requested,m);','if p.hp==p.max_hp{self.jmove_attr(move_index,"[still]");self.je("-fail",vec![self.jp(u),jt("heal")]);}self.heal(u,out.requested,m,"");'),
        ('damages.push(out.damage);','let eff:i32=q.types.iter().filter(|&&v|v!=0).map(|&v|match TYPE_CHART[v as usize][mt as usize]{1=>1,2=>-1,_=>0}).sum();if eff!=0{self.je(if eff>0{"-supereffective"}else{"-resisted"},vec![self.jp(t),jt(&eff.abs().to_string())]);}if critical!=0{self.je("-crit",vec![self.jp(t)]);}damages.push(out.damage);'),
        ('self.hurt(u,t,d,m,true)','self.hurt(u,t,d,m,true,"")'),
        ('self.update();\n        if data.recoil','self.update();self.jfaints();\n        if data.recoil'),
        ('self.hurt(u,u,out.requested,m,false)','self.hurt(u,u,out.requested,m,false,"[from] Recoil")'),
        ('self.hurt(u,u,((self.mon(u).max_hp+2)/4).max(1),m,false)','self.hurt(u,u,((self.mon(u).max_hp+2)/4).max(1),m,false,"[from] recoil")'),
        ('self.hurt(u,u,(self.mon(u).max_hp/10).max(1),I_LIFE_ORB,false)','self.hurt(u,u,(self.mon(u).max_hp/10).max(1),I_LIFE_ORB,false,"[from] item: Life Orb")'),
    ]
    loop=[
        ('''            if self.core.state.roster.terrain!=0 {hs.push((5,speed,2,u,1));}
            if p.item==I_LEFTOVERS {hs.push((5,speed,4,u,2));}
            if p.status==1 {hs.push((10,speed,2,u,3));}
            if p.protect!=0 {hs.push((u32::MAX,speed,2,u,4));}
            if p.stall_turn>0 {hs.push((u32::MAX,speed,2,u,5));}
            if self.core.state.flinch[u]!=0 {hs.push((u32::MAX,speed,2,u,6));}''', '''            // Pinned findPokemonEventHandlers: status, volatiles, item;
            // field handlers follow each Pokemon's own handlers. Selection
            // sort swaps make collection order observable even in later ties.
            if p.status==1 {hs.push((10,speed,0,u,3));}
            if p.protect!=0 {hs.push((u32::MAX,speed,2,u,4));}
            if p.stall_turn>0 {hs.push((u32::MAX,speed,2,u,5));}
            if self.core.state.flinch[u]!=0 {hs.push((u32::MAX,speed,2,u,6));}
            if p.item==I_LEFTOVERS {hs.push((5,speed,4,u,2));}
            if self.core.state.roster.terrain!=0 {hs.push((5,speed,2,u,1));}'''),
        ('history:Vec::new()','history:Vec::new(),journal:Vec::new(),faint_queue:Vec::new(),public_fainted:[false;12]'),
        ('self.core.state.roster.phase=4;true','if self.core.state.roster.phase!=4{self.core.jfaints();self.core.je("win",vec![JournalArg::Side(self.winner as usize)]);}self.core.state.roster.phase=4;true'),
        ('self.core.event(12,u,u,5,1);','self.core.event(12,u,u,5,1);self.core.je("-fieldstart",vec![jt("move: Grassy Terrain"),jt("[from] ability: Grassy Surge"),self.core.jof(u)]);'),
        ('A_INTIMIDATE=>for t in self.core.living() {if t/6!=u/6 {let mut c=[0;7];c[0]=-1;self.core.boost(u,t,c,A_INTIMIDATE);}},','A_INTIMIDATE=>{self.core.je("-ability",vec![self.core.jp(u),jt("Intimidate"),jt("boost")]);for t in self.core.living(){if t/6!=u/6{let mut c=[0;7];c[0]=-1;self.core.boost(u,t,c,A_INTIMIDATE);}}},'),
        ('self.force[slot]=0;self.core.event(19,u,target,slot as i32,0);','self.force[slot]=0;self.core.event(19,u,target,slot as i32,0);let mut fields=vec![self.core.jp(target),self.core.jdetails(target),self.core.jhealth(target)];if self.core.state.roster.phase==3{fields.push(jt("[from] Parting Shot"));}self.core.je("switch",fields);'),
        ('self.core.event(20,u,u,species as i32,ability);Ok(())','self.core.event(20,u,u,species as i32,ability);self.core.je("detailschange",vec![self.core.jp(u),self.core.jdetails(u)]);self.core.je("-mega",vec![self.core.jp(u),jt(jr_name(0,p.species)),jt(jr_name(1,p.item))]);Ok(())'),
        ('self.core.heal(u,self.core.mon(u).max_hp/16,1)','self.core.heal(u,self.core.mon(u).max_hp/16,1,"[from] Grassy Terrain")'),
        ('self.core.heal(u,self.core.mon(u).max_hp/16,I_LEFTOVERS)','self.core.heal(u,self.core.mon(u).max_hp/16,I_LEFTOVERS,"[from] item: Leftovers")'),
        ('self.core.hurt(u,u,(self.core.mon(u).max_hp/16).max(1),1,false)','self.core.hurt(u,u,(self.core.mon(u).max_hp/16).max(1),1,false,"[from] brn")'),
        ('self.core.state.terrain_source=-1;','self.core.state.terrain_source=-1;self.core.je("-fieldend",vec![jt("move: Grassy Terrain")]);'),
        ('}if self.terminal(){return;}','}self.core.jfaints();if self.terminal(){return;}'),
        ('self.residual_done=true;','self.residual_done=true;self.core.je("upkeep",vec![]);'),
        ('self.core.faint_cleanup();','self.core.jfaints();self.core.faint_cleanup();'),
        ('self.core.state.roster.phase=1;Ok(())','self.core.state.roster.phase=1;self.core.je("turn",vec![jt(&self.core.state.roster.turn.to_string())]);Ok(())'),
    ]
    preview=[
        ('entry_public:[Option<J>;2]}','entry_public:[Option<J>;2],public_events:[Vec<J>;2],journal_aliases:[[i32;12];2],journal_cursor:usize,journal_valid:bool}'),
        ('entry_public:[None,None]}','entry_public:[None,None],public_events:[vec![],vec![]],journal_aliases:[[-1;12];2],journal_cursor:0,journal_valid:false}'),
        ('self.establish_entry();Ok(())','self.establish_entry();self.journal_start();Ok(())'),
        ('side>1||kind>2','side>1||kind>3'),
        ('else{e.components(side as usize).map(|v|v.encode())}','else if kind==2{e.components(side as usize).map(|v|v.encode())}else{e.public_journal(side as usize).map(|v|v.encode())}'),
        ('next.state.revision=b.core.state.roster.revision;*e=next;','next.state.revision=b.core.state.roster.revision;next.journal_sync();*e=next;'),
    ]
    boundary=[('e.entry_public=[None,None];0','e.entry_public=[None,None];e.journal_valid=false;0')]
    return {'battle_core.rs':core,'battle_loop.rs':loop,'preview.rs':preview,'boundary.rs':boundary}

def build(out,foundation,optimization=3):
    out=out.resolve();base=verify_manifest(foundation)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if base['schema']!='native-boundary-build-v1' or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']!=0:raise ValueError('Sealed unadmitted boundary foundation required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text())
    if recipe['training_steps']!=0 or recipe['paid_compute_budget'] is not None:raise ValueError('Offline scope required')
    engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],ROOT/recipe['engine_root'])
    if engine['tree_sha256']!=base['engine']['tree_sha256']:raise ValueError('Pinned engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Boundary foundation changed')
    out.mkdir(parents=True)
    for name,row in base['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and not name.endswith('-command.json') and name!='frozen-source-edits.json':shutil.copyfile(row['path'],out/name)
    transforms=edits()
    for name,changes in transforms.items():
        text=(out/name).read_text()
        for old,new in changes:text=replace_once(text,old,new)
        (out/name).write_text(text,encoding='utf-8')
    write_json(out/'frozen-source-edits.json',transforms)
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("journal.rs");\ninclude!("journal_dex.rs");\n')
    shutil.copyfile(ROOT/'tools/selfplay_general/journal.rs',out/'journal.rs')
    args=['node',str(ROOT/'scripts/selfplay_journal_names.js'),base['engine_root'],str(out/'dex.json'),str(out/'journal-names.json')]
    run=subprocess.run(args,capture_output=True,text=True,timeout=60);write_json(out/'names-command.json',{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
    if run.returncode:raise RuntimeError(run.stderr)
    names=json.loads((out/'journal-names.json').read_text(encoding='utf-8'))
    dex=json.loads((out/'dex.json').read_text());header="fn jr_name(kind:u32,id:u32)->&'static str{match (kind,id){\n"
    for k,kind in enumerate(('species','items','abilities','natures','moves','types')):
        for row in dex[kind]:header+=f'({k},{row["numeric_id"]})=>{json.dumps(names[kind][row["id"]],ensure_ascii=False)},\n'
    (out/'journal_dex.rs').write_text(header+'_=>"",}}\n',encoding='utf-8')
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        run=subprocess.run(args,capture_output=True,text=True,timeout=90);write_json(out/(name+'-command.json'),{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-journal-build-v1','format_id':REGULATION.doubles_format,'transition_backend':'native-journal-lifecycle-unadmitted',
        'foundation':{'path':str(foundation.resolve()),'sha256':file_hash(foundation)},'engine':engine,'engine_root':base['engine_root'],'reference_release':base['reference_release'],'chance':base['chance'],
        'native_training_teams_admitted':0,'scope':'Callback public journal; knowledge/full actors after entry still reject; no admission',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'manifest_sha256':digest(payload),'admitted':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--foundation',type=Path,default=ROOT/'tmp/selfplay-p3e-build-final-01/build-manifest.json');p.add_argument('--optimization',type=int,choices=range(4),default=3)
    a=p.parse_args();build(a.out,a.foundation,a.optimization)
