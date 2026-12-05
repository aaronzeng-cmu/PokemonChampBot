"""Build selected static dependencies and complete raw logging over immutable P3r."""
from __future__ import annotations
import argparse,copy,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.dependencies_contract import core_read_sites,validate_dependencies_arguments
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.provenance import digest,file_hash,write_json
FOUNDATION=ROOT/'tmp/selfplay-p3r-build-final-02/build-manifest.json'
CONTRACT=ROOT/'config/selfplay/dependencies_contract.json'
SOURCES=('scripts/build_selfplay_dependencies.py','tools/selfplay_general/dependencies.rs','tools/selfplay_general/logging.rs',
 'src/doubles/selfplay/dependencies.py','src/doubles/selfplay/dependencies_contract.py','scripts/selfplay_dependencies_state.js',
 'scripts/selfplay_logging_state.js','config/selfplay/dependencies_contract.json','config/regulation.py','config/selfplay/p3b.json')
def transforms():
    return {
     'future.rs':[('kind>10{return 1;}','kind>12{return 1;}'),('9=>e.forward_state(),_=>e.queue_state()','9=>e.forward_state(),10=>e.queue_state(),11=>e.dependencies_state(),_=>e.logging_state()')],
     'preview.rs':[
      ('knowledge_cursor:[usize;2]}','knowledge_cursor:[usize;2],logging_entry_cursor:usize}'),
      ('knowledge_cursor:[0;2]});0','knowledge_cursor:[0;2],logging_entry_cursor:0});0'),
      ('self.journal_start();self.knowledge_start();Ok(())','self.journal_start();self.knowledge_start();self.logging_entry_cursor=self.battle.as_ref().unwrap().core.journal.len();Ok(())')],
     'journal.rs':[
      ('for ev in new{for side in 0..2{','for ev in new{if ev.kind.starts_with("@"){continue;}for side in 0..2{\n            let public_turn=if ev.kind=="turn"{ev.turn as i64}else{self.public_events[side].last().map(|v|v.get("turn").int()).unwrap_or(0)};'),
      ('("turn",ji(ev.turn))','("turn",ji(public_turn))')],
     'control.rs':[('("mid_turn",J::Bool(r.phase!=1))','("mid_turn",J::Bool(b.accepted_mid_turn()))')],
     'callbacks.rs':[('("mid_turn",J::Bool(r.phase!=1))','("mid_turn",J::Bool(b.accepted_mid_turn()))')],
     'battle_loop.rs':[
      ('if self.core.state.roster.phase!=4{self.core.jfaints();self.core.je("win"','if self.core.state.roster.phase!=4{self.core.jfaints();self.core.je("@blank",vec![]);self.core.je("win"'),
      ('fn residual(&mut self){','fn residual(&mut self){\n        self.core.je("@blank",vec![]);'),
      ('self.core.state.roster.phase=1;self.core.je("turn",vec![jt(&self.core.state.roster.turn.to_string())]);Ok(())',
       '''let turn=self.core.state.roster.turn;
        if turn>1000{self.core.je("@message",vec![jt("It is turn 1000. You have hit the turn limit!")]);self.core.je("@blank",vec![]);self.core.je("tie",vec![]);self.winner=2;self.core.state.roster.phase=4;return Ok(());}
        if (turn>=500&&turn%100==0)||(turn>=900&&turn%10==0)||turn>=990{let left=1000-turn;self.core.je("@bigerror",vec![jt(&format!("You will auto-tie if the battle doesn't end in {} (on turn 1000).",if left==1{"1 turn".into()}else{format!("{} turns",left)}))]);}
        self.core.state.roster.phase=1;self.core.je("turn",vec![jt(&turn.to_string())]);Ok(())'''),
      ('self.core.cache_speed();\n        let old=std::mem::take(&mut self.queue);let mut new=Vec::new();','self.core.je("@commit",vec![]);self.core.cache_speed();\n        let old=std::mem::take(&mut self.queue);let mut new=Vec::new();')]
    }
def rust(v):
    if v is None:return 'J::Null'
    if isinstance(v,bool):return 'J::Bool('+str(v).lower()+')'
    if isinstance(v,str):return 'js('+json.dumps(v,ensure_ascii=False)+')'
    if isinstance(v,int):return 'ji('+str(v)+')'
    if isinstance(v,list):return 'ja(['+','.join(rust(x) for x in v)+'])'
    if isinstance(v,dict):return 'jo(['+','.join('('+json.dumps(k)+','+rust(x)+')' for k,x in v.items())+'])'
    raise ValueError('Unexpected dependency metadata type')
def generated(domain):
    m=domain['logging_metadata'];rows=['fn dependencies_static()->J{'+rust(domain['static'])+'}']
    def strings(xs):return 'vec!['+','.join(json.dumps(x,ensure_ascii=False)+'.into()' for x in xs)+']'
    for key,name in [('prefix','log_prefix'),('suffix','log_suffix'),('entry_prefix','log_entry_prefix')]:rows.append('fn '+name+'()->Vec<String>{'+strings(m[key])+'}')
    rows.append('fn log_sheet(index:usize)->Vec<String>{match index{'+','.join(str(i)+'=>'+strings(xs) for i,xs in enumerate(m['sheet_fields']))+',_=>panic!("source set")}}')
    return '\n'.join(rows)+'\n'
def build(out,optimization=3):
    out=out.resolve();base=verify_manifest(FOUNDATION);contract=json.loads(CONTRACT.read_text(encoding='utf-8'))
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if file_hash(FOUNDATION)!=contract['foundation_sha256'] or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted'] or base.get('queue_extension')!='native-queue-v1':raise ValueError('Exact unadmitted P3r foundation required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text(encoding='utf-8'))
    if recipe['training_steps'] or recipe['paid_compute_budget'] is not None:raise ValueError('Offline scope required')
    engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],Path(base['engine_root']))
    if engine['tree_sha256']!=base['engine']['tree_sha256']:raise ValueError('Pinned engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('P3r source changed')
    out.mkdir(parents=True)
    for name,row in base['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and not name.endswith('-command.json'):shutil.copyfile(row['path'],out/name)
    for name,rows in transforms().items():
        source=(out/name).read_text(encoding='utf-8-sig')
        for old,new in rows:source=replace_once(source,old,new)
        (out/name).write_text(source,encoding='utf-8')
    write_json(out/'dependencies-source-edits.json',transforms())
    for name in ('dependencies.rs','logging.rs'):shutil.copyfile(ROOT/'tools/selfplay_general'/name,out/name)
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("dependencies.rs");\ninclude!("logging.rs");\n')
    args=['node',str(ROOT/'scripts/selfplay_dependencies_state.js'),base['engine_root'],base['artifacts']['cohort.json']['path'],str(out/'dependencies-domain.json')]
    r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',timeout=60);write_json(out/'dependencies-domain-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stderr)
    domain=json.loads((out/'dependencies-domain.json').read_text(encoding='utf-8'));sites=core_read_sites(Path(base['engine_root']),contract['reviewed_core_methods'])
    overlay=copy.deepcopy(json.loads(Path(base['artifacts']['reference-decisions.json']['path']).read_text(encoding='utf-8')))
    decision=validate_dependencies_arguments(domain,contract,sites,json.loads(Path(base['artifacts']['queue-domain.json']['path']).read_text(encoding='utf-8')),overlay)
    for proof in contract['proofs']:
        for field in proof['fields']:
            group,key=field.split('.');overlay['keys'][group][key]=proof['kind']+':'+proof['id']
    overlay['remaining_unresolved']=sum('unresolved' in s for g in overlay['keys'].values() for s in g.values())
    (out/'dependencies_data.rs').write_text(generated(domain),encoding='utf-8')
    write_json(out/'dependencies-read-paths.json',sites);write_json(out/'dependencies-decisions.json',decision);write_json(out/'reference-decisions.json',overlay)
    retained=json.loads((ROOT/'config/selfplay/retention_contract.json').read_text(encoding='utf-8'));row=retained['types']['PreviewEnv'];row['declaration']+=',logging_entry_cursor:usize'
    row['fields']['logging_entry_cursor']={'comparison':'independent_complete_raw_log_and_native_owned_snapshot','evidence':'Read-only original entry/core journal boundary; selected once, cloned/restored with PreviewEnv, bounded against complete native raw log. Explicit corruption and ownership tests.'}
    write_json(out/'dependencies-retention-contract.json',retained);write_json(out/'dependencies-retention-inventory.json',audit_contract({'artifacts':{p.name:{'path':str(p)} for p in out.glob('*.rs')}},retained))
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',timeout=120);write_json(out/(name+'-command.json'),{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    for name in SOURCES:
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},'dependencies_extension':'native-dependencies-logging-v1',
     'dependencies_foundation':{'path':str(FOUNDATION),'sha256':file_hash(FOUNDATION)},'dependencies_decisions':decision,'remaining_unresolved_reference_keys':overlay['remaining_unresolved'],
     'scope':'Complete selected static graph and exact raw protocol/backlog; constructor/entry and probability semantics/admission remain incomplete',
     'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':str(out/'build-manifest.json'),'decisions':5,'remaining':overlay['remaining_unresolved'],'admitted':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--optimization',type=int,choices=range(4),default=3);a=p.parse_args();build(a.out,a.optimization)
