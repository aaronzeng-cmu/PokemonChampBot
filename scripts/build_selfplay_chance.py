"""Build startup/semantic chance evidence over immutable P3s; admission closed."""
from __future__ import annotations
import argparse,copy,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.provenance import digest,file_hash,write_json
FOUNDATION=ROOT/'tmp/selfplay-p3s-build-final-03/build-manifest.json'
SOURCES=('scripts/build_selfplay_chance.py','tools/selfplay_general/chance.rs','src/doubles/selfplay/chance.py','scripts/selfplay_chance_state.js','config/selfplay/chance_contract.json','config/regulation.py')

def validate_contract(c):
    if c['schema']!='chance-lifecycle-contract-v1' or c['startup_roles']!=['gender','team-tie','entry-insertion','entry-order','entry-terrain','entry-update'] or c['semantic_roles']!=['target','accuracy','thaw','paralysis','protect','critical','damage','self-drop','secondary','static','switch-insertion','queue-tie','residual-tie','dispatcher-tie']:raise ValueError('Chance role contract changed')
    if c['startup_max_words']!=24 or c['remaining_unresolved_reference_keys']!=2 or c['complete_supported_domain_contract'] is not False or c['admission'] is not False:raise ValueError('Chance bounds or admission changed')
    if not c['argument'] or not c['source_paths'] or not c['defaults'] or len(c['remaining'])!=2:raise ValueError('Chance argument incomplete')

def transforms():
    core=[('self.consume_gameplay(ts.draws_used);','self.consume_target(ts.draws_used,&TargetInput{source:slot as u32,kind:md.target,target_loc:c.target,alive,draw:public_target_word,tracks_target:0,original_target:-1,redirects:[-1;4]});'),
          ('self.consume_gameplay(acc.draws_used);','self.consume_accuracy(acc.draws_used);')]
    for old,new in [('self.draw(4)','self.draw_role("thaw",4)'),('self.draw(8)','self.draw_role("paralysis",8)'),('self.draw(counter)','self.draw_role("protect",counter)'),('self.draw(24)','self.draw_role("critical",24)'),('self.draw(16)','self.draw_role("damage",16)'),('self.draw(100);','self.draw_role("self-drop",100);'),('self.draw(100)<','self.draw_role("secondary",100)<'),('self.draw(10)','self.draw_role("static",10)')]:core.append((old,new))
    return {'future.rs':[
        ('word:u32}','word:u32,role:&\'static str,range_from:u32,range_to:u32}'),
        ('channel,occurrence,word});','channel,occurrence,word,role:"unclassified",range_from:0,range_to:0});'),
        ('kind>12{return 1;}','kind>14{return 1;}'),
        ('11=>e.dependencies_state(),_=>e.logging_state()','11=>e.dependencies_state(),12=>e.logging_state(),13=>e.startup_chance(),_=>e.semantic_chance()')],
        'battle_core.rs':core,
        'battle_loop.rs':[
            ('first+self.core.draw((last-first+1) as u32) as usize','self.core.draw_from("switch-insertion",first as u32,(last+1) as u32) as usize'),
            ('            self.core.consume_gameplay(ts.draws_used);','            self.core.consume_target(ts.draws_used,&input);'),
            ('let ts=targets(&self.target_input(a,kind))?;self.core.consume_gameplay(ts.draws_used);','let input=self.target_input(a,kind);let ts=targets(&input)?;self.core.consume_target(ts.draws_used,&input);'),
            ('i+self.named(8,(end-i) as u32) as usize','self.named_from(8,i as u32,end as u32) as usize'),
            ('i+self.named(9,(end-i) as u32) as usize','self.named_from(9,i as u32,end as u32) as usize')],
        'journal_order.rs':[('self.record_draw(10,occurrence,word);','self.record_draw(10,occurrence,word);self.semantic_last("dispatcher-tie",i as u32,end as u32);')]}

def retained_contract(base):
    c=json.loads(Path(base['artifacts']['dependencies-retention-contract.json']['path']).read_text(encoding='utf-8'))
    r=c['types']['FutureDraw'];r['declaration']+=",role:&'static str,range_from:u32,range_to:u32"
    for k in ('role','range_from','range_to'):r['fields'][k]={'comparison':'independent_semantic_chance_trace','evidence':'Post-entry call-site roles and complete half-open bounds compare to reference PRNG.random calls. Revision-one synthetic entry bookkeeping is raw-snapshot only and cleared by the first ordinary submission before any word consumption. Owned in FutureDraw, cloned/restored and corruption rejected; old ordered-word export unchanged. Startup Gen5 consumption has a separate complete replay.'}
    return c

def build(out,optimization=3):
    out=out.resolve();base=verify_manifest(FOUNDATION);contract=json.loads((ROOT/'config/selfplay/chance_contract.json').read_text(encoding='utf-8'))
    validate_contract(contract)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if file_hash(FOUNDATION)!=contract['foundation_sha256'] or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']:raise ValueError('Exact unadmitted foundation required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text());assert recipe['training_steps']==0 and recipe['paid_compute_budget'] is None
    verify_engine_manifest(ROOT/recipe['engine_manifest'],Path(base['engine_root']))
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('P3s source changed')
    out.mkdir(parents=True)
    for name,row in base['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and not name.endswith('-command.json'):shutil.copyfile(row['path'],out/name)
    for name,edits in transforms().items():
        s=(out/name).read_text(encoding='utf-8-sig')
        for old,new in edits:s=replace_once(s,old,new)
        (out/name).write_text(s,encoding='utf-8')
    write_json(out/'chance-source-edits.json',transforms());shutil.copyfile(ROOT/'tools/selfplay_general/chance.rs',out/'chance.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("chance.rs");\n')
    retained=retained_contract(base);write_json(out/'chance-retention-contract.json',retained)
    write_json(out/'chance-retention-inventory.json',audit_contract({'artifacts':{p.name:{'path':str(p)} for p in out.glob('*.rs')}},retained))
    tc=ROOT/recipe['toolchain'];common=[str(tc/'bin/rustc.exe'),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',timeout=120);write_json(out/(name+'-command.json'),{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    for name in SOURCES:
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},'chance_extension':'native-chance-lifecycle-v1','chance_foundation':{'path':str(FOUNDATION),'sha256':file_hash(FOUNDATION)},
        'scope':'Independent constructor/entry consumption and semantic post-entry role/range evidence. Two complete PRNG decisions, combined interaction/distribution gates and admission remain open.',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'admitted':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--optimization',type=int,choices=range(4),default=3);a=p.parse_args();build(a.out,a.optimization)
