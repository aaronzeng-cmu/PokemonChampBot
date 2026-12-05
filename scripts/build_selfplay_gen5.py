"""Build opt-in continuous Gen5 over the immutable P3t source foundation."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.provenance import digest,file_hash,write_json
FOUNDATION=ROOT/'tmp/selfplay-p3t-build-final-03/build-manifest.json'
SOURCES=('scripts/build_selfplay_gen5.py','tools/selfplay_general/gen5.rs','src/doubles/selfplay/gen5.py','scripts/selfplay_gen5_state.js','config/selfplay/gen5_contract.json','config/regulation.py')

def validate_contract(c):
    if c['schema']!='continuous-gen5-contract-v1' or c['modes']!=['legacy','gen5'] or c['complete_supported_domain_contract'] is not False or c['admission'] is not False or c['remaining_unresolved_reference_keys']!=2:raise ValueError('Gen5 scope changed')
    if any(not c[k] for k in ('entry','execution','source_argument','paths','excluded','remaining')):raise ValueError('Incomplete Gen5 argument')

def transforms():
    return {
      'battle_core.rs':[
        ('callbacks:CallbackState}', 'callbacks:CallbackState,gen5:Gen5Stream}'),
        ('        pm_chance(self.state.seed,self.state.roster.turn,0,0,7,self.state.draw_counter+offset)', '        if self.gen5.enabled{let mut seed=self.gen5.seed;let mut word=0;for _ in 0..=offset{word=gen5_next(&mut seed);}word}else{pm_chance(self.state.seed,self.state.roster.turn,0,0,7,self.state.draw_counter+offset)}')],
      'battle_loop.rs':[
        ('let occurrence=*counter;*counter+=1;self.core.record_draw', 'let occurrence=*counter;*counter+=1;let word=self.core.stream_word(word);self.core.record_draw'),
        ('callbacks:CallbackState::new(&roster)},queue:', 'callbacks:CallbackState::new(&roster),gen5:Gen5Stream::default()},queue:')],
      'future.rs':[
        ('let occurrence=self.state.draw_counter;let word=self.word(0);','let occurrence=self.state.draw_counter;let peek=self.word(0);let word=self.stream_word(peek);'),
        ('kind>14{return 1;}','kind>15{return 1;}'),
        ('13=>e.startup_chance(),_=>e.semantic_chance()', '13=>e.startup_chance(),14=>e.semantic_chance(),_=>e.stream_state()')],
      'journal_order.rs':[('self.inert_draws+=1;self.record_draw(10,occurrence,word);', 'self.inert_draws+=1;let word=self.stream_word(word);self.record_draw(10,occurrence,word);')],
      'preview.rs':[
        ('logging_entry_cursor:usize}', 'logging_entry_cursor:usize,continuous:bool}'),
        ('logging_entry_cursor:0});0','logging_entry_cursor:0,continuous:false});0'),
        ('core.journal.len();Ok(())','core.journal.len();self.start_stream()?;Ok(())')],
      'chance.rs':[('if b.core.chance_trace.iter().any(|x|!semantic_valid(x)||x.word!=pm_chance(b.core.state.seed,x.turn,0,0,x.channel,x.occurrence)){return Err(3);}', 'if b.core.chance_trace.iter().any(|x|!semantic_valid(x)||(!self.continuous&&x.word!=pm_chance(b.core.state.seed,x.turn,0,0,x.channel,x.occurrence))){return Err(3);}if self.continuous{self.stream_state()?;}')]
    }

def retained_contract(base):
    c=json.loads(Path(base['artifacts']['chance-retention-contract.json']['path']).read_text())
    for name,field,typ in [('Dispatch','gen5','Gen5Stream'),('PreviewEnv','continuous','bool')]:
        c['types'][name]['declaration']+=','+field+':'+typ
        c['types'][name]['fields'][field]={'comparison':'independent_continuous_gen5_stream','evidence':'Explicit preview-only opt-in, snapshot-owned generator, no legacy reset changes; independent source cursor/position/complete words and restored continuations compare. Complete admission contract remains open.'}
    c['types']['Gen5Stream']={'kind':'struct','source':'gen5.rs','declaration':'enabled:bool,seed:[u32;4],words:Vec<u32>','fields':{k:{'comparison':'independent_continuous_gen5_stream','evidence':'Owned and cloned/restored; actual source original Gen5 words/cursor compare; replay validates complete word order and current seed; invalid mutations reject.'} for k in ('enabled','seed','words')}}
    return c

def build(out,optimization=3):
    out=out.resolve();base=verify_manifest(FOUNDATION)
    contract=json.loads((ROOT/'config/selfplay/gen5_contract.json').read_text());validate_contract(contract)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if file_hash(FOUNDATION)!=contract['foundation_sha256'] or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']:raise ValueError('Exact unadmitted P3t foundation required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text());assert recipe['training_steps']==0 and recipe['paid_compute_budget'] is None
    verify_engine_manifest(ROOT/recipe['engine_manifest'],Path(base['engine_root']))
    source_hashes={n:file_hash(ROOT/n) for n in SOURCES}
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('P3t source changed')
    out.mkdir(parents=True)
    for name,row in base['artifacts'].items():
        if '/' not in name and Path(name).suffix in ('.rs','.json') and not name.endswith('-command.json'):shutil.copyfile(row['path'],out/name)
    for name,edits in transforms().items():
        s=(out/name).read_text(encoding='utf-8-sig')
        for old,new in edits:s=replace_once(s,old,new)
        (out/name).write_text(s,encoding='utf-8')
    write_json(out/'gen5-source-edits.json',transforms());shutil.copyfile(ROOT/'tools/selfplay_general/gen5.rs',out/'gen5.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("gen5.rs");\n')
    retained=retained_contract(base);write_json(out/'gen5-retention-contract.json',retained)
    write_json(out/'gen5-retention-inventory.json',audit_contract({'artifacts':{p.name:{'path':str(p)} for p in out.glob('*.rs')}},retained))
    tc=ROOT/recipe['toolchain'];common=[str(tc/'bin/rustc.exe'),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',timeout=120);write_json(out/(name+'-command.json'),{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    for name in SOURCES:
        if file_hash(ROOT/name)!=source_hashes[name]:raise ValueError('Source changed during build')
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},'gen5_extension':'native-continuous-gen5-v1','gen5_foundation':{'path':str(FOUNDATION),'sha256':file_hash(FOUNDATION)},'scope':'Opt-in single Gen5 stream from owned native startup replay, all post-entry channels/turns and restored boundaries. Legacy mode preserved; complete PRNG argument/stochastic interactions and admission still open.','artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'admitted':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--optimization',type=int,choices=range(4),default=3);a=p.parse_args();build(a.out,a.optimization)
