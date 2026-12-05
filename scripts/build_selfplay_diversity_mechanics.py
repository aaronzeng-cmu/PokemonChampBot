"""Add opt-in actual-mechanic trace outputs over immutable P3AV."""
from pathlib import Path
import argparse,json,sys,shutil,copy
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_native_diversity import run
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.engine_validation import verify_engine_manifest
BASE=ROOT/'tmp/selfplay-p3av-build-06/build-manifest.json'
SOURCES=('scripts/build_selfplay_diversity_mechanics.py','tools/selfplay_general/diversity_mechanics_audit.rs',
 'src/doubles/selfplay/diversity_mechanics.py','scripts/selfplay_diversity_mechanics_state.js',
 'scripts/selfplay_diversity_mechanics_oracle.js','scripts/check_selfplay_diversity_mechanics.py')

def edits():
 return {'battle_core.rs':[
  ('flinch_audit:Option<Vec<J>>}','flinch_audit:Option<Vec<J>>,mechanic_audit:Option<Vec<J>>}'),
  ('let mut tried=Vec::new();','self.dm_try(u,m,mt,&targets);\n        let mut tried=Vec::new();'),
  ('self.consume_accuracy(acc.draws_used);','self.consume_accuracy(acc.draws_used);self.dm_accuracy(u,t,m,acc);'),
  ('let eff:i32=q.types.iter()', 'self.dm_power(u,t,m,mt,bp,out.base_power);\n            let eff:i32=q.types.iter()')],
  'battle_loop.rs':[('flinch_audit:None}','flinch_audit:None,mechanic_audit:None}')],
  'diversity.rs':[
   ('if self.callbacks.sides[side].contains_key("tailwind"){return false;}',
    'if let Some(v)=self.callbacks.sides[side].get("tailwind"){let duration=v.get("duration").int();self.dm_tw("restart-failure",side,u,duration);return false;}'),
   ('self.je("-sidestart",','self.dm_tw("start",side,u,4);self.je("-sidestart",'),
   ('if duration==0 {self.callbacks.sides[side].remove("tailwind");',
    'if duration==0 {let source=v.get("source").int() as usize;self.dm_tw("expire",side,source,0);self.callbacks.sides[side].remove("tailwind");')]}

def driver_sources():
 text=(ROOT/'scripts/selfplay_diversity_connected_oracle.js').read_text()
 text=replace_once(text,"const Deps=require('./selfplay_diversity_certification_dependencies');",
  "const Deps=require('./selfplay_diversity_certification_dependencies');\nconst Mechanics=require('./selfplay_diversity_mechanics_state');")
 text=replace_once(text,'const construction=enabled?beginStartup(Sim,process.argv[2]):null;',
  'const construction=enabled?beginStartup(Sim,process.argv[2]):null;const words=[];let mechanics=null;')
 text=replace_once(text,'construction?.constructed(e);',
  "construction?.constructed(e);\n if(enabled&&row.mechanic_audit!==false)mechanics=Mechanics.attach(e,e.battle.sides.flatMap(s=>s.pokemon),()=>words);")
 text=replace_once(text,'Logs.attachLogging(e);}', 'Logs.attachLogging(e);mechanics?.bindOuter();}')
 text=replace_once(text,'const entry=[...b.prng.rng.seed],words=[];', 'const entry=[...b.prng.rng.seed];')
 text=replace_once(text,'live_queue_marker_controls:entry?Connected.queueMarkerControls(e):0};',
  'live_queue_marker_controls:entry?Connected.queueMarkerControls(e):0,mechanic_events:entry&&mechanics?mechanics.state():null};')
 text=replace_once(text,'role,from:a,to:z,result});return result;};',
  'role,from:a,to:z,result});mechanics?.draw(semanticDraws.at(-1));return result;};')
 text=replace_once(text,'Logs.closeLogging(e);}', 'Logs.closeLogging(e);mechanics?.close();}')
 # The fixed public-view coverage mixture also exercises one restart attempt.
 text=replace_once(text,'const tw=!!v.observation.public.side_conditions.ally.tailwind;',
  'const tw=!!v.observation.public.side_conditions.ally.tailwind;')
 text=replace_once(text,'(tw?-10:20)',"(tw?(row.policy==='interaction'&&n%4===2?20:-10):20)")
 text=replace_once(text,'if(row.policy==="coverage"&&n%2===0)', 'if(["coverage","interaction"].includes(row.policy)&&n%2===0)')
 oracle=text
 text=(ROOT/'scripts/check_selfplay_diversity_connected.py').read_text()
 text=text.replace('selfplay_diversity_connected_oracle.js','selfplay_diversity_mechanics_oracle.js')
 text=replace_once(text,'from src.doubles.selfplay.diversity_connected import NativeDiversityConnectedPool as NativeDiversityPool',
  'from src.doubles.selfplay.diversity_mechanics import NativeDiversityMechanicsPool as NativeDiversityPool')
 text=replace_once(text,"compare(pool.connected_state_trusted(index),expected['connected'],'expanded-six-layer-state')",
  "compare(pool.connected_state_trusted(index),expected['connected'],'expanded-six-layer-state')\n                        compare(pool.mechanic_events_trusted(index),expected['mechanic_events'],'actual-mechanic-events')")
 text=replace_once(text,"state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)",
  "state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)\n                if schedule.get('certification') is not False and row.get('mechanic_audit') is not False:pool.enable_mechanic_audit(0)")
 text=replace_once(text,"SOURCES=('src/doubles/selfplay/diversity_connected.py'", "SOURCES=('scripts/check_selfplay_diversity_mechanics.py','src/doubles/selfplay/diversity_mechanics.py','scripts/selfplay_diversity_mechanics_state.js','src/doubles/selfplay/diversity_connected.py'")
 return {'scripts/selfplay_diversity_mechanics_oracle.js':oracle,'scripts/check_selfplay_diversity_mechanics.py':text}

def build(out):
 out=out.resolve()
 if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
 if file_hash(BASE)!='566fa2770577f8d67f9b157e10a351dcd9fac66061e7d0f160df922e353e840e':raise ValueError('Exact P3AV foundation required')
 b=verify_manifest(BASE);freeze=verify_manifest(ROOT/'tmp/selfplay-p3av-freeze-01/run-manifest.json')
 if any(file_hash(ROOT/n)!=h for n,h in freeze['sources'].items()):raise ValueError('Frozen P3AV source drift')
 verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
 for n,text in driver_sources().items():
  if (ROOT/n).read_text()!=text:raise ValueError('Generated source drift: '+n)
 out.mkdir(parents=True);hashes={n:file_hash(ROOT/n) for n in SOURCES}
 for n,row in b['artifacts'].items():
  if '/' not in n and n.endswith('.rs'):shutil.copyfile(row['path'],out/n)
 for n,changes in edits().items():
  text=(out/n).read_text(encoding='utf-8-sig')
  for a,z in changes:text=replace_once(text,a,z)
  (out/n).write_text(text,encoding='utf-8')
 shutil.copyfile(ROOT/'tools/selfplay_general/diversity_mechanics_audit.rs',out/'diversity_mechanics_audit.rs')
 with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("diversity_mechanics_audit.rs");\n')
 write_json(out/'mechanic-audit-source-edits.json',edits())
 retained=copy.deepcopy(json.loads(Path(b['artifacts']['diversity-retention-contract.json']['path']).read_text()))
 dispatch=retained['types']['Dispatch'];dispatch['declaration']=replace_once(dispatch['declaration'],'flinch_audit:Option<Vec<J>>','flinch_audit:Option<Vec<J>>,mechanic_audit:Option<Vec<J>>')
 dispatch['fields']['mechanic_audit']={'comparison':'output_only_owned_trace_with_source_events_and_enabled_disabled_trajectory_checks',
  'evidence':'Opt-in field read only by audit output writers/serialization and implicit owned Clone/diagnostic equality. Erasure source edits and paired complete-game continuations are bound; no resource-exhaustion equivalence claim.'}
 write_json(out/'mechanic-retention-contract.json',retained)
 inv=audit_contract({'artifacts':{p.name:{'path':str(p)} for p in out.glob('*.rs')}},retained);write_json(out/'mechanic-retention-inventory.json',inv)
 recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text());tc=ROOT/recipe['toolchain']
 common=[tc/'bin/rustc.exe',out/'combined.rs','--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes']
 run(out,'compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',out/'preview.dll'])
 run(out,'test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',out/'native-tests.exe']);run(out,'native-test',[out/'native-tests.exe'])
 for n,h in hashes.items():
  if file_hash(ROOT/n)!=h:raise ValueError('Build source changed')
  p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
 artifacts={**b['artifacts'],**{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
 payload={**{k:v for k,v in b.items() if k not in ('artifacts','manifest_sha256')},'artifacts':artifacts,
  'diversity_mechanics_extension':'three-team-actual-mechanic-audit-v1','mechanics_audit_foundation':{'path':str(BASE),'sha256':file_hash(BASE)},
  'admission':False,'complete_supported_domain_contract':False,'independent_review_accepted':False}
 write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json')
 print(json.dumps({'build':str(out/'build-manifest.json'),'inventory':[inv['types'],inv['fields']],'admission':False}))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.out)
