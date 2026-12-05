"""Build the canonical future-state diagnostics over sealed P3h."""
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
SOURCES=('scripts/build_selfplay_future.py','tools/selfplay_general/future.rs','src/doubles/selfplay/future.py','config/regulation.py','config/selfplay/p3b.json','config/selfplay/future_contract.json')

def transforms(core=None):
    return {'battle_core.rs':[
        ('cached_speed:[i32;12]}','cached_speed:[i32;12],chance_trace:Vec<FutureDraw>}'),
        ('fn draw(&mut self,n:u32)->u32 {let v=uniform(self.word(0),n);self.state.draw_counter+=1;v}',
         'fn draw(&mut self,n:u32)->u32 {let v=uniform(self.word(0),n);self.consume_gameplay(1);v}'),
        ('self.state.draw_counter+=ts.draws_used;', 'self.consume_gameplay(ts.draws_used);'),
        ('self.state.draw_counter+=acc.draws_used;', 'self.consume_gameplay(acc.draws_used);'),
    ],'battle_loop.rs':[
        ('*counter+=1;uniform(word,n)', 'let occurrence=*counter;*counter+=1;self.core.record_draw(channel,occurrence,word);uniform(word,n)'),
        ('            self.core.state.draw_counter+=ts.draws_used;', '            self.core.consume_gameplay(ts.draws_used);'),
        ('let ts=targets(&self.target_input(a,kind))?;self.core.state.draw_counter+=ts.draws_used;',
         'let ts=targets(&self.target_input(a,kind))?;self.core.consume_gameplay(ts.draws_used);'),
        ('self.core.inert_draws=0;self.core.state.draw_counter=0;', 'self.core.chance_trace.clear();self.core.inert_draws=0;self.core.state.draw_counter=0;'),
        ('cached_speed:[0;12]}','cached_speed:std::array::from_fn(|u|roster.mons[u].stats[5] as i32),chance_trace:Vec::new()}'),
    ],'journal_order.rs':[
        ('let word=pm_chance(self.state.seed,self.state.roster.turn,0,0,10,self.inert_draws);self.inert_draws+=1;',
         'let occurrence=self.inert_draws;let word=pm_chance(self.state.seed,self.state.roster.turn,0,0,10,occurrence);self.inert_draws+=1;self.record_draw(10,occurrence,word);'),
    ]}


def build(out,foundation,optimization=3):
    out=out.resolve();base=verify_manifest(foundation)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if base['schema']!='native-knowledge-build-v1' or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted']!=0:raise ValueError('Sealed unadmitted journal foundation required')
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
    write_json(out/'future-source-edits.json',changes)
    shutil.copyfile(ROOT/'tools/selfplay_general/future.rs',out/'future.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("future.rs");\n')
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        run=subprocess.run(args,capture_output=True,text=True,timeout=90);write_json(out/(name+'-command.json'),{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-future-build-v1','format_id':REGULATION.doubles_format,'transition_backend':'native-future-lifecycle-unadmitted',
        'foundation':{'path':str(foundation.resolve()),'sha256':file_hash(foundation)},'engine':engine,'engine_root':base['engine_root'],'reference_release':base['reference_release'],'chance':base['chance'],
        'native_training_teams_admitted':0,'scope':'Canonical future-state diagnostics and post-entry chance instrumentation; no training admission',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'manifest_sha256':digest(payload),'admitted':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--foundation',type=Path,default=ROOT/'tmp/selfplay-p3h-build-final-01/build-manifest.json');p.add_argument('--optimization',type=int,choices=range(4),default=3)
    a=p.parse_args();build(a.out,a.foundation,a.optimization)
