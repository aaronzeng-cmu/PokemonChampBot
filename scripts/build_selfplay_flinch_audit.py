"""Opt-in normal-game flinch audit over immutable native/reference foundation."""
from pathlib import Path
import argparse,json,shutil,subprocess,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.provenance import file_hash,digest,write_json
FOUNDATION=ROOT/'tmp/selfplay-p3w-build-01/build-manifest.json'
SHA='62b74f04aaf6538019f7db7af52dee336dad266d33679a93401c14ac1b39f2ce'
SOURCES=('scripts/build_selfplay_flinch_audit.py','tools/selfplay_general/flinch_audit.rs')
EDITS={
 'battle_core.rs':[
  ('gen5:Gen5Stream}', 'gen5:Gen5Stream,flinch_audit:Option<Vec<J>>}'),
  ('let triggered=self.draw_role("secondary",100)<data.secondary_chance as u32;', 'let triggered=self.draw_role("secondary",100)<data.secondary_chance as u32;\n                let fa_before=if data.secondary_flinch>0&&self.flinch_audit.is_some(){assert_eq!(m,M_FAKE_OUT);assert_eq!(data.secondary_chance,100);Some(self.fa_mon(t))}else{None};'),
  ('if data.secondary_flinch>0 {self.state.flinch[t]=1;self.callback_volatile(u,t,"flinch",m);}\n                }', 'if data.secondary_flinch>0 {self.state.flinch[t]=1;self.callback_volatile(u,t,"flinch",m);}\n                }\n                if let Some(before)=fa_before{self.fa_event("apply",u,t,m,Some(before));}'),
  ('self.je("cant",vec![self.jp(u),jt("flinch")]);return false;', 'self.je("cant",vec![self.jp(u),jt("flinch")]);self.fa_event("block",u,u,m,None);return false;')],
 'battle_loop.rs':[
  ('gen5:Gen5Stream::default()}', 'gen5:Gen5Stream::default(),flinch_audit:None}'),
  ('self.validate(&cs)?;\n        let ordinary=', 'self.validate(&cs)?;\n        if let Some(xs)=&mut self.core.flinch_audit{xs.clear();}\n        let ordinary='),
  ('6=>{self.core.state.flinch[u]=0;self.core.callbacks.mons[u].volatiles.remove("flinch");}', '6=>{self.core.state.flinch[u]=0;self.core.callbacks.mons[u].volatiles.remove("flinch");self.core.fa_event("expire",u,u,0,None);}')]
}
def build(out):
    out=out.resolve();base=verify_manifest(FOUNDATION)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    if file_hash(FOUNDATION)!=SHA or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted'] or base['complete_supported_domain_contract']:raise ValueError('Exact unadmitted foundation required')
    for n,r in base['artifacts'].items():
        if n.startswith('source/') and file_hash(ROOT/n.removeprefix('source/'))!=r['sha256']:raise ValueError('Foundation source drift')
    hashes={n:file_hash(ROOT/n) for n in SOURCES};out.mkdir(parents=True)
    for n,r in base['artifacts'].items():
        if n.startswith('source/') or '/' not in n and Path(n).suffix in ('.rs','.json') and not n.endswith('-command.json'):
            p=out/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(r['path'],p)
    for name,edits in EDITS.items():
        p=out/name;s=p.read_text(encoding='utf-8-sig')
        for a,b in edits:s=replace_once(s,a,b)
        p.write_text(s,encoding='utf-8')
    shutil.copyfile(ROOT/'tools/selfplay_general/flinch_audit.rs',out/'flinch_audit.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("flinch_audit.rs");\n')
    contract=json.loads((out/'gen5-retention-contract.json').read_text());row=contract['types']['Dispatch']
    row['declaration']+=',flinch_audit:Option<Vec<J>>';row['fields']['flinch_audit']={'comparison':'complete native debug snapshots, original inspector transient trace, opt-in/disabled comparison','evidence':'Owned optional append-only diagnostic events. Only audit enable/export/clear/record reads this field. Record reads gameplay state without modifying it or consuming RNG; no actor/transition uses event data. New lexical classification is not complete future-state certification.'}
    write_json(out/'gen5-retention-contract.json',contract)
    write_json(out/'flinch-retention-inventory.json',audit_contract({'artifacts':{p.name:{'path':str(p)} for p in out.glob('*.rs')}},contract));write_json(out/'flinch-source-edits.json',EDITS)
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text());assert recipe['training_steps']==0 and recipe['paid_compute_budget'] is None
    tc=ROOT/recipe['toolchain'];common=[str(tc/'bin/rustc.exe'),str(out/'combined.rs'),'--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes']
    for label,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        start=time.perf_counter();r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',timeout=300);write_json(out/(label+'-command.json'),{'args':args,'cwd':str(ROOT),'seconds':time.perf_counter()-start,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    for n in SOURCES:
        if file_hash(ROOT/n)!=hashes[n]:raise ValueError('Build source changed')
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    payload={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},'flinch_audit_extension':'native-flinch-application-audit-v1','flinch_foundation':{'path':str(FOUNDATION),'sha256':SHA},'scope':'Opt-in output-only normal-game flinch audit; added owned diagnostic field; no admission or strength claim','artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'sha256':file_hash(out/'build-manifest.json'),'admitted':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.out)
