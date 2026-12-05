"""Add the reached capped-Parting-Shot callback repair over immutable P3u."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.provenance import file_hash,digest,write_json
FOUNDATION=ROOT/'tmp/selfplay-p3u-build-final-02/build-manifest.json'
FOUNDATION_SHA='d0f252113cea35426c230ac17fda8c45005f277df09b0d4734d1d3b1f87d4c42'
SOURCES=('scripts/build_selfplay_parting_cap.py','tools/selfplay_general/parting_cap.rs')
OLD='}}if success{self.update();self.update();}return Ok(());'
NEW='}}if success||m==M_PARTING_SHOT{self.update();self.update();}return Ok(());'
def build(out):
    out=out.resolve();base=verify_manifest(FOUNDATION)
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if file_hash(FOUNDATION)!=FOUNDATION_SHA or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted'] or base['complete_supported_domain_contract']:raise ValueError('Exact unadmitted foundation required')
    hashes={name:file_hash(ROOT/name) for name in SOURCES}
    for name,row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Foundation source changed: '+name)
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text());assert recipe['training_steps']==0 and recipe['paid_compute_budget'] is None
    out.mkdir(parents=True)
    for name,row in base['artifacts'].items():
        if name.startswith('source/') or '/' not in name and Path(name).suffix in ('.rs','.json') and not name.endswith('-command.json'):
            target=out/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(row['path'],target)
    path=out/'battle_core.rs';path.write_text(replace_once(path.read_text(encoding='utf-8-sig'),OLD,NEW),encoding='utf-8')
    shutil.copyfile(ROOT/'tools/selfplay_general/parting_cap.rs',out/'parting_cap.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("parting_cap.rs");\n')
    write_json(out/'parting-cap-source-edits.json',{'battle_core.rs':[[OLD,NEW]],'combined.rs':'Append test-only include; retained runtime layout unchanged','reproduction':'p3w-effects-0355 boundary 34: zero atk/spa drops must not suppress two post-hit Update callbacks'})
    retained=json.loads((out/'gen5-retention-contract.json').read_text());write_json(out/'parting-cap-retention-inventory.json',audit_contract({'artifacts':{p.name:{'path':str(p)} for p in out.glob('*.rs')}},retained))
    tc=ROOT/recipe['toolchain'];common=[str(tc/'bin/rustc.exe'),str(out/'combined.rs'),'--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',timeout=120);write_json(out/(name+'-command.json'),{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stdout+r.stderr)
    for name in SOURCES:
        if file_hash(ROOT/name)!=hashes[name]:raise ValueError('Source changed during build')
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},'parting_cap_repair':{'path':str(FOUNDATION),'sha256':FOUNDATION_SHA,'runtime_edits':{'battle_core.rs':[[OLD,NEW]]},'retained_layout_changed':False},'scope':'Original continuous Gen5 foundation plus capped Parting Shot post-hit Update repair; complete contract and admission remain closed','artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'sha256':file_hash(out/'build-manifest.json'),'admitted':0}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.out)
