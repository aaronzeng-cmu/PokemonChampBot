"""Build the persistent public knowledge and full actors over sealed P3g."""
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
SOURCES=('scripts/build_selfplay_knowledge.py','tools/selfplay_general/knowledge.rs','src/doubles/selfplay/knowledge.py','config/regulation.py','config/selfplay/p3b.json')

def transforms(core=None):
    return {'preview.rs':[
        ('journal_valid:bool}', 'journal_valid:bool,knowledge:[Option<J>;2],knowledge_cursor:[usize;2]}'),
        ('journal_valid:false}', 'journal_valid:false,knowledge:[None,None],knowledge_cursor:[0;2]}'),
        ('return self.entry_view(side);', 'return self.knowledge_view(side);'),
        ('return self.entry_actor(side);', 'return self.knowledge_actor(side);'),
        ('self.journal_start();Ok(())', 'self.journal_start();self.knowledge_start();Ok(())'),
        ('next.journal_sync();*e=next;', 'next.journal_sync();next.knowledge_sync();*e=next;'),
    ],'boundary.rs':[
        ('Int(i64),Str(String)', 'Int(i64),Number(String),Str(String)'),
        ('Self::Str(v)=>jstr(v)', 'Self::Number(v)=>v.clone(),Self::Str(v)=>jstr(v)'),
        ('e.journal_valid=false;0', 'e.journal_valid=false;e.knowledge=[None,None];0'),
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
    changes=transforms()
    for name,rows in changes.items():
        text=(out/name).read_text()
        for old,new in rows:text=replace_once(text,old,new)
        (out/name).write_text(text,encoding='utf-8')
    write_json(out/'knowledge-source-edits.json',changes)
    shutil.copyfile(ROOT/'tools/selfplay_general/knowledge.rs',out/'knowledge.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("knowledge.rs");\n')
    dex=json.loads((out/'dex.json').read_text(encoding='utf-8'));names=json.loads((out/'journal-names.json').read_text(encoding='utf-8'))
    header="fn pk_code(kind:u32,name:&str)->u32{let id=pk_id(name);match (kind,id.as_str()){\n"
    for k,kind in enumerate(('species','items','abilities','natures','moves','types')):
        for row in dex[kind]:header+=f'({k},{json.dumps(row["id"])})=>{row["numeric_id"]},\n'
    header+='_=>0,}}\nfn pk_types(name:&str)->Option<&\'static [&\'static str]>{match name{\n'
    for row in dex['species']:
        name=names['species'][row['id']];header+=f'{json.dumps(name,ensure_ascii=False)}=>Some(&[{",".join(json.dumps(t) for t in row["types"])}]),\n'
    header+='_=>None,}}\n';(out/'knowledge_dex.rs').write_text(header,encoding='utf-8')
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C',f'opt-level={optimization}','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        run=subprocess.run(args,capture_output=True,text=True,timeout=90);write_json(out/(name+'-command.json'),{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-knowledge-build-v1','format_id':REGULATION.doubles_format,'transition_backend':'native-knowledge-lifecycle-unadmitted',
        'foundation':{'path':str(foundation.resolve()),'sha256':file_hash(foundation)},'engine':engine,'engine_root':base['engine_root'],'reference_release':base['reference_release'],'chance':base['chance'],
        'native_training_teams_admitted':0,'scope':'Persistent public knowledge and full diagnostic actors; no training admission',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json');print(json.dumps({'build':str(out/'build-manifest.json'),'manifest_sha256':digest(payload),'admitted':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--foundation',type=Path,default=ROOT/'tmp/selfplay-p3g-repairs-build-final-04/build-manifest.json');p.add_argument('--optimization',type=int,choices=range(4),default=3)
    a=p.parse_args();build(a.out,a.foundation,a.optimization)
