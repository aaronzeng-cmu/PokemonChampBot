"""Freeze a native preview extension over the unchanged P3c lifecycle build."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import digest, file_hash, write_json

SOURCES = ('tools/selfplay_general/preview.rs', 'src/doubles/selfplay/preview.py',
    'scripts/build_selfplay_preview.py', 'scripts/selfplay_preview_metadata.js', 'config/regulation.py', 'config/selfplay/p3b.json')


def build(out: Path, foundation: Path):
    out = out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):
        raise ValueError('Fresh workspace tmp output required')
    base = verify_manifest(foundation)
    if base['schema'] != 'native-lifecycle-build-v1' or base['format_id'] != REGULATION.doubles_format or base['native_training_teams_admitted'] != 0:
        raise ValueError('Unchanged unadmitted P3c lifecycle foundation required')
    recipe = json.loads((ROOT/'config/selfplay/p3b.json').read_text())
    if recipe['training_steps'] != 0 or recipe['paid_compute_budget'] is not None:
        raise ValueError('Offline scope required')
    engine = verify_engine_manifest(ROOT/recipe['engine_manifest'], ROOT/recipe['engine_root'])
    if engine['tree_sha256'] != base['engine']['tree_sha256']:
        raise ValueError('Pinned engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path']) != row['sha256']:
            raise ValueError('P2 runtime changed')
    for name, row in base['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/')) != row['sha256']:
            raise ValueError('Current lifecycle foundation changed')
    out.mkdir(parents=True)
    for name in ('combined.rs','mechanics.rs','mechanics_dex.rs','dex.rs','dex.json','cohort.json',
                 'dispatch_dex.rs','dispatch-data.json','battle_dex.rs','battle_core.rs','battle_loop.rs'):
        shutil.copyfile(base['artifacts'][name]['path'],out/name)
    with (out/'combined.rs').open('a',encoding='utf-8') as f:
        f.write('\ninclude!("preview.rs");\n')
    shutil.copyfile(ROOT/'tools/selfplay_general/preview.rs',out/'preview.rs')
    args = ['node',str(ROOT/'scripts/selfplay_preview_metadata.js'),base['engine_root'],str(out/'cohort.json'),str(out/'preview-metadata.json')]
    run = subprocess.run(args,capture_output=True,text=True,timeout=60)
    write_json(out/'metadata-command.json',{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
    if run.returncode:
        raise RuntimeError(run.stderr)
    metadata=json.loads((out/'preview-metadata.json').read_text());dex=json.loads((out/'dex.json').read_text())
    if metadata['format_id'] != REGULATION.doubles_format:
        raise ValueError('Preview metadata regulation mismatch')
    ids={kind:{r['id']:r['numeric_id'] for r in dex[kind]} for kind in metadata['names']}
    # Emit only reviewed static selected-effect names, not dex.reference actors.
    header='fn pv_name(kind:u32,id:u32)->&\'static str{match (kind,id){\n'
    for k,kind in enumerate(('species','items','abilities','natures','moves')):
        for name,label in metadata['names'][kind].items():
            if not label.isascii() or any(c in label for c in ('"','\\','\n')):
                raise ValueError('Review JSON/locale handling for new selected names')
            header+=f'({k},{ids[kind][name]})=>"{label}",\n'
    header+='_=>"",}}\nfn pv_id(kind:u32,id:u32)->&\'static str{match (kind,id){\n'
    for k,kind in enumerate(('species','items','abilities','natures','moves')):
        for name in metadata['names'][kind]:header+=f'({k},{ids[kind][name]})=>"{name}",\n'
    header+='_=>"",}}\nfn pv_fixed_gender(id:u32)->u32{match id{\n'
    for name,g in metadata['genders'].items():
        header+=f'{ids["species"][name]}=>{dict(M=1,F=2,N=3).get(g,0)},\n'
    header+='_=>0,}}\n';(out/'preview_dex.rs').write_text(header,encoding='utf-8')
    tc=ROOT/recipe['toolchain'];compiler=tc/'bin/rustc.exe';linker=tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'
    common=[str(compiler),str(out/'combined.rs'),'--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(linker),'-C','link-self-contained=yes']
    for name,args in [('compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',str(out/'preview.dll')]),
                      ('test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',str(out/'native-tests.exe')]),('native-test',[str(out/'native-tests.exe')])]:
        run=subprocess.run(args,capture_output=True,text=True,timeout=60)
        write_json(out/(name+'-command.json'),{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
        if run.returncode:raise RuntimeError(run.stdout+run.stderr)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-preview-build-v1','format_id':REGULATION.doubles_format,
        'transition_backend':'native-preview-lifecycle-unadmitted','foundation':{'path':str(foundation.resolve()),'sha256':file_hash(foundation)},
        'engine':engine,'engine_root':base['engine_root'],'reference_release':base['reference_release'],
        'native_training_teams_admitted':0,'actor_scope':'Complete general-doubles-v2 preview only; battle actor explicitly unavailable',
        'chance':{'construction':'Pinned Gen5 four 16-bit words, sequential constructor gender draws',
                  'post_preview':base['chance'],'origin':'Project diagnostic coupling; no complete canonical battle RNG certificate'},
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)})
    verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':str(out/'build-manifest.json'),'manifest_sha256':digest(payload),'admitted':0}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--foundation',type=Path,default=ROOT/'tmp/selfplay-p3c-build-12/build-manifest.json')
    a=p.parse_args();build(a.out,a.foundation)
