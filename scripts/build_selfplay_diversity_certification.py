"""Add read-only three-team certification diagnostics over immutable P3AT."""
from pathlib import Path
import argparse,copy,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_native_diversity import run
from scripts.build_selfplay_dependencies import generated
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from src.doubles.selfplay.retention import audit_contract
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.diversity_certification_contract import validate_additional_arguments
from src.doubles.selfplay.omissions import core_read_sites

FOUNDATION=ROOT/'tmp/selfplay-p3at-build-08/build-manifest.json'
SHA='ec9618ca3b262f52b7eb4121861d29ed3d8991950fbeea79d76ac925c06f1fa1'
SOURCES=('scripts/build_selfplay_diversity_certification.py','scripts/selfplay_diversity_certification_dependencies.js',
    'tools/selfplay_general/diversity_certification.rs','src/doubles/selfplay/diversity_certification.py',
    'src/doubles/selfplay/diversity_certification_contract.py','config/selfplay/diversity_certification_contract.json')

def edits():
    return {'future.rs':[
        ('kind>16{return 1;}','kind>19{return 1;}'),
        ('15=>e.stream_state(),_=>e.diversity_state()',
         '15=>e.stream_state(),16=>e.diversity_state(),17=>e.certification_state(),18=>e.certification_protocol(),_=>e.semantic_chance()')],
        'logging.rs':[('ev.fields.iter().map(|a|self.logging_arg(a,secret))',
            'ev.fields.iter().map(|a|if matches!(ev.kind,"-sidestart"|"-sideend"){if let JournalArg::Side(s)=a{format!("p{}: p{}",s+1,s+1)}else{self.logging_arg(a,secret)}}else{self.logging_arg(a,secret)})')]}

def retained(base,out):
    original=verify_manifest(ROOT/'tmp/selfplay-p3ai-build-01/build-manifest.json')
    c=json.loads(Path(original['artifacts']['gen5-retention-contract.json']['path']).read_text(encoding='utf-8'))
    row=c['types']['CallbackState'];old='terrain:J,original_targets:'
    row['declaration']=replace_once(row['declaration'],old,'terrain:J,sides:[BTreeMap<String,J>;2],original_targets:')
    row['fields']['sides']={'comparison':'independent_typed_side_effect_state_and_owned_restored_continuations',
        'evidence':'Per-side Tailwind dictionary: exact id, target side, source identity, sourceSlot, duration and effectOrder retained; unknown keys/conditions reject. Speed and residual reads, callback creation and source state compare. Full connected omission argument remains pending.'}
    c['reference_keys']['side']['sideConditions']='three_team_typed_tailwind_state_retained_and_compared; full connected argument pending'
    write_json(out/'diversity-retention-contract.json',c)
    inv=audit_contract({'artifacts':{p.name:{'path':str(p)} for p in out.glob('*.rs')}},c)
    write_json(out/'diversity-retention-inventory.json',inv)

def build(out):
    if file_hash(FOUNDATION)!=SHA:raise ValueError('Exact P3AT foundation required')
    base=verify_manifest(FOUNDATION);out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted'] or base['complete_supported_domain_contract']:raise ValueError('Unadmitted three-team diagnostic only')
    freeze=verify_manifest(ROOT/'tmp/selfplay-p3at-freeze-03/run-manifest.json')
    if any(file_hash(ROOT/n)!=sha for n,sha in freeze['sources'].items()):raise ValueError('Frozen P3AT source drift')
    verify_engine_manifest(Path(base['engine']['manifest_path']),Path(base['engine_root']))
    out.mkdir(parents=True);hashes={n:file_hash(ROOT/n) for n in SOURCES}
    for n,row in base['artifacts'].items():
        if '/' not in n and (Path(n).suffix=='.rs' or n in ('cohort.json','dex.json','dispatch-data.json','candidate-provenance.json')):shutil.copyfile(row['path'],out/n)
    for name,rows in edits().items():
        text=(out/name).read_text(encoding='utf-8-sig')
        for old,new in rows:text=replace_once(text,old,new)
        (out/name).write_text(text,encoding='utf-8')
    write_json(out/'certification-source-edits.json',edits())
    shutil.copyfile(ROOT/'tools/selfplay_general/diversity_certification.rs',out/'diversity_certification.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("diversity_certification.rs");\n')
    run(out,'dependencies-domain',['node',ROOT/'scripts/selfplay_diversity_certification_dependencies.js',base['engine_root'],out/'cohort.json',out/'dependencies-domain.json'])
    domain=json.loads((out/'dependencies-domain.json').read_text(encoding='utf-8'))
    if 'tailwind' not in domain['lookup_ids']['conditions'] or len(domain['logging_metadata']['sheet_fields'])!=18:raise ValueError('Incomplete new dependency/sheet closure')
    (out/'dependencies_data.rs').write_text(generated(domain),encoding='utf-8')
    retained(base,out)
    contract=json.loads((ROOT/'config/selfplay/diversity_certification_contract.json').read_text(encoding='utf-8'))
    sites=core_read_sites(Path(base['engine_root']),contract['reviewed_core_methods'])
    write_json(out/'additional-read-sites.json',sites)
    write_json(out/'additional-argument-check.json',validate_additional_arguments(domain,json.loads((out/'diversity-retention-contract.json').read_text()),contract,sites))
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text());tc=ROOT/recipe['toolchain']
    common=[tc/'bin/rustc.exe',out/'combined.rs','--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld',
        '-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes']
    run(out,'compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',out/'preview.dll'])
    run(out,'test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',out/'native-tests.exe'])
    run(out,'native-test',[out/'native-tests.exe'])
    for n,sha in hashes.items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Build source drift')
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    payload={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},
        'diversity_certification_extension':'native-diversity-certification-diagnostic-v1',
        'certification_foundation':{'path':str(FOUNDATION),'sha256':SHA},
        'scope':'Typed retained state, complete selected static graph, raw logging and chance diagnostics. Connected future-state and statistical/admission gates remain open.',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':str(out/'build-manifest.json'),'admission':False,'static_nodes':domain['static']['graph_nodes']}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.out)
