"""Bind concrete history omission arguments to the unchanged P3k engine/cohort."""
from __future__ import annotations
import argparse,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.omissions import core_read_sites,validate_arguments,read_certificate
from src.doubles.selfplay.provenance import digest,file_hash,write_json
CONTRACT=ROOT/'config/selfplay/history_omissions.json'
SOURCES=('config/selfplay/history_omissions.json','scripts/build_selfplay_omission_proofs.py','scripts/selfplay_omission_state.js','src/doubles/selfplay/omissions.py','config/regulation.py')
def build(out,build_path):
    out=out.resolve();base=verify_manifest(build_path);contract=json.loads(CONTRACT.read_text())
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if base['schema']!='native-retention-build-v1' or base['format_id']!=REGULATION.doubles_format or base['native_training_teams_admitted'] or file_hash(build_path)!=contract['foundation_sha256'] or base['artifacts']['cohort.json']['sha256']!=contract['cohort_sha256']:raise ValueError('Exact unadmitted cohort/build required')
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text());engine=verify_engine_manifest(ROOT/recipe['engine_manifest'],Path(base['engine_root']))
    if engine['tree_sha256']!=contract['engine_tree_sha256']:raise ValueError('Reviewed engine changed')
    for row in base['reference_release']['runtime']:
        if file_hash(ROOT/row['path'])!=row['sha256']:raise ValueError('P2 runtime changed')
    out.mkdir(parents=True)
    args=['node',str(ROOT/'scripts/selfplay_omission_state.js'),base['engine_root'],base['artifacts']['cohort.json']['path'],str(out/'closure.json')]
    run=subprocess.run(args,capture_output=True,text=True,timeout=60);write_json(out/'closure-command.json',{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
    if run.returncode:raise RuntimeError(run.stderr)
    value=json.loads((out/'closure.json').read_text());sites=core_read_sites(Path(base['engine_root']),contract['reviewed_core_methods']);decision=validate_arguments(value['closure'],contract,sites)
    write_json(out/'read-paths.json',sites);write_json(out/'decisions.json',decision)
    old=json.loads((ROOT/'config/selfplay/retention_contract.json').read_text());overlay={g:dict(v) for g,v in old['reference_keys'].items()}
    for p in contract['proofs']:
        for field in p['fields']:
            group,key=field.split('.');overlay[group][key]='source_bound_conditional_history_argument:'+p['id']
    write_json(out/'reference-decisions.json',{'keys':overlay,'remaining_unresolved':sum('unresolved' in s for g in overlay.values() for s in g.values()),'complete_supported_domain_contract':False,'admission':False})
    for name in SOURCES:
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={'schema':'history-omission-certificate-v1','format_id':REGULATION.doubles_format,'build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},
        'contract':{'path':str(CONTRACT),'sha256':file_hash(CONTRACT)},'engine':engine,**value,**decision,'native_training_teams_admitted':0,
        'scope':'Conditional exact-cohort history/cache arguments and guards; remaining future/chance/admission gates open',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});read_certificate(out/'run-manifest.json',build_path,CONTRACT)
    print(json.dumps({'certificate':str(out/'run-manifest.json'),'closure_functions':len(value['closure']['functions']),**decision}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,default=ROOT/'tmp/selfplay-p3l-build-final-01/build-manifest.json');a=p.parse_args();build(a.out,a.build)
