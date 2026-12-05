"""Bind the reviewed Gen5 driver/future-state argument to executable evidence."""
from __future__ import annotations
import argparse,json,shutil,sys
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.chance_reachability import validate_argument,validate_row,reader_inventory,selected_rng_callers
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import write_json,file_hash,digest

def check(out,build_path,schedule_path,contract_path):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    b=verify_manifest(build_path);c=json.loads(contract_path.read_text());argument=validate_argument(c)
    if b.get('gen5_extension')!='native-continuous-gen5-v1' or b['remaining_unresolved_reference_keys']!=2 or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Unmodified unadmitted Gen5 foundation required')
    for name,row in b['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Current native source drift')
    engine=Path(b['engine_root']);verified=verify_engine_manifest(Path(b['engine']['manifest_path']),engine)
    sites=reader_inventory(engine);actual=defaultdict(set)
    for site in sites:actual[site['file']].add(site['method'])
    if {k:sorted(v) for k,v in actual.items()}!=c['reviewed_reader_methods']:raise ValueError('Unreviewed PRNG reader/writer location')
    callers=selected_rng_callers(json.loads(Path(b['artifacts']['forward-domain.json']['path']).read_text()))
    schedule=json.loads(schedule_path.read_text());ids=set()
    for row in schedule['games']:
        validate_row(row,c)
        if row['id'] in ids:raise ValueError('Duplicate game identity')
        ids.add(row['id'])
    out.mkdir(parents=True);write_json(out/'reader-locations.json',sites);write_json(out/'selected-callers.json',callers)
    shutil.copyfile(contract_path,out/'argument.json');shutil.copyfile(schedule_path,out/'schedule.json')
    sources=('scripts/check_selfplay_chance_reachability.py','src/doubles/selfplay/chance_reachability.py','scripts/check_selfplay_stochastic_mechanics.py','scripts/selfplay_stochastic_oracle.js','scripts/selfplay_stochastic_state.js','scripts/selfplay_gen5_oracle.js','scripts/selfplay_gen5_state.js','scripts/selfplay_chance_state.js','scripts/selfplay_reference_env.js','tools/selfplay_general/gen5.rs','tools/selfplay_general/chance.rs','config/regulation.py')
    for name in sources:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'gen5-driver-argument-bundle-v1','status':'source-argument-for-review; structural-premises-checked; not-independent-proof-verification','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},'contract':{'path':str(contract_path.resolve()),'sha256':file_hash(contract_path)},
        **argument,'engine_files_verified':verified,'reader_locations':len(sites),'selected_rng_callers':len(callers),'valid_schedule_rows':len(ids),
        'historical_build_unresolved_keys':2,'historical_overlay_rewritten':False,'native_training_teams_admitted':0,
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);p.add_argument('--contract',type=Path,default=ROOT/'config/selfplay/chance_reachability.json');a=p.parse_args();check(a.out,a.build,a.schedule,a.contract)
