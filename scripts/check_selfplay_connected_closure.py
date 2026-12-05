"""Produce exact source arguments and finite model checks for independent review."""
from pathlib import Path
import argparse,json,sys,subprocess,shutil,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import source_check,bound
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.connected_closure import evaluate
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from config.regulation import REGULATION
SOURCES=('scripts/check_selfplay_connected_closure.py','scripts/selfplay_closure_sources.js','src/doubles/selfplay/connected_closure.py','src/doubles/selfplay/flinch_flow.py','src/doubles/selfplay/prng_closure.py','src/doubles/selfplay/protect_transitions.py','src/doubles/selfplay/integer_law.py','config/selfplay/connected_contract.json','src/doubles/selfplay/omissions.py','src/doubles/selfplay/retention.py')
def check(out,build):
    out=out.resolve();contract=strict_json(ROOT/'config/selfplay/connected_contract.json')
    if out.exists() or not out.is_relative_to(ROOT/'tmp') or file_hash(build)!=contract['build_sha256']:raise ValueError('Fresh tmp/exact source argument build required')
    b=verify_manifest(build);source_check(b)
    if b['format_id']!=REGULATION.doubles_format or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Wrong regulation/admission state')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']));out.mkdir(parents=True);hashes={n:file_hash(ROOT/n) for n in SOURCES}
    args=['node','scripts/selfplay_closure_sources.js',str(build),str(out/'original-sources.json')];t=time.perf_counter();r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=60);write_json(out/'source-command.json',{'args':args,'cwd':str(ROOT),'exit_code':r.returncode,'seconds':time.perf_counter()-t,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stderr)
    result=evaluate(strict_json(out/'original-sources.json'),contract,b)
    for key in ('flinch_model','negative_controls','integer_generator','integer_ranges','conditional_simulation_argument','audit_erasure','original_candidate_decisions','native_candidate_decisions'):write_json(out/(key+'.json'),result.pop(key))
    for n,sha in hashes.items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Source argument changed during evaluation')
        q=out/'source'/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    payload={**result,'build':bound(build),'normal_games':0,'natural_frequency_samples':0,'artifacts':{q.relative_to(out).as_posix():bound(q) for q in out.rglob('*') if q.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();check(a.out,a.build)
