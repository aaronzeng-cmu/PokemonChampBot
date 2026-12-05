"""Seal explicit reader-bound arguments for all 27 inherited partial fields."""
from pathlib import Path
import argparse,json,sys,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import bound,source_check
from src.doubles.selfplay.future_influence import evidence
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import file_hash,digest,write_json
SOURCES=('scripts/check_selfplay_future_influence.py','src/doubles/selfplay/future_influence.py','src/doubles/selfplay/retention.py')
def check(out,build,closure):
    out=out.resolve();spec=strict_json(ROOT/'config/selfplay/connected_contract.json')
    if out.exists() or not out.is_relative_to(ROOT/'tmp') or file_hash(build)!=spec['build_sha256']:raise ValueError('Fresh tmp/exact build required')
    b=verify_manifest(build);source_check(b);c=verify_manifest(closure);source_check(c)
    if c['build']['sha256']!=file_hash(build) or not c['source_argument_candidate_ready'] or c['complete_supported_domain_contract'] or b['native_training_teams_admitted']:raise ValueError('Unreviewed connected source candidate required')
    result=evidence(b);out.mkdir(parents=True);write_json(out/'field-arguments.json',result)
    for n in SOURCES:
        q=out/'source'/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    payload={k:v for k,v in result.items() if k!='rows'};payload.update(build=bound(build),connected_argument=bound(closure),artifacts={q.relative_to(out).as_posix():bound(q) for q in out.rglob('*') if q.is_file()})
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--closure',type=Path,required=True);a=p.parse_args();check(a.out,a.build,a.closure)
