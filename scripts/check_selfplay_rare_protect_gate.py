"""Seal a prospective replacement gate's readiness without approving admission."""
from pathlib import Path
import argparse,json,sys,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.rare_protect_gate import specification,assess
from src.doubles.selfplay.provenance import digest,file_hash,write_json
from scripts.audit_selfplay_admission import verify_manifest
from scripts.audit_selfplay_transitions import bound
SOURCES=('scripts/check_selfplay_rare_protect_gate.py','src/doubles/selfplay/rare_protect_gate.py','config/selfplay/rare_protect_replacement.json','src/doubles/selfplay/integer_law.py','src/doubles/selfplay/effects_statistics.py')
def check(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    d=specification();result=assess(d);out.mkdir(parents=True);write_json(out/'readiness.json',result)
    for n in SOURCES:
        q=out/'source'/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    payload={**result,'proposal':bound(ROOT/'config/selfplay/rare_protect_replacement.json'),'normal_games':0,'natural_frequency_samples':0,'artifacts':{q.relative_to(out).as_posix():bound(q) for q in out.rglob('*') if q.is_file()}}
    payload['artifacts'].update({'input/'+n:r for n,r in d['inputs'].items()});write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();check(a.out)
