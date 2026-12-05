"""Same 25 applied-effect gates on the new, unpooled prospective coverage family."""
from __future__ import annotations
import argparse,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from scripts.audit_selfplay_admission import verify_manifest
def check(out,schedule,runs):
    path=ROOT/'scripts/check_selfplay_effects_statistics.py';s=path.read_text(encoding='utf-8')
    a='from src.doubles.selfplay.closed_driver import strict_json,validate_schedule';b='from src.doubles.selfplay.closed_driver import strict_json\nfrom src.doubles.selfplay.coverage_driver import validate_schedule'
    if s.count(a)!=1 or s.count('config/selfplay/effects_statistics.json')!=2:raise ValueError('Coverage statistics source drift')
    scope={'__file__':str(path),'__name__':'coverage_statistics_adapter'}
    exec(compile(s.replace(a,b).replace('config/selfplay/effects_statistics.json','config/selfplay/coverage_statistics.json'),str(path),'exec'),scope)
    code=0
    try:scope['check'](out,schedule,runs)
    except SystemExit as e:code=e.code
    # Bind the adapter as well as unchanged calculation sources, including failed gates.
    folder=out.resolve();m=verify_manifest(folder/'run-manifest.json')
    for name in ('scripts/check_selfplay_coverage_statistics.py','src/doubles/selfplay/coverage_driver.py'):
        target=folder/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target);m['artifacts']['source/'+name]={'path':str(target),'sha256':file_hash(target)}
    m['schema']='coverage-effect-statistics-v1';m['prior_family_pooled']=False
    m['manifest_sha256']=digest({k:v for k,v in m.items() if k!='manifest_sha256'});write_json(folder/'run-manifest.json',m);verify_manifest(folder/'run-manifest.json')
    if code:raise SystemExit(code)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);p.add_argument('--runs',type=Path,nargs='+',required=True);a=p.parse_args();check(a.out,a.schedule,a.runs)
