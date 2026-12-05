"""Seal isolated source callback/lifetime diagnostics; zero natural samples."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_native_diversity import run
from src.doubles.selfplay.campaign_preparation import binding,seal

def check(out,build):
    if out.exists() or not out.resolve().is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    b=verify_manifest(build);out.mkdir(parents=True)
    run(out,'isolated',['node',ROOT/'scripts/selfplay_diversity_aerilate_lifetimes.js',build,out/'cases.json'])
    c=json.loads((out/'cases.json').read_text())
    assert c['cases']==len(c['rows']) and c['admission'] is False and c['natural_game_samples']==0
    p=seal(out,{'schema':'isolated-aerilate-lifetime-report-v1','build':binding(build),'cases':c['cases'],
        'identity_negative_controls':sum(r['identity_negative_control'] for r in c['rows']),
        'natural_game_samples':0,'admission':False,'complete_supported_domain_contract':False})
    print(json.dumps({'manifest':binding(p),'cases':c['cases'],'natural_samples':0}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();check(a.out,a.build)
