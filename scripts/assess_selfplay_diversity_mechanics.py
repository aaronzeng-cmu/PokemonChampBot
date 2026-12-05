"""Recompute natural mechanic samples and their prospective diagnostic verdict."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.diversity_mechanics_statistics import sample,evaluate,DESIGN
from src.doubles.selfplay.provenance import file_hash,write_json,digest
from src.doubles.selfplay.campaign_preparation import binding,seal

def assess(run,out):
    if out.exists() or not out.resolve().is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    m=verify_manifest(run);b=verify_manifest(Path(m['build']['path']))
    if file_hash(Path(m['build']['path']))!=m['build']['sha256'] or m['errors'] or m['native_training_teams_admitted']:
        raise ValueError('Only intact passing unadmitted collection runs can be assessed')
    s=json.loads(Path(m['artifacts']['schedule.json']['path']).read_text())
    if s.get('origin_kind')!='prospective-diagnostic' or s.get('certification') is not True:raise ValueError('Frozen natural diagnostic sampling scope required')
    ids={r['id']:r['numeric_id'] for r in json.loads(Path(b['artifacts']['dex.json']['path']).read_text())['abilities']}
    out.mkdir(parents=True);samples=[]
    with Path(m['artifacts']['reference.jsonl']['path']).open(encoding='utf-8') as f:
        for row,line in zip(s['games'],f,strict=True):
            g=json.loads(line)
            if g['id']!=row['id']:raise ValueError('Schedule/reference identity changed')
            samples.append(sample(g,row,ids))
    result=evaluate(samples)
    if result['games']!=m['counts']['complete_games'] or result['boundaries']!=m['counts']['boundaries']:raise ValueError('Incomplete sample reconciliation')
    write_json(out/'samples.json',samples);write_json(out/'statistics.json',result)
    p=seal(out,{'schema':'three-team-mechanic-assessment-v1','run':binding(run),'build':m['build'],'design':binding(DESIGN),
        'samples_sha256':digest(samples),'collection_integrity_pass':True,'extension_validation_pass':result['extension_validation_pass'],
        'historical_validation_credit':False,'admission':False,'complete_supported_domain_contract':False,'strength':'unmeasured'})
    print(json.dumps({'manifest':binding(p),'statistics':result},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();assess(a.run,a.out)
