"""Verify the accepted source basis; never count historical diagnostics as admission."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.accepted_contract import SPEC as LEGACY
from src.doubles.selfplay.reviewed_validation import readiness,SPEC
from src.doubles.selfplay.campaign_preparation import fresh_output,binding
from src.doubles.selfplay.provenance import digest,write_json

def check(out):
    out=fresh_output(out);status=readiness();out.mkdir(parents=True)
    result={'schema':'production-validation-readiness-v2','historical_contract':binding(LEGACY),
        **status,'campaign_status':'not_frozen',
        'complete_admission_certificate':False,'native_training_teams_admitted':0,
        'admission_games':0,'admission_boundaries':0,
        'artifacts':{'historical-contract.json':binding(LEGACY),
            **({'current-basis.json':binding(SPEC)} if SPEC.exists() else {})}}
    write_json(out/'run-manifest.json',{**result,'manifest_sha256':digest(result)})
    print(json.dumps({k:v for k,v in result.items() if k!='artifacts'}))
    return out/'run-manifest.json'

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    check(p.parse_args().out)
