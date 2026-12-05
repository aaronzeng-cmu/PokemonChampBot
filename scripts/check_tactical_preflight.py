from pathlib import Path
import os,sys,argparse,json
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.tactical_preflight import run
from src.doubles.selfplay.campaign_preparation import binding
p=argparse.ArgumentParser();p.add_argument('--proposal',type=Path,required=True);p.add_argument('--sha256',required=True)
p.add_argument('--calibration',type=Path,required=True);p.add_argument('--calibration-sha256',required=True);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();print(json.dumps(binding(run(a.proposal,a.sha256,a.calibration,a.calibration_sha256,a.out))))
