"""Learned role-control supplement; no primary training or launch authority."""
from pathlib import Path
import os,sys,argparse,json
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay import tactical_coverage_bridge as bridge
from src.doubles.selfplay.campaign_preparation import binding
p=argparse.ArgumentParser();p.add_argument('command',choices=['execute','audit']);p.add_argument('--proposal',type=Path,required=True);p.add_argument('--sha256',required=True);p.add_argument('--result',type=Path);p.add_argument('--out',type=Path,required=True)
a=p.parse_args();result=bridge.execute(a.proposal,a.sha256,a.out) if a.command=='execute' else bridge.audit(a.proposal,a.sha256,a.result,a.out)
print(json.dumps(binding(result)))
