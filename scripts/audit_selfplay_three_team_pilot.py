"""Audit one durably completed accepted PPO pilot without replaying any battles."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from pathlib import Path
import sys,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.doubles.selfplay.three_team_pilot_audit import audit
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',type=Path,required=True);p.add_argument('--sha256',required=True)
    p.add_argument('--command',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(audit(a.pilot,a.sha256,a.command,a.out))
