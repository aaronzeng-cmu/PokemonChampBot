"""Prepare or run the durable local validation host, with automatic assessment."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.execution_host import create,run_job,inspect_job

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='op',required=True)
    c=sub.add_parser('create');c.add_argument('--campaign',type=Path,required=True);c.add_argument('--out',type=Path,required=True)
    r=sub.add_parser('run');r.add_argument('--job',type=Path,required=True)
    i=sub.add_parser('inspect');i.add_argument('--job',type=Path,required=True)
    a=p.parse_args()
    if a.op=='create':print(json.dumps({'job':str(create(a.out,a.campaign))}))
    elif a.op=='inspect':print(json.dumps(inspect_job(a.job)))
    else:
        result,passed=run_job(a.job);print(json.dumps({'result':str(result),'campaign_pass':passed}));sys.exit(0 if passed else 1)
