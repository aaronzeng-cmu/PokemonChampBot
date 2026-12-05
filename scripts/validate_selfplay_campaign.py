"""Freeze, execute and assess fresh validation against the separate accepted basis."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.production_campaign import freeze, run, assess

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='operation',required=True)
    f=sub.add_parser('freeze');f.add_argument('--out',type=Path,required=True)
    f.add_argument('--diagnostic',action='store_true');f.add_argument('--lanes',type=int,choices=(2,4));f.add_argument('--replay-schedule',type=Path)
    r=sub.add_parser('run');r.add_argument('--campaign',type=Path,required=True)
    a=sub.add_parser('assess');a.add_argument('--campaign',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    result=freeze(args.out,args.diagnostic,args.lanes,args.replay_schedule) if args.operation=='freeze' else run(args.campaign) if args.operation=='run' else assess(args.campaign,args.out)
    print(json.dumps({'result':str(result) if result else None}))
