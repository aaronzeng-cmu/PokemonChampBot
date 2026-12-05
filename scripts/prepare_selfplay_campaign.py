"""Prepare immutable diagnostic shards; this pending revision rejects admission."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.campaign_preparation import prepare,require_admission_ready

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('freeze');f.add_argument('--out',type=Path,required=True);f.add_argument('--build',type=Path,required=True);f.add_argument('--schedule',type=Path,required=True);f.add_argument('--shard-size',type=int,default=64)
    a=sub.add_parser('admission-preflight');a.add_argument('--preparation',type=Path,required=True)
    a=p.parse_args()
    if a.command=='freeze':print(json.dumps({'preparation':str(prepare(a.out,a.build,a.schedule,a.shard_size))}))
    else:require_admission_ready(a.preparation)
