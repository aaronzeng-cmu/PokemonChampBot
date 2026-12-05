"""Execute/resume frozen diagnostic shards with a durable failure-preserving journal."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.campaign_execution import create,run,status,reconcile,admission_preflight,inspect
from src.doubles.selfplay.campaign_preparation import fresh_output
from src.doubles.selfplay.provenance import write_json,digest

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('create');c.add_argument('--preparation',type=Path,required=True);c.add_argument('--out',type=Path,required=True)
    r=sub.add_parser('run');r.add_argument('--session',type=Path,required=True);r.add_argument('--shard',type=int,required=True)
    for name in ('status','inspect','reconcile','admission-preflight'):
        c=sub.add_parser(name);c.add_argument('--session',type=Path,required=True)
        if name=='status':c.add_argument('--out',type=Path)
    a=p.parse_args()
    if a.command=='create':result={'session':str(create(a.out,a.preparation))}
    elif a.command=='run':result=run(a.session,a.shard)
    elif a.command=='reconcile':result=reconcile(a.session)
    elif a.command=='inspect':result=inspect(a.session)
    elif a.command=='admission-preflight':admission_preflight(a.session);return
    else:
        out=fresh_output(a.out) if a.out else None
        result=status(a.session)
        if out:
            out.mkdir();write_json(out/'run-manifest.json',{**result,'manifest_sha256':digest(result)})
    print(json.dumps(result))
    if result.get('outcome')=='failed':raise SystemExit(1)

if __name__=='__main__':main()
