"""Create or verify a lossless diagnostic trace archive; preserve source files."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.trace_archive import create,verify_archive,admission_preflight,measure

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    c=sub.add_parser('create');c.add_argument('--session',type=Path,required=True);c.add_argument('--out',type=Path,required=True)
    c=sub.add_parser('measure');c.add_argument('--archive',type=Path,required=True);c.add_argument('--out',type=Path,required=True)
    for name in ('verify','admission-preflight'):
        c=sub.add_parser(name);c.add_argument('--archive',type=Path,required=True)
        if name=='verify':c.add_argument('--expected-sha256')
    a=p.parse_args()
    if a.command=='create':result={'archive':str(create(a.session,a.out))}
    elif a.command=='measure':result=measure(a.archive,a.out)
    elif a.command=='admission-preflight':admission_preflight(a.archive);raise SystemExit()
    else:
        m=verify_archive(a.archive,a.expected_sha256);result={k:m[k] for k in ('games','boundaries','unique_words','plain_bytes','compressed_bytes','compressed_fraction','new_comparison_games','admission_games')}
        result['byte_integrity_verified']=True
    print(json.dumps(result))
