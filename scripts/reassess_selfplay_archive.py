"""Prepare/test a separate archival route; full execution requires its own review."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.archival_contract import freeze
from src.doubles.selfplay.archival_reassessment import benchmark, assess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation',required=True)
    prepare = sub.add_parser('freeze')
    prepare.add_argument('--out',type=Path,required=True)
    bench = sub.add_parser('benchmark')
    bench.add_argument('--contract',type=Path,required=True)
    bench.add_argument('--out',type=Path,required=True)
    full = sub.add_parser('assess')
    full.add_argument('--contract',type=Path,required=True)
    full.add_argument('--out',type=Path,required=True)
    full.add_argument('--acceptance',type=Path,required=True)
    full.add_argument('--workers',type=int,choices=(1,2),required=True)
    args = parser.parse_args()
    if args.operation == 'freeze':
        result = freeze(args.out)
    elif args.operation == 'benchmark':
        result = benchmark(args.contract,args.out)
    else:
        result = assess(args.contract,args.out,args.acceptance,args.workers)
    print(json.dumps({'result':str(result)}))


if __name__ == '__main__':
    main()
