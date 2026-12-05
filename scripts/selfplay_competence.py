"""P3BT competence preparation; long execution needs its own exact authority."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['diagnose', 'audit-diagnosis'])
    p.add_argument('--out', required=True)
    p.add_argument('--result')
    args = p.parse_args()
    from src.doubles.selfplay import competence_diagnosis
    if args.command == 'diagnose':
        result = competence_diagnosis.execute(args.out)
    else:
        if not args.result: p.error('--result required')
        result = competence_diagnosis.audit(args.result, args.out)
    print(result, flush=True)


if __name__ == '__main__': main()
