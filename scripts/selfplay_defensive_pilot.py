"""Development-only self-play diagnosis and v3-hosted tactical pilot."""
import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['diagnose', 'prepare', 'launch', '_controller', '_worker', '_recover'])
    parser.add_argument('--out', type=Path)
    parser.add_argument('--diagnosis', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        parser.error('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before running the CUDA pilot')
    if args.command in ('diagnose', 'prepare'):
        if args.out is None:
            parser.error('--out is required for diagnosis and preparation')
        if args.command == 'diagnose':
            from src.doubles.selfplay.defensive_evidence import diagnose

            result = diagnose(args.out)
        else:
            if args.diagnosis is None:
                parser.error('--diagnosis is required for preparation')
            from src.doubles.selfplay.defensive_pilot_plan import prepare

            result = prepare(args.out, args.diagnosis)
    else:
        if args.plan is None or args.sha256 is None:
            parser.error('--plan and --sha256 are required for pilot execution')
        from src.doubles.selfplay import defensive_pilot_host as host
        from src.doubles.selfplay.defensive_pilot_plan import load_plan

        path = args.plan.resolve()
        plan, root = load_plan(path, args.sha256)
        if args.command == '_recover':
            result = host.recovery(plan, path, root)
        else:
            stage = {'launch': host.launch, '_controller': host.controller, '_worker': host.worker}
            result = stage[args.command](plan, path, args.sha256, root)
    print(result, flush=True)


if __name__ == '__main__':
    main()
