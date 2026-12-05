"""Run P3BW's sealed, training-family branch and fitting diagnostics."""
import argparse
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]


def launch(stage, plan_path, sha, plan, root):
    import psutil

    from src.doubles.selfplay import archival_contract as archive
    from src.doubles.selfplay.campaign_execution import write_once
    from src.doubles.selfplay.campaign_preparation import binding
    from src.doubles.selfplay.defensive_pilot_host import verify_capture
    from src.doubles.selfplay.owned_host_v3 import run_owned
    from src.doubles.selfplay.restricted_capability import require

    require(sys.platform == 'win32' and psutil.virtual_memory().available >= 6*2**30
            and shutil.disk_usage(root).free >= 2*plan['caps']['output_bytes'], 'Diagnostic host resource precheck failed')
    require({p.name for p in root.iterdir()} == {'basis'}, 'Diagnostic capture is already reserved')
    parent = psutil.Process()
    write_once(root / 'reservation.json', {'pid': parent.pid, 'created': parent.create_time(), 'plan': binding(plan_path)})
    capture = root / 'capture'
    args = [sys.executable, '-u', str(Path(__file__).resolve()), f'_worker-{stage}',
            '--plan', str(plan_path), '--sha256', sha]
    result = run_owned(args, capture, plan['caps'], [root], sample_seconds=.5)
    require(result['normal_completion'], f'Diagnostic worker failed. Evidence: {capture / "command.json"}')
    receipt = verify_capture(capture, result, [root], args, plan['caps'])
    path = root / 'results/run-manifest.json'
    completed = archive.manifest(path)
    require(completed['plan'] == binding(plan_path) and completed['final_family_games'] == 0, 'Diagnostic output detached')
    return {'process': receipt, 'result': binding(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=[
        'prepare-branches', 'run-branches', '_worker-branches', 'prepare-fit', 'run-fit', '_worker-fit',
    ])
    parser.add_argument('--out', type=Path)
    parser.add_argument('--branches', type=Path)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--sha256')
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT))
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        parser.error('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before running the CUDA diagnostic')
    action, stage = args.command.rsplit('-', 1)
    if stage == 'branches':
        from src.doubles.selfplay import protect_branches as module
    else:
        from src.doubles.selfplay import protect_fitting as module
    if action == 'prepare':
        if args.out is None or stage == 'fit' and args.branches is None:
            parser.error('Give a fresh --out directory and, for fitting, the sealed --branches result manifest')
        extra = [args.branches.resolve()] if stage == 'fit' else []
        result = module.prepare(args.out.resolve(), Path(__file__).resolve(), *extra)
    else:
        if args.plan is None or args.sha256 is None:
            parser.error('Give --plan and --sha256 for the sealed diagnostic basis')
        path = args.plan.resolve()
        plan, root = module.load_plan(path, args.sha256)
        if action == 'run':
            result = launch(stage, path, args.sha256, plan, root)
        else:
            from src.doubles.selfplay import archival_contract as archive
            from src.doubles.selfplay.campaign_preparation import binding
            from src.doubles.selfplay.defensive_pilot_host import owned_birth
            from src.doubles.selfplay.restricted_capability import require

            bootstrap = owned_birth(root / 'capture')
            parent = bootstrap.parent()
            reservation = archive.strict_json(root / 'reservation.json')
            require(parent is not None and parent.pid == reservation['pid'] and parent.create_time() == reservation['created']
                    and reservation['plan'] == binding(path), 'Diagnostic is detached from its reserved v3 execution')
            result = module.execute(path, plan, root)
    print(result, flush=True)


if __name__ == '__main__':
    main()
