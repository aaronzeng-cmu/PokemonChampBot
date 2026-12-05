"""One owned P3BX study over sealed training-family states."""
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

    available = psutil.virtual_memory().available
    free = shutil.disk_usage(root).free
    require(sys.platform == 'win32' and available >= plan['minimum_available_bytes']
            and free >= 2*plan['caps']['output_bytes'], f'P3BX host resource check failed: available={available}, free={free}')
    require({p.name for p in root.iterdir()} == {'basis'}, 'P3BX capture is already reserved')
    parent = psutil.Process()
    write_once(root / 'reservation.json', {'pid': parent.pid, 'created': parent.create_time(), 'plan': binding(plan_path)})
    capture = root / 'capture'
    args = [sys.executable, '-u', str(Path(__file__).resolve()), f'_worker-{stage}',
            '--plan', str(plan_path), '--sha256', sha]
    result = run_owned(args, capture, plan['caps'], [root], sample_seconds=1.)
    require(result['normal_completion'], f'P3BX worker failed. Evidence: {capture / "command.json"}')
    receipt = verify_capture(capture, result, [root], args, plan['caps'])
    path = root / 'results/run-manifest.json'
    completed = archive.manifest(path)
    require(completed['plan'] == binding(plan_path) and completed['final_family_games'] == completed['ppo_steps'] == 0,
            'P3BX result does not bind the frozen scope')
    return {'process': receipt, 'result': binding(path)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare-labels', 'run-labels', '_worker-labels',
                                       'prepare-fit', 'run-fit', '_worker-fit'])
    p.add_argument('--out', type=Path)
    p.add_argument('--labels', type=Path)
    p.add_argument('--plan', type=Path)
    p.add_argument('--sha256')
    a = p.parse_args()
    sys.path.insert(0, str(ROOT))
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        p.error('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before running the CUDA study')
    action, stage = a.command.rsplit('-', 1)
    if stage == 'labels':
        from src.doubles.selfplay import protect_command_labels as module
    else:
        from src.doubles.selfplay import protect_command_fit as module
    if action == 'prepare':
        if a.out is None or stage == 'fit' and a.labels is None:
            p.error('Give a fresh --out and, for fitting, the sealed --labels result')
        extra = [a.labels.resolve()] if stage == 'fit' else []
        result = module.prepare(a.out.resolve(), Path(__file__).resolve(), *extra)
    else:
        if a.plan is None or a.sha256 is None:
            p.error('Give --plan and --sha256 for the sealed basis')
        path = a.plan.resolve()
        plan, root = module.load_plan(path, a.sha256)
        if action == 'run':
            result = launch(stage, path, a.sha256, plan, root)
        else:
            import psutil

            from src.doubles.selfplay import archival_contract as archive
            from src.doubles.selfplay.campaign_preparation import binding
            from src.doubles.selfplay.defensive_pilot_host import owned_birth
            from src.doubles.selfplay.restricted_capability import require

            bootstrap = owned_birth(root / 'capture')
            reserved = archive.strict_json(root / 'reservation.json')
            parent = bootstrap.parent()
            require(parent is not None and isinstance(parent, psutil.Process) and parent.pid == reserved['pid']
                    and parent.create_time() == reserved['created'] and reserved['plan'] == binding(path),
                    'P3BX worker is detached from its reserved v3 process')
            result = module.execute(path, plan, root)
    print(result, flush=True)


if __name__ == '__main__':
    main()
