"""Calibrate, execute and audit P3BZ's bounded targeting comparison."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.doubles.selfplay import archival_contract as archive, joint_target_study as study
from src.doubles.selfplay.campaign_execution import write_once
from src.doubles.selfplay.campaign_preparation import binding
from src.doubles.selfplay.defensive_pilot_host import owned_birth
from src.doubles.selfplay.owned_host_v3 import run_owned
from src.doubles.selfplay.restricted_capability import require


def launch(path, sha, plan, root):
    available = psutil.virtual_memory().available
    free = shutil.disk_usage(root).free
    require(sys.platform=='win32' and available>=plan['minimum_available_bytes'] and free>=2*plan['caps']['output_bytes'],
            f'Targeting host resource check failed: {available} free RAM, {free} free storage')
    require({p.name for p in root.iterdir()}=={'basis'}, 'Targeting output is already reserved')
    p = psutil.Process()
    write_once(root/'reservation.json', {'pid':p.pid,'created':p.create_time(),'plan':binding(path)})
    folder = root/'capture'
    result = run_owned(study.owned_args(path,sha),folder,plan['caps'],[root],sample_seconds=1.)
    require(result['normal_completion'], f'Targeting worker failure. Evidence: {folder / "command.json"}')
    receipt = study.capture_receipt(root,plan)
    release = root/'results/run-manifest.json'
    manifest = archive.manifest(release)
    require(manifest['plan']==binding(path) and manifest['final_family_games']==manifest['optimizer_steps']==0,
            'Wrong targeting result scope')
    return {'process':receipt,'result':binding(release)}


def worker(path,plan,root):
    bootstrap = owned_birth(root/'capture')
    p = bootstrap.parent()
    reserved = archive.strict_json(root/'reservation.json')
    require(p is not None and p.pid==reserved['pid'] and p.create_time()==reserved['created']
            and reserved['plan']==binding(path), 'Targeting worker escaped its reservation')
    return study.execute(path,plan,root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for stage in ('calibration','study'):
        prepare = commands.add_parser('prepare-'+stage)
        prepare.add_argument('--out',required=True,type=Path)
        if stage=='study':
            prepare.add_argument('--calibration',required=True,type=Path)
    for stage in ('run','_worker'):
        run = commands.add_parser(stage)
        run.add_argument('--plan',required=True,type=Path)
        run.add_argument('--sha256',required=True)
    audit = commands.add_parser('audit')
    audit.add_argument('--study',required=True,type=Path)
    audit.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    if args.action=='audit':
        result = study.audit(args.study.resolve(),args.out.resolve())
    elif os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        parser.error('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 for the CUDA study')
    elif args.action.startswith('prepare-'):
        result = study.prepare(args.out.resolve(),args.action.removeprefix('prepare-'),getattr(args,'calibration',None))
    else:
        path = args.plan.resolve()
        plan,root = study.load_plan(path,args.sha256)
        result = launch(path,args.sha256,plan,root) if args.action=='run' else worker(path,plan,root)
    print(result,flush=True)


if __name__=='__main__':
    main()
