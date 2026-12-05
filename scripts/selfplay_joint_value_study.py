"""Launch the sealed P3CA calibration, fit and cold-restored actual play."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.doubles.selfplay import archival_contract as archive, joint_value_study as study
from src.doubles.selfplay.campaign_execution import write_once
from src.doubles.selfplay.campaign_preparation import binding
from src.doubles.selfplay.defensive_pilot_host import owned_birth
from src.doubles.selfplay.owned_host_v3 import run_owned
from src.doubles.selfplay.restricted_capability import require


def launch(path,sha,plan,root):
    require(plan['launchable'],'The complete joint value forecast exceeds two hours. Use the sealed basis as the approval proposal.')
    available = psutil.virtual_memory().available
    free = shutil.disk_usage(root).free
    require(sys.platform=='win32' and available>=plan['minimum_available_bytes'] and free>=2*plan['caps']['output_bytes'],
            f'Joint value host resource check failed: {available} free RAM, {free} free storage')
    require({p.name for p in root.iterdir()}=={'basis'},'Joint value output is already reserved')
    proc = psutil.Process()
    write_once(root/'reservation.json',{'pid':proc.pid,'created':proc.create_time(),'plan':binding(path)})
    folder = root/'capture'
    result = run_owned(study.owned_args(path,sha),folder,plan['caps'],[root],sample_seconds=1.)
    require(result['normal_completion'],f'Joint value worker failure. Evidence: {folder / "command.json"}')
    receipt = study.capture_receipt(root,plan)
    release = root/'results/run-manifest.json'; m = archive.manifest(release)
    require(m['plan']==binding(path) and m['final_family_games']==m['ppo_steps']==0,'Wrong joint value result scope')
    return {'process':receipt,'result':binding(release)}


def worker(path,plan,root):
    bootstrap = owned_birth(root/'capture'); proc = bootstrap.parent()
    reserved = archive.strict_json(root/'reservation.json')
    require(proc is not None and reserved['plan']==binding(path) and reserved['pid']==proc.pid
            and reserved['created']==proc.create_time(),'Joint value worker escaped the reservation')
    return study.execute(path,plan,root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for stage in ('calibration','fit','play'):
        command = sub.add_parser('prepare-'+stage)
        command.add_argument('--out',required=True,type=Path)
        if stage!='calibration':
            command.add_argument('--calibration',required=True,type=Path)
        if stage=='play':
            command.add_argument('--fit',required=True,type=Path)
    for name in ('run','_worker'):
        command = sub.add_parser(name)
        command.add_argument('--plan',required=True,type=Path)
        command.add_argument('--sha256',required=True)
    command = sub.add_parser('audit')
    command.add_argument('--play',required=True,type=Path)
    command.add_argument('--out',required=True,type=Path)
    command = sub.add_parser('reconcile',help='Compare a repaired calibration result with a sealed earlier one')
    command.add_argument('--calibration',required=True,type=Path)
    command.add_argument('--sealed',required=True,type=Path)
    command.add_argument('--out',required=True,type=Path)
    a = parser.parse_args()
    if a.action=='audit':
        result = study.audit(a.play.resolve(),a.out.resolve())
    elif a.action=='reconcile':
        result = study.reconcile(a.calibration.resolve(),a.sealed.resolve(),a.out.resolve())
    elif os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        parser.error('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 for the CUDA study')
    elif a.action.startswith('prepare-'):
        result = study.prepare(a.out.resolve(),a.action.removeprefix('prepare-'),getattr(a,'calibration',None),getattr(a,'fit',None))
    else:
        path = a.plan.resolve(); plan,root = study.load_plan(path,a.sha256)
        result = launch(path,a.sha256,plan,root) if a.action=='run' else worker(path,plan,root)
    print(result,flush=True)


if __name__=='__main__':
    main()
