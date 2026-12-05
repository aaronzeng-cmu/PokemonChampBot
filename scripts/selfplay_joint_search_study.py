"""Launch the sealed P3CD scheduled actor-visible search calibration and paired play."""
import argparse
import os
from pathlib import Path
import shutil
import sys

import psutil

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from src.doubles.selfplay import archival_contract as archive, joint_search_study as study
from src.doubles.selfplay.campaign_execution import write_once
from src.doubles.selfplay.campaign_preparation import binding
from src.doubles.selfplay.defensive_pilot_host import owned_birth
from src.doubles.selfplay.owned_host_v3 import run_owned
from src.doubles.selfplay.restricted_capability import require


def launch(path,sha,plan,root):
    require(plan['launchable'],'The complete search forecast exceeds two hours. Use the sealed basis as the approval proposal.')
    available = psutil.virtual_memory().available
    free = shutil.disk_usage(root).free
    require(sys.platform=='win32' and available>=plan['minimum_available_bytes'] and free>=2*plan['caps']['output_bytes'],
            f'Search host resource check failed: {available} free RAM, {free} free storage')
    require({p.name for p in root.iterdir()}=={'basis'},'Search output is already reserved')
    proc = psutil.Process()
    write_once(root/'reservation.json',{'pid':proc.pid,'created':proc.create_time(),'plan':binding(path)})
    folder = root/'capture'
    result = run_owned(study.owned_args(path,sha),folder,plan['caps'],[root],sample_seconds=1.)
    require(result['normal_completion'],f'Search worker failure. Evidence: {folder / "command.json"}')
    receipt = study.capture_receipt(root,plan)
    release = root/'results/run-manifest.json'; m = archive.manifest(release)
    require(m['plan']==binding(path) and m['final_family_games']==m['ppo_steps']==0,'Wrong search result scope')
    return {'process':receipt,'result':binding(release)}


def worker(path,plan,root):
    bootstrap = owned_birth(root/'capture'); proc = bootstrap.parent()
    reserved = archive.strict_json(root/'reservation.json')
    require(proc is not None and reserved['plan']==binding(path) and reserved['pid']==proc.pid
            and reserved['created']==proc.create_time(),'Search worker escaped the reservation')
    return study.execute(path,plan,root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    command = sub.add_parser('prepare-calibration')
    command.add_argument('--out',required=True,type=Path)
    command = sub.add_parser('prepare-play')
    command.add_argument('--out',required=True,type=Path)
    command.add_argument('--calibration',required=True,type=Path)
    for name in ('run','_worker'):
        command = sub.add_parser(name)
        command.add_argument('--plan',required=True,type=Path)
        command.add_argument('--sha256',required=True)
    command = sub.add_parser('audit')
    command.add_argument('--play',required=True,type=Path)
    command.add_argument('--out',required=True,type=Path)
    command = sub.add_parser('close',help='Passively close a play run that stored every panel but failed while summarizing')
    command.add_argument('--play',required=True,type=Path)
    command.add_argument('--archived',required=True,type=Path)
    command.add_argument('--out',required=True,type=Path)
    a = parser.parse_args()
    if a.action=='audit':
        result = study.audit(a.play.resolve(),a.out.resolve())
    elif a.action=='close':
        result = study.close_play(a.play.resolve(),a.out.resolve(),a.archived.resolve())
    elif os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':
        parser.error('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 for the CUDA study')
    elif a.action=='prepare-calibration':
        result = study.prepare(a.out.resolve(),'calibration')
    elif a.action=='prepare-play':
        result = study.prepare(a.out.resolve(),'play',a.calibration.resolve())
    else:
        path = a.plan.resolve(); plan,root = study.load_plan(path,a.sha256)
        result = launch(path,a.sha256,plan,root) if a.action=='run' else worker(path,plan,root)
    print(result,flush=True)


if __name__=='__main__':
    main()
