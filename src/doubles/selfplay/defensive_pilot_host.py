"""Own each subprocess boundary of the bounded Windows development pilot."""
import os
from pathlib import Path
import shutil
import sys
import time

import psutil

from . import archival_contract as archive
from .campaign_execution import write_once
from .campaign_preparation import binding, seal
from .defensive_pilot_plan import command
from .diverse_host import storage_bytes
from .owned_host_v3 import run_owned
from .restricted_capability import ROOT, require


def owned_birth(folder):
    born = archive.strict_json(folder / 'child.json')
    process = psutil.Process(os.getppid())
    require(born['pid'] == process.pid and born['created'] == process.create_time()
            and born['job_assigned_before_work'] is True and born['os_suspended_before_job'] is True,
            'Pilot subcommand must run under its assigned v3 bootstrap')
    return process


def verify_capture(folder, result, roots, args, caps):
    inv = archive.strict_json(folder / 'invocation.json')
    require(inv['schema'] == 'owned-host-v3'
            and inv['driver'] == binding(Path(__file__).with_name('owned_host_v3.py'))
            and inv['bootstrap'] == binding(ROOT / 'scripts/owned_child_bootstrap_v2.py')
            and inv['args'] == args and inv['caps'] == caps and inv['power_held'] is True
            and inv['storage_roots'] == [str(path) for path in roots], 'Wrong pilot ownership/storage basis')
    work = archive.strict_json(folder / 'workload-exit.json')
    require(result['schema'] == 'owned-host-command-v3' and type(result['exit_code']) is int
            and result['exit_code'] == 0 and type(work['exit_code']) is int and work['exit_code'] == 0
            and work['pid'] == archive.strict_json(folder / 'workload-start.json')['pid'] and work['waited'] is True
            and result['normal_completion'] is True and result['clean_shutdown_pass'] is True
            and result['forced_cleanup'] is False and result['resource_violation'] is None
            and not any(result[key] for key in ('required_inspection_errors', 'unknown_processes',
                                                'surviving_descendants_before_cleanup', 'owned_cleanup_pids'))
            and result['post_cleanup_job_empty_confirmed'] is True and result['power_released'] is True
            and archive.strict_json(folder / 'power-released.json') == {'released': True},
            'Unverified process exit, cleanup or power hold')
    resources = archive.strict_json(folder / 'resources.json')
    final_job = resources['final_job_accounting']
    require(final_job == result['job_accounting'] and final_job['active_processes'] == 0
            and resources['samples'] and all(row['accounting_complete'] for row in resources['samples']),
            'Incomplete lifetime resource receipt')
    command_bytes = (folder / 'command.json').stat().st_size
    require(result['final_output_bytes_including_command'] == storage_bytes(roots)
            == result['storage_before_command_bytes'] + command_bytes <= caps['output_bytes'],
            'Terminal storage or command receipt did not reconcile')
    return {'command': binding(folder / 'command.json'), 'resources': binding(folder / 'resources.json'),
            'wall_seconds': result['seconds'], 'cpu_seconds': final_job['cpu_seconds'],
            'peak_sampled_tree_rss_bytes': max(r['sampled_tree_rss'] for r in resources['samples']),
            'terminal_output_bytes': result['final_output_bytes_including_command']}


def run_capture(stage, path, sha, folder, caps, roots):
    args = command(stage, path, sha)
    result = run_owned(args, folder, caps, roots, sample_seconds=.5)
    require(result['normal_completion'], f'Pilot {stage} failed. Evidence: {folder / "command.json"}')
    return verify_capture(folder, result, roots, args, caps)


def launch(plan, path, sha, root):
    require(sys.platform == 'win32' and psutil.virtual_memory().available >= 6*2**30
            and shutil.disk_usage(root).free >= 2*plan['outer_caps']['output_bytes'], 'Pilot resource checks failed')
    require({p.name for p in root.iterdir()} == {'basis'}, 'Pilot output/reservation already exists')
    process = psutil.Process()
    write_once(root / 'launcher.json', {'pid': process.pid, 'created': process.create_time(),
                                        'plan': binding(path), 'at_unix_ns': time.time_ns()})
    outer = run_capture('_controller', path, sha, root / 'outer-capture', plan['outer_caps'], [root])
    receipt = archive.manifest(root / 'controller-release/run-manifest.json')
    require(receipt['plan'] == binding(path) and receipt['passed'] is True, 'Missing controller audit release')
    return {'controller': binding(root / 'controller-release/run-manifest.json'), 'outer': outer,
            'go': receipt['development_gate_pass'] and
                  outer['wall_seconds'] <= plan['go_gates']['maximum_acceptable_outer_wall_seconds']}


def controller(plan, path, sha, root):
    bootstrap = owned_birth(root / 'outer-capture')
    reservation = archive.strict_json(root / 'launcher.json')
    launcher = bootstrap.parent()
    require(launcher is not None and reservation['pid'] == launcher.pid
            and reservation['created'] == launcher.create_time() and reservation['plan'] == binding(path),
            'Controller is detached from the reserved launch')
    folder = root / 'worker-capture'
    receipt = run_capture('_worker', path, sha, folder, plan['worker_caps'], [folder, root / 'results'])
    begin = time.perf_counter()
    result_path = root / 'results/run-manifest.json'
    result = archive.manifest(result_path)
    require(result['plan'] == binding(path) and result['passed'] is True
            and result['campaign_credit'] == result['final_family_evaluation_games'] == 0
            and result['producer_training_games'] == result['development_games'] == 576
            and result['cold_replay_games'] == 64, 'Pilot artifact or coverage check failed')
    release = root / 'controller-release'
    release.mkdir()
    return seal(release, {'schema': 'defensive-pilot-controller-v1', 'passed': True, 'plan': binding(path),
        'worker': receipt, 'result': binding(result_path), 'artifact_audit_seconds': time.perf_counter()-begin,
        'development_gate_pass': result['mechanism_gate_pass'] and result['statistics']['paired_score_gate_pass']})


def worker(plan, path, sha, root):
    from .defensive_pilot import execute, recovery_path

    owned_birth(root / 'worker-capture')

    def recover(recovery_plan, recovery_basis):
        folder = recovery_path(recovery_plan)
        capture = folder / 'recovery-command'
        return run_capture('_recover', recovery_basis, sha, capture, recovery_plan['cold_caps'],
                           [capture, folder / 'replay'])

    return execute(plan, path, recover)


def recovery(plan, path, root):
    from .defensive_pilot import recovery_path, run_recovery

    child = owned_birth(recovery_path(plan) / 'recovery-command')
    worker = child.parent()
    capture = root / 'worker-capture'
    require(worker is not None
            and archive.strict_json(capture / 'workload-start.json')['pid'] == worker.pid
            and worker.parent() is not None
            and worker.parent().pid == archive.strict_json(capture / 'child.json')['pid'],
            'Recovery is detached from the producer')
    return run_recovery(plan, path)
