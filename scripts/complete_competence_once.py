"""Passive completion exactly once, after all durable automatic execution gates."""
from pathlib import Path
import argparse
import os
import sys
import time
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


def main():
    from src.doubles.selfplay import archival_contract as archive
    from src.doubles.selfplay.campaign_execution import write_once
    from src.doubles.selfplay.campaign_preparation import binding
    from src.doubles.selfplay.competence_protocol import load
    from src.doubles.selfplay.diverse_host import run_owned
    from src.doubles.selfplay.three_team_pilot_audit import normal_exit, exact_manifest
    import psutil
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--proposal', required=True); p.add_argument('--sha256', required=True)
    a = p.parse_args(); os.chdir(ROOT); m, _, _, _ = load(a.proposal, a.sha256)
    root = Path(m['canonical_output']); start = Path(m['launch_capture_folder']).parent; out = Path(m['completion_output'])
    folders = [start/'long-cli', root.parent/(root.name+'.outer'), root.parent/(root.name+'.host')]
    folders += [root/str(s)/arm/'round-1/recovery-command' for s in m['design']['training_seeds'] for arm in m['design']['arms']]
    for folder in folders:
        actual = archive.strict_json(folder/'command.json'); normal_exit(actual, outer=True)
        assert actual['normal_completion'] and archive.strict_json(folder/'power-released.json')['released']
    assert archive.strict_json(start/'launcher-result.json')['normal_completion'] is True
    assert exact_manifest(root.parent/(root.name+'.audit/run-manifest.json'))['passed'] is True
    assert not any(x.exists() for x in [start/'completion-reservation.json', start/'finalization-cli', out]), 'Completion attempt exists;never repeat'
    write_once(start/'completion-reservation.json', {'pid': os.getpid(), 'created': psutil.Process().create_time(),
        'proposal': binding(Path(a.proposal)), 'helper': binding(Path(__file__)), 'at_unix_ns': time.time_ns()})
    args = [sys.executable, '-u', str(ROOT/'scripts/selfplay_competence_campaign.py'), 'finalize',
        '--proposal', a.proposal, '--sha256', a.sha256, '--root', str(root),
        '--capture-folder', str(start/'long-cli'), '--out', str(out)]
    actual = run_owned(args, start/'finalization-cli', {'wall_seconds': 1200, 'cpu_seconds': 2400,
        'rss_bytes': 8*2**30, 'output_bytes': 2*2**30}, [out])
    write_once(start/'completion-result.json', {'exit_code': actual['exit_code'], 'normal_completion': actual['normal_completion'],
        'command': binding(start/'finalization-cli/command.json'),
        'final_release': binding(out/'run-manifest.json') if (out/'run-manifest.json').exists() else None})
    assert actual['normal_completion'] and exact_manifest(out/'run-manifest.json')['pipeline_pass'] is True


if __name__ == '__main__': main()
