"""One hidden external launcher; requires separate exact review and human grant."""
from pathlib import Path
import argparse
import os
import sys
import time
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


def main():
    import psutil
    from src.doubles.selfplay.competence_protocol import authority
    from src.doubles.selfplay.competence_host import args
    from src.doubles.selfplay.diverse_host import run_owned
    from src.doubles.selfplay.campaign_execution import write_once
    from src.doubles.selfplay.campaign_preparation import binding, seal
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('proposal', 'sha256', 'integration', 'integration-sha256', 'approval', 'approval-sha256'): p.add_argument('--'+n, required=True)
    a = p.parse_args(); os.chdir(ROOT)
    proposal = Path(a.proposal).resolve()
    review = {'path': str(Path(a.integration).resolve()), 'sha256': a.integration_sha256}
    grant = {'path': str(Path(a.approval).resolve()), 'sha256': a.approval_sha256}
    from src.doubles.selfplay import archival_contract as archive
    raw = archive.envelope(proposal); out = Path(raw['canonical_output'])
    m, _, _, _ = authority(proposal, a.sha256, review, grant, out)
    start = Path(m['launch_capture_folder']).parent; start.mkdir(parents=True, exist_ok=True)
    require_absent = [Path(m['claim']), out, out.parent/(out.name+'.outer'), out.parent/(out.name+'.host'),
                      start/'launcher-reservation.json', start/'long-cli']
    assert not any(path.exists() for path in require_absent), 'Attempt/claim already exists;preserve without retry'
    write_once(start/'launcher-reservation.json', {'pid': os.getpid(), 'created': psutil.Process().create_time(),
        'proposal': binding(proposal), 'integration': review, 'approval': grant, 'launcher': binding(Path(__file__)),
        'at_unix_ns': time.time_ns()})
    write_once(start/'launcher.json', {'pid': os.getpid(), 'created': psutil.Process().create_time(),
        'parent_pid': os.getppid(), 'cwd': str(ROOT), 'proposal': binding(proposal)})
    actual = run_owned(args('launch', proposal, a.sha256, review, grant, out), start/'long-cli',
        dict(m['design'], wall_seconds=m['design']['wall_seconds']+300),
        [out, out.parent/(out.name+'.outer'), out.parent/(out.name+'.host'), out.parent/(out.name+'.audit')])
    write_once(start/'launcher-result.json', {'exit_code': actual['exit_code'], 'normal_completion': actual['normal_completion'],
        'at_unix_ns': time.time_ns(), 'command': binding(start/'long-cli/command.json')})
    assert actual['normal_completion'], 'Campaign failed/uncertain;no retry or partial promotion'
    seal(start/'execution-release', {'schema': 'competence-launch-capture-release-v1', 'pipeline_pass': True,
        'proposal': binding(proposal), 'integration': review, 'approval': grant,
        'result': binding(out/'run-manifest.json'), 'audit': binding(out.parent/(out.name+'.audit/run-manifest.json'))})


if __name__ == '__main__': main()
