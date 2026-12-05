"""Prepare, diagnose, review-gate, run, recover and audit the versioned experiment."""
from pathlib import Path
import argparse
import sys
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['prepare', 'cohort', 'diagnostic', 'diagnostic-recover', 'launch', '_host', '_execute', 'recover', 'audit'])
    for name in ('out', 'proposal', 'review', 'config', 'cohort', 'root', 'checkpoint', 'contract', 'result'):
        p.add_argument('--'+name, type=Path)
    for name in ('sha256', 'review-sha256', 'cohort-sha256', 'checkpoint-sha256', 'run-id'):
        p.add_argument('--'+name)
    a = p.parse_args()
    if a.mode == 'prepare':
        from src.doubles.selfplay.experiment_design import prepare
        result = prepare(a.config, a.out, a.run_id)
    elif a.mode == 'cohort':
        from src.doubles.selfplay.experiment_design import load
        from src.doubles.selfplay.reference_cohort import prepare
        m = load(a.proposal, a.sha256); result = prepare(a.out, m['sources'])
    elif a.mode == 'diagnostic':
        from src.doubles.selfplay.experiment_diagnostic import run
        result = run(a.proposal, a.sha256, a.cohort, a.cohort_sha256, a.out)
    elif a.mode == 'diagnostic-recover':
        from src.doubles.selfplay.experiment_diagnostic import recovery
        result = recovery(a.out, a.proposal, a.sha256, a.checkpoint, a.checkpoint_sha256, a.contract)
    elif a.mode == 'launch':
        from src.doubles.selfplay.experiment_host import capture
        result = capture(a.proposal, a.sha256, a.review, a.review_sha256, a.out)
    elif a.mode == '_host':
        from src.doubles.selfplay.experiment_host import host_entry
        result = host_entry(a.proposal, a.sha256, a.review, a.review_sha256, a.out)
    elif a.mode == '_execute':
        from src.doubles.selfplay.learning_experiment import execute, audit
        result = execute(a.proposal, a.sha256, a.review, a.review_sha256, a.out, already_claimed=True)
        audit(a.proposal, a.sha256, result, a.out.parent/(a.out.name+'.audit'))
    elif a.mode == 'recover':
        from src.doubles.selfplay.learning_experiment import recover
        result = recover(a.out, a.proposal, a.sha256, a.review, a.review_sha256, a.root,
            a.checkpoint, a.checkpoint_sha256, a.contract)
    else:
        from src.doubles.selfplay.learning_experiment import audit
        result = audit(a.proposal, a.sha256, a.result, a.out)
    print(result)


if __name__ == '__main__': main()
