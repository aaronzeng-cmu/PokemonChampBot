"""Prepare/review exact validation; execution requires separate pinned approvals.

This command never issues approval, admission or learner-scaling authority.
Use capture for an approved execution, then final-audit only after durable exit.
Launch approval fixes one run ID, canonical job/outer paths and durable one-use
claims. Create/capture accept only those paths; interrupted claims never reset.
"""
from pathlib import Path
import argparse
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.doubles.selfplay import long_campaign as L
from src.doubles.selfplay.campaign_preparation import binding


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='phase', required=True)
    prepare = sub.add_parser('prepare'); prepare.add_argument('--out', type=Path, required=True)
    for phase in ('check', 'create'):
        s = sub.add_parser(phase)
        s.add_argument('--proposal', type=Path, required=True)
        s.add_argument('--review', type=Path); s.add_argument('--review-sha256')
        s.add_argument('--launch', type=Path); s.add_argument('--launch-sha256')
        if phase == 'create': s.add_argument('--out', type=Path, required=True)
    for phase in ('capture', 'host', 'run', 'assess', 'final-audit'):
        s = sub.add_parser(phase); s.add_argument('--job', type=Path, required=True)
        if phase in ('capture', 'final-audit'): s.add_argument('--out', type=Path, required=True)
        if phase == 'final-audit': s.add_argument('--outer', type=Path, required=True)
    saved = sub.add_parser('inspect-saved')
    saved.add_argument('--benchmark', type=Path, required=True); saved.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.phase == 'prepare': result = binding(L.prepare(a.out))
    elif a.phase in ('create', 'check'):
        args = (a.proposal.resolve(), a.review.resolve() if a.review else None, a.review_sha256,
                a.launch.resolve() if a.launch else None, a.launch_sha256)
        if a.phase == 'create': result = binding(L.create(a.out, *args))
        else:
            _, _, _, approval = L.authority(*args, launch_time=True)
            L.creation_preflight(approval, a.launch_sha256)
            result = {'ready_for_exact_long_execution': True, 'run_identity': approval['run_identity'],
                      'readiness_scope': 'one fresh approved job creation; created jobs use their canonical capture',
                      'one_use_claims_required': True, 'admission': False}
    elif a.phase == 'inspect-saved': result = binding(L.inspect_saved(a.benchmark.resolve(), a.out))
    elif a.phase == 'assess': result = binding(L.assess(a.job.resolve()))
    elif a.phase == 'final-audit': result = binding(L.final_audit(a.job.resolve(), a.outer.resolve(), a.out))
    else:
        fn = {'capture': L.capture, 'host': L.host, 'run': L.controller}[a.phase]
        return 0 if (fn(a.job.resolve(), a.out) if a.phase == 'capture' else fn(a.job.resolve())) else 1
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    sys.exit(main())
