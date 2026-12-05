"""Prepare/diagnose the admitted three-team learner; separately gate bounded PPO."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.doubles.selfplay import three_team_learner as plan
from src.doubles.selfplay import three_team_learner_diagnostic as diagnostic
from src.doubles.selfplay import three_team_learner_pilot as pilot


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','diagnostic','resume-diagnostic','pilot','resume-pilot'])
    p.add_argument('--out',type=Path,required=True)
    for name in ('plan','diagnostic','review','checkpoint','contract','pilot-root'):
        p.add_argument('--'+name,type=Path)
    for name in ('sha256','diagnostic-sha256','review-sha256','checkpoint-sha256'):p.add_argument('--'+name)
    a=p.parse_args()
    if a.mode!='prepare' and not (a.plan and a.sha256):p.error('Exact --plan and --sha256 required')
    if a.mode in ('pilot','resume-pilot') and not all((a.diagnostic,a.diagnostic_sha256,a.review,a.review_sha256)):
        p.error('Exact independent learner review and diagnostic pins required')
    if a.mode.startswith('resume-') and not all((a.checkpoint,a.checkpoint_sha256,a.contract)):
        p.error('Exact checkpoint and contract required')
    if a.mode=='prepare':result=plan.prepare(a.out)
    elif a.mode=='diagnostic':result=diagnostic.run(a.out,a.plan,a.sha256)
    elif a.mode=='resume-diagnostic':result=diagnostic.resume(a.out,a.plan,a.sha256,a.checkpoint,a.checkpoint_sha256,a.contract)
    elif a.mode=='pilot':result=pilot.run(a.out,a.plan,a.sha256,a.diagnostic,a.diagnostic_sha256,a.review,a.review_sha256)
    else:
        if not a.pilot_root:p.error('--pilot-root required')
        result=pilot.resume(a.out,a.plan,a.sha256,a.diagnostic,a.diagnostic_sha256,a.review,a.review_sha256,
            a.pilot_root,a.checkpoint,a.checkpoint_sha256,a.contract)
    print(result)

if __name__=='__main__':main()
