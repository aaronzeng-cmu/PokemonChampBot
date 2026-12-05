"""Prepare/check a separate reference cohort; run only with exact fresh authority."""
from pathlib import Path
import argparse
import json
import os
import sys
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.campaign_preparation import binding
from src.doubles.selfplay import diverse_design as design


def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','diagnostic','audit-diagnostic',
        'launch','_host','_execute','_recover','audit'])
    p.add_argument('--proposal',type=Path);p.add_argument('--sha256');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--run-id');p.add_argument('--integration',type=Path);p.add_argument('--integration-sha256')
    p.add_argument('--approval',type=Path);p.add_argument('--approval-sha256');p.add_argument('--root',type=Path)
    p.add_argument('--saved',type=Path);p.add_argument('--result',type=Path);p.add_argument('--diagnostic',action='store_true')
    a=p.parse_args();integration={'path':str(a.integration.resolve()),'sha256':a.integration_sha256} if a.integration else None
    approval={'path':str(a.approval.resolve()),'sha256':a.approval_sha256} if a.approval else None
    if a.command=='prepare':result=design.prepare(a.out,a.run_id)
    elif a.command in ('diagnostic','audit-diagnostic'):
        from src.doubles.selfplay import diverse_diagnostic as d
        result=d.execute(a.proposal,a.sha256,a.out) if a.command=='diagnostic' else d.audit(a.proposal,a.sha256,a.result,a.out)
    elif a.command in ('launch','_host'):
        from src.doubles.selfplay import diverse_host as h
        result=(h.capture if a.command=='launch' else h.launch)(a.proposal,a.sha256,integration,approval,a.out)
    else:
        from src.doubles.selfplay import diverse_campaign as campaign
        if a.command=='_execute':
            result=campaign.execute(a.proposal,a.sha256,integration,approval,a.out)
            campaign.audit(a.proposal,a.sha256,result,a.out.parent/(a.out.name+'.audit'))
        elif a.command=='audit':result=campaign.audit(a.proposal,a.sha256,a.result,a.out)
        else:result=campaign.recovery(a.proposal,a.sha256,integration,approval,a.root,a.saved,a.out,diagnostic=a.diagnostic)
    print(json.dumps(binding(result)))


if __name__=='__main__':main()
