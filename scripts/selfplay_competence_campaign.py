"""Competence package CLI; preparation/validation are separate from launch."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['collect-teacher', 'compare-actors', 'prepare', 'diagnostic', 'audit-diagnostic',
        'launch', '_host', '_execute', '_recover', 'audit', 'finalize'])
    for name in ('out', 'proposal', 'sha256', 'dataset', 'decision', 'run-id', 'result', 'root', 'saved',
                 'integration', 'integration-sha256', 'approval', 'approval-sha256', 'capture-folder'):
        p.add_argument('--'+name)
    p.add_argument('--diagnostic', action='store_true'); a = p.parse_args()
    def need(*keys):
        for key in keys:
            if getattr(a, key.replace('-', '_')) is None: p.error('--'+key+' required')
    need('out')
    def pin(name):
        need(name, name+'-sha256')
        return {'path': str(Path(getattr(a, name)).resolve()), 'sha256': getattr(a, name+'_sha256')}
    if a.command == 'collect-teacher':
        from src.doubles.selfplay.competence_supervision import build_dataset
        result = build_dataset(a.out)
    elif a.command == 'compare-actors':
        need('result')
        from src.doubles.selfplay.competence_actor_comparison import execute
        result = execute(a.result, a.out)
    elif a.command == 'prepare':
        need('dataset', 'decision', 'run-id')
        from src.doubles.selfplay.competence_protocol import prepare
        result = prepare(a.out, a.run_id, a.dataset, a.decision)
    else:
        need('proposal', 'sha256')
        if a.command in ('diagnostic', 'audit-diagnostic'):
            from src.doubles.selfplay import competence_diagnostic as module
            if a.command == 'diagnostic': result = module.execute(a.proposal, a.sha256, a.out)
            else:
                need('result'); result = module.audit(a.proposal, a.sha256, a.result, a.out)
        elif a.command in ('launch', '_host', 'finalize'):
            from src.doubles.selfplay import competence_host as module
            if a.command == 'finalize':
                need('root', 'capture-folder'); result = module.finalize(a.proposal, a.sha256, a.root, a.capture_folder, a.out)
            else:
                result = (module.capture if a.command == 'launch' else module.host)(
                    a.proposal, a.sha256, pin('integration'), pin('approval'), a.out)
        else:
            from src.doubles.selfplay import competence_campaign as module
            if a.command == '_recover':
                need('root', 'saved')
                result = module.recovery(a.proposal, a.sha256, None if a.diagnostic else pin('integration'),
                    None if a.diagnostic else pin('approval'), a.root, a.saved, a.out, diagnostic=a.diagnostic)
            elif a.command == 'audit':
                need('result'); result = module.audit(a.proposal, a.sha256, a.result, a.out)
            else:
                result = module.execute(a.proposal, a.sha256, pin('integration'), pin('approval'), a.out)
                result = module.audit(a.proposal, a.sha256, result, str(Path(a.out).parent/(Path(a.out).name+'.audit')))
    print(result, flush=True)


if __name__ == '__main__': main()
