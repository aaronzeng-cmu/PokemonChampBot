"""Fail-closed one-use competence host and passive finalizer."""
from pathlib import Path
import shutil
import sys
import psutil

from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .competence_protocol import authority, load, execution_counts
from .competence_statistics import statistics
from .diverse_host import run_owned
from .experiment_design import claim
from .restricted_capability import ROOT, require
from .three_team_pilot_audit import exact_manifest, normal_exit


def args(command, proposal, sha, review, approval, out):
    return [sys.executable, '-u', str(ROOT/'scripts/selfplay_competence_campaign.py'), command,
            '--proposal', str(proposal), '--sha256', sha, '--integration', review['path'],
            '--integration-sha256', review['sha256'], '--approval', approval['path'],
            '--approval-sha256', approval['sha256'], '--out', str(out)]


def capture(proposal, sha, review, approval, out):
    m, _, _, _ = authority(proposal, sha, review, approval, out); out = Path(out)
    folder = out.parent/(out.name+'.outer')
    actual = run_owned(args('_host', proposal, sha, review, approval, out), folder,
                       dict(m['design'], wall_seconds=m['design']['wall_seconds']+120),
                       [out, out.parent/(out.name+'.host'), out.parent/(out.name+'.audit')])
    normal_exit(actual, outer=True); require(actual['normal_completion'], 'Outer failed/uncertain;never retry')
    return seal(folder, {'schema': 'competence-outer-release-v1', 'pipeline_pass': True,
        'proposal': binding(Path(proposal)), 'host': binding(out.parent/(out.name+'.host/run-manifest.json'))})


def host(proposal, sha, review, approval, out):
    m, _, _, _ = authority(proposal, sha, review, approval, out); out = Path(out)
    require(not out.exists() and psutil.virtual_memory().available >= 6*2**30
            and shutil.disk_usage(ROOT).free >= 2*m['design']['output_bytes'], 'Fresh competence resource checks required')
    claim(m); folder = out.parent/(out.name+'.host')
    actual = run_owned(args('_execute', proposal, sha, review, approval, out), folder, m['design'],
                       [out, out.parent/(out.name+'.audit')])
    normal_exit(actual, outer=True); require(actual['normal_completion'], 'Host failed/uncertain;preserve claim;never retry')
    audited = exact_manifest(out.parent/(out.name+'.audit/run-manifest.json'))
    require(audited['passed'] is True and audited['proposal'] == binding(Path(proposal))
            and audited['counts'] == execution_counts(m) and audited['verified_ppo_updates'] == 288
            and audited['verified_supervised_replays'] == 3, 'Complete automatic audit required')
    return seal(folder, {'schema': 'competence-host-release-v1', 'pipeline_pass': True,
        'proposal': binding(Path(proposal)), 'integration': review, 'approval': approval,
        'result': binding(out/'run-manifest.json'), 'audit': binding(out.parent/(out.name+'.audit/run-manifest.json'))})


def finalize(proposal, sha, root, capture_folder, out):
    m, _, _, _ = load(proposal, sha); root = Path(root).resolve(); capture_folder = Path(capture_folder).resolve()
    require(root == Path(m['canonical_output']) and capture_folder == Path(m['launch_capture_folder'])
            and Path(out).resolve() == Path(m['completion_output']), 'Wrong competence completion identity/path')
    folders = [capture_folder, root.parent/(root.name+'.outer'), root.parent/(root.name+'.host')]
    folders += [root/str(seed)/arm/'round-1/recovery-command'
                for seed in m['design']['training_seeds'] for arm in m['design']['arms']]
    for folder in folders:
        actual = archive.strict_json(folder/'command.json'); normal_exit(actual, outer=True)
        require(actual['normal_completion'] is True and type(actual['exit_code']) is int and actual['exit_code'] == 0
                and actual.get('resource_violation') is None and actual.get('error') is None
                and archive.strict_json(folder/'power-released.json')['released'] is True,
                'Incomplete execution/power/resource boundary')
    result = exact_manifest(root/'run-manifest.json'); audited = exact_manifest(root.parent/(root.name+'.audit/run-manifest.json'))
    authority(proposal, sha, result['integration'], result['approval'], root)
    for suffix in ('.outer', '.host'):
        require(exact_manifest(root.parent/(root.name+suffix)/'run-manifest.json')['pipeline_pass'] is True,
                'Missing sealed host/outer release')
    claim_row = archive.strict_json(Path(m['claim']))
    require(claim_row['run_id'] == m['run_id'] and claim_row['output'] == str(root)
            and claim_row['source_digest'] == m['source_digest'], 'Consumed claim lineage drift')
    require(result['execution_complete'] is True and audited['passed'] is True
            and result['proposal'] == audited['proposal'] == binding(Path(proposal))
            and audited['counts'] == execution_counts(m) and audited['verified_ppo_updates'] == 288
            and audited['verified_supervised_replays'] == 3, 'Final competence execution/objective floors')
    require(len(result['cases']) == 6 and {(r['seed'], r['arm']) for r in result['cases']}
            == {(s, a) for s in m['design']['training_seeds'] for a in m['design']['arms']}
            and all(r['games'] == 3072 and 48 <= r['ppo_steps'] <= 96
                    and r['supervised_steps'] == (512 if r['arm'] == 'candidate' else 0) for r in result['cases']),
            'Matched continuation allocation drift')
    report = statistics(archive.strict_json(root/'outcomes.json'), m, archive.strict_json(archive.checked(m['schedule'])))
    require(report == result['statistics'] == audited['statistics'], 'Final independently recomputed statistics mismatch')
    out = fresh_output(Path(out)); out.mkdir()
    return seal(out, {'schema': 'competence-final-completion-v1', 'pipeline_pass': True,
        'proposal': binding(Path(proposal)), 'integration': result['integration'], 'approval': result['approval'],
        'result': binding(root/'run-manifest.json'), 'audit': binding(root.parent/(root.name+'.audit/run-manifest.json')),
        'counts': audited['counts'], 'budget': m['budget'], 'verified_ppo_updates': 288,
        'verified_supervised_replays': 3, 'statistics': report, 'cases': result['cases'],
        'native_training_teams': 3, 'reference_training_teams': 32, 'competitive_strength_claim': False})
