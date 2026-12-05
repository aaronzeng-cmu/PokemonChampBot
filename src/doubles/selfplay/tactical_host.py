"""One-use reviewed tactical execution and complete passive final release."""
from pathlib import Path
import sys
import shutil
import psutil
from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .diverse_host import run_owned
from .experiment_design import claim
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .tactical_protocol import authority, load, execution_counts
from .three_team_pilot_audit import exact_manifest, normal_exit


def arguments(command, proposal, sha, review, approval, out):
    return [sys.executable, '-u', str(ROOT/'scripts/selfplay_tactical_learning.py'), command,
        '--proposal', str(Path(proposal).resolve()), '--sha256', sha,
        '--integration', review['path'], '--integration-sha256', review['sha256'],
        '--approval', approval['path'], '--approval-sha256', approval['sha256'], '--out', str(Path(out).resolve())]


def capture(proposal, sha, review, approval, out):
    m, _, _ = authority(proposal, sha, review, approval, out); out = Path(out).resolve()
    outer = out.parent/(out.name+'.outer'); caps = dict(m['design'], wall_seconds=m['design']['wall_seconds']+120)
    r = run_owned(arguments('_host', proposal, sha, review, approval, out), outer, caps,
        [out, out.parent/(out.name+'.host'), out.parent/(out.name+'.audit')])
    require(r['normal_completion'], 'Tactical outer failed/uncertain;never retry')
    return seal(outer, {'schema': 'tactical-outer-release-v1', 'pipeline_pass': True,
        'proposal': binding(Path(proposal)), 'host': binding(out.parent/(out.name+'.host/run-manifest.json'))})


def host(proposal, sha, review, approval, out):
    m, _, _ = authority(proposal, sha, review, approval, out); out = Path(out).resolve(); c = m['design']
    require(not out.exists() and psutil.virtual_memory().available >= 6*2**30
        and shutil.disk_usage(ROOT).free >= 2*c['output_bytes'], 'Fresh tactical resource checks required')
    claim(m); folder = out.parent/(out.name+'.host')
    r = run_owned(arguments('_execute', proposal, sha, review, approval, out), folder, c,
        [out, out.parent/(out.name+'.audit')])
    require(r['normal_completion'], 'Tactical host failed;preserve consumed claim and evidence')
    v = exact_manifest(out.parent/(out.name+'.audit/run-manifest.json'))
    require(v['schema'] == 'tactical-learning-audit-v1' and v['passed'] is True and v['counts'] == execution_counts(m), 'Full tactical audit floors required')
    return seal(folder, {'schema': 'tactical-host-release-v1', 'pipeline_pass': True,
        'proposal': binding(Path(proposal)), 'integration': review, 'approval': approval,
        'result': binding(out/'run-manifest.json'), 'audit': binding(out.parent/(out.name+'.audit/run-manifest.json'))})


def finalize(proposal, sha, root, capture_folder, out):
    m, _, _ = load(proposal, sha); root = Path(root).resolve(); capture_folder = Path(capture_folder).resolve()
    require(root == Path(m['canonical_output']), 'Wrong tactical completion identity')
    for folder in [capture_folder, root.parent/(root.name+'.outer'), root.parent/(root.name+'.host')] + [
            root/str(seed)/arm/'round-1/recovery-command' for seed in m['design']['training_seeds'] for arm in m['design']['arms']]:
        c = archive.strict_json(folder/'command.json'); normal_exit(c, outer=True)
        require(c.get('resource_violation') is None and c.get('error') is None
            and archive.strict_json(folder/'power-released.json')['released'] is True, 'Incomplete tactical exit/power/resource boundary')
    result = exact_manifest(root/'run-manifest.json'); v = exact_manifest(root.parent/(root.name+'.audit/run-manifest.json'))
    for suffix in ('.host', '.outer'):
        require(exact_manifest(root.parent/(root.name+suffix)/'run-manifest.json')['pipeline_pass'] is True, 'Missing tactical host seal')
    require(result['schema'] == 'tactical-learning-result-v1' and result['execution_complete'] is True
        and v['schema'] == 'tactical-learning-audit-v1' and v['passed'] is True and v['proposal'] == result['proposal'] == binding(Path(proposal))
        and v['verified_ppo_updates'] == len(m['design']['training_seeds'])*len(m['design']['arms'])*(m['design']['games_per_seed_arm']//64)
        and v['verified_supervised_replays'] == 6 and v['counts'] == execution_counts(m), 'Final tactical floors')
    authority(proposal, sha, result['integration'], result['approval'], root)
    claim_row = archive.strict_json(Path(m['claim']))
    require(claim_row['run_id'] == m['run_id'] and claim_row['output'] == str(root)
        and claim_row['source_digest'] == m['source_digest'], 'Tactical completion claim drift')
    require(len(result['cases']) == len(m['design']['training_seeds'])*len(m['design']['arms']) and {(r['seed'], r['arm']) for r in result['cases']} == {
        (s, a) for s in m['design']['training_seeds'] for a in m['design']['arms']}
        and all(r['games'] == m['design']['games_per_seed_arm'] and m['design']['games_per_seed_arm']//64 <= r['ppo_steps'] <= 2*(m['design']['games_per_seed_arm']//64)
            and r['supervised_steps'] == (m['design']['teacher_steps'] if 'teacher' in r['arm'] else 0) for r in result['cases']), 'Tactical matched treatment budgets')
    from .tactical_statistics import statistics
    stats = statistics(archive.strict_json(root/'outcomes.json'), m, archive.strict_json(archive.checked(m['schedule'])))
    require(stats == result['statistics'] == v['statistics'], 'Final tactical statistics mismatch')
    source_guard(m); out = fresh_output(Path(out)); out.mkdir();
    return seal(out, {'schema': 'tactical-learning-final-completion-v1', 'pipeline_pass': True,
        'proposal': binding(Path(proposal)), 'integration': result['integration'], 'approval': result['approval'],
        'result': binding(root/'run-manifest.json'), 'audit': binding(root.parent/(root.name+'.audit/run-manifest.json')),
        'capture_exit': binding(capture_folder/'command.json'), 'counts': v['counts'],
        'verified_ppo_updates': v['verified_ppo_updates'], 'verified_supervised_replays': 6,
        'statistics': stats, 'cases': result['cases'], 'native_training_teams': 3, 'reference_training_teams': 32,
        'competitive_strength_claim': False})
