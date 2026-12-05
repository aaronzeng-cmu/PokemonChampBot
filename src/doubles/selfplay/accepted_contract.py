"""Validate the independently accepted basis for a future admission campaign.

Acceptance of source arguments is not a game certificate. Historical diagnostics
and the unchanged pending controller never become admission evidence here.
"""
from pathlib import Path

from config.regulation import REGULATION
from .closed_driver import strict_json
from .provenance import digest, file_hash

ROOT = Path(__file__).resolve().parents[3]
SPEC = ROOT / 'config/selfplay/accepted_validation_contract.json'
INPUTS = {
    'review', 'source_contract', 'future_influence', 'rare_proposal',
    'ordinary_design', 'build', 'statistical_replay_contract', 'repair_evidence',
}
REQUIREMENTS = {'full_games': 1000, 'boundaries': 100000, 'mismatches': 0,
                'unexplained_exits': 0, 'ordinary_cells': 22,
                'minimum_eligible_games_per_cell': 64}


def source_names():
    from scripts.check_selfplay_gen5 import SOURCES as general
    from scripts.check_selfplay_campaign import SOURCES as campaign
    from scripts.check_selfplay_connected_closure import SOURCES as closure
    from scripts.check_selfplay_future_influence import SOURCES as influence
    from .campaign_execution import SOURCES as execution
    from .trace_archive import SOURCES as archive
    from .archive_statistics_contract import SOURCES as statistical
    return set(general + campaign + closure + influence + execution + archive + statistical) | {
        'src/doubles/selfplay/accepted_contract.py',
        'scripts/check_selfplay_accepted_contract.py',
        'tests/selfplay/test_accepted_contract.py',
        'tests/selfplay/test_archive_statistics_contract.py',
    }


def local_file(name):
    if not isinstance(name, str) or '\\' in name or ':' in name or '..' in name.split('/'):
        raise ValueError('Relative workspace contract binding required')
    p = (ROOT / name).resolve()
    if not p.is_relative_to(ROOT) or not p.is_file():
        raise ValueError('Contract binding outside workspace or missing')
    return p


def validate_document(d):
    if digest({k:v for k,v in d.items() if k != 'manifest_sha256'}) != d.get('manifest_sha256'):
        raise ValueError('Accepted contract envelope changed')
    if (d['schema'] != 'accepted-selfplay-validation-contract-v1'
            or d['format_id'] != REGULATION.doubles_format
            or d['review_status'] != 'accepted_for_fresh_validation'
            or d['source_argument_accepted'] is not True
            or d['rare_replacement_accepted'] is not True
            or d['ordinary_null_interpretation'] != 'ideal_iid_diagnostic_only'
            or d['campaign_status'] != 'not_frozen'
            or d['training_admitted'] is not False
            or d['historical_admission_credit'] != 0
            or d['complete_admission_certificate'] is not False
            or d['requirements'] != REQUIREMENTS
            or set(d['inputs']) != INPUTS
            or set(d['sources']) != source_names()):
        raise ValueError('Accepted basis is not a completed admission certificate')
    for name, row in d['inputs'].items():
        if file_hash(local_file(row['path'])) != row['sha256']:
            raise ValueError('Accepted input changed: ' + name)
    for name, sha in d['sources'].items():
        if file_hash(local_file(name)) != sha:
            raise ValueError('Accepted implementation changed: ' + name)
    return d


def read_contract(path=SPEC):
    from scripts.audit_selfplay_admission import verify_manifest
    from .campaign_preparation import specification
    from .rare_protect_gate import assess
    from .corpus import verify_engine_manifest
    d = validate_document(strict_json(path))
    if d['inputs']['build']['sha256'] != specification()['foundation_build_sha256']:
        raise ValueError('Accepted build differs from reviewed foundation')
    build = verify_manifest(local_file(d['inputs']['build']['path']))
    verify_engine_manifest(Path(build['engine']['manifest_path']), Path(build['engine_root']))
    future = verify_manifest(local_file(d['inputs']['future_influence']['path']))
    repair = verify_manifest(local_file(d['inputs']['repair_evidence']['path']))
    if (future['inherited_partial_fields'] != 27 or future['build']['sha256'] != d['inputs']['build']['sha256']
            or repair['finding'] != 'P3ACAF-archive-statistical-source-binding'
            or repair['resolved'] is not True or repair['historical_parity'] is not True
            or repair['fresh_parity'] is not True or repair['test_failures'] != 0
            or repair['new_admission_credit'] != 0):
        raise ValueError('Required future-state or repair evidence incomplete')
    # The old proposal must still be pending and the old family still failed.
    old = assess()
    if old['gate_accepted'] or old['historical_family_pass'] or not old['replacement_evidence_ready']:
        raise ValueError('Historical proposal/verdict was promoted or lost')
    return d
