"""A separately versioned runtime certificate over the accepted two-team pool.

Historical unadmitted build/roster certificates remain unchanged. This certificate
permits adapter validation; a separate reviewed admission is required for PPO.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import shutil

from config.regulation import REGULATION
from . import archival_contract as archive
from .admission import TrainingCorpus
from .campaign_execution import runtime
from .campaign_preparation import binding, fresh_output, seal
from .closed_driver import strict_json
from .engine_validation import verify_engine_manifest
from .provenance import digest, file_hash, write_json
from .validation_sources import import_closure

ROOT = Path(__file__).resolve().parents[3]
POLICY = 'config/selfplay/restricted_runtime.json'
EXTRA = {POLICY, 'src/doubles/selfplay/restricted_capability.py',
    'src/doubles/selfplay/training_adapter.py', 'src/doubles/selfplay/restricted_collector.py',
    'scripts/prepare_selfplay_runtime.py', 'scripts/check_selfplay_runtime.py',
    'scripts/rank_selfplay_diversity.py','tests/selfplay/test_restricted_diversity.py',
    'src/doubles/selfplay/restricted_admission.py','scripts/admit_selfplay_runtime.py',
    'tests/selfplay/test_restricted_runtime.py'}
MODES = ['cts', 'ots']
OPERATIONS = ['preview', 'reset', 'legal-joint-actions', 'step', 'terminal-reward',
              'administrative-cutoff', 'owned-snapshot-restore']


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sources():
    return import_closure(ROOT, archive.source_names() | EXTRA)


def runtime_binding():
    """Pin resolved executables and injection switches, not search-path spelling.

    Pytest's Qt plugin appends PySide6 to PATH after process startup. Both native
    DLL and Node are resolved by exact verified paths; a PATH-only change must
    not invalidate that identity. Keep the full launch fingerprint as provenance.
    """
    actual = runtime()  # Also rejects Node injection and the wrong Python env.
    switches = {k:v for k,v in os.environ.items()
                if k.upper() in {'PATHEXT','CONDA_PREFIX'}
                or k.upper().startswith(('PYTHON','NODE','SELFPLAY_'))}
    return {k:actual[k] for k in ('python','python_version','node')} | {
        'inherited_switches_sha256':digest(switches), 'bound_environment_keys':sorted(switches)}


def policy():
    p = strict_json(ROOT / POLICY)
    require(p['schema'] == 'restricted-runtime-policy-v1' and p['information_modes'] == MODES
            and p['chance_mode'] == 'continuous-gen5-v1' and p['operations'] == OPERATIONS
            and p['training_admitted'] is False, 'Restricted runtime policy changed')
    return p


def evidence(p):
    row = p['verdict_acceptance']
    path = archive.checked({'path':str((ROOT/row['path']).resolve()), 'sha256':row['sha256']})
    accepted = archive.manifest(path)
    require(accepted['schema'] == 'independent-archival-verdict-review-v1'
            and accepted['accepted'] is True and accepted['validation_evidence_accepted'] is True
            and accepted['all22_gates_passed'] is True and accepted['all_output_artifacts_verified'] is True
            and accepted['all_receipt_chains_verified'] is True and accepted['training_admission_allowed'] is False
            and accepted['required_gates'] == archive.REQUIREMENTS, 'Accepted two-team verdict required')
    for name in ('report', 'audit', 'release', 'implementation_acceptance'):
        archive.checked(accepted[name])
    # Consume accepted historical evidence, rather than request another archival
    # execution with its exact old process environment. The acceptance pins the
    # entire contract; verify its artifacts, current sources and proof lineage.
    contract = archive.manifest(archive.checked(accepted['contract']))
    require(set(contract['sources']) == archive.source_names(), 'Historical source inventory changed')
    for name, sha in contract['sources'].items():
        require(file_hash(ROOT/name) == sha, 'Accepted runtime source changed: '+name)
    archive.capsule(contract, contract['sources'])
    for row in contract['original_basis_inputs'].values():
        original = archive.checked({'path':str((ROOT/row['path']).resolve()), 'sha256':row['sha256']})
        if original.suffix == '.json' and 'manifest_sha256' in strict_json(original):
            archive.manifest(original)
    for row in contract['original_source_capsule'].values():
        archive.checked(row)
    require(digest(contract['sources']) == accepted['current_source_digest_at_review'], 'Verdict source mismatch')
    assessed = archive.envelope(archive.checked(accepted['assessment']))
    require(assessed['validation_pass'] is True and assessed['failure_reasons'] == []
            and assessed['historical_execution_games'] == accepted['historical_games'] == 6144
            and assessed['archival_validation_boundaries'] == accepted['boundaries'] == 156311
            and accepted['shards'] == 384 and assessed['original_failed_verdict_preserved'] is True,
            'Accepted complete validation counts/verdict required')
    build_path = archive.checked(accepted['build'])
    build = archive.manifest(build_path)
    require(build['artifacts']['cohort.json'] == accepted['cohort'], 'Accepted cohort mismatch')
    verify_engine_manifest(Path(build['engine']['manifest_path']), Path(build['engine_root']))
    recipe = strict_json(ROOT/p['corpus_recipe'])
    corpus = TrainingCorpus(ROOT/recipe['corpus'], recipe['corpus_sha256'], build['engine']['tree_sha256'])
    cohort = strict_json(archive.checked(accepted['cohort']))
    require(len(cohort['teams']) == len(accepted['reviewed_teams']) == 2, 'Exact two-team pool required')
    teams = []
    for original, expected in zip(cohort['teams'], accepted['reviewed_teams'], strict=True):
        team_id = expected['semantic_team_id']
        actual = corpus.binding(team_id)
        require(actual == expected and actual['split'] == 'train'
                and corpus.runtime_team(team_id) == original['runtime'], 'Source team/runtime/corpus differs from review')
        teams.append(actual)
    return path, accepted, contract, build, corpus, teams


def prepare(out):
    out = fresh_output(out)
    p = policy()
    path, accepted, historical, build, corpus, teams = evidence(p)
    out.mkdir()
    names = sources()
    hashes = {name:file_hash(ROOT/name) for name in sorted(names)}
    for name in names:
        target = out/'source'/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT/name, target)
    return seal(out, {'schema':'restricted-native-runtime-capability-v1',
        'format_id':REGULATION.doubles_format, 'policy':p, 'sources':hashes, 'source_digest':digest(hashes),
        'runtime':runtime_binding(), 'launch_runtime':runtime(),
        'verdict_acceptance':binding(path), 'assessment':accepted['assessment'],
        'build':accepted['build'], 'cohort':accepted['cohort'], 'engine':build['engine'],
        'corpus':binding(corpus.path), 'teams':teams, 'opponent_pool_sha256':digest(sorted(t['semantic_team_id'] for t in teams)),
        'historical_contract':accepted['contract'], 'proof_inputs':historical['original_basis_inputs'],
        'original_sources':historical['original_sources'], 'original_source_capsule':historical['original_source_capsule'],
        'requirements':accepted['required_gates'], 'information_modes':MODES, 'operations':OPERATIONS,
        'chance_mode':'continuous-gen5-v1', 'adapter_validation_allowed':True,
        'integration_review_accepted':False, 'training_admitted':False, 'native_training_teams_admitted':0,
        'complete_admission_certificate':False, 'strength':'unmeasured'})


class RestrictedCapability:
    """Validate once on load, then pin loaded assets and recheck mutable inputs.

    No persistent verification cache. Each instance verifies the current source
    closure, native bytes, corpus, engine and accepted proof bindings. Transitions
    use the loaded immutable pool; resets also rehash the corpus. The small exact
    certificate is rechecked before every mutating operation.
    """
    def __init__(self, path, expected_sha256):
        self._path = Path(path).resolve()
        self._sha256 = expected_sha256
        require(file_hash(self.path) == expected_sha256, 'Capability hash changed')
        m = archive.manifest(self.path)
        require(m['schema'] == 'restricted-native-runtime-capability-v1'
                and m['format_id'] == REGULATION.doubles_format and m['policy'] == policy()
                and m['information_modes'] == MODES and m['operations'] == OPERATIONS
                and m['chance_mode'] == 'continuous-gen5-v1' and m['adapter_validation_allowed'] is True
                and m['training_admitted'] is False and m['integration_review_accepted'] is False
                and m['native_training_teams_admitted'] == 0 and m['complete_admission_certificate'] is False
                and m['requirements'] == archive.REQUIREMENTS and m['runtime'] == runtime_binding(), 'Restricted capability scope changed')
        require(set(m['sources']) == sources() and digest(m['sources']) == m['source_digest'], 'Capability source inventory changed')
        for name, sha in m['sources'].items():
            require(file_hash(ROOT/name) == sha, 'Runtime source changed: '+name)
        archive.capsule(m, m['sources'])
        path, accepted, historical, build, corpus, teams = evidence(m['policy'])
        require(m['verdict_acceptance'] == binding(path) and m['assessment'] == accepted['assessment']
                and m['build'] == accepted['build'] and m['cohort'] == accepted['cohort']
                and m['engine'] == build['engine'] and m['corpus'] == binding(corpus.path)
                and m['teams'] == teams and m['proof_inputs'] == historical['original_basis_inputs']
                and m['original_sources'] == historical['original_sources']
                and m['original_source_capsule'] == historical['original_source_capsule']
                and m['historical_contract'] == accepted['contract'], 'Capability evidence/pool binding changed')
        ids = tuple(t['semantic_team_id'] for t in teams)
        require(m['opponent_pool_sha256'] == digest(sorted(ids)), 'Opponent pool changed')
        self._document = copy.deepcopy(m)
        self._corpus = corpus
        self._team_ids = ids
        self._build_path = Path(m['build']['path'])

    @property
    def path(self):
        return self._path

    @property
    def sha256(self):
        return self._sha256

    @property
    def team_ids(self):
        return self._team_ids

    @property
    def build_path(self):
        return self._build_path

    def guard(self):
        require(file_hash(self.path) == self.sha256, 'Capability changed during runtime')

    def validate_reset(self, team_ids, mode, opponent_pool=None):
        self.guard()
        require(type(team_ids) is list and len(team_ids) == 2
                and all(type(t) is str and t in self.team_ids for t in team_ids), 'Only exact certified team IDs may reset')
        require(type(mode) is str and mode in MODES, 'Only certified CTS/OTS modes may reset')
        if opponent_pool is not None:
            require(type(opponent_pool) is list and len(opponent_pool) == 2
                    and sorted(opponent_pool) == sorted(self.team_ids), 'Only the reviewed opponent pool is supported')
        require(binding(self._corpus.path) == self._document['corpus'], 'Training corpus changed during runtime')
        return tuple(self.team_ids.index(t) for t in team_ids)

    def require_training(self,admission=None):
        self.guard()
        from .restricted_admission import RestrictedAdmission
        require(type(admission) is RestrictedAdmission,
                'Restricted adapter integration review and explicit two-team admission are required')
        admission.guard(self)
