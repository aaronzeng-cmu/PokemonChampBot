"""Separately versioned exact-three-team adapter authority; never auto-admits.

Consume the independently accepted closed verdict. Do not re-enter its host or
require its old PATH for read-only evidence inspection. Current battle execution
pins resolved executables and injection switches with the existing runtime ABI.
"""
import copy
from pathlib import Path
import shutil

from config.regulation import REGULATION
from . import archival_contract as archive
from .admission import TrainingCorpus
from .campaign_execution import runtime
from .campaign_preparation import binding, fresh_output, seal
from .closed_driver import strict_json
from .diversity_coverage_execution import source_guard
from .engine_validation import verify_engine_manifest
from .provenance import digest, file_hash
from .restricted_capability import MODES, OPERATIONS, RestrictedCapability, require, runtime_binding
from .validation_sources import import_closure

ROOT = Path(__file__).resolve().parents[3]
POLICY = 'config/selfplay/three_team_runtime.json'
ACCEPTANCE_SHA = '37b5915cadf6ada41695aac94166d35ac8a34514e9efc57c8e2b31af6e57baff'
RELEASE_SHA = '81cad255d044d4e02e458983119da52c621f9f33492eff7627e1673b26e4b474'
SCHEMA = 'restricted-three-team-native-runtime-capability-v1'
EXTRA = {POLICY, 'src/doubles/selfplay/three_team_capability.py',
    'src/doubles/selfplay/three_team_adapter.py', 'src/doubles/selfplay/three_team_admission.py',
    'scripts/prepare_selfplay_three_team_runtime.py', 'scripts/check_selfplay_three_team_runtime.py',
    'scripts/admit_selfplay_three_team_runtime.py', 'tests/selfplay/test_three_team_runtime.py'}


def policy():
    p = strict_json(ROOT/POLICY)
    expected = {'schema':'restricted-three-team-runtime-policy-v1',
        'origin':'Project exact-pool adapter defaults; not disclosed author settings',
        'verdict_acceptance':{'path':'tmp/p3bf-independent-review-01/acceptance/run-manifest.json','sha256':ACCEPTANCE_SHA},
        'archival_release':{'path':'tmp/selfplay-p3bf-archival-final-release-01/run-manifest.json','sha256':RELEASE_SHA},
        'corpus_recipe':'config/selfplay/p3b.json','information_modes':MODES,
        'chance_mode':'continuous-gen5-v1','operations':OPERATIONS,'training_admitted':False,
        'learner_scaling_allowed':False,'strength':'unmeasured'}
    require(digest(p) == digest(expected), 'Three-team policy changed')
    return p


def evidence(p):
    def pinned(row):
        return archive.checked({'path':str((ROOT/row['path']).resolve()),'sha256':row['sha256']})
    accepted_path = pinned(p['verdict_acceptance'])
    accepted = archive.manifest(accepted_path)
    release_path = pinned(p['archival_release'])
    release = archive.manifest(release_path)
    require(accepted['schema'] == 'independent-exact-three-team-final-verdict-review-v1'
        and all(accepted[k] is True for k in ('accepted','archival_finalization_accepted',
            'independent_final_verdict_review_completed','validation_evidence_accepted',
            'all22_historical_gates_passed','highhorsepower_gates_passed','all9_interaction_floors_passed',
            'all_receipt_chains_verified','all_host_artifacts_verified'))
        and all(accepted[k] is False for k in ('training_admission_allowed','third_team_admitted',
            'learner_scaling_allowed','complete_admission_certificate')),
        'Independent exact three-team verdict required')
    require(release['schema'] == 'independently-reviewed-closed-campaign-archival-final-release-v1'
        and release['archival_finalization_complete'] is True
        and release['independent_final_verdict_review_required'] is False
        and release['independent_verdict_acceptance'] == binding(accepted_path), 'Accepted archival release required')
    shared = ('run_identity','proposal','source_acceptance','launch_acceptance','source_digest','build',
        'requirements','source_obligations_sha256','reviewed_pool','all_source_obligations_accepted',
        'final_audit','independent_audit','controls','failed_finalizer','blocked_milestone','procedure',
        'audit_implementation','finalization_implementation','report','games','boundaries','shards')
    require(all(release[k] == accepted[k] for k in shared), 'Archival release lineage differs')
    for name in ('source_acceptance','launch_acceptance','final_audit','independent_audit','controls',
                 'failed_finalizer','blocked_milestone'):
        archive.manifest(archive.checked(accepted[name]))
    for name in ('procedure','audit_implementation','finalization_implementation','report'):
        archive.checked(accepted[name])
    proposal = archive.manifest(archive.checked(accepted['proposal']))
    source_guard(proposal)
    archive.capsule(proposal, proposal['sources'])
    require(len(proposal['sources']) == accepted['sources'] == 312
        and digest(proposal['sources']) == accepted['source_digest']
        and proposal['build'] == accepted['build'] and proposal['requirements'] == accepted['requirements']
        and digest(proposal['source_obligations']) == accepted['source_obligations_sha256']
        and list(proposal['source_obligations']['obligations']) == accepted['all_source_obligations_accepted']
        and len(accepted['all_source_obligations_accepted']) == 11, 'Accepted source/pool proof changed')
    archive.checked(accepted['requirements'])
    final = archive.manifest(archive.checked(accepted['final_audit']))
    require(final['validation_evidence_pass'] is True and final['failure_reasons'] == []
        and accepted['failure_reasons'] == [] and accepted['games'] == 8192
        and accepted['boundaries'] == 194428 and accepted['shards'] == 1024,
        'Accepted complete campaign verdict required')
    build = archive.manifest(archive.checked(accepted['build']))
    require(build['format_id'] == REGULATION.doubles_format, 'Current regulation differs from accepted build')
    verify_engine_manifest(Path(build['engine']['manifest_path']),Path(build['engine_root']))
    recipe = strict_json(ROOT/p['corpus_recipe'])
    corpus = TrainingCorpus(ROOT/recipe['corpus'],recipe['corpus_sha256'],build['engine']['tree_sha256'])
    cohort = strict_json(archive.checked(build['artifacts']['cohort.json']))
    teams = accepted['reviewed_pool']
    require(len(teams) == len(cohort['teams']) == 3
        and len({t['semantic_team_id'] for t in teams}) == 3, 'Exact three-team pool required')
    for row, expected in zip(cohort['teams'],teams,strict=True):
        team_id = expected['semantic_team_id']
        require(corpus.binding(team_id) == expected and expected['split'] == 'train'
            and {k:v for k,v in row.items() if k != 'runtime'} == expected
            and corpus.runtime_team(team_id) == row['runtime'], 'Accepted team order/spreads/corpus changed')
    return accepted_path, release_path, accepted, proposal, build, corpus, teams


def sources(proposal):
    return import_closure(ROOT, set(proposal['sources']) | EXTRA)


def metadata(p, accepted_path, release_path, accepted, build, corpus, teams):
    return {'schema':SCHEMA,'format_id':REGULATION.doubles_format,'policy':p,
        'runtime':runtime_binding(),'verdict_acceptance':binding(accepted_path),
        'archival_release':binding(release_path),'build':accepted['build'],
        'cohort':build['artifacts']['cohort.json'],'engine':build['engine'],'corpus':binding(corpus.path),
        'teams':teams,'opponent_pool_sha256':digest(sorted(t['semantic_team_id'] for t in teams)),
        'information_modes':MODES,'operations':OPERATIONS,'chance_mode':'continuous-gen5-v1',
        'requirements':accepted['requirements'],'source_obligations_sha256':accepted['source_obligations_sha256'],
        'adapter_validation_allowed':True,'integration_review_accepted':False,'training_admitted':False,
        'native_training_teams_admitted':0,'complete_admission_certificate':False,
        'learner_scaling_allowed':False,'strength':'unmeasured'}


def prepare(out):
    out = fresh_output(out);p = policy()
    accepted_path, release_path, accepted, proposal, build, corpus, teams = evidence(p)
    names = sources(proposal);hashes = {n:file_hash(ROOT/n) for n in sorted(names)}
    out.mkdir()
    for n in names:
        target=out/'source'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,target)
    source_guard({'sources':hashes,'source_digest':digest(hashes)})
    return seal(out,{**metadata(p,accepted_path,release_path,accepted,build,corpus,teams),
        'sources':hashes,'source_digest':digest(hashes),'launch_runtime':runtime()})


class ThreeTeamCapability(RestrictedCapability):
    """New certificate kind; old two-team capability/admission remain unchanged."""
    def __init__(self,path,expected_sha256):
        self._path=Path(path).resolve();self._sha256=expected_sha256
        require(file_hash(self.path) == expected_sha256, 'Three-team capability hash changed')
        m=archive.manifest(self.path);p=policy()
        accepted_path,release_path,accepted,proposal,build,corpus,teams=evidence(p)
        expected=metadata(p,accepted_path,release_path,accepted,build,corpus,teams)
        require(all(type(m.get(k)) is type(v) and digest(m.get(k)) == digest(v)
                    for k,v in expected.items()), 'Three-team capability scope changed')
        require(set(m['sources']) == sources(proposal), 'Three-team source inventory changed')
        source_guard(m);archive.capsule(m,m['sources'])
        self._document=copy.deepcopy(m);self._corpus=corpus
        self._team_ids=tuple(t['semantic_team_id'] for t in teams);self._build_path=Path(m['build']['path'])

    def validate_reset(self,team_ids,mode,opponent_pool=None):
        self.guard()
        require(type(team_ids) is list and len(team_ids) == 2
            and all(type(t) is str and t in self.team_ids for t in team_ids), 'Only exact three-team certificate members may reset')
        require(type(mode) is str and mode in MODES, 'Only certified CTS/OTS modes may reset')
        if opponent_pool is not None:
            require(type(opponent_pool) is list and len(opponent_pool) == 3
                and all(type(t) is str for t in opponent_pool)
                and sorted(opponent_pool) == sorted(self.team_ids), 'Exact reviewed three-team opponent pool required')
        require(binding(self._corpus.path) == self._document['corpus'], 'Training corpus changed during runtime')
        return tuple(self.team_ids.index(t) for t in team_ids)

    def require_training(self,admission=None):
        from .three_team_admission import ThreeTeamAdmission
        self.guard()
        require(type(admission) is ThreeTeamAdmission, 'Separate three-team integration review and explicit admission required')
        admission.guard(self)
