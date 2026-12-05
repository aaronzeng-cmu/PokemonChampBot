"""Immutable three-team learner plan and separate bounded-pilot review gate.

Runtime admission authorizes exact native resets. It is deliberately insufficient
to launch PPO: independent learner acceptance must pin this plan and diagnostics.
"""
from __future__ import annotations

import random
import shutil
from pathlib import Path
from config.regulation import REGULATION

from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .coordinate_pilot import EXTRA as COORDINATE_SOURCES
from .batched_pilot import EXTRA as BATCH_SOURCES, OLD_EXTRA
from .coordinate_policy import FEATURE_VERSION, MODEL_VERSION
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import ACTION_VERSION
from .three_team_capability import ThreeTeamCapability
from .three_team_admission import ThreeTeamAdmission
from .validation_sources import import_closure

CONFIG = 'config/selfplay/three_team_learner.json'
EXTRA = {CONFIG, 'src/doubles/selfplay/three_team_learner.py',
    'src/doubles/selfplay/three_team_learner_diagnostic.py',
    'src/doubles/selfplay/three_team_learner_pilot.py',
    'scripts/train_selfplay_three_team.py', 'scripts/audit_selfplay_three_team_learner.py',
    'tests/selfplay/test_three_team_learner.py'}
FIXTURES = ('tmp/selfplay-p3aq-start-01/actor-move-0.json',
            'tmp/selfplay-p3aq-start-01/actor-preview-0.json')


def configuration():
    c = archive.strict_json(ROOT/CONFIG)
    require(c['schema'] == 'three-team-learner-design-v1'
        and [c[k] for k in ('rounds','games_per_round','diagnostic_games','benchmark_games',
            'evaluation_games_per_baseline','pool_width','maximum_inference_batch','maximum_boundaries',
            'pause_after_ticks','wall_seconds')] == [2,72,18,18,36,6,12,512,5,900]
        and c['baselines'] == ['uniform','frozen-initial']
        and c['learner_review_required'] is True and c['learner_scaling_allowed'] is False,
        'Bounded three-team learner design changed')
    return c


def assets():
    c = configuration(); row = c['capability']
    cap = ThreeTeamCapability(ROOT/row['path'], row['sha256'])
    admrow = binding(ROOT/c['admission'])
    admission = ThreeTeamAdmission(cap, admrow['path'], admrow['sha256'])
    build = archive.manifest(cap.build_path)
    dex = archive.checked(build['artifacts']['dex.json'])
    vocabulary = {k:max(r['numeric_id'] for r in archive.strict_json(dex)[k])
        for k in ('species','moves','items','abilities','natures')}
    old = archive.strict_json(ROOT/c['learner_defaults'])
    coords = archive.strict_json(ROOT/c['coordinate_defaults'])
    require(old['gamma'] == 1 and old['gae_lambda'] == .95 and old['epochs'] == 2
        and old['microbatch'] == 16 and old['model']['width'] == 64,
        'Reviewed learner defaults changed')
    return c, old, coords, cap, admission, admrow, dex, vocabulary


def schedules(c):
    rng = random.Random(c['seed'])
    def rows(offset, count, evaluation=False):
        result = []
        for i in range(count):
            result.append({'id':offset+i, 'teams':[i%3, (i//3)%3], 'mode':('cts','ots')[(i//9)%2],
                'seed':[rng.randrange(65536) for _ in range(4)],
                'permutations':[rng.sample(list(range(6)),6) for _ in range(2)],
                'policy_seeds':[rng.randrange(2**31) for _ in range(2)],
                **({'learner_side':(i//18)%2} if evaluation else {})})
        return result
    result = {'training':rows(0,c['rounds']*c['games_per_round']),
        'diagnostic':rows(10000,c['diagnostic_games']), 'benchmark':rows(20000,c['benchmark_games']),
        'evaluation':rows(30000,c['evaluation_games_per_baseline'],True)}
    allrows = [r for values in result.values() for r in values]
    require(len({r['id'] for r in allrows}) == len(allrows)
        and len({tuple(r['seed']) for r in allrows}) == len(allrows), 'Repeated schedule identity/seed')
    return result


def sources(cap):
    names = import_closure(ROOT, set(cap._document['sources']) | OLD_EXTRA | BATCH_SOURCES | COORDINATE_SOURCES | EXTRA)
    return {n:file_hash(ROOT/n) for n in sorted(names)}


def prepare(out):
    out = fresh_output(out)
    c, old, coords, cap, _, admrow, dex, vocab = assets()
    hashes = sources(cap); rows = schedules(c); out.mkdir()
    for name in hashes:
        target = out/'source'/name; target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,target)
    data = {name:binding(ROOT/name) for name in FIXTURES}
    (out/'data').mkdir()
    for name in data:
        target=out/'data'/Path(name).name;shutil.copyfile(ROOT/name,target)
    write_json(out/'schedule.json',rows)
    source_guard({'sources':hashes,'source_digest':digest(hashes)})
    return seal(out, {'schema':'three-team-learner-plan-v1','design':c,'learner':old,'coordinates':coords,
        'sources':hashes,'source_digest':digest(hashes),'frozen_runtime_sources':cap._document['sources'],
        'capability':binding(cap.path),'admission':admrow,'dex':binding(dex),'vocabulary':vocab,
        'fixture_inputs':data,'schedule':binding(out/'schedule.json'),'schedule_digest':digest(rows),
        'resolved_regulation':{'code':REGULATION.code,'doubles_format':REGULATION.doubles_format},
        'team_ids':list(cap.team_ids),'feature_version':FEATURE_VERSION,'model_version':MODEL_VERSION,
        'action_version':ACTION_VERSION,'training_teams_admitted':3,'learner_review_required':True,
        'learner_scaling_allowed':False,'optimizer_steps':0,'strength':'unmeasured'})


def load_plan(path, sha):
    path = Path(path).resolve(); require(file_hash(path) == sha, 'Learner plan hash changed')
    m = archive.manifest(path);source_guard(m)
    c, old, coords, cap, admission, admrow, dex, vocab = assets()
    require(m['schema'] == 'three-team-learner-plan-v1' and m['design'] == c and m['learner'] == old
        and m['coordinates'] == coords and m['capability'] == binding(cap.path) and m['admission'] == admrow
        and m['dex'] == binding(dex) and m['vocabulary'] == vocab
        and m['team_ids'] == list(cap.team_ids) and m['sources'] == sources(cap)
        and m['frozen_runtime_sources'] == cap._document['sources']
        and m['feature_version'] == FEATURE_VERSION and m['model_version'] == MODEL_VERSION
        and m['action_version'] == ACTION_VERSION and m['learner_review_required'] is True
        and m['resolved_regulation'] == {'code':REGULATION.code,'doubles_format':REGULATION.doubles_format}
        and m['learner_scaling_allowed'] is False and m['optimizer_steps'] == 0, 'Learner plan scope changed')
    rows = archive.strict_json(archive.checked(m['schedule']))
    require(rows == schedules(c) and digest(rows) == m['schedule_digest'], 'Learner schedule changed')
    require(set(m['fixture_inputs']) == set(FIXTURES), 'Toy input closure changed')
    for row in m['fixture_inputs'].values():archive.checked(row)
    return m, rows, cap, admission


def contract(m, plan, device, width):
    from .smoke_pilot import environment
    return {'schema':'three-team-learner-session-contract-v1','plan':binding(Path(plan)),
        'sources':m['sources'],'source_digest':m['source_digest'],'admission':m['admission'],
        'capability':m['capability'],'dex':m['dex'],'team_ids':m['team_ids'],
        'feature_version':FEATURE_VERSION,'model_version':MODEL_VERSION,'action_version':ACTION_VERSION,
        'runtime':environment(device),'pool_width':width,'maximum_batch':m['design']['maximum_inference_batch']}


def accepted_review(plan_path, plan_sha, diagnostic_path, diagnostic_sha, review_path, review_sha, output):
    """Read operator-pinned independent acceptance; never produce acceptance."""
    m, _, _, _ = load_plan(plan_path,plan_sha)
    diagnostic_path=Path(diagnostic_path).resolve(); review_path=Path(review_path).resolve()
    require(file_hash(diagnostic_path) == diagnostic_sha and file_hash(review_path) == review_sha,
        'Learner diagnostic/review hash changed')
    d=archive.manifest(diagnostic_path);r=archive.manifest(review_path)
    require(d['schema'] == 'three-team-learner-diagnostic-v1' and d['passed'] is True
        and d['plan'] == binding(Path(plan_path)) and d['source_digest'] == m['source_digest']
        and d['optimizer_steps'] == 0 and d['training_credit'] == 0
        and d['resume_pass'] is True and d['reference_pass'] is True and d['benchmark_pass'] is True
        and d['tasks_pass'] is True, 'Complete exact learner diagnostic required')
    require(r['schema'] == 'independent-three-team-learner-review-v1'
        and r['accepted'] is True and r['bounded_pilot_allowed'] is True
        and r['learner_scaling_allowed'] is False and r['plan'] == binding(Path(plan_path))
        and r['diagnostic'] == binding(diagnostic_path) and r['admission'] == m['admission']
        and r['source_digest'] == m['source_digest'] and r['team_ids'] == m['team_ids']
        and r['unique_training_games'] == 144 and type(r['unique_training_games']) is int
        and r['evaluation_backend_executions'] == 144 and type(r['evaluation_backend_executions']) is int
        and r['canonical_output'] == str(Path(output).resolve()), 'Separate exact bounded learner acceptance required')
    archive.checked(r['report'])
    return m,d,r
