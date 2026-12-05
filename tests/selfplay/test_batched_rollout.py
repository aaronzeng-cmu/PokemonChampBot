"""Batch independence, complete reward streams and committed prefix recovery."""
import copy
import json
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path

import numpy as np
import pytest
import torch

from src.doubles.selfplay.batched_rollout import NativeSession, BatchedPolicy, BatchedCollector, actor_hash
from src.doubles.selfplay.smoke_model import SmokeModel, NeuralPolicy, from_json, seed_runtime, parameter_hash
from src.doubles.selfplay.smoke_pilot import assets, stable_game
from src.doubles.selfplay.smoke_ppo import prepare_game
from src.doubles.selfplay.restricted_collector import collect_game, UniformPolicy
from src.doubles.selfplay.training_adapter import RestrictedTrainingPool

ROOT = Path(__file__).resolve().parents[2]


def schedule(n=8):
    return [{'id': i, 'teams': [i % 2, (i // 2) % 2], 'mode': ('cts', 'ots')[(i // 4) % 2],
             'seed': [17 + i, 33, 901, 200], 'permutations': [list(range(6)), list(reversed(range(6)))],
             'policy_seeds': [5 + i, 99 + i]} for i in range(n)]


@pytest.fixture(scope='module')
def domain():
    c, cap, admission, _, _, vocab = assets()
    seed_runtime(817)
    model = SmokeModel(c['model'], vocab).eval()
    return c, cap, admission, model


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_batched_probabilities_and_independent_player_rngs(domain, device):
    if device == 'cuda' and not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    _, _, _, original = domain
    model = copy.deepcopy(original).to(device)
    actors = [from_json(json.loads((ROOT / f'tmp/selfplay-p3aq-start-01/actor-{phase}-0.json').read_text()))
              for phase in ('preview', 'move')]
    rows = schedule(2)
    batch = BatchedPolicy(model, rows, maximum_batch=4)
    individual = [NeuralPolicy(model, rows[i]['policy_seeds'][0], parameter_hash(model)) for i in range(2)]
    for _ in range(6):
        many = batch.select_many([((i, 0), actor) for i, actor in enumerate(actors)])
        for i, actor in enumerate(actors):
            one = individual[i].select(actor)
            assert many[i, 0].candidate == one.candidate
            assert abs(many[i, 0].log_probability - one.log_probability) < 5e-5
            assert abs(many[i, 0].value - one.value) < 5e-5
    state = batch.state()
    restored = BatchedPolicy(model, rows, maximum_batch=4)
    restored.restore(state)
    request = [((0, 0), actors[0]), ((1, 1), actors[1])]
    assert batch.select_many(request) == restored.select_many(request)


@pytest.mark.parametrize('teams', [(0, 0), (1, 0), (0, 1), (1, 1)])
@pytest.mark.parametrize('mode', ['cts', 'ots'])
def test_native_session_matches_existing_collector_and_prefix_recovery(domain, teams, mode):
    _, cap, admission, _ = domain
    spec = schedule(1)[0] | {'teams': list(teams), 'mode': mode}
    ids = [cap.team_ids[t] for t in teams]
    with RestrictedTrainingPool(cap, 2, admission=admission) as pool:
        policies = [UniformPolicy(s) for s in spec['policy_seeds']]
        session = NativeSession(pool, 0, spec, ids, 'uniform-diagnostic-v1')
        for _ in range(3):
            session.advance([p.select(v.actor) if v.action_count else None for p, v in zip(policies, session.views)])
        restored = NativeSession.recover(pool, 1, session.state())
        assert restored.history == session.history
        assert [actor_hash(v.actor) for v in restored.views] == [actor_hash(v.actor) for v in session.views]
        while restored.game is None:
            restored.advance([p.select(v.actor) if v.action_count else None for p, v in zip(policies, restored.views)])
        game = collect_game(pool, 0, ids, spec['seed'], [UniformPolicy(s) for s in spec['policy_seeds']],
            information_mode=mode, permutations=spec['permutations'], training=True)
        assert stable_game(restored.game) == stable_game(game)


def test_cutoff_discards_whole_game_and_pause_is_not_cutoff(domain):
    c, cap, admission, model = domain
    with RestrictedTrainingPool(cap, 2, admission=admission) as pool:
        collector = BatchedCollector(pool, cap.team_ids, model, schedule(4), maximum_boundaries=1)
        collector.tick()
        assert len(collector.completed) == 2 and len(collector.sessions) == 2
        assert all(g['truncated'] and g['rewards'] == [0, 0] for g in collector.completed.values())
        for game in collector.completed.values():
            with pytest.raises(ValueError, match='Incomplete'):
                prepare_game(game, c['model'], collector.policy.version)
        assert all(not s.history and s.game is None for s in collector.sessions.values())


@pytest.mark.parametrize('field', ['before', 'after', 'rewards', 'decisions'])
def test_prefix_drift_rejected(domain, field):
    _, cap, admission, _ = domain
    with RestrictedTrainingPool(cap, 2, admission=admission) as pool:
        s = NativeSession(pool, 0, schedule(1)[0], list(cap.team_ids), 'uniform-diagnostic-v1')
        s.advance([UniformPolicy(i).select(v.actor) for i, v in enumerate(s.views)])
        state = copy.deepcopy(s.state())
        if field == 'decisions':
            state['history'][0][field][0]['version'] = 'stale'
        elif field == 'rewards':
            state['history'][0][field] = [1, -1]
        else:
            state['history'][0][field][0] = '0' * 64
        with pytest.raises(ValueError):
            NativeSession.recover(pool, 1, state)


@pytest.mark.parametrize('damage', ['cursor', 'slot', 'lost_rng', 'spec', 'version', 'team'])
def test_collector_recovery_rejects_lost_or_changed_identity(domain, damage):
    _, cap, admission, model = domain
    with RestrictedTrainingPool(cap, 2, admission=admission) as pool:
        batch = BatchedCollector(pool, cap.team_ids, model, schedule(4))
        batch.tick()
        state = copy.deepcopy(batch.state())
        if damage == 'cursor': state['cursor'] = 4
        if damage == 'slot': state['sessions'][1]['index'] = 0
        if damage == 'lost_rng': state['policy']['generators'].pop()
        if damage == 'spec': state['sessions'][0]['state']['spec']['seed'][0] += 1
        if damage == 'version': state['sessions'][0]['state']['version'] = 'stale'
        if damage == 'team': state['sessions'][0]['state']['team_ids'][0] = 'foreign'
        with pytest.raises(ValueError):
            BatchedCollector.recover(pool, model, state)
