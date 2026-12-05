import copy
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import pytest
import torch

from src.doubles.selfplay import session_checkpoint as checkpoint
from src.doubles.selfplay.batched_rollout import BatchedCollector
from src.doubles.selfplay.smoke_pilot import assets
from src.doubles.selfplay.smoke_model import SmokeModel, parameter_hash, seed_runtime
from src.doubles.selfplay.smoke_ppo import state_hash, rng_state, prepare_game, update
from src.doubles.selfplay.provenance import file_hash, digest
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.training_adapter import RestrictedTrainingPool


def schedule(n):
    return [{'id': i, 'teams': [i % 2, (i // 2) % 2], 'mode': ('cts', 'ots')[i // 4 % 2],
             'seed': [17 + i, 33, 901, 200], 'permutations': [list(range(6)), list(reversed(range(6)))],
             'policy_seeds': [5 + i, 99 + i]} for i in range(n)]


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
def test_live_sessions_optimizer_and_rng_continue_exactly(tmp_path, device):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA unavailable')
    c, cap, admission, _, _, vocab = assets()
    seed_runtime(2017)
    model = SmokeModel(c['model'], vocab).to(device).eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=c['learning_rate'])
    source = 'src/doubles/selfplay/session_checkpoint.py'
    sources = {source: file_hash(ROOT / source)}
    contract = {'sources': sources, 'source_digest': digest(sources), 'device': device}
    with RestrictedTrainingPool(cap, 2, admission=admission) as pool:
        collector = BatchedCollector(pool, cap.team_ids, model, schedule(4), maximum_batch=4)
        for _ in range(3): collector.tick()
        assert len(collector.sessions) == 2 and all(s.pending[0] is not None for s in collector.sessions.values())
        path = checkpoint.save(tmp_path / 'pending', model, optimizer, collector, contract, {'round': 0})
        original = collector.finish()
        samples = [s for g in original for s in prepare_game(g, c['model'], collector.policy.version)]
        metrics = update(model, optimizer, samples, c)
        target = (parameter_hash(model), state_hash(optimizer.state_dict()), state_hash(rng_state()))
    other = SmokeModel(c['model'], vocab).to(device).eval()
    opt = torch.optim.AdamW(other.parameters(), lr=c['learning_rate'])
    with RestrictedTrainingPool(cap, 2, admission=admission) as pool:
        resumed, cursor = checkpoint.load(path, file_hash(path), other, opt, pool, contract)
        games = resumed.finish()
        assert cursor == {'round': 0} and games == original
        samples = [s for g in games for s in prepare_game(g, c['model'], resumed.policy.version)]
        assert update(other, opt, samples, c) == metrics
        assert target == (parameter_hash(other), state_hash(opt.state_dict()), state_hash(rng_state()))
    changed = copy.deepcopy(contract); changed['device'] = 'other'
    with RestrictedTrainingPool(cap, 2, admission=admission) as pool:
        with pytest.raises(ValueError, match='contract'):
            checkpoint.load(path, file_hash(path), other, opt, pool, changed)
        with pytest.raises(ValueError, match='manifest'):
            checkpoint.load(path, '0' * 64, other, opt, pool, contract)


def test_source_guard_rejects_drift_or_missing_contract():
    with pytest.raises(ValueError): checkpoint.source_guard({})
    sources = {'src/doubles/selfplay/session_checkpoint.py': '0' * 64}
    with pytest.raises(ValueError, match='drift'):
        checkpoint.source_guard({'sources': sources, 'source_digest': digest(sources)})
