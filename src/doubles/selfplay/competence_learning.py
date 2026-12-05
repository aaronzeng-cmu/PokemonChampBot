"""Exact typed continuation and separate refreshed supervision boundaries."""
from pathlib import Path
import torch

from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .campaign_preparation import binding, seal
from .competence_assets import continuation_models, saved_state
from .competence_supervision import fit
from .provenance import write_json
from .restricted_capability import require
from .smoke_model import parameter_hash
from .smoke_ppo import state_hash, restore_rng
from .tactical_learning import audit_round as historical_audit_round
from .tactical_model import optimizer_boundary


def initialize(m, parent, result, seed):
    i = m['design']['training_seeds'].index(seed)
    ancestor = m['design']['parent_seeds'][i]
    models, optimizer, steps = continuation_models(parent, result, ancestor)
    # Constructing the other frozen ancestors may restore their random state.
    # The learner continues its own exact saved stream after population setup.
    _, state = saved_state(parent, result, ancestor, 'final')
    restore_rng(state['rng'])
    return models, optimizer, steps


def contract(m, proposal, seed, arm, models, *, diagnostic, warm=None):
    from .smoke_pilot import environment
    require(arm in m['design']['arms'], 'Unknown competence arm')
    return {'schema': 'typed-competence-session-v1', 'proposal': binding(Path(proposal)),
            'sources': m['sources'], 'source_digest': m['source_digest'], 'seed': seed, 'arm': arm,
            'parent_checkpoint': m['parent_checkpoints'][m['design']['training_seeds'].index(seed)],
            'pool_sha256': __import__('src.doubles.selfplay.provenance', fromlist=['digest']).digest(m['pool']),
            'dataset': m['dataset'], 'warm_receipt': warm, 'diagnostic': diagnostic,
            'runtime': environment(m['design']['device']),
            'frozen_versions': {k: parameter_hash(v) for k, v in models.items() if k not in ('learner', 'current')},
            'request_correction_contract': m['request_correction_contract'],
            'objective_schedule': 'Inherit all typed tensors/PPO moments at304;separate teacher optimizer;fresh post-fit on-policy samples only'}


def warm(folder, m, proposal, seed, models, ppo, samples, *, diagnostic):
    folder.mkdir(); before = state_hash(ppo.state_dict())
    metrics, sup = fit(models, ppo, m, samples)
    ct = contract(m, proposal, seed, 'candidate', models, diagnostic=diagnostic)
    checkpoint.save(folder/'after', models, ppo, None, ct, {'games': 0, 'steps': 304})
    torch.save(sup.state_dict(), folder/'teacher-optimizer.pt'); write_json(folder/'metrics.json', metrics)
    return seal(folder, {'schema': 'competence-separate-supervision-v1', 'proposal': binding(Path(proposal)),
        'seed': seed, 'dataset': m['dataset'], 'metrics': metrics, 'ppo_optimizer_before': before,
        'ppo_optimizer_after': state_hash(ppo.state_dict()), 'teacher_optimizer': state_hash(sup.state_dict()),
        'ppo_steps_added': 0, 'primary_training_games': 0, 'teacher_steps': m['design']['teacher_steps']})


def session_contract(m, proposal, seed, arm, folder, models, *, diagnostic):
    pin = binding(folder/'warm/run-manifest.json') if arm == 'candidate' else None
    return contract(m, proposal, seed, arm, models, diagnostic=diagnostic, warm=pin)


def audit_warm(folder, m, proposal, seed, parent, result, samples, *, diagnostic):
    r = archive.manifest(folder/'run-manifest.json'); models, ppo, _ = initialize(m, parent, result, seed)
    before = state_hash(ppo.state_dict()); metrics, sup = fit(models, ppo, m, samples)
    require(r['schema'] == 'competence-separate-supervision-v1' and r['proposal'] == binding(Path(proposal))
            and r['seed'] == seed and r['dataset'] == m['dataset'] and r['ppo_steps_added'] == r['primary_training_games'] == 0
            and r['teacher_steps'] == m['design']['teacher_steps'] and r['ppo_optimizer_before'] == r['ppo_optimizer_after'] == before
            == state_hash(ppo.state_dict()) and r['teacher_optimizer'] == state_hash(sup.state_dict()),
            'Teacher/PPO lineage or optimizer isolation drift')
    require({k: v for k, v in metrics.items() if k != 'seconds'}
            == {k: v for k, v in r['metrics'].items() if k != 'seconds'}, 'Exact teacher replay mismatch')
    require(state_hash(torch.load(folder/'teacher-optimizer.pt', map_location='cpu', weights_only=True))
            == state_hash(sup.state_dict()), 'Saved teacher optimizer drift')
    ck = archive.manifest(folder/'after/run-manifest.json')
    state = torch.load(archive.checked(ck['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state_hash(state) == ck['state_sha256'] and ck['contract'] == state['contract']
            == contract(m, proposal, seed, 'candidate', models, diagnostic=diagnostic)
            and ck['cursor'] == state['cursor'] == {'games': 0, 'steps': 304}
            and ck['versions'] == {k: parameter_hash(v) for k, v in models.items()}
            and state_hash(state['models']) == state_hash({k: v.state_dict() for k, v in models.items()})
            and state_hash(state['optimizer']) == before and state_hash(state['rng']) == metrics['global_rng_after'],
            'Post-fit model/optimizer/RNG boundary mismatch')
    return models, ppo, {'seed': seed, 'teacher_steps': m['design']['teacher_steps'], 'ppo_steps': 0, 'exact_replay': True}


def audit_round(folder, m, models, optimizer, ct, rows, before, steps, dex):
    result, cursor = historical_audit_round(folder, m, models, optimizer, ct, rows, before, steps, dex)
    require(ct['frozen_versions'] == {k: parameter_hash(v) for k, v in models.items() if k not in ('learner', 'current')},
            'Frozen typed/legacy population changed during PPO')
    optimizer_boundary(optimizer, models['learner'], m['learner'], cursor['steps'])
    return result, cursor
