"""Full population/model/AdamW/global and per-player RNG recovery at a tick."""
from pathlib import Path
import os
import torch
from . import archival_contract as archive
from .campaign_preparation import binding
from .experiment_population import PopulationCollector
from .provenance import digest, write_json
from .restricted_capability import require
from .session_checkpoint import source_guard
from .rollout_storage import dumps, loads
from .smoke_model import parameter_hash
from .smoke_ppo import rng_state, restore_rng, state_hash


def save(folder, models, optimizer, collector, contract, cursor):
    folder = Path(folder); require(not folder.exists(), 'Fresh experiment checkpoint required')
    source_guard(contract)
    state = {'schema': 'population-checkpoint-state-v1', 'contract': contract, 'cursor': cursor,
        'models': {k: m.state_dict() for k, m in models.items()}, 'optimizer': optimizer.state_dict(),
        'rng': rng_state(), 'collector': None if collector is None else torch.tensor(list(dumps(collector.state())), dtype=torch.uint8)}
    folder.mkdir(); partial = folder/'state.pt.partial'; path = folder/'state.pt'
    with partial.open('xb') as stream:
        torch.save(state, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(partial, path)
    payload = {'schema': 'population-checkpoint-v1', 'contract': contract, 'cursor': cursor,
        'versions': {k: parameter_hash(m) for k, m in models.items()}, 'state_sha256': state_hash(state),
        'artifacts': {'state.pt': binding(path)}}
    write_json(folder/'run-manifest.json', payload | {'manifest_sha256': digest(payload)})
    return folder/'run-manifest.json'


def load(path, sha, models, optimizer, pool, contract):
    source_guard(contract)
    m = archive.manifest(archive.checked({'path': str(Path(path).resolve()), 'sha256': sha}))
    require(m['schema'] == 'population-checkpoint-v1' and m['contract'] == contract, 'Checkpoint contract drift')
    state = torch.load(archive.checked(m['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state['schema'] == 'population-checkpoint-state-v1' and state['contract'] == contract
        and state['cursor'] == m['cursor'] and state_hash(state) == m['state_sha256']
        and set(models) == set(state['models']), 'Checkpoint state/population drift')
    for name, model in models.items():
        model.load_state_dict(state['models'][name], strict=True)
    require({k: parameter_hash(v) for k, v in models.items()} == m['versions'], 'Checkpoint policy hash drift')
    optimizer.load_state_dict(state['optimizer'])
    collector = None if state['collector'] is None else PopulationCollector.recover(pool, models, loads(bytes(state['collector'].tolist())))
    restore_rng(state['rng'])
    return collector, state['cursor']
