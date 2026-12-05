"""Fresh atomic learner/optimizer/RNG checkpoints with unfinished native sessions."""
from pathlib import Path
import os

import torch

from . import archival_contract as archive
from .batched_rollout import BatchedCollector
from .campaign_preparation import binding
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .rollout_storage import dumps, loads
from .smoke_model import parameter_hash
from .smoke_ppo import rng_state, restore_rng, state_hash


def source_guard(contract):
    require(contract.get('sources') and digest(contract['sources']) == contract['source_digest'], 'Missing source contract')
    require(all(file_hash(ROOT / name) == sha for name, sha in contract['sources'].items()), 'Session source drift')


def save(folder, model, optimizer, collector, contract, cursor):
    folder = Path(folder)
    require(not folder.exists() and collector.policy.model is model, 'Fresh folder and owned behavior model required')
    source_guard(contract)
    sessions = collector.state()
    state = {'schema': 'learner-native-session-state-v1', 'contract': contract, 'cursor': cursor,
        'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(),
        'collector': torch.tensor(list(dumps(sessions)), dtype=torch.uint8)}
    folder.mkdir()
    path, temporary = folder / 'state.pt', folder / 'state.pt.partial'
    with temporary.open('xb') as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    payload = {'schema': 'learner-native-session-checkpoint-v1', 'contract': contract, 'cursor': cursor,
        'pending_games': len(collector.sessions), 'completed_games': len(collector.completed),
        'parameter_sha256': parameter_hash(model), 'state_sha256': state_hash(state),
        'scope': 'Synchronous tick boundary; native prefix replay, all player RNGs; no league or recurrent state',
        'artifacts': {'state.pt': binding(path)}}
    manifest = folder / 'run-manifest.json'
    write_json(manifest, payload | {'manifest_sha256': digest(payload)})
    return manifest


def load(path, expected_sha256, model, optimizer, pool, contract):
    source_guard(contract)
    path = Path(path)
    require(file_hash(path) == expected_sha256, 'Session checkpoint manifest changed')
    m = archive.manifest(path)
    require(m['schema'] == 'learner-native-session-checkpoint-v1' and m['contract'] == contract, 'Session contract mismatch')
    state = torch.load(archive.checked(m['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state['schema'] == 'learner-native-session-state-v1' and state['contract'] == contract
            and state['cursor'] == m['cursor'] and state_hash(state) == m['state_sha256'], 'Session state changed')
    model.load_state_dict(state['model'], strict=True)
    optimizer.load_state_dict(state['optimizer'])
    require(parameter_hash(model) == m['parameter_sha256'], 'Session model hash changed')
    collector = BatchedCollector.recover(pool, model, loads(bytes(state['collector'].tolist())))
    require(len(collector.sessions) == m['pending_games'] and len(collector.completed) == m['completed_games'],
            'Session completion counts changed')
    restore_rng(state['rng'])
    return collector, state['cursor']
