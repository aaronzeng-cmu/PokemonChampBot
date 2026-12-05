"""Read-only P3BS ancestry for the separately proposed competence experiment.

No historical checkpoint, native certificate, or launch grant is rewritten.
The saved reference result is data; current source and engine checks still run.
"""
from pathlib import Path
import copy
import torch

from . import archival_contract as archive
from .campaign_preparation import binding
from .provenance import digest
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import parameter_hash
from .smoke_ppo import state_hash, restore_rng
from .tactical_learning import initialize as historical_initialize
from .tactical_model import optimizer_boundary
from .diverse_scope import SplitCorpus

PROPOSAL = ROOT/'tmp/selfplay-p3bs-proposal-01/run-manifest.json'
PROPOSAL_SHA = 'ec4900939df2efe6a70392760842e2698034315a55900a63982836346858feec'
FINAL = ROOT/'tmp/selfplay-p3bs-long-final-release-01/run-manifest.json'
FINAL_SHA = 'b74b08ddbae5714f7f4312f2b56ede3c33d187a81492a32a6c1fca72575d7ec3'
REVIEW = ROOT/'tmp/p3bs-outcome-review-01/review/run-manifest.json'
RESULT = ROOT/'tmp/selfplay-tactical-runs/424a27d4611e43c9875313adeb57c08f'
STAGES = ('pre-fit', 'post-fit', 'final')


def historical_assets():
    require(binding(PROPOSAL)['sha256'] == PROPOSAL_SHA and binding(FINAL)['sha256'] == FINAL_SHA,
            'Exact accepted P3BS ancestry required')
    m = archive.manifest(PROPOSAL)
    source_guard(m)
    final = archive.envelope(FINAL)
    review = archive.manifest(REVIEW)
    require(review['schema'] == 'independent-tactical-outcome-review-v1'
            and review['accepted'] is True and review['proposal'] == binding(PROPOSAL)
            and review['final_release'] == binding(FINAL) and review['source_digest'] == m['source_digest'],
            'Accepted independent P3BS outcome review required')
    require(final['pipeline_pass'] is True and final['proposal'] == binding(PROPOSAL)
            and final['result'] == binding(RESULT/'run-manifest.json'), 'Closed P3BS result binding drift')
    result = archive.envelope(RESULT/'run-manifest.json')
    require(result['execution_complete'] is True and result['proposal'] == binding(PROPOSAL),
            'Complete historical result required')
    build = archive.manifest(archive.checked(m['build']))
    from .engine_validation import verify_engine_manifest
    verify_engine_manifest(Path(build['engine']['manifest_path']), Path(build['engine_root']))
    corpora = {split: SplitCorpus(archive.checked(pin), pin['sha256'], build['engine']['tree_sha256'], split)
               for split, pin in m['pool']['corpora'].items()}
    archive.checked(m['dex'])
    return m, result, corpora


def checkpoint_path(seed, stage):
    require(stage in ('post-fit', 'final'), 'Pre-fit is the exact inherited deterministic migration')
    return RESULT/str(seed)/'typed-teacher-mixed'/(
        'warm/after/run-manifest.json' if stage == 'post-fit' else 'round-23/after/run-manifest.json')


def saved_state(m, result, seed, stage):
    path = checkpoint_path(seed, stage)
    key = path.relative_to(RESULT).as_posix()
    require(result['artifacts'].get(key) == binding(path), 'Checkpoint not a member of accepted result')
    ck = archive.manifest(path)
    expected = {'games': 0, 'steps': 256} if stage == 'post-fit' else {'games': 1536, 'steps': 304}
    require(ck['cursor'] == expected and ck['contract']['proposal'] == binding(PROPOSAL)
            and ck['contract']['seed'] == seed and ck['contract']['arm'] == 'typed-teacher-mixed'
            and ck['contract']['diagnostic'] is False, 'Wrong historical typed endpoint')
    state = torch.load(archive.checked(ck['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state_hash(state) == ck['state_sha256'] and state['contract'] == ck['contract']
            and state['cursor'] == ck['cursor'] and state['collector'] is None,
            'Historical checkpoint tensor/contract/cursor drift')
    require(result['artifacts'].get((path.parent/'state.pt').relative_to(RESULT).as_posix())
            == ck['artifacts']['state.pt'], 'Tensor file not in accepted result')
    return ck, state


def stage_models(m, result, seed, stage):
    require(seed in m['design']['training_seeds'] and stage in STAGES, 'Foreign ancestry/stage')
    models, optimizer, steps = historical_initialize(m, seed, 'typed-teacher-mixed')
    if stage != 'pre-fit':
        ck, state = saved_state(m, result, seed, stage)
        require(set(models) == set(state['models']), 'Historical model population mismatch')
        for key, model in models.items():
            model.load_state_dict(state['models'][key], strict=True)
            if hasattr(model, 'check_static'): model.check_static()
        require({k: parameter_hash(v) for k, v in models.items()} == ck['versions'],
                'Historical parameter hash mismatch')
        optimizer.load_state_dict(state['optimizer']); steps = state['cursor']['steps']
        optimizer_boundary(optimizer, models['learner'], m['learner'], steps)
        restore_rng(state['rng'])
    return models, optimizer, steps


def continuation_models(m, result, parent_seed):
    """All three typed finals are fixed opponents; inherit exact PPO moments."""
    models, optimizer, steps = stage_models(m, result, parent_seed, 'final')
    inherited = models['learner']
    legacy = {f'legacy-{i}': models[f'prior-{i}'] for i in range(3)}
    priors = {}
    for i, seed in enumerate(m['design']['training_seeds']):
        if seed == parent_seed:
            prior = copy.deepcopy(inherited).eval()
        else:
            other, _, _ = stage_models(m, result, seed, 'final')
            prior = other['learner']
        for p in prior.parameters(): p.requires_grad_(False)
        priors[f'prior-{i}'] = prior
    for model in legacy.values():
        for p in model.parameters(): p.requires_grad_(False)
    models = priors | legacy | {'learner': inherited, 'current': inherited,
                      'predecessor': priors[f'prior-{m["design"]["training_seeds"].index(parent_seed)}']}
    return models, optimizer, steps
