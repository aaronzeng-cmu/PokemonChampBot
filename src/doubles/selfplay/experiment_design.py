"""Frozen schedules, source closure and canonical single-attempt experiment gate."""
from __future__ import annotations

import random
import shutil
from pathlib import Path

from config.regulation import REGULATION
from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .three_team_learner import assets, sources as old_sources
from .validation_sources import import_closure

CONFIG = 'config/selfplay/learning_experiment.json'
EXTRA = {CONFIG, 'src/doubles/selfplay/experiment_design.py',
    'src/doubles/selfplay/experiment_population.py', 'src/doubles/selfplay/experiment_checkpoint.py',
    'src/doubles/selfplay/experiment_evaluation.py', 'src/doubles/selfplay/learning_experiment.py',
    'src/doubles/selfplay/experiment_host.py', 'src/doubles/selfplay/experiment_diagnostic.py',
    'src/doubles/selfplay/reference_cohort.py', 'scripts/selfplay_learning_experiment.py',
    'tests/selfplay/test_learning_experiment.py', 'tests/selfplay/test_experiment_controls.py',
    'tests/selfplay/test_experiment_update_audit.py', 'tests/selfplay/test_experiment_memory.py',
    'scripts/check_selfplay_experiment_memory.py'}


def validate(c):
    require(type(c.get('evaluation_chunk_games')) is int and 1 <= c['evaluation_chunk_games'] <= 64,
            'Frozen bounded evaluation chunk required')
    require(c['schema'] == 'restricted-learning-experiment-v1' and c['arms'] == ['latest', 'population'], 'Experiment schema/arms')
    seeds = c['training_seeds']
    require(type(seeds) is list and len(seeds) >= 3 and len(set(seeds)) == len(seeds)
            and all(type(s) is int and 0 <= s < 2**32 for s in seeds), 'Three independent training seeds required')
    for key in ('games_per_arm_seed', 'games_per_rollout', 'epochs', 'microbatch', 'pool_width',
                'maximum_inference_batch', 'maximum_boundaries', 'wall_seconds', 'cpu_seconds',
                'rss_bytes', 'gpu_reserved_bytes', 'output_bytes', 'development_contexts', 'holdout_contexts'):
        require(type(c[key]) is int and c[key] > 0, 'Positive integer budget: ' + key)
    n, batch = c['games_per_arm_seed'], c['games_per_rollout']
    require(n % batch == 0 and batch <= 256 and n <= 8192 and c['epochs'] == 2 and c['microbatch'] == 16,
            'Bounded full-rollout PPO contract changed')
    require(type(c['checkpoint_games']) is list and bool(c['checkpoint_games'])
        and c['checkpoint_games'] == sorted(set(c['checkpoint_games']))
        and c['checkpoint_games'][-1] == n and all(type(k) is int and 0 < k <= n and k % batch == 0 for k in c['checkpoint_games']),
        'Checkpoints must align with complete rollouts')
    require(c['holdout_contexts'] >= 512 and c['holdout_contexts'] % 36 == 0
        and c['development_contexts'] % 36 == 0 and c['baselines'] == ['initial', 'uniform'], 'Balanced evaluation floors')
    w = c['population_weights']
    require(set(w) == {'uniform', 'initial', 'previous'} and all(type(v) in (int, float) and 0 < v <= 1 for v in w.values())
        and abs(sum(w.values()) - 1) < 1e-12, 'Frozen population weights')
    require(c['training_teams'] == 3 and c['new_team_admission'] is False and c['launch_approved'] is False
        and c['device'] in ('cpu', 'cuda') and c['recovery_rollout'] == 1
        and type(c['parity_contexts_per_arm_seed']) is int and c['parity_contexts_per_arm_seed'] == 36,
        'Restricted proposal authority/scope changed')
    return c


def schedule(seed, phase, count, *, start=0, teams=3):
    """Domain-separated contexts; arms and baselines share paired contexts."""
    require(phase in ('train', 'development', 'holdout', 'parity', 'diagnostic'), 'Unknown sampling domain')
    result = []
    for i in range(start, start + count):
        rng = random.Random(int(digest([seed, phase, i]), 16))
        result.append({'id': i, 'context_id': digest([seed, phase, i]),
            'teams': [i % teams, (i // teams) % teams],
            'mode': ('cts', 'ots')[(i // (teams*teams)) % 2],
            'learner_side': (i // (2*teams*teams)) % 2,
            'seed': [rng.randrange(65536) for _ in range(4)],
            'permutations': [rng.sample(list(range(6)), 6) for _ in range(2)],
            'policy_seeds': [rng.randrange(2**31) for _ in range(2)]})
    return result


def parity_schedule(seed, count=36):
    """One context per ordered pairing x information mode x learner role."""
    require(type(count) is int and count == 36, 'Complete36-cell learned parity required')
    rows = schedule(seed, 'parity', count)
    require({(tuple(r['teams']), r['mode'], r['learner_side']) for r in rows} ==
        {((a,b), mode, side) for a in range(3) for b in range(3) for mode in ('cts','ots') for side in (0,1)},
        'Learned parity strata missing')
    return rows


def opponents(rows, arm, weights):
    require(arm in ('latest', 'population'), 'Unknown experiment arm')
    result = []
    for row in rows:
        name = 'current'
        if arm == 'population':
            draw = random.Random(int(digest([row['context_id'], 'opponent']), 16)).random()
            cumulative = 0.
            for key in sorted(weights):
                cumulative += weights[key]
                if draw < cumulative:
                    name = key; break
        result.append(dict(row, opponent=name))
    return result


def all_schedules(c):
    result = {str(seed): {phase: schedule(seed, phase, count) for phase, count in (
        ('train', c['games_per_arm_seed']), ('development', c['development_contexts']),
        ('holdout', c['holdout_contexts']), ('parity', c['parity_contexts_per_arm_seed']))} for seed in c['training_seeds']}
    for seed in c['training_seeds']:
        result[str(seed)]['parity'] = parity_schedule(seed, c['parity_contexts_per_arm_seed'])
    rows = [r for s in result.values() for values in s.values() for r in values]
    require(len({r['context_id'] for r in rows}) == len(rows)
        and len({tuple(r['seed']) for r in rows}) == len(rows), 'Repeated context or constructor seed')
    return result


def budgets(c):
    runs = len(c['arms']) * len(c['training_seeds'])
    training = runs * c['games_per_arm_seed']
    evaluation = runs * len(c['baselines']) * (len(c['checkpoint_games']) * c['development_contexts'] + c['holdout_contexts'])
    recovery = runs * c['games_per_rollout']
    parity = runs * c['parity_contexts_per_arm_seed'] * 2
    return {'primary_training_games': training, 'evaluation_games': evaluation,
        'recovery_replays': recovery, 'parity_backend_executions': parity,
        'total_backend_executions': training + evaluation + recovery + parity,
        'maximum_primary_optimizer_steps': runs * (c['games_per_arm_seed']//c['games_per_rollout']) * c['epochs'],
        'maximum_replayed_optimizer_steps': runs * c['epochs'],
        'sample_reuse_epochs': c['epochs'], 'optimizer_batch': 'All learner-side decisions in one complete rollout per AdamW step; microbatches accumulate weighted gradients'}


def prepare(config, out, run_id):
    import re
    c = validate(archive.strict_json(config)); out = fresh_output(Path(out))
    require(re.fullmatch('[a-f0-9]{32}', run_id) is not None, 'Canonical 128-bit run identity required')
    _, learner, _, cap, _, adm, dex, vocab = assets()
    names = import_closure(ROOT, set(old_sources(cap)) | EXTRA)
    sources = {n: file_hash(ROOT/n) for n in sorted(names)}
    rows = all_schedules(c); out.mkdir()
    for name in sources:
        target = out/'source'/name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT/name, target)
    write_json(out/'schedule.json', rows); write_json(out/'design.json', c)
    canonical = ROOT/'tmp/selfplay-learning-runs'/run_id
    return seal(out, {'schema': 'learning-experiment-proposal-v1', 'design': c, 'run_id': run_id,
        'canonical_output': str(canonical.resolve()), 'claim': str((canonical.parent/(run_id+'.claim.json')).resolve()),
        'sources': sources, 'source_digest': digest(sources), 'configuration': binding(Path(config)),
        'schedule': binding(out/'schedule.json'), 'budget': budgets(c), 'format_id': REGULATION.doubles_format,
        'capability': binding(cap.path), 'admission': adm, 'team_ids': list(cap.team_ids),
        'dex': binding(dex), 'vocabulary': vocab, 'learner': dict(learner, epochs=c['epochs'], microbatch=c['microbatch']),
        'accepted_runtime_source_count': len(old_sources(cap)), 'launch_approved': False,
        'training_teams_admitted': 3, 'new_team_admission': False, 'strength': 'unmeasured'})


def load(path, sha):
    path = archive.checked({'path': str(Path(path).resolve()), 'sha256': sha})
    m = archive.manifest(path)
    require(m['schema'] == 'learning-experiment-proposal-v1' and m['format_id'] == REGULATION.doubles_format,
            'Proposal schema/regulation drift')
    validate(m['design']); source_guard(m)
    canonical = (ROOT/'tmp/selfplay-learning-runs'/m['run_id']).resolve()
    import re
    require(re.fullmatch('[a-f0-9]{32}', m['run_id']) is not None
        and Path(m['canonical_output']).resolve() == canonical
        and Path(m['claim']).resolve() == canonical.parent/(m['run_id']+'.claim.json'), 'Canonical run/claim identity drift')
    require(m['budget'] == budgets(m['design']) and archive.strict_json(archive.checked(m['schedule'])) == all_schedules(m['design']),
            'Proposal budget/schedule drift')
    return m


def authority(path, sha, review, review_sha, out):
    m = load(path, sha)
    r = archive.manifest(archive.checked({'path': str(Path(review).resolve()), 'sha256': review_sha}))
    require(r['schema'] in ('independent-learning-experiment-acceptance-v1', 'human-authorized-learning-repair-v1') and r['accepted'] is True
        and r['proposal'] == binding(Path(path)) and r['budget'] == m['budget'] and r['run_id'] == m['run_id']
        and r['canonical_output'] == m['canonical_output'] and r['source_digest'] == m['source_digest']
        and r['new_team_admission'] is False and r['training_teams'] == 3 and r.get('launch_approved') is True
        and Path(out).resolve() == Path(m['canonical_output']).resolve(), 'Exact separate experiment acceptance required')
    diagnostic = archive.manifest(archive.checked(r['diagnostic']))
    require(diagnostic['schema'] == 'learning-experiment-diagnostic-v1' and diagnostic['passed'] is True
        and diagnostic['proposal'] == binding(Path(path)) and diagnostic['battle_ppo_steps'] == 0
        and diagnostic['runtime'] == r['runtime'], 'Accepted diagnostic/runtime binding required')
    if r['schema'] == 'human-authorized-learning-repair-v1':
        from .experiment_repair_acceptance import validate_acceptance
        validate_acceptance(r, m, Path(path))
    return m


def claim(m):
    """Global canonical exclusive claim, independent of a caller's output folder."""
    path = Path(m['claim']); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        import json
        import os, psutil
        json.dump({'run_id': m['run_id'], 'output': m['canonical_output'], 'source_digest': m['source_digest'],
            'host_pid': os.getpid(), 'host_created': psutil.Process().create_time()}, stream)
        stream.flush()
        import os
        os.fsync(stream.fileno())


def worker_claim(m):
    import os, psutil
    row = archive.strict_json(Path(m['claim']))
    require(row['run_id'] == m['run_id'] and row['output'] == m['canonical_output']
        and row['source_digest'] == m['source_digest'] and row['host_pid'] == os.getppid()
        and psutil.Process(row['host_pid']).create_time() == row['host_created'], 'Worker requires original live canonical host')
