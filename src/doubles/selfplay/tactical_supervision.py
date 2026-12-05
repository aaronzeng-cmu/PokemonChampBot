"""Training-only, episode-split actor supervision; never a PPO behavior batch."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
import copy
import math
import time
import numpy as np
import torch
from . import archival_contract as archive, rollout_storage
from .campaign_preparation import binding, fresh_output, seal
from .diverse_coordinates import canonical
from .experiment_storage import checked_index, read_batch
from .provenance import digest, write_json
from .restricted_capability import require
from .smoke_model import from_json, encode, collate, parameter_hash
from .smoke_ppo import state_hash, rng_state
from .tactical_teacher import TacticalTeacher, label
from .three_team_pilot_audit import validate_stream, finite_tree


def episode_partition(context_id, seed, modulus):
    return 'validation' if int(digest(['teacher-episode-split-v1', seed, context_id]), 16) % modulus == 0 else 'train'


def build_dataset(out, m, base, base_root):
    """Bounded old TRAIN rollouts, balanced across parents/rounds; no final data."""
    out = fresh_output(Path(out)); out.mkdir()
    c = m['design']; root = Path(base_root); original = archive.envelope(root/'run-manifest.json')
    schedule = archive.strict_json(archive.checked(base['schedule']))
    teacher = TacticalTeacher(archive.strict_json(archive.checked(m['dex'])))
    rows = []; seen = set(); episodes = {}; skipped = {'duplicate': 0, 'uninformative': 0}
    counts = {}; source_hashes = {}
    # Interleave game ordinal, ancestral seed and original source round. The
    # cap cannot silently fill from only the first ancestry or early rollout.
    cache = {}
    for i in range(64):
        for seed in c['parent_seeds']:
            for round_ in c['teacher_source_rounds']:
                path = root/str(seed)/f'round-{round_}/games'
                key = str(path)
                if key not in cache:
                    selected = schedule[str(seed)]['train'][64*round_:64*(round_+1)]
                    archive.checked(original['artifacts'][(path/'games.json').relative_to(root).as_posix()])
                    cache[key] = (selected, checked_index(path, selected))
                selected, index = cache[key]; spec, record = selected[i], index[i]
                game_pin = original['artifacts'][(path/record['file']).relative_to(root).as_posix()]
                require(game_pin['sha256'] == record['storage']['sha256'], 'Teacher source game not bound by closed result')
                game = read_batch(path, [spec], [record])[0]
                team_ids = [base['pool']['selected']['train'][v] for v in spec['teams']]
                require(all(t in m['pool']['selected']['train'] for t in team_ids), 'Teacher source crosses training pool')
                episode = digest(['p3bo-teacher-source', seed, spec['context_id']])
                partition = episode_partition(episode, c['teacher_seed'], c['teacher_validation_modulus'])
                source_hashes[key+'/'+record['file']] = game_pin
                for side in range(2):
                    stream = validate_stream(game, side, record['behavior_version'])
                    choices = sorted(range(len(stream)), key=lambda j: digest([episode, side, j]))[:6]
                    for j in sorted(choices):
                        actor = from_json(stream[j]['actor']); item = label(actor, teacher)
                        if np.ptp(item['target_canonical']) < 1e-10:
                            skipped['uninformative'] += 1; continue
                        if item['state_sha256'] in seen:
                            skipped['duplicate'] += 1; continue
                        seen.add(item['state_sha256'])
                        item.update(episode_id=episode, partition=partition,
                            source={'seed': seed, 'round': round_, 'game_id': spec['id'], 'context_id': spec['context_id'],
                                'side': side, 'step': j, 'game': game_pin, 'team_ids': team_ids,
                                'purpose': 'train', 'source_behavior_version': stream[j]['policy_version']})
                        rows.append(item); episodes[episode] = partition
                        counts[f'{seed}:{actor.phase}:{spec["mode"]}:side{side}'] = counts.get(
                            f'{seed}:{actor.phase}:{spec["mode"]}:side{side}', 0)+1
                        if len(rows) == c['teacher_max_samples']:
                            break
                    if len(rows) == c['teacher_max_samples']: break
                if len(rows) == c['teacher_max_samples']: break
            if len(rows) == c['teacher_max_samples']: break
        if len(rows) == c['teacher_max_samples']: break
    require(len(rows) >= 128 and all(any(r['partition'] == p for r in rows) for p in ('train', 'validation')),
        'Nonempty independent teacher episode partitions required')
    chunks = []
    for start in range(0, len(rows), 128):
        p = out/f'labels-{start//128:04d}.json.gz'
        p.write_bytes(rollout_storage.dumps(rows[start:start+128])); chunks.append(binding(p))
    write_json(out/'exposure.json', counts)
    return seal(out, {'schema': 'training-actor-teacher-dataset-v1', 'teacher': teacher.version,
        'generator_sources': {'supervision': binding(Path(__file__)),
            'teacher': binding(Path(__file__).with_name('tactical_teacher.py'))},
        'pool_sha256': digest(m['pool']), 'base_result': binding(root/'run-manifest.json'),
        'design_sha256': digest(c), 'samples': len(rows), 'chunks': chunks,
        'episodes': episodes, 'skipped': skipped, 'source_games': list(source_hashes.values()),
        'partitions': {p: sum(r['partition'] == p for r in rows) for p in ('train', 'validation')},
        'ppo_training_credit': 0, 'new_battle_executions': 0})


def checked_labels(path, m, base, base_root):
    """Regenerate labels AND inspect original training actors; no self-attested labels."""
    if 'dataset' in m: require(binding(Path(path)) == m['dataset'], 'Teacher dataset manifest binding drift')
    d = archive.manifest(path); c = m['design']; root = Path(base_root)
    require(d['generator_sources'] == {'supervision': binding(Path(__file__)),
        'teacher': binding(Path(__file__).with_name('tactical_teacher.py'))}, 'Teacher generator sources changed')
    require(d['schema'] == 'training-actor-teacher-dataset-v1' and d['pool_sha256'] == digest(m['pool'])
        and d['design_sha256'] == digest(c) and d['base_result'] == binding(root/'run-manifest.json')
        and d['ppo_training_credit'] == d['new_battle_executions'] == 0, 'Teacher dataset lineage/credit drift')
    original = archive.envelope(root/'run-manifest.json'); schedule = archive.strict_json(archive.checked(base['schedule']))
    teacher = TacticalTeacher(archive.strict_json(archive.checked(m['dex'])))
    require(d['teacher'] == teacher.version, 'Teacher version changed')
    seen = set(); episodes = {}; result = []
    @lru_cache(maxsize=2)
    def source(seed, round_, id_):
        require(seed in c['parent_seeds'] and round_ in c['teacher_source_rounds'], 'Unknown teacher source ancestry/round')
        rows = schedule[str(seed)]['train'][round_*64:(round_+1)*64]
        spec = next(r for r in rows if r['id'] == id_)
        folder = root/str(seed)/f'round-{round_}/games'; index = archive.strict_json(archive.checked(
            original['artifacts'][(folder/'games.json').relative_to(root).as_posix()]))
        record = next(r for r in index if r['id'] == id_)
        pin = original['artifacts'][(folder/record['file']).relative_to(root).as_posix()]
        require(pin['sha256'] == record['storage']['sha256'], 'Unbound original teacher actor')
        return spec, record, read_batch(folder, [spec], [record])[0], pin
    for chunk in d['chunks']:
        for r in rollout_storage.loads(archive.checked(chunk).read_bytes()):
            s = r['source']; spec, record, game, pin = source(s['seed'], s['round'], s['game_id'])
            ids = [base['pool']['selected']['train'][v] for v in spec['teams']]
            episode = digest(['p3bo-teacher-source', s['seed'], spec['context_id']])
            partition = episode_partition(episode, c['teacher_seed'], c['teacher_validation_modulus'])
            require(s['purpose'] == 'train' and s['team_ids'] == ids
                and all(t in m['pool']['selected']['train'] for t in ids)
                and s['context_id'] == spec['context_id'] and s['game'] == pin
                and type(s['side']) is int and s['side'] in (0, 1)
                and type(s['step']) is int and 0 <= s['step'] < len(game['trajectories'][s['side']]), 'Teacher source scope drift')
            t = game['trajectories'][s['side']][s['step']]
            require(t['actor'] == r['actor'] and t['policy_version'] == s['source_behavior_version'] == record['behavior_version'],
                'Teacher actor differs from original learner-reachable state')
            expected = label(from_json(t['actor']), teacher)
            require(all(r[k] == v for k, v in expected.items()) and r['episode_id'] == episode
                and r['partition'] == partition and r['state_sha256'] not in seen, 'Teacher target/mapping/split drift')
            require(episode not in episodes or episodes[episode] == partition, 'Episode crosses teacher splits')
            seen.add(r['state_sha256']); episodes[episode] = partition; result.append(r)
    require(128 <= len(result) == d['samples'] <= c['teacher_max_samples'] and episodes == d['episodes']
        and d['partitions'] == {p: sum(r['partition'] == p for r in result) for p in ('train', 'validation')},
        'Teacher membership/counts drift')
    return result


@dataclass(frozen=True)
class TeacherSample:
    encoded: object
    target: tuple[float, ...]
    episode_id: str
    partition: str
    canonical_sha256: str


def pack_labels(rows, config):
    result = []
    for r in rows:
        actor = canonical(from_json(r['actor'])).actor
        q = tuple(r['target_canonical'])
        require(len(q) == len(actor.preview_orders if actor.phase == 'preview' else actor.pairs)
            and all(math.isfinite(v) and v >= 0 for v in q) and abs(sum(q)-1) < 1e-10
            and r['objective'] == 'separate-supervised-cross-entropy' and r['ppo_credit'] == 0
            and r['partition'] in ('train', 'validation') and r['source']['purpose'] == 'train',
            'Teacher labels cannot be behavior samples')
        result.append(TeacherSample(encode(actor, config), q, r['episode_id'], r['partition'], r['state_sha256']))
    return result


def teacher_metrics(model, samples, microbatch):
    require(samples and all(type(s) is TeacherSample for s in samples), 'Separate typed teacher samples required')
    device = next(model.parameters()).device; ce = 0.; agreement = 0.; n = 0
    with torch.no_grad():
        for start in range(0, len(samples), microbatch):
            part = samples[start:start+microbatch]; lp, _, _ = model(collate([s.encoded for s in part], device))
            for i, s in enumerate(part):
                logs = lp[i, :len(s.target)]; q = torch.tensor(s.target, dtype=logs.dtype, device=device)
                ce += float(-(q*logs).sum()); chosen = int(logs.argmax())
                agreement += float(s.target[chosen] >= max(s.target)-1e-10); n += 1
    return {'samples': n, 'cross_entropy': ce/n, 'top_tie_set_accuracy': agreement/n}


def supervised_step(model, optimizer, samples, config):
    require(samples and all(type(s) is TeacherSample and s.partition == 'train' for s in samples),
        'Supervision requires training-only TeacherSample;no PPO ratios or evaluation labels')
    model.eval(); device = next(model.parameters()).device; optimizer.zero_grad(set_to_none=True); total = 0.
    for start in range(0, len(samples), config['teacher_microbatch']):
        part = samples[start:start+config['teacher_microbatch']]
        lp, _, _ = model(collate([s.encoded for s in part], device)); loss = 0.
        for i, s in enumerate(part):
            q = torch.tensor(s.target, device=device, dtype=lp.dtype)
            loss = loss-(q*lp[i, :len(s.target)]).sum()/len(samples)
        require(bool(torch.isfinite(loss)), 'Nonfinite supervised objective')
        loss.backward(); total += float(loss.detach())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    require(float(norm) > 0, 'Zero supervised gradient')
    optimizer.step(); require(finite_tree(model.state_dict()), 'Nonfinite supervised parameters')
    return {'cross_entropy': total, 'gradient_norm': float(norm), 'samples': len(samples)}


def warm_start(model, optimizer, samples, c, *, steps=None):
    train = [s for s in samples if s.partition == 'train']; valid = [s for s in samples if s.partition == 'validation']
    require(train and valid and not {s.episode_id for s in train} & {s.episode_id for s in valid}, 'Disjoint teacher episode split required')
    require(not {s.canonical_sha256 for s in train} & {s.canonical_sha256 for s in valid}, 'Teacher state leakage')
    before = parameter_hash(model); begin = time.perf_counter(); metrics = []
    pre = {p: teacher_metrics(model, part, c['teacher_microbatch']) for p, part in (('train', train), ('validation', valid))}
    n = c['teacher_steps'] if steps is None else steps
    require(type(n) is int and 1 <= n <= c['teacher_steps'], 'Bounded explicit supervised update count')
    rng = np.random.default_rng(c['teacher_seed'])
    for _ in range(n):
        indices = rng.choice(len(train), min(c['teacher_batch'], len(train)), replace=False).tolist()
        metrics.append(dict(supervised_step(model, optimizer, [train[i] for i in indices], c), indices=indices))
    post = {p: teacher_metrics(model, part, c['teacher_microbatch']) for p, part in (('train', train), ('validation', valid))}
    require(parameter_hash(model) != before, 'Supervision did not change parameters')
    return {'schema': 'separate-supervised-objective-v1', 'before': before, 'after': parameter_hash(model),
        'optimizer_after': state_hash(optimizer.state_dict()), 'global_rng_after': state_hash(rng_state()),
        'pre': pre, 'post': post, 'steps': metrics, 'optimizer_steps': n, 'seconds': time.perf_counter()-begin,
        'ppo_samples': 0, 'new_training_games': 0, 'value_labels_used': False,
        'data_scope': 'Original admitted training families;episode-split teacher validation is not battle holdout evaluation'}
