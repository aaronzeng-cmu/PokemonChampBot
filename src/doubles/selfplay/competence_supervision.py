"""Fresh training-family actor supervision with independently checked lineage."""
from pathlib import Path
from collections import Counter
import copy
import time
import numpy as np
import torch

from . import archival_contract as archive, rollout_storage
from .campaign_preparation import binding, fresh_output, seal
from .competence_assets import historical_assets, continuation_models, PROPOSAL, FINAL, checkpoint_path
from .competence_protocol import CONFIG, validate, pool_document, schedules, CompetencePool
from .experiment_storage import GameWriter, checked_index, read_batch
from .provenance import digest, write_json
from .restricted_capability import ROOT, require
from .smoke_model import from_json, parameter_hash
from .smoke_ppo import state_hash, rng_state
from .tactical_learning import TacticalCollector, pack_and_audit
from .tactical_supervision import episode_partition, pack_labels, warm_start
from .tactical_teacher import TacticalTeacher, label
from .tactical_features import for_model
from .batched_pilot import optimizer_for
from .three_team_pilot_audit import validate_stream


def collection_context():
    parent, result, corpora = historical_assets(); c = validate(archive.strict_json(ROOT/CONFIG))
    m = copy.deepcopy(parent); m['design'] = c; m['pool'] = pool_document(parent, corpora, c)
    return m, parent, result, corpora


def build_dataset(out):
    """Collect once under frozen P3BS typed finals; no gradient/PPO credit."""
    m, parent, result, corpora = collection_context(); rows = schedules(m['design'], m['pool'])
    out = fresh_output(Path(out)); out.mkdir(); write_json(out/'schedule.json', rows)
    deadline = time.perf_counter()+1800; timings = []; source_games = []
    for seed, ancestor in zip(m['design']['training_seeds'], m['design']['parent_seeds'], strict=True):
        models, _, _ = continuation_models(parent, result, ancestor)
        part = rows[str(seed)]['teacher-collection']; writer = GameWriter(out/str(seed), part, parameter_hash(models['learner']))
        with CompetencePool(m, binding(PROPOSAL), corpora, purpose='train') as pool:
            for start in range(0, len(part), 32):
                selected = part[start:start+32]; begin = time.perf_counter()
                batch = TacticalCollector(pool, pool.ids, models, selected,
                    dex=archive.strict_json(archive.checked(m['dex'])))
                games = batch.finish(deadline, failure_path=out/str(seed)/f'failure-{start}')
                collect = time.perf_counter()-begin; begin = time.perf_counter(); writer.append(selected, games)
                serial = time.perf_counter()-begin; begin = time.perf_counter()
                pack_and_audit(models, batch.policy, games, selected, m['learner'], for_ppo=False)
                from .tactical_corrections import audit_corrections
                corrections = audit_corrections(m, 'train', selected, games)
                timings.append({'seed': seed, 'games': len(games), 'collection': collect,
                    'serialization': serial, 'behavior_audit': time.perf_counter()-begin,
                    'reference_correction_replays': corrections})
            source_games += [binding(out/str(seed)/r['file']) for r in writer.finish()]
    write_json(out/'timings.json', timings)
    labels, metadata = derive_labels(out, m, verify_behavior=True)
    chunks = []
    for start in range(0, len(labels), 128):
        p = out/f'labels-{start//128:04d}.json.gz'; p.write_bytes(rollout_storage.dumps(labels[start:start+128])); chunks.append(binding(p))
    write_json(out/'label-exposure.json', metadata)
    return seal(out, {'schema': 'competence-training-state-teacher-data-v1', 'parent': binding(FINAL),
        'parent_proposal': binding(PROPOSAL), 'configuration': binding(ROOT/CONFIG),
        'pool_sha256': digest(m['pool']), 'schedule': binding(out/'schedule.json'),
        'teacher': TacticalTeacher(archive.strict_json(archive.checked(m['dex']))).version,
        'generator': binding(Path(__file__)), 'teacher_source': binding(Path(__file__).with_name('tactical_teacher.py')),
        'source_games': source_games, 'new_battle_executions': 384, 'primary_training_credit': 0,
        'new_optimizer_steps': 0, 'samples': len(labels), 'chunks': chunks, 'metadata': metadata})


def derive_labels(root, m, *, verify_behavior):
    root = Path(root); c = m['design']; schedule = schedules(c, m['pool'])
    require(archive.strict_json(root/'schedule.json') == schedule, 'Teacher-state schedule drift')
    teacher = TacticalTeacher(archive.strict_json(archive.checked(m['dex'])))
    cache = {}; models = {}
    if verify_behavior:
        parent, result, _ = historical_assets()
        for seed, ancestor in zip(c['training_seeds'], c['parent_seeds'], strict=True):
            models[seed], _, _ = continuation_models(parent, result, ancestor)
    for seed in c['training_seeds']:
        rows = schedule[str(seed)]['teacher-collection']; index = checked_index(root/str(seed), rows)
        require(len(index) == 128, 'All128 training-state episodes per ancestry required')
        cache[seed] = (rows, index)
        if verify_behavior:
            from .tactical_learning import TacticalPopulation
            for start in range(0, 128, 32):
                part = rows[start:start+32]; games = read_batch(root/str(seed), part, index[start:start+32])
                pop = TacticalPopulation(models[seed], part, c['maximum_inference_batch'], teacher.dex)
                pack_and_audit(models[seed], pop, games, part, m['learner'], for_ppo=False)
                from .tactical_corrections import audit_corrections
                audit_corrections(m, 'train', part, games)
    labels = []; seen = set(); exposure = Counter(); episodes = {}
    for i in range(128):
        for seed, ancestor in zip(c['training_seeds'], c['parent_seeds'], strict=True):
            rows, index = cache[seed]; spec, record = rows[i], index[i]
            game = read_batch(root/str(seed), [spec], [record])[0]
            side = spec['learner_side']; stream = validate_stream(game, side, record['behavior_version'])
            team_ids = [m['pool']['selected']['train'][t] for t in spec['teams']]
            episode = digest(['p3bt-training-state-episode-v1', seed, spec['context_id']])
            partition = episode_partition(episode, c['teacher_seed'], c['teacher_validation_modulus'])
            for j in sorted(sorted(range(len(stream)), key=lambda j: digest([episode, j]))[:12]):
                item = label(from_json(stream[j]['actor']), teacher)
                if np.ptp(item['target_canonical']) < 1e-10 or item['state_sha256'] in seen: continue
                seen.add(item['state_sha256']); episodes[episode] = partition
                item.update(episode_id=episode, partition=partition, source={
                    'purpose': 'train', 'seed': seed, 'parent_seed': ancestor, 'game_id': spec['id'],
                    'context_id': spec['context_id'], 'side': side, 'step': j, 'mode': spec['mode'],
                    'team_ids': team_ids, 'family_ids': [m['pool']['teams'][t]['family_id'] for t in team_ids],
                    'checkpoint': binding(checkpoint_path(ancestor, 'final')),
                    'game': binding(root/str(seed)/record['file']), 'source_behavior_version': stream[j]['policy_version']})
                labels.append(item); exposure[f'{seed}:{spec["mode"]}:side{side}:{partition}'] += 1
                if len(labels) == c['teacher_max_samples']: break
            if len(labels) == c['teacher_max_samples']: break
        if len(labels) == c['teacher_max_samples']: break
    require(len(labels) >= 128 and all(any(x['partition'] == p for x in labels) for p in ('train', 'validation')),
            'Independent nonempty episode-split labels required')
    require({x['source']['seed'] for x in labels} == set(c['training_seeds'])
            and {x['source']['mode'] for x in labels} == {'cts', 'ots'}
            and {x['source']['side'] for x in labels} == {0, 1}, 'Teacher ancestry/mode/side coverage incomplete')
    return labels, {'exposure': dict(sorted(exposure.items())), 'episodes': episodes,
                    'partitions': {p: sum(x['partition'] == p for x in labels) for p in ('train', 'validation')}}


def checked_labels(path, m):
    d = archive.manifest(path); root = Path(path).parent
    require(d['schema'] == 'competence-training-state-teacher-data-v1' and d['parent'] == binding(FINAL)
            and d['parent_proposal'] == binding(PROPOSAL) and d['configuration'] == binding(ROOT/CONFIG)
            and d['pool_sha256'] == digest(m['pool']) and d['generator'] == binding(Path(__file__))
            and d['teacher_source'] == binding(Path(__file__).with_name('tactical_teacher.py'))
            and d['new_battle_executions'] == 384 and d['primary_training_credit'] == d['new_optimizer_steps'] == 0,
            'Training-state teacher lineage/credit drift')
    expected, metadata = derive_labels(root, m, verify_behavior=True)
    actual = [row for pin in d['chunks'] for row in rollout_storage.loads(archive.checked(pin).read_bytes())]
    require(actual == expected and metadata == d['metadata'] and d['samples'] == len(actual),
            'Actor-source/episode/teacher-label reproduction failed')
    # pack_labels rechecks objective isolation and episode partitions; augmenting
    # for the typed model happens only after reconstructing the source actors.
    pack_labels(actual, m['learner']['model'])
    return actual


def fit(models, ppo, m, samples):
    """Teacher optimizer starts fresh; all inherited PPO moments stay intact."""
    before = state_hash(ppo.state_dict()); sup = optimizer_for(models['learner'], m['learner'])
    metrics = warm_start(models['learner'], sup, for_model(samples, models['learner']), m['design'])
    require(before == state_hash(ppo.state_dict()), 'Teacher fitting changed inherited PPO moments')
    return metrics, sup
