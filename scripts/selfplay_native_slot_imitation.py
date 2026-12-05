"""Compare native shared action scoring with a dense policy on identical teacher labels."""

import argparse
from pathlib import Path
import os
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools, selfplay_native_teacher as teacher  # noqa: E402
from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from scripts.selfplay_native_evaluate import _opponent  # noqa: E402
from scripts.selfplay_native_profile import Policy  # noqa: E402
from scripts.selfplay_train_loop import make_pool  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, experiment_storage, fast_path  # noqa: E402
from src.doubles.selfplay.batched_pilot import optimizer_for  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.native_slot_policy import NativeSlotPolicy, SlotObservation  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash, seed_runtime  # noqa: E402


DESIGN = {'seed': 2026112806, 'slot_width': 128, 'steps': 1600, 'batch': 256,
          'observations': (0, 200, 800, 1600), 'minimum_agreement_gain': .10,
          'minimum_cross_entropy_gain': .30, 'max_wall_seconds': 7200,
          'ppo_games_if_qualified': 65536, 'ppo_samples_per_round_if_qualified': 1024,
          'ppo_updates_per_round_if_qualified': 1}


class AlignedFeatures:
    """Regenerate the player view while checking every historical label and request."""

    def __init__(self, layout, original):
        self.layout, self.original = layout, original
        self.values = np.empty((len(original['label']), layout.size), np.float32)
        self.modes = np.empty(len(original['label']), dtype='<U3')
        self.cursor = 0

    def attach(self, population, rows):
        self.population = population
        self.rows = {r['context_id']: r for r in rows}

    def append(self, sample):
        context, phase, obs, mask, label = sample
        index, prior = self.cursor, self.original
        require(context == prior['episodes'][index] and phase == prior['phases'][index]
                and label == prior['label'][index] and np.array_equal(obs, prior['obs'][index])
                and np.array_equal(mask, prior['mask'][index]), 'Archived native teacher request or choice changed')
        row = self.rows[context]
        view = self.population.channels[row['id']].session.view
        self.values[index] = self.layout.encode(obs, view)
        self.modes[index] = row['mode']
        self.cursor += 1


def _dataset(out, source, scope, ids, layout, corpora, work, pin, dex, deadline):
    folder = source/scope
    summary = archive.strict_json(folder/'summary.json')
    require(summary['source_team_ids'] == ids and summary['teacher'] == teacher.TEACHERS[0], 'Wrong historical teacher dataset')
    with np.load(archive.checked(summary['data']), allow_pickle=False) as saved:
        original = {name: saved[name] for name in saved.files}
    sink = AlignedFeatures(layout, original)
    corpus = corpora['train']
    pool_setup = pools.pool_with(work, 'train', ids, {team: corpus.team(team)['family_id'] for team in ids})
    matches = 0
    for name in ('heuristic', 'variant'):
        rows = archive.strict_json(folder/f'{name}-rows.json')
        original_games = archive.checked(summary['opponents'][name]['index']).parent
        receipts = experiment_storage.checked_index(original_games, rows)
        opponent = _opponent(name, dex)
        with make_pool('pikapro', pool_setup, pin, corpora) as pool:
            for i in range(0, len(rows), 64):
                part = rows[i:i+64]
                batch = teacher.TeacherCollector(pool, part, summary['teacher'], dex, opponent, None)
                sink.attach(batch.policy, part)
                batch.policy.samples = sink
                replay = batch.finish(deadline, failure_path=out/f'{scope}-{name}-failure-{i:06}')
                expected = experiment_storage.read_batch(original_games, part, receipts[i:i+len(part)])
                require(replay == expected, 'Reconstructed teacher game differs from its archived receipt')
                matches += len(replay)
                if matches % 512 == 0:
                    print(f'{scope}: {matches} games reverified', flush=True)
    require(matches == summary['games'] and sink.cursor == len(original['label']), 'Teacher replay ended early')
    features = out/f'{scope}-features.npz'
    np.savez_compressed(features, obs=sink.values, modes=sink.modes)
    with np.load(features, allow_pickle=False) as saved:
        require(np.array_equal(saved['obs'], sink.values) and np.array_equal(saved['modes'], sink.modes),
                'Slot-aware training input changed on disk')
    data = original | {'obs': sink.values, 'modes': sink.modes}
    receipt = {'source': binding(folder/'summary.json'), 'features': binding(features), 'verified_games': matches,
               'verified_labels': sink.cursor}
    return data, receipt


def _metrics(model, data, device):
    labels = data['label']
    confidence, correct = [], []
    with torch.inference_mode():
        for i in range(0, len(labels), DESIGN['batch']):
            sl = slice(i, i+DESIGN['batch'])
            obs, mask, wanted = [torch.as_tensor(data[key][sl], device=device) for key in ('obs','mask','label')]
            logp, _ = model(obs, mask)
            confidence.extend((-logp.gather(1, wanted[:, None]).flatten()).cpu().tolist())
            correct.extend((logp.argmax(dim=1) == wanted).cpu().tolist())
    confidence, correct = np.array(confidence), np.array(correct)
    require(np.isfinite(confidence).all(), 'Nonfinite imitation evaluation')

    def summarize(selected):
        return {'agreement': float(correct[selected].mean()), 'cross_entropy': float(confidence[selected].mean()),
                'labels': int(np.count_nonzero(selected))}

    result = {'all': summarize(np.ones(len(labels), bool))}
    for key in ('phases','modes'):
        result.update({str(k): summarize(data[key] == k) for k in set(data[key])})
    return result


def _fit(out, name, model, data, device, config, deadline):
    optimizer = optimizer_for(model, config)
    rng = np.random.default_rng(DESIGN['seed'])
    train = data['train']
    readings = {}
    for step in range(DESIGN['steps']+1):
        if step in DESIGN['observations']:
            readings[str(step)] = {part: _metrics(model, rows, device) for part, rows in data.items()}
            print(f'{name} step {step} validation {readings[str(step)]["validation"]["all"]}', flush=True)
        if step == DESIGN['steps']:
            break
        require(time.perf_counter() < deadline, 'Native slot imitation budget exhausted')
        batch = rng.choice(len(train['label']), size=DESIGN['batch'], replace=False)
        obs, mask, labels = [torch.as_tensor(train[key][batch], device=device) for key in ('obs', 'mask', 'label')]
        optimizer.zero_grad(set_to_none=True)
        logp, _ = model(obs, mask)
        loss = -logp.gather(1, labels[:, None]).mean()
        require(bool(torch.isfinite(loss)), 'Nonfinite native imitation update')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_gradient_norm'], error_if_nonfinite=True)
        optimizer.step()
    checkpoint = out/f'{name}.pt'
    torch.save(model.state_dict(), checkpoint)
    loaded = torch.load(checkpoint, weights_only=True, map_location=device)
    require(all(torch.equal(v, loaded[k]) for k, v in model.state_dict().items()), 'Imitation checkpoint reload changed')
    return {'measures': readings, 'parameters': sum(v.numel() for v in model.parameters()),
            'model_sha256': parameter_hash(model), 'checkpoint': binding(checkpoint)}


def run(out, baseline, collision, reference):
    started = time.perf_counter()
    deadline = started+DESIGN['max_wall_seconds']
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    fast_path.enable()
    previous = archive.strict_json(baseline/'plan.json')
    original_proof, reference_proof = archive.strict_json(collision), archive.strict_json(reference)
    policy_pin = binding(ROOT/'src/doubles/selfplay/native_slot_policy.py')
    require(original_proof['policy_source'] == reference_proof['policy_source'] == policy_pin
            and original_proof['hidden_reserve_requests'] == 8 and original_proof['max_log_error'] < 1e-5
            and reference_proof['counts']['replacement'] > 0 and reference_proof['counts']['preview'] > 0,
            'Slot semantics and pinned reference gates must pass first')
    parent, dex, corpora, work, pin = teacher.settings()
    split = previous['split']
    aliases, forbidden = reserved()
    corpus = corpora['train']
    scopes = {name: {corpus.team(t)['family_id'] for t in values} for name, values in split.items()}
    require(scopes['train'].isdisjoint(scopes['validation'])
            and all(not (set(values) & forbidden or scopes[name] & aliases) for name, values in split.items()),
            'Imitation split leaks an independent family or reservation')
    schema_env = VecEnv(FORMAT, n=1, teams=tuple(corpus.team(t)['packed_team'] for t in split['train'][:2]),
                        threads=1, masks='joint', opponent='external')
    layout = SlotObservation.from_columns(schema_env.observation['columns'])
    width = schema_env.mask_width
    del schema_env
    out = fresh_output(out)
    out.mkdir(parents=True)
    plan = out/'plan.json'
    write_json(plan, {'design': DESIGN, 'baseline': binding(baseline/'plan.json'), 'collision': binding(collision),
                      'reference': binding(reference), 'policy': policy_pin, 'split': split, 'basis': pin,
                      'engine': pk.__version__, 'dimensions': {'observations': layout.size, 'actions': width},
                      'sources': {name: file_hash(ROOT/name) for name in ('scripts/selfplay_native_slot_imitation.py',
                          'scripts/selfplay_native_teacher.py', 'scripts/selfplay_native_profile.py')},
                      'final_family_games': 0, 'reserved_family_games': 0})
    data, receipts = {}, {}
    for scope, ids in split.items():
        data[scope], receipts[scope] = _dataset(out, baseline, scope, ids, layout, corpora, work, pin, dex, deadline)
    device = parent['design']['device']
    results = {}
    for name in ('dense', 'slot-aware'):
        seed_runtime(DESIGN['seed'])
        if name == 'dense':
            model = Policy(layout.size, width)
        else:
            model = NativeSlotPolicy(layout, action_table(FORMAT), pk.ActionSpace(FORMAT).slot_size, width=DESIGN['slot_width'])
        results[name] = _fit(out, name, model.to(device).eval(), data, device, parent['learner'], deadline)
    step = str(DESIGN['steps'])
    dense, slots = (results[arm]['measures'][step]['validation']['all'] for arm in ('dense', 'slot-aware'))
    gates = {'agreement': slots['agreement']-dense['agreement'] >= DESIGN['minimum_agreement_gain'],
             'cross_entropy': dense['cross_entropy']-slots['cross_entropy'] >= DESIGN['minimum_cross_entropy_gain']}
    path = out/'report.json'
    write_json(path, {'plan': binding(plan), 'datasets': receipts, 'arms': results, 'screens': gates,
                      'advance_to_ppo': all(gates.values()), 'wall_seconds': time.perf_counter()-started})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--collision', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out, args.baseline, args.collision, args.reference), flush=True)
