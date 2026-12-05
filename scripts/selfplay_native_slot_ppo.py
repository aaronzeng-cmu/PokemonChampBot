"""Compare qualified native action representations at equal PPO sample and update budgets."""

import argparse
from pathlib import Path
import os
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts import selfplay_native_evaluate as evaluate, selfplay_native_profile as native  # noqa: E402
from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from scripts.selfplay_native_study import _interval  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.batched_pilot import optimizer_for  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.native_slot_policy import NativeSlotPolicy, SlotObservation  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash, seed_runtime  # noqa: E402
from src.doubles.selfplay.smoke_ppo import rng_state, state_hash  # noqa: E402


ARMS = ('dense', 'slot-aware')
GATES = {'minimum_primary_score': .45, 'minimum_paired_gain': .10, 'minimum_paired_lower': 0.,
         'minimum_independent_lower': -.05, 'maximum_loss_from_imitation': .03}


class VectorStep:
    def __init__(self, raw, obs):
        self.raw, self.obs = raw, obs

    def __getattr__(self, item):
        return getattr(self.raw, item)


class SlotVector:
    """Leave the vector simulator and its legal masks unchanged while encoding each request."""

    def __init__(self, env, layout):
        self.env, self.layout = env, layout

    def reset(self, seed):
        step = self.env.reset(seed=seed)
        self.first_episode = step.episode.copy()
        return self._encode(step)

    def step(self, actions):
        return self._encode(self.env.step(actions))

    def take_errors(self):
        return self.env.take_errors()

    def _encode(self, step):
        shape = (*step.obs.shape[:2], self.layout.size)
        features = np.zeros(shape, dtype=np.float32)
        new = step.needs_action & (step.episode == self.first_episode)[:, None]
        for lane, side in zip(*np.nonzero(new), strict=True):
            view = self.env.view(int(lane), int(side))
            features[lane, side] = self.layout.encode(step.obs[lane, side], view)
        return VectorStep(step, features)


def _train(out, model, rows, roster, cfg, options, seed, layout, learner, device, sample_count, deadline):
    from pikapro.rl import VecEnv

    out.mkdir()
    seed_runtime(seed)
    optimizer = optimizer_for(model, learner)
    n = cfg['games_per_round']
    rounds = cfg['rounds']
    stats = []
    started = time.perf_counter()
    for i in range(rounds):
        require(time.perf_counter() < deadline, 'Matched native PPO exceeded its wall budget')
        began = time.perf_counter()
        streams, rewards = [], []
        for j, (mode, part, teams) in enumerate(native._round_groups(rows[i*n:(i+1)*n], roster)):
            env = SlotVector(VecEnv(native.FORMAT, n=len(part), teams=teams, ots=mode=='ots', **options), layout)
            s, r, _ = native._gather(env, model, part, seed+2*i+j, device)
            streams.extend(s)
            rewards.extend(r)
            del env
        collection = time.perf_counter()-began
        raw = native._arrays(streams, rewards, learner)
        available = len(raw['actions'])
        require(available >= sample_count, 'Completed round cannot meet its matched learner sample quota')
        rng = np.random.default_rng([seed, i])
        indices = np.sort(rng.choice(available, sample_count, replace=False))
        matched = {k: v[indices] for k, v in raw.items()}
        path = out/'rollout.npz'
        np.savez_compressed(path, **matched)
        with np.load(path, allow_pickle=False) as saved:
            stored = {k: saved[k] for k in matched}
        require(all(np.array_equal(value, stored[key]) for key, value in matched.items()), 'Structured PPO dataset changed on disk')
        previous = parameter_hash(model)
        step = native._update(model, optimizer, stored, learner, device)
        require(step['steps'] == learner['epochs'] and step['samples'] == sample_count
                and parameter_hash(model) != previous, 'Matched optimizer step count or update changed')
        stats.append({'round': i+1, 'games': len(rewards), 'samples_available': available, 'update': step,
                      'collection_seconds': collection, 'seconds': time.perf_counter()-began})
        if (i+1) % 32 == 0:
            print(f'{out.name}: {i+1}/{rounds} PPO rounds', flush=True)
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(),
             'cursor': {'rounds': rounds, 'games': n*rounds, 'samples': rounds*sample_count}}
    checkpoint = out/'final.pt'
    torch.save(state, checkpoint)
    restored = torch.load(checkpoint, weights_only=True, map_location='cpu')
    require(state_hash(state) == state_hash(restored), 'Structured PPO checkpoint reload changed')
    seconds = time.perf_counter()-started
    receipt = {'checkpoint': binding(checkpoint), 'rounds': stats, 'cursor': state['cursor'],
               'wall_seconds': seconds, 'games_per_hour': 3600*n*rounds/seconds}
    write_json(out/'profile.json', receipt)
    return receipt


def run(out, imitation, control, evaluation_plan):
    started = time.perf_counter()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    pk = native.load_pikapro()
    from pikapro.rl import VecEnv, action_table

    fit = archive.strict_json(imitation)
    require(fit['advance_to_ppo'] and all(fit['screens'].values()), 'Held-out slot imitation gates must pass before PPO')
    fit_plan = archive.strict_json(archive.checked(fit['plan']))
    archive.checked(fit_plan['policy'])
    design = fit_plan['design']
    deadline = started+design['max_wall_seconds']-fit['wall_seconds']-120
    require(deadline-started > 1800, 'Insufficient budget remains for the matched PPO and battle comparison')
    base = archive.strict_json(control)
    old = archive.strict_json(archive.checked(base['plan']))
    train_plan = archive.strict_json(archive.checked(old['training']))
    cfg = train_plan['config']
    rows, training = train_plan['round_rows'], train_plan['pool']
    require(len(rows) == cfg['rounds']*cfg['games_per_round'] == design['ppo_games_if_qualified'],
            'Training game budget or historic pairing changed')
    ev = archive.strict_json(evaluation_plan)
    eval_rows = ev['rows']
    teams = archive.strict_json(archive.checked(ev['teams']))['teams']
    require(len(eval_rows) == 384 and all('mirror_id' in r for r in eval_rows), 'A side-swapped spent evaluation is required')
    aliases, forbidden = reserved()
    require(not forbidden.intersection(training+teams['ids']) and not aliases.intersection(teams['families'].values()),
            'Matched native PPO crossed the reservation')
    parent, dex, corpora, work, pin = settings()
    corpus = corpora['train']
    source_families = {corpus.team(team)['family_id'] for team in training}
    require(source_families.isdisjoint(teams['families'].values()) and source_families.isdisjoint(aliases),
            'Training and spent battle-evaluation families overlap')
    roster = native._packing(corpus, training)
    options = {'threads': old['design']['threads'], 'masks': 'joint', 'opponent': 'external',
               'reward': 'terminal', 'hp': 'percent', 'max_turns': 200, 'spin_us': 0}
    schema = VecEnv(native.FORMAT, n=1, teams=tuple(']'.join(team) for team in roster[:2]), **options)
    layout = SlotObservation.from_columns(schema.observation['columns'])
    actions = schema.mask_width
    del schema
    require(fit_plan['dimensions'] == {'observations': layout.size, 'actions': actions}, 'Slot-aware PPO schema changed')
    out = fresh_output(out)
    out.mkdir(parents=True)
    plan = out/'plan.json'
    samples = design['ppo_samples_per_round_if_qualified']
    updates = design['ppo_updates_per_round_if_qualified']
    write_json(plan, {'imitation': binding(imitation), 'control': binding(control), 'training': old['training'],
                      'evaluation': binding(evaluation_plan), 'gates': GATES, 'source': binding(Path(__file__)),
                      'options': options, 'updates_per_round': updates, 'samples_per_round': samples,
                      'evaluation_source': file_hash(Path(evaluate.__file__)), 'final_family_games': 0})
    fast_path.enable()
    device = parent['design']['device']
    learner = parent['learner'] | {'epochs': updates, 'microbatch': cfg['microbatch']}
    seed = old['design']['train_seed']
    family_index = {f: i for i, f in enumerate(sorted(set(teams['families'].values())))}
    ownership = np.array([[family_index[teams['families'][teams['ids'][i]]] for i in row['teams']] for row in eval_rows])
    eval_work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    results, scores = {}, {}
    for name in ARMS:
        model = (native.Policy(layout.size, actions) if name == 'dense' else
                 NativeSlotPolicy(layout, action_table(native.FORMAT), pk.ActionSpace(native.FORMAT).slot_size,
                                  width=design['slot_width'])).to(device).eval()
        artifact = fit['arms'][name]
        model.load_state_dict(torch.load(archive.checked(artifact['checkpoint']), weights_only=True, map_location='cpu'))
        require(parameter_hash(model) == artifact['model_sha256'], 'Imitation policy changed')
        states = out/name
        states.mkdir()
        scores[name] = {'before': {}, 'after': {}}
        pre = evaluate.play(states/'before', model, eval_rows, eval_work, pin, corpora, dex, 'heuristic',
                            deadline=deadline, encode=layout.encode)
        scores[name]['before']['heuristic'] = pre | {'interval': _interval((np.asarray(pre['outcomes'])+1)/2, ownership)}
        results[name] = _train(states/'ppo', model, rows, roster, cfg, options, seed, layout, learner, device, samples, deadline)
        final = torch.load(archive.checked(results[name]['checkpoint']), weights_only=True, map_location='cpu')
        model.load_state_dict(final['model'])
        for opponent in evaluate.OPPONENTS:
            result = evaluate.play(states/opponent, model, eval_rows, eval_work, pin, corpora, dex, opponent,
                                   deadline=deadline, encode=layout.encode, visible_gender_helper=True)
            scores[name]['after'][opponent] = result | {'interval': _interval((np.asarray(result['outcomes'])+1)/2, ownership)}
            print(f'{name} vs {opponent}: {100*result["score"]:.1f}%', flush=True)
        write_json(states/'scores.json', scores[name])
    paired = {opp: _interval((np.asarray(scores['slot-aware']['after'][opp]['outcomes'])
                              - np.asarray(scores['dense']['after'][opp]['outcomes']))/2, ownership)
              for opp in evaluate.OPPONENTS}
    current = scores['slot-aware']
    p = current['after']['heuristic']['score']
    checks = {'primary_absolute': p >= GATES['minimum_primary_score'],
              'primary_paired': paired['heuristic']['score'] >= GATES['minimum_paired_gain']
                   and paired['heuristic']['lower95'] > GATES['minimum_paired_lower'],
              'independent': paired['helper']['lower95'] >= GATES['minimum_independent_lower'],
              'warm_retention': p >= current['before']['heuristic']['score']-GATES['maximum_loss_from_imitation']}
    report = out/'report.json'
    write_json(report, {'plan': binding(plan), 'training': {a: binding(out/a/'ppo/profile.json') for a in ARMS},
                        'scores': {a: binding(out/a/'scores.json') for a in ARMS}, 'paired': paired, 'screens': checks,
                        'advance_to_incumbent_comparison': all(checks.values()),
                        'wall_seconds_with_imitation': fit['wall_seconds']+time.perf_counter()-started,
                        'final_family_games': 0})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--imitation', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--evaluation-plan', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out, args.imitation, args.control, args.evaluation_plan), flush=True)
