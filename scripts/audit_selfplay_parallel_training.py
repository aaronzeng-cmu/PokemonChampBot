"""Verify cold PPO continuation and the archived real held-choice regression."""

import argparse
from pathlib import Path
import os
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts.selfplay_train_loop import make_pool, pikapro_corrections  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path, parallel_training, rollout_storage  # noqa: E402
from src.doubles.selfplay import tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.defensive_parity import fixture_pin, load_fixture  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
from src.doubles.selfplay.smoke_ppo import restore_rng, state_hash  # noqa: E402


def checkpoint_state(ref):
    manifest = archive.manifest(archive.checked(ref))
    state = torch.load(archive.checked(manifest['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state_hash(state) == manifest['state_sha256'], 'Checkpoint state drift')
    return state, manifest


def correction(out, previous):
    # These exact two teams and this exact game were already exposed by P3BQ
    # and finished by the P3BR integration. They never enter a PPO update.
    pin = fixture_pin()
    fixture, build, corpus = load_fixture(pin)
    integration = archive.envelope(archive.checked(pin))
    historical = archive.envelope(archive.checked(integration['basis']))
    state, manifest = checkpoint_state(integration['real_request_correction_checkpoint'])
    old = rollout_storage.loads(bytes(state['collector'].tolist()))
    models, optimizer, _ = learning.initialize(historical, manifest['contract']['seed'])
    for role, model in models.items():
        model.load_state_dict(state['models'][role])
    require({role: parameter_hash(model) for role, model in models.items()} == manifest['versions'],
            'Fixture behavior version drift')
    optimizer.load_state_dict(state['optimizer'])
    restore_rng(state['rng'])
    _, _, proposal, _ = assets()
    base = archive.manifest(pools.PLAN)
    work = proposal | {'build': binding(build), 'sources': base['sources'], 'source_digest': base['source_digest'],
                       'design': proposal['design'] | {'pool_width': old['width'],
                                                       'maximum_inference_batch': old['maximum_batch']},
                       'pool': {'selected': {'final': fixture['team_ids']}, 'corpora': {'final': binding(corpus.path)}}}
    row = dict(fixture['spec'], teams=[0, 1])
    dex = archive.strict_json(archive.checked(work['dex']))
    fast_path.enable()
    fast_path.enable_encoding_cache()
    with make_pool('pikapro', work, binding(pools.PLAN), {'final': corpus}, purpose='final') as pool:
        games = out / 'games'
        games.mkdir()
        if previous is None:
            batch = learning.TacticalCollector(pool, pool.ids, models, [row], dex=dex)
            for _ in fixture['history']:
                batch.tick()
            session, = batch.sessions.values()
            reject = session.history[-1]
            expected = fixture['history'][-1]
            require(reject.get('correction_side') == expected['correction_side']
                    and all(reject[key] == expected[key] for key in ('before', 'after', 'rewards'))
                    and session.held[1-reject['correction_side']] is not None, 'Real Pikapro correction fixture drift')
            require(learning.population_rng(batch.policy) == learning.population_rng(_archived_policy(models, row, old, dex)),
                    'Archived correction prefix consumed different RNG')
            shard = parallel_training._save_shard(out, 0, batch)
            finished = batch.finish()
            records = parallel_training._write_games(games, [row], finished, parameter_hash(models['learner']))
            policy = batch.policy
        else:
            original = archive.strict_json(previous)
            shard = original['shard']
            policy, (records, _) = parallel_training._collect(pool, models, dex, [row], 0, games, shard, None)
    stored = learning.read_batch(games, [row], records)
    _, errors = learning.pack_and_audit(models, policy, stored, [row], historical['learner'],
                                        for_ppo=False)
    corrected = pikapro_corrections(work, 'final', [row], stored)
    require(shard['held'] == 1 and corrected['games'] == 1 and corrected['corrections'] >= 1,
            'Held choice was not exercised')
    receipt = {
        'fixture': pin, 'shard': shard, 'game': records[0]['storage']['sha256'],
        'target': learning.target(models, optimizer, learning.population_rng(policy)),
        'correction_replays': corrected, 'behavior_errors': errors,
    }
    if previous is not None:
        require(receipt == original, 'Held-choice game, RNG or policy differs after a cold restart')
    return receipt


def _archived_policy(models, row, old, dex):
    population = learning.TacticalPopulation(models, [row], old['maximum_batch'], dex)
    population.restore(old['policy'])
    return population


def compare(control, resumed):
    a, b = [archive.strict_json(p / 'report.json') for p in (control, resumed)]
    require(a['config'] == b['config'] and a['sources'] == b['sources'], 'Mismatched comparison config')
    rounds = []
    for x, y in zip(a['rounds'], b['rounds'], strict=True):
        for key in ('hashes', 'samples', 'actor_decisions', 'cursor', 'target', 'learning', 'update_audit',
                    'behavior_errors', 'reference_correction_replays'):
            require(x[key] == y[key], f'Round {x["round"]} differs after restart in {key}')
        require(checkpoint_state(x['checkpoint'])[1]['state_sha256']
                == checkpoint_state(y['checkpoint'])[1]['state_sha256'], 'Saved boundary state differs')
        rounds.append({'round': x['round'], 'games': x['games'], 'target': x['target']})
    ev_a, ev_b = a['evaluation'], b['evaluation']
    for key in ('games', 'wins', 'draws', 'losses', 'score', 'strata', 'decisions', 'artifact_version'):
        require(ev_a[key] == ev_b[key], 'Reloaded model evaluation differs: ' + key)
    for entry in (ev_a, ev_b):
        archive.checked(entry['game_index'])
    require(ev_a['game_index']['sha256'] == ev_b['game_index']['sha256'], 'Evaluation game receipts differ')
    return {'rounds': rounds, 'evaluated_games': ev_a['games'], 'evaluation_score': ev_a['score'],
            'evaluation_game_index_sha256': ev_a['game_index']['sha256'], 'identical': True}


def compare_single(parallel, single):
    plan = archive.strict_json(parallel / 'plan.json')
    width = plan['config']['games_per_round']
    rounds = []
    for i in range(plan['config']['rounds']):
        a, b = [p / f'round-{i:03}' for p in (parallel, single)]
        rows = plan['round_rows'][width*i:width*(i+1)]
        left, right = [learning.checked_index(p / 'games', rows) for p in (a, b)]
        ignored = {'old_log_probability', 'old_value', 'policy_version'}
        logs = values = 0.
        for row, x, y in zip(rows, left, right, strict=True):
            xg = learning.read_batch(a / 'games', [row], [x])[0]
            yg = learning.read_batch(b / 'games', [row], [y])[0]
            xs, ys = xg.pop('trajectories'), yg.pop('trajectories')
            require(xg == yg, 'Single-process control changed an outcome or boundary')
            for xstream, ystream in zip(xs, ys, strict=True):
                for u, v in zip(xstream, ystream, strict=True):
                    require({k: u[k] for k in u.keys()-ignored} == {k: v[k] for k in v.keys()-ignored},
                            'Single-process control changed an action or actor view')
                    logs = max(logs, abs(u['old_log_probability'] - v['old_log_probability']))
                    values = max(values, abs(u['old_value'] - v['old_value']))
        x, y = [archive.strict_json(p / 'rollout.json') for p in (a, b)]
        require(logs <= 5e-4 and values <= 5e-4 and all(x[k] == y[k] for k in ('games', 'boundaries', 'samples', 'cursor'))
                and all(x['target'][k] == y['target'][k] for k in ('global_rng', 'player_rng')),
                'Single-process control behavior, count or RNG drift')
        xs, ys = [checkpoint_state(entry['checkpoint'])[0]['models']['learner'] for entry in (x, y)]
        require(xs.keys() == ys.keys()
                and all(torch.equal(tensor, ys[key]) for key, tensor in xs.items() if not tensor.is_floating_point()),
                'Frozen integer or boolean model buffers changed')
        difference = max(float((tensor-ys[key]).abs().max())
                         for key, tensor in xs.items() if tensor.is_floating_point())
        rounds.append({'games': width, 'round': i, 'max_log_probability_delta': logs,
                       'max_value_delta': values, 'max_parameter_delta': difference})
    return {'rounds': rounds, 'choices_views_rewards_and_rng_equal': True}


def compare_native(profile_path):
    import numpy as np
    from scripts import selfplay_native_profile as native
    from src.doubles.selfplay.batched_pilot import optimizer_for
    from src.doubles.selfplay.smoke_model import seed_runtime
    from src.doubles.selfplay.smoke_ppo import rng_state

    stat = archive.strict_json(profile_path)
    plan = archive.strict_json(archive.checked(stat['control_schedule']))
    round_index = len(stat['rounds'])-1
    require(round_index > 0, 'Expected at least two native checkpoint boundaries')
    seed = stat['seeds_start']
    native.load_pikapro()
    from pikapro.rl import VecEnv

    seed_runtime(seed)
    parent, _, _, corpora = assets(open_corpora=True)
    roster = native._packing(corpora['train'], plan['pool'])
    device = parent['design']['device']
    learner = parent['learner'] | {'epochs': 2, 'microbatch': plan['config']['microbatch']}
    model = native.Policy(stat['observation'], stat['actions']).to(device).eval()
    optimizer = optimizer_for(model, learner)
    before, expected = [torch.load(archive.checked(row['checkpoint']), map_location='cpu', weights_only=True)
                        for row in stat['rounds'][-2:]]
    model.load_state_dict(before['model'])
    optimizer.load_state_dict(before['optimizer'])
    restore_rng(before['rng'])
    n = stat['rounds'][-1]['games']
    require(before['cursor'] == {'games': round_index*n, 'rounds': round_index}, 'Native checkpoint cursor drift')
    rows = plan['round_rows'][round_index*n:(round_index+1)*n]
    streams, rewards = [], []
    for i, (mode, group, teams) in enumerate(native._round_groups(rows, roster)):
        env = VecEnv(stat['format'], n=len(group), teams=teams, ots=mode=='ots', **stat['options'])
        steps, scores, _ = native._gather(env, model, group, seed+2*round_index+i, device)
        del env
        streams.extend(steps)
        rewards.extend(scores)
    packed = native._arrays(streams, rewards, learner)
    trajectory = profile_path.parent / f'round-{round_index:03}.npz'
    with np.load(trajectory) as original:
        require(np.array_equal(original['rewards'], rewards)
                and all(np.array_equal(array, original[key]) for key, array in packed.items()),
                'Native cold PPO trajectory differs')
    metrics = native._update(model, optimizer, packed, learner, device)
    actual = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(),
              'cursor': {'games': (round_index+1)*n, 'rounds': round_index+1}}
    require(metrics == stat['rounds'][-1]['update'] and state_hash(expected) == state_hash(actual),
            'Native cold update or saved state differs')
    return {'games': n, 'round': round_index, 'profile': binding(profile_path), 'state_sha256': state_hash(actual),
            'identical_trajectories_optimizer_and_rng': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    modes = parser.add_subparsers(dest='mode', required=True)
    corr = modes.add_parser('correction')
    corr.add_argument('--previous', type=Path)
    matched = modes.add_parser('compare')
    matched.add_argument('control', type=Path)
    matched.add_argument('resumed', type=Path)
    single = modes.add_parser('compare-single')
    single.add_argument('parallel', type=Path)
    single.add_argument('single', type=Path)
    native = modes.add_parser('compare-native')
    native.add_argument('profile', type=Path)
    args = parser.parse_args()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    out = fresh_output(args.out)
    out.mkdir(parents=True)
    if args.mode == 'correction':
        result = correction(out, args.previous)
    elif args.mode == 'compare':
        result = compare(args.control, args.resumed)
    elif args.mode == 'compare-single':
        result = compare_single(args.parallel, args.single)
    else:
        result = compare_native(args.profile)
    path = out / 'report.json'
    write_json(path, result)
    print(path)


if __name__ == '__main__':
    main()
