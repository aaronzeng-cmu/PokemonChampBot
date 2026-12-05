"""Measure a small native Pikapro policy through complete episodes, PPO and checkpoint reload."""

import argparse
from pathlib import Path
import os
import sys
import time

import numpy as np
import psutil
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.batched_pilot import gpu_memory, optimizer_for  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, load_pikapro  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash, seed_runtime  # noqa: E402
from src.doubles.selfplay.smoke_ppo import gae, restore_rng, rng_state, state_hash  # noqa: E402


class Policy(nn.Module):
    def __init__(self, observations, actions):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(observations, 128), nn.LayerNorm(128), nn.GELU(),
                                     nn.Linear(128, 128), nn.GELU())
        self.actor = nn.Linear(128, actions)
        self.critic = nn.Linear(128, 1)

    def forward(self, obs, mask):
        encoded = self.encoder(obs)
        logs = self.actor(encoded).masked_fill(~mask, -torch.inf).log_softmax(dim=1)
        return logs, self.critic(encoded).flatten().tanh()


def _packing(corpus, team_ids):
    _, sealed_ids = reserved()
    require(not set(team_ids) & sealed_ids and set(team_ids) <= set(corpus.team_ids), 'Reserved or foreign native team')
    roster = [corpus.team(team)['packed_team'].split(']') for team in team_ids]
    require(all(len(r) == 6 for r in roster), 'Packed six-member teams required')
    return roster


def _round_groups(rows, roster):
    for mode in ('cts', 'ots'):
        group = [r for r in rows if r['mode'] == mode]
        require(group, 'Both information modes are required')
        yield mode, group, [tuple(']'.join(roster[t][i] for i in perm)
                                  for t, perm in zip(r['teams'], r['permutations'], strict=True)) for r in group]


def _gather(env, model, rows, seed, device):
    last = env.reset(seed=seed)
    episodes = last.episode.copy()
    learner_sides = np.array([r['learner_side'] for r in rows])
    active = np.ones(len(rows), dtype=bool)
    streams = [[] for _ in rows]
    rewards = np.zeros(len(rows), dtype=np.int8)
    decisions = rejections = steps = 0
    inference_seconds = simulator_seconds = 0.
    while active.any():
        require(steps < 512 and (last.episode[active] == episodes[active]).all(), 'Native active episode changed')
        lanes, sides = np.nonzero(last.needs_action & active[:, None])
        require(len(lanes), 'Native battles are waiting without a legal request')
        # Advanced indexing takes owned copies before step overwrites its buffers.
        obs, mask = last.obs[lanes, sides], last.masks[lanes, sides]
        require(mask.any(axis=1).all(), 'Native request is missing a legal action')
        start = time.perf_counter()
        with torch.no_grad():
            lp, v = model(torch.as_tensor(obs, device=device), torch.as_tensor(mask, device=device))
            chosen = torch.multinomial(lp.exp(), 1)
            actions = chosen.flatten().cpu().numpy()
            old_logs = lp.gather(1, chosen).flatten().cpu().numpy()
            old_values = v.cpu().numpy()
        inference_seconds += time.perf_counter()-start
        require(mask[np.arange(len(lanes)), actions].all(), 'Sampled a masked native action')
        wire = np.full((len(rows), 2), -1, dtype=np.int64)
        wire[lanes, sides] = actions
        start = time.perf_counter()
        last = env.step(wire)
        simulator_seconds += time.perf_counter()-start
        status = last.status[lanes, sides]
        require(np.isin(status, (-1, 1)).all(), 'Native action was unavailable or ignored')
        require(not last.truncated[active].any() and not env.take_errors(), 'Native game truncated or failed')
        for i, (lane, side) in enumerate(zip(lanes, sides, strict=True)):
            if side == learner_sides[lane]:
                streams[lane].append((obs[i], mask[i], actions[i], old_logs[i], old_values[i]))
        require((last.reward[active].sum(axis=1) == 0).all()
                and (last.reward[active & ~last.terminated] == 0).all(), 'Native terminal reward drift')
        ended = np.flatnonzero(active & last.terminated)
        scores = last.reward[ended, learner_sides[ended]]
        require(np.isin(scores, (-1, 0, 1)).all(), 'Invalid native terminal reward')
        rewards[ended] = scores
        active[ended] = False
        decisions += len(lanes)
        rejections += int((status == -1).sum())
        steps += 1
    return streams, rewards, {'decisions': decisions, 'rejections': rejections, 'request_ticks': steps,
                              'inference_seconds': inference_seconds, 'simulator_seconds': simulator_seconds}


def _arrays(streams, rewards, learner):
    advantages, targets = [], []
    for game, outcome in zip(streams, rewards, strict=True):
        require(game, 'Native terminal game lacked a learner trajectory')
        n = len(game)
        advantage, target = gae([0]*(n-1) + [outcome], [float(step[4]) for step in game],
                                [False]*(n-1) + [True], learner['gamma'], learner['gae_lambda'])
        advantages.extend(advantage)
        targets.extend(target)
    obs, mask, actions, logs, values = zip(*(step for game in streams for step in game), strict=True)
    advantages = np.asarray(advantages)
    return {'obs': np.stack(obs), 'mask': np.stack(mask), 'actions': np.asarray(actions), 'logs': np.asarray(logs),
            'values': np.asarray(values), 'targets': np.asarray(targets, dtype=np.float32),
            'advantages': ((advantages-advantages.mean()) / max(advantages.std(), 1e-8)).astype(np.float32)}


def _update(model, optimizer, data, learner, device):
    data = {k: torch.as_tensor(v, device=device) for k, v in data.items()}
    n = len(data['actions'])

    def scores(ids):
        mask = data['mask'][ids]
        lp, v = model(data['obs'][ids], mask)
        h = -(lp.exp()*lp.masked_fill(~mask, 0)).sum(dim=1)
        return lp.gather(1, data['actions'][ids, None]).flatten(), v, h

    with torch.no_grad():
        lg, v, _ = scores(slice(None))
        error = max(float((lg-data['logs']).abs().max()), float((v-data['values']).abs().max()))
    require(error <= learner['no_update_log_ratio_tolerance'], 'Native behavior likelihood/value cannot be reproduced')
    epochs = []
    for _ in range(learner['epochs']):
        optimizer.zero_grad(set_to_none=True)
        idx = torch.randperm(n).to(device)
        for ids in idx.split(learner['microbatch']):
            lg, v, entropy = scores(ids)
            ratio = (lg-data['logs'][ids]).exp()
            advantage = data['advantages'][ids]
            clip = learner['clip_ratio']
            policy = -torch.minimum(ratio*advantage, ratio.clamp(1-clip, 1+clip)*advantage).mean()
            value = (v-data['targets'][ids]).square().mean()
            loss = policy + learner['value_coefficient']*value - learner['entropy_coefficient']*entropy.mean()
            require(bool(torch.isfinite(loss)), 'Nonfinite native PPO objective')
            (loss*(len(ids)/n)).backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), learner['max_gradient_norm'], error_if_nonfinite=True)
        require(float(norm) > 0, 'Native PPO gradient is zero')
        optimizer.step()
        with torch.no_grad():
            delta = scores(slice(None))[0] - data['logs']
            kl = float((delta.exp()-1-delta).mean())
        require(np.isfinite(kl), 'Native PPO KL is nonfinite')
        epochs.append(kl)
        if kl > learner['target_kl']:
            break
    return {'steps': len(epochs), 'per_epoch_kl': epochs, 'max_behavior_error': error, 'samples': n}


def run(out, control_plan, threads, *, seed=2026112707, milestones=None, initial_checkpoint=None, deadline=float('inf')):
    start = time.perf_counter()
    out = fresh_output(out)
    out.mkdir(parents=True)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    pikapro = load_pikapro()
    from pikapro.rl import VecEnv

    seed_runtime(seed)
    plan = archive.strict_json(control_plan)
    parent, _, _, corpora = assets(open_corpora=True)
    roster = _packing(corpora['train'], plan['pool'])
    cfg = plan['config']
    device = parent['design']['device']
    learner = parent['learner'] | {'epochs': 2, 'microbatch': cfg['microbatch']}
    env_options = {'threads': threads, 'masks': 'joint', 'opponent': 'external',
                   'reward': 'terminal', 'hp': 'percent', 'max_turns': 200, 'spin_us': 0}
    first = VecEnv(FORMAT, n=1, teams=tuple(']'.join(team) for team in roster[:2]), **env_options)
    dims = (first.obs_shape[-1], first.mask_width)
    del first
    model = Policy(*dims).to(device).eval()
    optimizer = optimizer_for(model, learner)
    if initial_checkpoint is not None:
        initial_state = torch.load(archive.checked(initial_checkpoint), map_location='cpu', weights_only=True)
        require(initial_state['cursor'] == {'games': 0, 'rounds': 0} and not initial_state['optimizer']['state'],
                'A native warm start must precede all PPO updates')
        model.load_state_dict(initial_state['model'], strict=True)
        optimizer.load_state_dict(initial_state['optimizer'])
        restore_rng(initial_state['rng'])
    setup_seconds = time.perf_counter() - start
    results = []
    n = cfg['games_per_round']
    initial = None
    if milestones is not None:
        require(0 in milestones and cfg['rounds'] in milestones and max(milestones) == cfg['rounds'],
                'A native study must save its initial and final checkpoints')
        initial_path = out / 'initial.pt'
        torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(),
                    'cursor': {'rounds': 0, 'games': 0}}, initial_path)
        initial = binding(initial_path)
    for i in range(cfg['rounds']):
        require(time.perf_counter() < deadline, 'Native PPO time budget exhausted')
        wall = time.perf_counter()
        streams, rewards, phases = [], [], []
        rows = plan['round_rows'][i*n:(i+1)*n]
        begin = time.perf_counter()
        for j, (mode, group, pairs) in enumerate(_round_groups(rows, roster)):
            env = VecEnv(FORMAT, n=len(group), teams=pairs, ots=mode=='ots', **env_options)
            s, r, p = _gather(env, model, group, seed+2*i+j, device)
            del env  # Native worker threads are owned by the environment.
            streams.extend(s)
            rewards.extend(r)
            phases.append({'mode': mode, 'games': len(s)} | p)
        collection = time.perf_counter() - begin
        begin = time.perf_counter()
        arrays = _arrays(streams, rewards, learner)
        retain = milestones is None or i+1 in milestones
        trajectory = out / (f'round-{i:03}.npz' if retain else 'latest-rollout.npz')
        np.savez_compressed(trajectory, **arrays, rewards=rewards)
        with np.load(trajectory) as stored:
            stored = {key: stored[key] for key in arrays}
        require(all(np.array_equal(arrays[key], stored[key]) for key in arrays), 'Native trajectory storage drift')
        storage = time.perf_counter() - begin
        before = parameter_hash(model)
        begin = time.perf_counter()
        update = _update(model, optimizer, stored, learner, device)
        optimization = time.perf_counter() - begin
        require(parameter_hash(model) != before, 'Native PPO did not change parameters')
        begin = time.perf_counter()
        checkpoint = None
        if retain:
            state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(),
                     'cursor': {'rounds': i+1, 'games': len(rewards)*(i+1)}}
            path = out / f'round-{i:03}.pt'
            torch.save(state, path)
            checkpoint = binding(path)
        stats = gpu_memory(device)
        checkpoint_seconds = time.perf_counter() - begin
        results.append({'games': len(rewards), 'phases': phases, 'collection': collection, 'storage': storage,
                        'update': update, 'optimization': optimization, 'checkpoint_seconds': checkpoint_seconds,
                        'wall_seconds':time.perf_counter()-wall, 'checkpoint': checkpoint, 'gpu': stats})
        if retain or (i+1) % 32 == 0:
            print(f'native round {i}: {len(rewards)} games in {results[-1]["wall_seconds"]:.2f}s', flush=True)
    restored = torch.load(archive.checked(results[-1]['checkpoint']), map_location='cpu', weights_only=True)
    require(state_hash(state) == state_hash(restored), 'Native checkpoint state drift')
    fresh = Policy(*dims).to(device).eval()
    fresh.load_state_dict(restored['model'])
    fresh_optimizer = optimizer_for(fresh, learner)
    fresh_optimizer.load_state_dict(restored['optimizer'])
    require(parameter_hash(fresh) == parameter_hash(model)
            and state_hash(fresh_optimizer.state_dict()) == state_hash(optimizer.state_dict()),
            'Native checkpoint failed to restore learner or optimizer')
    steady = results[1:] or results
    memory = psutil.Process().memory_info()
    report = {
        'control_schedule': binding(control_plan), 'wheel_version': pikapro.__version__, 'seeds_start': seed,
        'format': FORMAT, 'options': env_options, 'setup_seconds': setup_seconds,
        'parameters': sum(p.numel() for p in model.parameters()), 'observation': dims[0], 'actions': dims[1],
        'games_per_hour_steady': 3600*sum(r['games'] for r in steady) / sum(r['wall_seconds'] for r in steady),
        'decisions_per_second_collection': sum(p['decisions'] for r in steady for p in r['phases'])
        / sum(r['collection'] for r in steady),
        'source_sha256': file_hash(Path(__file__)), 'wall_seconds':time.perf_counter()-start,
        'rss_bytes': memory.rss, 'peak_rss_bytes': getattr(memory, 'peak_wset', None), 'rounds': results,
        'initial_checkpoint': initial, 'starting_from': initial_checkpoint,
        'checkpoint_reload_equal': True, 'scope': 'Native network and self-play with matched team pairs and round sizes',
    }
    path = out / 'profile.json'
    write_json(path, report)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--control-plan', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--initial-checkpoint', type=Path)
    args = parser.parse_args()
    print(run(args.out, args.control_plan, args.threads,
              initial_checkpoint=binding(args.initial_checkpoint) if args.initial_checkpoint else None))
