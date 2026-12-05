"""Play a native Pikapro checkpoint against the project's independent opponents."""

import argparse
from collections import Counter
from pathlib import Path
import os
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools, selfplay_m4_long_ppo as long_ppo  # noqa: E402
from scripts.selfplay_native_profile import Policy  # noqa: E402
from scripts.selfplay_train_loop import make_pool, pikapro_corrections  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay import tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.diverse_opponents import JointHeuristic  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.pikapro_env import _format_id, load_pikapro  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.restricted_collector import PolicyDecision  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash, seed_runtime  # noqa: E402
from src.doubles.selfplay.tactical_teacher import TacticalTeacher  # noqa: E402

OPPONENTS = ('heuristic', 'variant', 'helper')
SELECTION_LAW = 'native-player-mask-required-switch-v2'


class PlayerChannel:
    """Build inputs using only the player's protocol, requests and own team."""

    def __init__(self, side, team, *, encode=None):
        from pikapro.rl import ChannelSession

        self.session = ChannelSession(_format_id(), masks='joint', username=f'p{side+1}', team=team)
        self.side, self.cursor, self.opened = side, 0, False
        self.encode = encode

    def update(self, game):
        battle = game.battle
        self.session.feed_many(battle.log(f'p{self.side+1}', start=self.cursor))
        self.cursor = battle.event_count
        if not self.opened and game.mode == 'ots':
            self.session.feed_many(battle.open_team_sheets())
        self.opened = True
        request = battle.request_json(self.side)
        require(request, 'The native actor is missing its own request')
        self.session.feed('|request|' + request)
        require(self.session.needs_action and not self.session.error and not self.session.unknown_names,
                'Player channel failed to reconstruct the request')
        obs = self.session.obs
        if self.encode is not None:
            obs = self.encode(obs, self.session.view)
        return obs, self.session.mask


def required_switch_mask(mask, double_pass, commands):
    """Keep the player's native swaps when a forced request disallows double pass."""
    if not mask[double_pass] or 'pass, pass' in commands:
        return mask
    mask = mask.copy()
    mask[double_pass] = False
    require(mask.any(), 'Native forced switch has no replacement action')
    return mask


def _behavior_version(model):
    return f'{SELECTION_LAW}:{parameter_hash(model)}'


class NativePopulation:
    """Batch the native learner. Delegate the other player to its own policy."""

    def __init__(self, collector, model, rows, opponent, *, encode=None):
        self.collector, self.model, self.opponent = collector, model, opponent
        self.learner_version = _behavior_version(model)
        self.rows = {r['id']: r for r in rows}
        self.device = next(model.parameters()).device
        self.channels = {}
        self.masked_double_pass = 0
        self.encode = encode
        self.rng = {r['id']: torch.Generator(device=self.device).manual_seed(r['policy_seeds'][r['learner_side']])
                    for r in rows}

    def versions(self, row):
        result = [self.opponent.version, self.opponent.version]
        result[row['learner_side']] = self.learner_version
        return result

    def guard(self):
        require(_behavior_version(self.model) == self.learner_version, 'Evaluation policy changed')

    def select_many(self, requests):
        adapter = self.collector.pool.adapter
        active = {s.spec['id']: s.index for s in self.collector.sessions.values()}
        result, own, observations, masks = {}, [], [], []
        for (game_id, side), actor in requests:
            if side != self.rows[game_id]['learner_side']:
                result[game_id, side] = self.opponent.decision(actor)
                continue
            game = adapter.pool.games[adapter.ids[active[game_id]]]
            if game_id not in self.channels:
                self.channels[game_id] = PlayerChannel(side, game.battle.teams(packed=True)[side], encode=self.encode)
            channel = self.channels[game_id]
            obs, mask = channel.update(game)
            require(mask.any(), 'Native observation has no legal action')
            commands = game.bridge.call({'op': 'menu', 'id': game.gid, 'side': side})['choices']
            if actor.phase in ('pivot', 'replacement'):
                space = channel.session.view.space
                double_pass = space.joint_index([space.pass_index, space.pass_index])
                constrained = required_switch_mask(mask, double_pass, commands)
                self.masked_double_pass += constrained is not mask
                mask = constrained
            own.append((game_id, side, channel, commands))
            observations.append(obs)
            masks.append(mask)
        if not own:
            return result
        with torch.no_grad():
            logs, values = self.model(torch.as_tensor(np.stack(observations), device=self.device),
                                      torch.as_tensor(np.stack(masks), device=self.device))
            for i, (game_id, side, channel, typed) in enumerate(own):
                action = int(torch.multinomial(logs[i].exp(), 1, generator=self.rng[game_id]))
                command = channel.session.choice(action)
                require(command in typed, 'Native choice is absent from the typed command menu: ' + command)
                result[game_id, side] = PolicyDecision(typed.index(command), float(logs[i, action]),
                                                       float(values[i]), self.learner_version)
        return result


class NativeCollector(learning.TacticalCollector):
    def __init__(self, pool, model, rows, opponent, *, encode=None):
        self.pool, self.team_ids, self.rows = pool, list(pool.ids), rows
        self.maximum_boundaries = pool.m['design']['maximum_boundaries']
        self.training = False
        self.cursor, self.ticks, self.sessions, self.completed = 0, 0, {}, {}
        self.policy = NativePopulation(self, model, rows, opponent, encode=encode)
        self._fill()


def _opponent(name, dex):
    if name == 'helper':
        return HelperMaxDamage(dex)
    opponent = JointHeuristic(dex) if name == 'heuristic' else TacticalTeacher(dex, conservative=True)
    opponent.types.setdefault('???', {})
    return opponent


def play(out, model, rows, work, pin, corpora, dex, name, *, deadline=float('inf'), encode=None, visible_gender_helper=False):
    started = time.perf_counter()
    out.mkdir()
    version = _behavior_version(model)
    writer = learning.GameWriter(out / 'games', rows, version)
    opponent = HelperMaxDamage(dex, visible_gender=True) if name == 'helper' and visible_gender_helper else _opponent(name, dex)
    wins = Counter()
    corrections = Counter()
    outcomes = []
    masked_double_pass = 0
    try:
        with make_pool('pikapro', work, pin, corpora) as pool:
            for offset in range(0, len(rows), 64):
                share = rows[offset:offset+64]
                collector = NativeCollector(pool, model, share, opponent, encode=encode)
                games = collector.finish(deadline, failure_path=out / f'failure-{offset:06}')
                masked_double_pass += collector.policy.masked_double_pass
                writer.append(share, games)
                stored = learning.read_batch(out / 'games', share, writer.records[-len(share):])
                corrections.update(pikapro_corrections(work, 'train', share, stored))
                for row, game in zip(share, stored, strict=True):
                    scores = game['rewards']
                    for side, expected_version in enumerate(collector.policy.versions(row)):
                        require(all(step['policy_version'] == expected_version for step in game['trajectories'][side]),
                                'Native evaluation actor version drift')
                    outcome = scores[row['learner_side']]
                    outcomes.append(outcome)
                    wins[outcome] += 1
            writer.finish()
        index = out / 'games' / 'games.json'
        learning.checked_index(out / 'games', rows)
        return {'learner': version, 'opponent': opponent.version, 'score': (wins[1]+.5*wins[0])/len(rows),
                'wins': wins[1], 'draws': wins[0], 'losses': wins[-1], 'outcomes': outcomes,
                'games': binding(index), 'corrections': corrections, 'helper_calls': getattr(opponent, 'calls', 0),
                'helper_failures': getattr(opponent, 'failures', 0), 'masked_double_pass': masked_double_pass,
                'seconds': time.perf_counter()-started}
    finally:
        if name == 'helper':
            opponent.close()


def run(out, profile, count, seed):
    started = time.perf_counter()
    require(type(count) is int and count >= 4, 'A native evaluation needs at least four games per opponent')
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    out = fresh_output(out)
    out.mkdir(parents=True)
    native = load_pikapro()
    seed_runtime(seed)
    parent, _, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex']))
    stat = archive.strict_json(profile)
    require(stat['wheel_version'] == native.__version__, 'Native wheel version drift')
    model = Policy(stat['observation'], stat['actions']).to(parent['design']['device']).eval()
    checkpoint = stat['rounds'][-1]['checkpoint']
    require(stat['checkpoint_reload_equal'], 'Native checkpoint was not replay-verified')
    state = torch.load(archive.checked(checkpoint), weights_only=True, map_location='cpu')
    model.load_state_dict(state['model'])
    fast_path.enable()
    _, teams, _ = long_ppo.load(ROOT/'tmp/selfplay-m4-longppo-01/basis')
    aliases, reserved = long_ppo.reserved()
    require(not reserved & set(teams['ids']) and not aliases & set(teams['families'].values()),
            'Native evaluation crossed the reserved development panel')
    pin = binding(pools.PLAN)
    base = archive.manifest(pools.PLAN)
    work = proposal | {'sources': base['sources'], 'source_digest': base['source_digest']}
    work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    work['design'] = work['design'] | {'pool_width': min(64, count)}
    rows = pools.balanced(contexts(seed, 'm2b-native-opponent-smoke-v1', teams['ids'], count))
    write_json(out / 'plan.json', {'checkpoint': checkpoint, 'policy': _behavior_version(model), 'teams': teams,
               'engine': 'pikapro-0.2.0', 'source_sha256': file_hash(Path(__file__)), 'rows': rows,
               'opponents': list(OPPONENTS), 'final_family_games': 0})
    report = {}
    for name in OPPONENTS:
        report[name] = play(out/name, model, rows, work, pin, corpora, dex, name)
        print(f'native vs {name}: {report[name]["wins"]}/{count} wins', flush=True)
    path = out / 'report.json'
    write_json(path, {'profile': binding(profile), 'plan': binding(out/'plan.json'), 'opponents': report,
                      'wall_seconds': time.perf_counter()-started, 'final_family_games': 0})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--games', type=int, default=32)
    parser.add_argument('--seed', type=int, default=2026112717)
    args = parser.parse_args()
    print(run(args.out, args.profile, args.games, args.seed))
