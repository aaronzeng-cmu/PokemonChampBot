"""Compare native vector action indices with the typed bridge at matched game prefixes."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.defensive_parity import fixture_pin, load_fixture  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, PikaproGame, ViewBridge, _format_id, load_pikapro  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402


class MatchedGame(PikaproGame):
    """Use VecEnv's integer seed with the existing typed view construction."""

    def __init__(self, bridge, gid, mode, record):
        self.pk = load_pikapro()
        self.bridge, self.gid, self.mode = bridge, gid, mode
        packed = record['teams']
        self.battle = self.pk.Battle(FORMAT, packed, record['seed'], players=['p1', 'p2'])
        self.rosters = bridge.call({
            'op': 'open', 'id': gid, 'format_id': _format_id(), 'mode': mode, 'packed': packed,
            'sheet_lines': self.battle.open_team_sheets() if mode == 'ots' else None,
            'preview_log': self.battle.raw_log(),
        })['rosters']
        self.revisions, self.preview_done, self.rewarded = [0, 0], False, False
        self.marked, self.corrected, self.sent = [set(), set()], {}, 0


def _actions(game, env, step, views, side):
    req = views[side]['request']
    if not req['requires_action']:
        return {}, {}
    ours = game.bridge.call({'op': 'menu', 'id': game.gid, 'side': side})['choices']
    key = 'order' if req['phase'] == 'preview' else 'codes'
    options = req['preview_orders' if key == 'order' else 'legal_pairs']
    typed = {text: {'decision_id': req['decision_id'], key: option}
             for text, option in zip(ours, options, strict=True)}
    require(len(typed) == len(ours), 'Typed commands are ambiguous')
    indices = np.flatnonzero(step.masks[0, side])
    native = {env.describe(0, side, int(i)): int(i) for i in indices}
    require(len(native) == len(indices), 'Native joint indices decode ambiguously')
    return typed, native


def _compare(bridge, gid, spec, packed, seed):
    from pikapro.rl import ChannelSession, VecEnv

    mode = spec['mode']
    env = VecEnv(FORMAT, n=1, teams=packed, masks='joint', opponent='external', ots=mode=='ots',
                 threads=1, record=True, spin_us=0)
    native = env.reset(seed=seed)
    replay = env.record(0)
    game = MatchedGame(bridge, gid, mode, replay)
    channels = [ChannelSession(_format_id(), masks='joint', username=f'p{side+1}', team=team)
                for side, team in enumerate(replay['teams'])]
    log_cursor = 0
    rng = random.Random(seed)
    coverage, drift = Counter(), []
    expected_outcome = None
    try:
        for tick in range(512):
            views = game.views()
            if game.battle.over or native.done[0]:
                require(game.battle.over and native.terminated[0] and not native.truncated[0]
                        and list(native.reward[0]) == list(expected_outcome), 'Native and typed terminal rewards differ')
                break
            choices, wire = [None, None], np.full((1, 2), -1, dtype=np.int64)
            for side, view in enumerate(views):
                req = view['request']
                phase = req['phase']
                coverage[phase] += 1
                require(req['requires_action'] == bool(native.needs_action[0, side]), 'Native and typed clocks differ')
                channel = channels[side]
                channel.feed_many(game.battle.log(f'p{side+1}', start=log_cursor))
                if tick == 0 and mode == 'ots':
                    channel.feed_many(game.battle.open_team_sheets())
                request = game.battle.request_json(side)
                if request:
                    channel.feed('|request|' + request)
                if not req['requires_action']:
                    continue
                ours, theirs = _actions(game, env, native, views, side)
                require(channel.needs_action and not channel.error, 'Player channel missed a native request')
                mask_equal = np.array_equal(channel.mask, native.masks[0, side])
                coverage['channel_mask_equal'] += mask_equal
                coverage['channel_observation_equal'] += np.array_equal(channel.obs, native.obs[0, side])
                coverage['channel_checked'] += 1
                coverage['choices'] += len(ours)
                if ours.keys() != theirs.keys():
                    battle_api = {str(choice) for choice in game.battle.legal_choices(side)}
                    drift.append({'tick': tick, 'side': side, 'phase': phase,
                                  'typed_only': sorted(ours.keys()-theirs.keys()),
                                  'native_only': sorted(theirs.keys()-ours.keys()),
                                  'omitted_by_vector_with_battle_api': sorted(battle_api-theirs.keys()),
                                  'vector_only_vs_battle_api': sorted(theirs.keys()-battle_api)})
                common = sorted(ours.keys() & theirs.keys())
                require(common, 'The native and typed legal menus are disjoint')
                coverage['mega_menus'] += any(' mega' in x for x in common)
                coverage['switch_menus'] += any('switch ' in x for x in common)
                coverage['mixed_target_menus'] += any(' -1' in x or ' -2' in x for x in common)
                command = rng.choice(common)
                if mask_equal:
                    channel_command = channel.choice(theirs[command])
                    coverage['channel_commands_equal'] += channel_command == command
                choices[side], wire[0, side] = ours[command], theirs[command]
            log_cursor = game.battle.event_count
            accepted, rejected, expected_outcome = game.step(choices)
            native = env.step(wire)
            rejected_sides = np.flatnonzero(native.status[0] == -1).tolist()
            require(rejected_sides == ([] if accepted else [rejected]) and not env.take_errors(),
                    'Native and typed choice acceptance differs')
            coverage['corrections'] += not accepted
        else:
            raise ValueError('Native action probe exceeded its fixed request cap')
    finally:
        bridge.call({'op': 'close', 'id': gid})
    return {'mode': mode, 'native_seed': replay['seed'], 'context_id': spec['context_id'],
            'counts': coverage, 'outcome': expected_outcome, 'menu_drift': drift}


def _held_choice():
    from scripts.selfplay_native_evaluate import PlayerChannel

    pin = fixture_pin()
    fixture, build_path, corpus = load_fixture(pin)
    spec = fixture['spec']
    build = archive.envelope(build_path)
    raw = [corpus.runtime_team(t) for t in fixture['team_ids']]
    teams = [[members[j] for j in order] for members, order in zip(raw, spec['permutations'], strict=True)]
    with ViewBridge(build['engine_root']) as bridge:
        packed = bridge.call({'op': 'pack', 'format_id': _format_id(), 'teams': teams})['packed']
        game = PikaproGame(bridge, 'native-channel-held', packed, spec['seed'], spec['mode'])
        channels = [PlayerChannel(side, team) for side, team in enumerate(packed)]
        rejected_index = None
        for event in fixture['history']:
            views = game.views()
            wire = []
            before = [channel.update(game) for channel in channels]
            for side, original in enumerate(event['decisions']):
                req = views[side]['request']
                if original is None:
                    wire.append(None)
                    continue
                pick = original['candidate']
                key = 'order' if req['phase'] == 'preview' else 'codes'
                menu = req['preview_orders' if key == 'order' else 'legal_pairs']
                wire.append({'decision_id': req['decision_id'], key: menu[pick]})
                if event.get('correction_side') == side:
                    text = bridge.call({'op': 'menu', 'id': game.gid, 'side': side})['choices'][pick]
                    space = game.battle.space
                    matching = [i for i in range(space.size) if space.describe(i) == text]
                    require(len(matching) == 1, 'Known move-only command has no native index')
                    rejected_index = matching[0]
                    if before[side][1][rejected_index]:
                        require(channels[side].session.choice(rejected_index) == text, 'Native Imprison command drift')
            accepted, rejected, _ = game.step(wire)
            require((accepted, rejected) == ('correction_side' not in event, event.get('correction_side')),
                    'Archived correction no longer matches Pikapro')
        require(rejected is not None and rejected_index is not None, 'Known correction was not reached')
        views = game.views()
        after = [channel.update(game) for channel in channels]
        require(not after[rejected][1][rejected_index]
                and all(np.array_equal(x, y) for x, y in zip(before[1-rejected], after[1-rejected], strict=True)),
                'Native channel changed the held actor or retained the rejected command')
        req = views[rejected]['request']
        commands = bridge.call({'op': 'menu', 'id': game.gid, 'side': rejected})['choices']
        replacement = int(np.flatnonzero(after[rejected][1])[0])
        selected = channels[rejected].session.choice(replacement)
        wire[rejected] = {'decision_id': req['decision_id'], 'codes': req['legal_pairs'][commands.index(selected)]}
        committed, _, _ = game.step(wire)
        require(committed, 'Corrected choice and held command did not commit')
    return {'fixture': pin, 'corrected_side': rejected, 'rejected_action': rejected_index,
            'offered_before_correction': bool(before[rejected][1][rejected_index]),
            'replacement_action': replacement, 'other_observation_and_mask_equal': True, 'held_commit': True}


def _private_spread(bridge, teams, seed):
    from scripts.selfplay_native_evaluate import PlayerChannel

    checked = []
    for side in (0, 1):
        variant = deepcopy(teams)
        points = variant[1-side][5]['points']
        old, new = max(points, key=points.get), min(points, key=points.get)
        require(old != new and points[old] >= 4, 'Privacy fixture has no movable stat points')
        points[old] -= 4
        points[new] += 4
        pairs = [bridge.call({'op': 'pack', 'format_id': _format_id(), 'teams': pair})['packed']
                 for pair in (teams, variant)]
        require(pairs[0][side] == pairs[1][side] and pairs[0][1-side] != pairs[1][1-side],
                'Privacy test must change only the opposing bench spread')
        for mode in ('cts', 'ots'):
            matches = []
            for i, packed in enumerate(pairs):
                gid = f'native-privacy-{side}-{mode}-{i}'
                game = PikaproGame(bridge, gid, packed, seed, mode)
                channel = PlayerChannel(side, packed[side])
                actor = [channel.update(game)]
                views = game.views()
                preview = [{'decision_id': v['request']['decision_id'], 'order': [f'r{j}' for j in range(4)]}
                           for v in views]
                require(game.step(preview)[0], 'Privacy fixture preview failed')
                actor.append(channel.update(game))
                matches.append(actor)
                bridge.call({'op': 'close', 'id': gid})
            require(all(np.array_equal(a, b) for x, y in zip(*matches, strict=True)
                        for a, b in zip(x, y, strict=True)), 'Opposing hidden stats reached the native player')
            checked.append({'observer_side': side, 'mode': mode, 'equal_requests': len(matches[0])})
    return checked


def run(out, control_plan):
    load_pikapro()
    plan = archive.strict_json(control_plan)
    _, _, proposal, corpora = assets(open_corpora=True)
    require(not reserved()[1] & set(plan['pool']), 'Reserved development team in native probe')
    build = archive.envelope(archive.checked(proposal['build']))
    out = fresh_output(out)
    out.mkdir(parents=True)
    results = []
    with ViewBridge(build['engine_root']) as bridge:
        for i, row in enumerate(plan['round_rows'][:16]):
            raw = [corpora['train'].runtime_team(plan['pool'][k]) for k in row['teams']]
            teams = [[members[j] for j in order] for members, order in zip(raw, row['permutations'], strict=True)]
            packed = bridge.call({'op': 'pack', 'format_id': _format_id(), 'teams': teams})['packed']
            result = _compare(bridge, f'native-actions-{i}', row, packed, 2026112790+i)
            results.append(result)
            print(f'{i} {row["mode"]} menu differences={len(result["menu_drift"])}', flush=True)
        privacy = _private_spread(bridge, teams, row['seed'])
    coverage = Counter()
    for result in results:
        coverage.update(result['counts'])
    path = out / 'report.json'
    write_json(path, {'control_schedule': binding(control_plan), 'source_sha256': file_hash(Path(__file__)),
                      'counts': coverage, 'games': results, 'menu_bijection': all(not x['menu_drift'] for x in results),
                      'historical_correction': _held_choice(), 'obs_and_mask_hidden_spread': privacy})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--control-plan', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out, args.control_plan))
