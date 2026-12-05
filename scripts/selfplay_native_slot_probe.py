"""Verify native slot semantics on recorded ambiguities and player-only requests."""

import argparse
from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from scripts.selfplay_native_action_probe import MatchedGame  # noqa: E402
from scripts.selfplay_native_evaluate import PlayerChannel, _opponent  # noqa: E402
from scripts.selfplay_native_teacher import _project_choice, settings  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_projector import Projector  # noqa: E402
from src.doubles.selfplay.native_slot_policy import NativeSlotPolicy, SlotObservation  # noqa: E402
from src.doubles.selfplay.pikapro_env import FORMAT, PikaproGame, ViewBridge, _format_id, load_pikapro  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import seed_runtime  # noqa: E402


def _preview_wire(views, orders):
    return [{'decision_id': view['request']['decision_id'], 'order': [f'r{i}' for i in order]}
            for view, order in zip(views, orders, strict=True)]


def _slot_swap(table, size):
    def descriptors(i, swapped):
        values = [int(table[key][i]) for key in ('kind', 'move_slot', 'target', 'switch', 'gimmick')]
        if swapped and values[2] in (3, 4):
            values[2] = 7-values[2]
        return tuple(values)

    original = {descriptors(i, False): i for i in range(size)}
    swap = np.array([original[descriptors(i, True)] for i in range(size)])
    require(len(original) == size and np.array_equal(swap[swap], np.arange(size)), 'Slot swap lost an action')
    return (swap[None, :]*size + swap[:, None]).flatten()


def _meaning(packet, index, table, size):
    members = packet['active']
    parts = []
    for slot, single in enumerate(divmod(index, size)):
        actor = members[slot]
        kind = int(table['kind'][single])
        if kind != 0:
            command = (kind, int(table['switch'][single]))
        else:
            move = int(table['move_slot'][single])
            target = int(table['target'][single])
            target_slot = {1: 2, 2: 3, 3: 0, 4: 1}.get(target)
            target_row = members[target_slot]['row'] if target_slot is not None and members[target_slot] else None
            command = (kind, actor['moves'][move], target_row, int(table['gimmick'][single]))
        parts.append((actor['row'] if actor else -1, command))
    return sorted(parts)


def _opened(pk, env, bridge, layout, projector, teacher, case, own_order, mode, gid):
    env.reset(seed=case['seed'])
    recorded = env.record(0)
    game = MatchedGame(bridge, gid, mode, recorded)
    try:
        view = env.view(0, 0)
        channel = PlayerChannel(0, recorded['teams'][0])
        preview_obs, preview_mask = channel.update(game)
        before = layout.encode(preview_obs, channel.session.view)
        require(np.array_equal(before, layout.encode(env.last.obs[0, 0], view))
                and np.array_equal(preview_mask, env.last.masks[0, 0]), 'Preview player and vector encoders differ')
        orders = [own_order, case['opponent_order']]
        wire = np.array([[view.space.encode(pk.Choice.team(order)) for order in orders]], dtype=np.int64)
        preview = game.views()
        require(game.step(_preview_wire(preview, orders))[0], 'Archived preview order is illegal')
        step = env.step(wire)
        require((step.status == 1).all() and not env.take_errors(), 'Native preview order failed')
        actors = game.views()
        observation, mask = channel.update(game)
        channel_view = channel.session.view
        extended = layout.encode(observation, channel_view)
        require(np.array_equal(extended, layout.encode(step.obs[0, 0], env.view(0, 0)))
                and np.array_equal(mask, step.masks[0, 0]), 'Structured vector and player channel differ')
        commands = bridge.call({'op': 'menu', 'id': gid, 'side': 0})['choices']
        _, label = _project_choice(teacher, projector(actors[0]), commands, channel, mask, pk, Counter())
        active = [None if mon is None else {'row': mon.row + (6 if slot >= 2 else 0),
                                           'moves': {m.slot: m.id for m in mon.moves.values()}}
                  for slot, mon in enumerate(channel_view.all_active_pokemons)]
        return {'raw': observation, 'mask': mask, 'features': extended, 'label': label, 'active': active}
    finally:
        bridge.call({'op': 'close', 'id': gid})


def _privacy(bridge, raw, layout):
    checks = 0
    for side in (0, 1):
        changed = deepcopy(raw)
        points = changed[1-side][5]['points']
        high, low = max(points, key=points.get), min(points, key=points.get)
        require(high != low and points[high] >= 4, 'Spent reserve lacks a hidden stat move')
        points[high] -= 4
        points[low] += 4
        packed = [bridge.call({'op': 'pack', 'format_id': _format_id(), 'teams': team})['packed']
                  for team in (raw, changed)]
        for mode in ('cts', 'ots'):
            loaded = []
            for i, teams in enumerate(packed):
                gid = f'slot-privacy-{side}-{mode}-{i}'
                game = PikaproGame(bridge, gid, teams, (321, 43, 93, 11), mode)
                channel = PlayerChannel(side, teams[side])
                try:
                    outcome = []
                    for stage in (0, 1):
                        if stage:
                            require(game.step(_preview_wire(game.views(), [[0, 1, 2, 3]]*2))[0], 'Privacy preview failed')
                        obs, mask = channel.update(game)
                        outcome.append((layout.encode(obs, channel.session.view), mask))
                    loaded.append(outcome)
                finally:
                    bridge.call({'op': 'close', 'id': gid})
            require(all(np.array_equal(a, b) for x, y in zip(*loaded, strict=True)
                        for a, b in zip(x, y, strict=True)), 'Hidden opposing reserve reached structured inputs')
            checks += 2
    return checks


def run(out, collision_path, label_path):
    started = time.perf_counter()
    pk = load_pikapro()
    from pikapro.rl import VecEnv, action_table

    fast_path.enable()
    seed_runtime(2026112803)
    out = fresh_output(out)
    out.mkdir(parents=True)
    examples = archive.strict_json(collision_path)['examples']
    labels = archive.strict_json(label_path)
    require(labels['basis'] == binding(collision_path) and labels['identical_incompatible_labels'] == 8,
            'Expected the eight frozen native semantic conflicts')
    _, dex, corpora, work, _ = settings()
    known, banned = reserved()
    corpus = corpora['train']
    ids = {team for case in examples for team in case['team_ids']}
    require(not ids & banned and not {corpus.team(t)['family_id'] for t in ids} & known, 'Slot fixture crossed the reservation')
    engine = archive.manifest(archive.checked(work['build']))['engine_root']
    teacher = _opponent('heuristic', dex)
    projector = Projector(dex)
    table = action_table(FORMAT)
    rows = []
    maximum_log_error = 0.
    coverage = Counter()
    with ViewBridge(engine) as bridge:
        for case in labels['cases']:
            if not case['identical_inputs']:
                continue
            i, mode = case['case'], case['mode']
            frozen = examples[i]
            raw = [corpus.runtime_team(t) for t in frozen['team_ids']]
            packed = bridge.call({'op': 'pack', 'format_id': _format_id(), 'teams': raw})['packed']
            env = VecEnv(FORMAT, n=1, teams=tuple(packed), threads=1, masks='joint', opponent='external',
                         record=True, ots=mode=='ots', spin_us=0)
            layout = SlotObservation.from_columns(env.observation['columns'])
            size = pk.ActionSpace(FORMAT).slot_size
            model = NativeSlotPolicy(layout, table, size).eval()
            pair = [_opened(pk, env, bridge, layout, projector, teacher, frozen, order, mode, f'slot-{i}-{mode}-{j}')
                    for j, order in enumerate(frozen['own_orders'])]
            require(np.array_equal(pair[0]['raw'], pair[1]['raw']) and np.array_equal(pair[0]['mask'], pair[1]['mask'])
                    and [p['label'] for p in pair] == case['labels'], 'Frozen collision changed')
            require(not np.array_equal(pair[0]['features'], pair[1]['features']), 'Physical slots remain indistinguishable')
            remap = _slot_swap(table, size)
            legal = np.flatnonzero(pair[0]['mask'])
            require(np.array_equal(np.sort(remap[legal]), legal), 'The exact collision menu does not map to itself')
            require(all(_meaning(pair[0], int(j), table, size) == _meaning(pair[1], int(remap[j]), table, size)
                        for j in legal), 'A move, target, switch or gimmick did not follow its Pokémon')
            with torch.no_grad():
                features = torch.as_tensor(np.stack([p['features'] for p in pair]))
                masks = torch.as_tensor(np.stack([p['mask'] for p in pair]))
                logp, values = model(features, masks)
            error = float((logp[0, legal] - logp[1, remap[legal]]).abs().max())
            maximum_log_error = max(maximum_log_error, error)
            require(error < 1e-5 and (values[0]-values[1]).abs() < 1e-6
                    and torch.allclose(logp.exp().sum(dim=1), torch.ones(2)), 'Structured policy breaks slot equivariance')
            by_slot = [divmod(int(j), size) for j in legal]
            kinds = {int(table['kind'][a]) for actions in by_slot for a in actions}
            coverage.update({mode: 1, 'legal_joint_indices': len(legal), 'move_menus': int(0 in kinds),
                             'switch_menus': int(1 in kinds), 'pass_menus': int(2 in kinds)})
            rows.append({'case': i, 'mode': mode, 'teacher_labels': case['labels'], 'checked_choices': len(legal),
                         'teacher_label_follows_slot': bool(remap[case['labels'][0]] == case['labels'][1]),
                         'max_log_error': error})
        privacy_checks = _privacy(bridge, raw, layout)
    require(sum(row['teacher_labels'][0] != row['teacher_labels'][1] for row in rows) == 8,
            'A conflicting-label case was omitted')
    report = out/'report.json'
    write_json(report, {'fixture': binding(collision_path), 'labels': binding(label_path), 'coverage': coverage,
                        'rows': rows, 'hidden_reserve_requests': privacy_checks, 'max_log_error': maximum_log_error,
                        'source': file_hash(Path(__file__)), 'policy_source': binding(ROOT/'src/doubles/selfplay/native_slot_policy.py'),
                        'final_family_games': 0, 'wall_seconds': time.perf_counter()-started})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--collisions', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out, args.collisions, args.labels), flush=True)
