"""Check which actor-visible teacher can supply native Pikapro training labels."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools, selfplay_m4_long_ppo as long_ppo  # noqa: E402
from scripts.selfplay_native_evaluate import PlayerChannel, _opponent  # noqa: E402
from scripts.selfplay_native_study import _interval  # noqa: E402
from scripts.selfplay_train_loop import make_pool, pikapro_corrections  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay import tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.restricted_collector import PolicyDecision  # noqa: E402

TEACHERS = ('project-heuristic', 'simple_heuristics')
REQUIRED_ABSOLUTE = .40


def _index(command, view, pk):
    """Encode a visible Showdown choice in native stable roster-row coordinates."""
    space = view.space
    if command.startswith('team '):
        return space.encode(pk.Choice.team([int(position)-1 for position in command.removeprefix('team ')]))
    rows = {member._m['team_pos']: member.row for member in view.team.values()}
    actions = []
    for command_part in command.split(', '):
        kind, *words = command_part.split()
        if kind == 'pass':
            actions.append(pk.SlotAction('pass'))
        elif kind == 'switch':
            actions.append(pk.SlotAction('switch', rows[int(words[0])-1]))
        else:
            require(kind == 'move', 'Unknown typed command: ' + command_part)
            move, *flags = words
            target = int(flags.pop(0)) if flags and flags[0].lstrip('-').isdigit() else None
            gimmick = flags[0] if flags else None
            actions.append(pk.SlotAction('move', int(move)-1, target=target, gimmick=gimmick))
    return space.encode(pk.Choice.from_actions(actions))


def _project_choice(teacher, actor, commands, channel, mask, pk, counts):
    pick = teacher.decision(actor).candidate
    view = channel.session.view
    label = _index(commands[pick], view, pk)
    if not mask[label]:
        counts['masked_original'] += 1
        indexed = [_index(command, view, pk) for command in commands]
        common = [i for i, index in enumerate(indexed) if mask[index]]
        require(common, 'Typed and native legal commands are disjoint')
        narrowed = (replace(actor, preview_orders=actor.preview_orders[common]) if actor.phase == 'preview'
                    else replace(actor, pairs=actor.pairs[common]))
        pick = common[teacher.decision(narrowed).candidate]
        label = indexed[pick]
    require(channel.session.choice(label) == commands[pick], 'Teacher command did not round-trip through Pikapro')
    return pick, label


class TeacherPopulation:
    def __init__(self, collector, rows, source, dex, opponent, samples):
        self.collector, self.source, self.opponent = collector, source, opponent
        self.pk = load_pikapro()
        self.teacher = _opponent('heuristic', dex)
        self.learner_version = (self.teacher.version + ':native-masked-v1' if source == TEACHERS[0]
                                else f'pikapro-{source}-{self.pk.__version__}')
        self.rows = {r['id']: r for r in rows}
        self.channels = {}
        self.counts = Counter()
        self.samples = samples

    def versions(self, row):
        result = [self.opponent.version, self.opponent.version]
        result[row['learner_side']] = self.learner_version
        return result

    def guard(self):
        pass

    def select_many(self, requests):
        adapter = self.collector.pool.adapter
        active = {s.spec['id']: s.index for s in self.collector.sessions.values()}
        selected = {}
        for key, actor in requests:
            game_id, side = key
            row = self.rows[game_id]
            if side != row['learner_side']:
                selected[key] = self.opponent.decision(actor)
                continue
            game = adapter.pool.games[adapter.ids[active[game_id]]]
            if game_id not in self.channels:
                self.channels[game_id] = PlayerChannel(side, game.battle.teams(packed=True)[side])
            channel = self.channels[game_id]
            obs, mask = channel.update(game)
            commands = game.bridge.call({'op': 'menu', 'id': game.gid, 'side': side})['choices']
            self.counts[actor.phase] += 1
            if self.source == TEACHERS[0]:
                pick, label = _project_choice(self.teacher, actor, commands, channel, mask, self.pk, self.counts)
            else:
                text = channel.session.choose_builtin(self.source, seed=row['policy_seeds'][side]+actor.revision)
                require(text in commands, 'Native teacher chose a command absent from the typed bridge')
                pick = commands.index(text)
                label = _index(text, channel.session.view, self.pk)
                require(mask[label], 'Native teacher selected a masked label')
            if self.samples is not None:
                self.samples.append((row['context_id'], actor.phase, obs, mask, label))
            selected[key] = PolicyDecision(pick, 0., 0., self.learner_version)
        return selected


class TeacherCollector(learning.TacticalCollector):
    def __init__(self, pool, rows, source, dex, opponent, samples):
        self.pool, self.team_ids, self.rows = pool, list(pool.ids), rows
        self.maximum_boundaries = pool.m['design']['maximum_boundaries']
        self.training = False
        self.cursor, self.ticks, self.sessions, self.completed = 0, 0, {}, {}
        self.policy = TeacherPopulation(self, rows, source, dex, opponent, samples)
        self._fill()


def play(out, rows, work, pin, corpora, dex, source, opponent, *, samples=None, deadline=float('inf')):
    out.mkdir()
    counts, corrections = Counter(), Counter()
    records = []
    with make_pool('pikapro', work, pin, corpora) as pool:
        for offset in range(0, len(rows), 64):
            part = rows[offset:offset+64]
            batch = TeacherCollector(pool, part, source, dex, opponent, samples)
            if not records:
                writer = learning.GameWriter(out / 'games', rows, batch.policy.learner_version)
            games = batch.finish(deadline, failure_path=out/f'failure-{offset:06}')
            writer.append(part, games)
            stored = learning.read_batch(out/'games', part, writer.records[-len(part):])
            counts.update(batch.policy.counts)
            corrections.update(pikapro_corrections(work, 'train', part, stored))
            records.extend(game['rewards'][row['learner_side']] for row, game in zip(part, stored, strict=True))
        writer.finish()
    return {'choices': counts, 'rewards': records, 'corrections': corrections, 'version': writer.version,
            'opponent': opponent.version, 'index': binding(out/'games'/'games.json')}


def settings():
    parent, _, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex']))
    plan = archive.manifest(pools.PLAN)
    work = proposal | {'sources': plan['sources'], 'source_digest': plan['source_digest'],
                       'design': proposal['design'] | {'pool_width': 64}}
    return parent, dex, corpora, work, binding(pools.PLAN)


def run(out, reference_plan, *, count=None):
    start = time.perf_counter()
    load_pikapro()
    fast_path.enable()
    out = fresh_output(out)
    out.mkdir(parents=True)
    plan = archive.strict_json(reference_plan)
    rows = plan['evaluation'] if count is None else pools.balanced(plan['evaluation'][:count])
    teams = plan['evaluation_teams']
    aliases, reserved = long_ppo.reserved()
    require(not reserved & set(teams['ids']) and not aliases & set(teams['families'].values()),
            'Teacher preflight crossed the development reservation')
    _, dex, corpora, work, pin = settings()
    work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    _order = {family: i for i, family in enumerate(sorted(set(teams['families'].values())))}
    ownership = np.array([[_order[teams['families'][teams['ids'][i]]] for i in r['teams']] for r in rows])
    write_json(out/'plan.json', {'reference_plan': binding(reference_plan), 'required_score': REQUIRED_ABSOLUTE,
               'source_sha256': file_hash(Path(__file__)), 'teachers': list(TEACHERS), 'rows': rows,
               'opponent': 'heuristic', 'final_family_games': 0})
    reports = {}
    for teacher in TEACHERS:
        report = play(out/teacher, rows, work, pin, corpora, dex, teacher, _opponent('heuristic', dex), deadline=start+7200)
        report['interval'] = _interval((np.array(report['rewards'])+1)/2, ownership)
        reports[teacher] = report
        print(teacher, report['interval'], dict(report['choices']), flush=True)
    path = out/'report.json'
    write_json(path, {'plan': binding(out/'plan.json'), 'teachers': reports,
                      'qualified': [t for t in TEACHERS if reports[t]['interval']['score'] >= REQUIRED_ABSOLUTE],
                      'seconds': time.perf_counter()-start})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference-plan', type=Path, required=True)
    parser.add_argument('--smoke-games', type=int)
    args = parser.parse_args()
    print(run(args.out, args.reference_plan, count=args.smoke_games))
