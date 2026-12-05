"""Screen the portable target filter against P3BS on matched spent-family games."""

import argparse
from collections import Counter
from pathlib import Path
import os
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools, selfplay_m4_long_ppo as long_ppo  # noqa: E402
from scripts.selfplay_m4_capacity_battles import _play as play_model  # noqa: E402
from scripts.selfplay_native_evaluate import _opponent  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_train_loop import make_pool, pikapro_corrections  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path, tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.competence_assets import checkpoint_path, stage_models  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.evaluation_schedule import mirrored_contexts  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.occupied_target_policy import OccupiedTargetHeuristic  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402

DESIGN = {
    'ancestries': [2026103001, 2026103002, 2026103003], 'rotations': 8, 'bootstrap_seed': 2026112747,
    'opponents': ('heuristic', 'variant', 'helper'), 'wall_seconds': 7200,
    'minimum_primary_lower': .50, 'minimum_paired_lower': 0., 'secondary_lower': -.05,
}
MIRRORED_ROTATIONS = 4


class ActorPopulation:
    """Use the same correction sessions for static actor policies and neural policies."""

    def __init__(self, rows, candidate, opponent):
        self.rows = {row['id']: row for row in rows}
        self.candidate, self.opponent = candidate, opponent
        self.decision_seconds = []

    def versions(self, row):
        sides = [self.opponent.version, self.opponent.version]
        sides[row['learner_side']] = self.candidate.version
        return sides

    def guard(self):
        pass

    def select_many(self, requests):
        decisions = {}
        for key, actor in requests:
            game, side = key
            if side == self.rows[game]['learner_side']:
                start = time.perf_counter()
                decisions[key] = self.candidate.decision(actor)
                self.decision_seconds.append(time.perf_counter()-start)
            else:
                decisions[key] = self.opponent.decision(actor)
        return decisions


class ActorCollector(learning.TacticalCollector):
    def __init__(self, pool, rows, candidate, opponent):
        self.pool, self.team_ids, self.rows = pool, list(pool.ids), rows
        self.maximum_boundaries = pool.m['design']['maximum_boundaries']
        self.training = False
        self.cursor, self.ticks, self.sessions, self.completed = 0, 0, {}, {}
        self.policy = ActorPopulation(rows, candidate, opponent)
        self._fill()


def play_rule(out, rows, work, pin, corpora, dex, candidate, opponent_name, deadline):
    out.mkdir()
    opponent = _opponent(opponent_name, dex)
    writer = learning.GameWriter(out/'games', rows, candidate.version)
    values, timing, corrections = [], [], Counter()
    try:
        with make_pool('pikapro', work, pin, corpora) as pool:
            for i in range(0, len(rows), 64):
                part = rows[i:i+64]
                batch = ActorCollector(pool, part, candidate, opponent)
                completed = batch.finish(deadline, failure_path=out/f'failure-{i:06}')
                writer.append(part, completed)
                stored = learning.read_batch(out/'games', part, writer.records[-len(part):])
                corrections.update(pikapro_corrections(work, 'train', part, stored))
                for row, game in zip(part, stored, strict=True):
                    require(all(t['policy_version'] == batch.policy.versions(row)[side]
                                for side, stream in enumerate(game['trajectories']) for t in stream), 'Actor version drift')
                    values.append((game['rewards'][row['learner_side']]+1)/2)
                timing.extend(batch.policy.decision_seconds)
        writer.finish()
        return {'scores': values, 'index': binding(out/'games'/'games.json'), 'policy_version': candidate.version,
                'opponent_version': opponent.version, 'corrections': corrections,
                'helper_calls': getattr(opponent, 'calls', 0), 'helper_failures': getattr(opponent, 'failures', 0),
                'decision_p95_ms': 1000*float(np.quantile(timing, .95))}
    finally:
        if opponent_name == 'helper':
            opponent.close()


def _schedule(seed, index, ids):
    n = len(ids)
    rows = contexts(seed, 'm4-occupied-targets-v1', ids, DESIGN['rotations']*n)
    for i, row in enumerate(rows):
        cycle, owner = divmod(i, n)
        side = (cycle + index) % 2
        mode = ('cts', 'ots')[(cycle//2 + index) % 2]
        opponent = (owner+1+(13*cycle+17*index) % (n-1)) % n
        row.update(learner_side=side, mode=mode, teams=[owner, opponent] if side == 0 else [opponent, owner])
    require(len({tuple(r['seed']) for r in rows}) == len(rows), 'Repeated battle seed')
    return rows


def _analysis(results, plan):
    teams = plan['teams']
    units, by_mode = [], {'cts': [], 'ots': []}
    for seed, arms in results.items():
        rows = plan['rows'][seed]
        for row, candidate, control in zip(rows, arms['filtered']['scores'], arms['p3bs']['scores'], strict=True):
            units.append({'seed': int(seed), 'learner_side': row['learner_side'],
                          'families': [teams['families'][teams['ids'][i]] for i in row['teams']],
                          'candidate': candidate, 'control': control, 'paired': candidate-control})
            by_mode[row['mode']].append((candidate, control))
    report = {}
    for key in ('candidate', 'control', 'paired'):
        bounds = family_interval([dict(row, value=row[key]) for row in units], seed=plan['design']['bootstrap_seed'])
        report[key] = {k: bounds[k] for k in ('mean', 'lower95', 'upper95', 'per_seed')}
    report['paired_games'] = len(units)
    report['by_sheet'] = {mode: {'candidate': float(np.mean(scores, axis=0)[0]),
                                'control': float(np.mean(scores, axis=0)[1])} for mode, scores in by_mode.items()}
    return report


def run(out, native_probe, *, mirrored_after=None):
    start = time.perf_counter()
    deadline = start + DESIGN['wall_seconds']
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    out = fresh_output(out)
    out.mkdir(parents=True)
    from src.doubles.selfplay.pikapro_env import load_pikapro

    load_pikapro()
    fast_path.enable()
    prior = archive.strict_json(native_probe)
    previous_plan = archive.strict_json(archive.checked(prior['plan']))
    reference = archive.strict_json(archive.checked(previous_plan['reference_plan']))
    teams = reference['evaluation_teams']
    aliases, reserved = long_ppo.reserved()
    require(not reserved & set(teams['ids']) and not aliases & set(teams['families'].values()),
            'Occupied target study crossed the reservation')
    parent, dex, corpora, work, pin = settings()
    _, accepted, _, _ = assets()
    work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    candidate = OccupiedTargetHeuristic(dex)
    seeds = DESIGN['ancestries']
    incumbent = {str(seed): binding(checkpoint_path(seed, 'final')) for seed in seeds}
    design = dict(DESIGN, schedule='rotated')
    if mirrored_after is None:
        rows = {str(seed): _schedule(seed, i, teams['ids']) for i, seed in enumerate(seeds)}
        prerequisite = None
    else:
        prior_screen = archive.strict_json(mirrored_after)
        prior_plan = archive.strict_json(archive.checked(prior_screen['plan']))
        prior_stats = prior_screen['stats']['heuristic']
        require(prior_plan['teams'] == teams and prior_plan['learner_version'] == candidate.version
                and prior_plan['incumbent'] == incumbent
                and prior_stats['candidate']['mean'] > DESIGN['minimum_primary_lower']
                and prior_stats['paired']['lower95'] > DESIGN['minimum_paired_lower']
                and prior_stats['candidate']['lower95'] <= DESIGN['minimum_primary_lower'],
                'Mirrored replication needs a matched gain and an imprecise absolute score')
        design.update(schedule='side-swapped', rotations=MIRRORED_ROTATIONS, bootstrap_seed=2026112750)
        rows = {str(seed): mirrored_contexts(seed, 'm4-occupied-targets-mirrored-v1', teams['ids'],
                                            MIRRORED_ROTATIONS) for seed in seeds}
        prerequisite = binding(mirrored_after)
    plan = {'design': design, 'teams': teams, 'engine': 'pikapro-0.2.0', 'learner_version': candidate.version,
            'teacher_probe': binding(native_probe), 'basis': pin, 'final_family_games': 0,
            'rows': rows, 'previous_screen': prerequisite,
            'incumbent': incumbent,
            'sources': {name:file_hash(ROOT/name) for name in (
                'scripts/selfplay_occupied_targets.py', 'src/doubles/selfplay/occupied_target_policy.py',
                'src/doubles/selfplay/diverse_opponents.py', 'src/doubles/selfplay/evaluation_schedule.py')}}
    write_json(out/'plan.json', plan)
    stats, scores, checks = {}, {}, {}
    for opponent in design['opponents']:
        if opponent != 'heuristic' and not checks['primary']:
            break
        folder = out/opponent
        folder.mkdir()
        results = {}
        for seed in seeds:
            require(time.perf_counter() < deadline, 'Occupied target study exhausted its time budget')
            ancestry = folder/str(seed)
            ancestry.mkdir()
            role = 'heuristic' if opponent == 'helper' else opponent
            rows = [dict(row, opponent=role) for row in plan['rows'][str(seed)]]
            rule = play_rule(ancestry/'filtered', rows, work, pin, corpora, dex, candidate, opponent, deadline)
            models, _, _ = stage_models(parent, accepted, seed, 'final')
            pools.typeless(models)
            control = play_model(ancestry/'p3bs', {'learner': models['learner']}, work, pin, corpora, dex,
                                 rows, opponent, deadline)
            results[str(seed)] = {'filtered': rule, 'p3bs': control}
            print(f'{seed} vs {opponent}: filtered {np.mean(rule["scores"]):.3f}, P3BS {np.mean(control["scores"]):.3f}',
                  flush=True)
        write_json(folder/'scores.json', results)
        scores[opponent] = binding(folder/'scores.json')
        stats[opponent] = _analysis(results, plan)
        if opponent == 'heuristic':
            checks['primary'] = (stats[opponent]['candidate']['lower95'] > design['minimum_primary_lower']
                                 and stats[opponent]['paired']['lower95'] > design['minimum_paired_lower'])
        else:
            checks[opponent] = stats[opponent]['paired']['lower95'] >= design['secondary_lower']
    path = out/'report.json'
    write_json(path, {'plan': binding(out/'plan.json'), 'scores': scores, 'stats': stats, 'screens': checks,
                      'qualifies_for_prospective_test': len(checks) == 3 and all(checks.values()),
                      'final_family_games': 0, 'wall_seconds': time.perf_counter()-start})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--native-probe', type=Path, required=True)
    parser.add_argument('--mirrored-after', type=Path)
    args = parser.parse_args()
    print(run(args.out, args.native_probe, mirrored_after=args.mirrored_after))
