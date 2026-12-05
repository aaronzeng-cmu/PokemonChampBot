"""Audit occupied-target reference games and replay a fixed spent-family fixture."""

import argparse
from collections import Counter
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_occupied_reference_bench import OPPONENTS, play  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, experiment_storage as storage, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.occupied_target_policy import OccupiedTargetHeuristic  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import from_json  # noqa: E402


ARMS = ('filtered', 'p3bs')


class DamageErrors:
    def __init__(self, service):
        self.service = service
        self.errors = Counter()

    def evaluate(self, state, queries, **options):
        try:
            return self.service.evaluate(state, queries, **options)
        except Exception as exc:
            self.errors[len(queries), type(exc).__name__, str(exc)] += 1
            raise


def audit_arm(root, rows, receipt, *, target=None, helper=None):
    index = archive.checked(receipt['index'])
    require(index == root.resolve()/'games.json', 'Reference game ledger was substituted')
    records = storage.checked_index(root, rows)
    scores, coverage = [], Counter()
    for start in range(0, len(rows), 64):
        part = rows[start:start+64]
        games = storage.read_batch(root, part, records[start:start+64])
        for row, record, game in zip(part, records[start:start+64], games, strict=True):
            owner = row['learner_side']
            score = game['rewards'][owner]
            require(score in (-1, 0, 1) and score == -game['rewards'][1-owner]
                    and record['behavior_version'] == receipt['policy_version'], 'Reference outcome or policy drift')
            scores.append((score+1)/2)
            for side, steps in enumerate(game['trajectories']):
                expected = receipt['policy_version'] if side == owner else receipt['opponent_version']
                diagnostic = target if side == owner else helper
                for step in steps:
                    require(step['policy_version'] == expected, 'Stored reference actor has the wrong version')
                    if diagnostic is not None:
                        chosen = diagnostic.decision(from_json(step['actor']))
                        require((chosen.candidate, chosen.version) == (step['candidate'], expected),
                                'Frozen reference actor selection did not reproduce')
                    if side == owner:
                        coverage[f'{row["mode"]}:{step["phase"]}'] += 1
            coverage['games'] += 1
            coverage['wins' if score == 1 else 'losses' if score == -1 else 'draws'] += 1
    require(scores == receipt['scores'], 'Reference score differs from stored terminal outcomes')
    return records, coverage


def pilot(out, report_path):
    started = time.perf_counter()
    fast_path.enable()
    report = archive.strict_json(report_path)
    plan = archive.strict_json(archive.checked(report['plan']))
    spent = archive.strict_json(archive.checked(plan['spent_scope']))
    teams = spent['teams']
    aliases, excluded = reserved()
    require(plan['final_family_games'] == report['final_family_games'] == 0
            and aliases.isdisjoint(teams['families'].values()) and excluded.isdisjoint(teams['ids'])
            and all(file_hash(ROOT/path) == sha for path, sha in plan['sources'].items()),
            'Cold replay requires the exact spent-family reference pilot')
    _, dex, corpora, work, pin = settings()
    rule = OccupiedTargetHeuristic(dex)
    require(rule.version == plan['learner'] and work['build'] == plan['engine'], 'Reference artifact changed')
    work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    out = fresh_output(out)
    out.mkdir(parents=True)
    coverage, replays, causes = {}, {}, []
    for name in OPPONENTS:
        folder = out/name
        folder.mkdir()
        coverage[name] = {arm: Counter() for arm in ARMS}
        replays[name] = {}
        for seed, rows in plan['rows'].items():
            rows = [dict(row, opponent='heuristic' if name == 'helper' else name) for row in rows]
            scope = report_path.parent/name/seed
            for arm in ARMS:
                receipt = report['opponents'][name][seed][arm]
                helper = HelperMaxDamage(dex, visible_gender=True) if name == 'helper' else None
                if helper is not None:
                    helper.service = DamageErrors(helper.service)
                try:
                    records, counts = audit_arm(scope/arm/'games', rows, receipt,
                                                target=rule if arm == 'filtered' else None, helper=helper)
                    if helper is not None:
                        require((helper.calls, helper.failures) == (receipt['helper_calls'], receipt['helper_failures']),
                                'Reference helper fallback count changed in the fresh process')
                        causes.extend({'ancestry': seed, 'arm': arm, 'queries': key[0], 'exception': key[1],
                                       'message': key[2], 'count': count}
                                      for key, count in helper.service.errors.items())
                finally:
                    if helper is not None:
                        helper.close()
                coverage[name][arm].update(counts)
                if arm == 'filtered':
                    sample = [next(row for row in rows if row['mode'] == mode) for mode in ('cts', 'ots')]
                    result = play(folder/seed, sample, work, pin, corpora, dex, name, started+450, rule=rule)
                    restored = storage.checked_index(folder/seed/'games', sample)
                    original = {record['id']: record for record in records}
                    require(all(record == original[record['id']] for record in restored),
                            'Fresh pinned-reference replay produced a different game trace')
                    replays[name][seed] = result['index']
    path = out/'report.json'
    write_json(path, {'pilot': binding(report_path), 'replays': replays, 'replayed_games': 18,
                      'coverage': coverage, 'damage_fallbacks': causes, 'final_family_games': 0,
                      'wall_seconds': time.perf_counter()-started})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    args = parser.parse_args()
    print(pilot(args.out, args.pilot), flush=True)
