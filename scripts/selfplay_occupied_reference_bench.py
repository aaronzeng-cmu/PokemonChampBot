"""Measure pinned-reference evaluation for the frozen occupied-target policy on spent teams."""

import argparse
from collections import Counter
from pathlib import Path
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts.selfplay_m4_capacity_battles import HelperCollector, typeless_opponents  # noqa: E402
from scripts.selfplay_m4_long_ppo import reserved  # noqa: E402
from scripts.selfplay_native_evaluate import _opponent  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_occupied_targets import ActorCollector  # noqa: E402
from scripts.selfplay_train_loop import make_pool  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path, tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.occupied_target_policy import OccupiedTargetHeuristic  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402


OPPONENTS = ('heuristic', 'variant', 'helper')
ROWS_PER_SHEET = 16


def play(out, rows, work, pin, corpora, dex, name, deadline, *, rule=None, model=None, purpose='train'):
    require((rule is None) != (model is None), 'Exactly one reference player is required')
    started = time.perf_counter()
    out.mkdir()
    helper = HelperMaxDamage(dex, visible_gender=True) if name == 'helper' else None
    opponent = helper or _opponent(name, dex)
    version = rule.version if rule is not None else parameter_hash(model)
    writer = learning.GameWriter(out/'games', rows, version)
    scores, corrections = [], Counter()
    try:
        with make_pool('reference', work, pin, corpora, purpose=purpose) as pool:
            for i in range(0, len(rows), 64):
                scheduled = rows[i:i+64]
                if rule is not None:
                    batch = ActorCollector(pool, scheduled, rule, opponent)
                elif helper is not None:
                    batch = HelperCollector(pool, pool.ids, {'learner': model}, scheduled, dex=dex, helper=helper)
                else:
                    batch = learning.TacticalCollector(pool, pool.ids, {'learner': model}, scheduled, dex=dex)
                    typeless_opponents(batch.policy)
                completed = batch.finish(deadline, failure_path=out/f'failure-{i:06}')
                writer.append(scheduled, completed)
                replay = learning.read_batch(out/'games', scheduled, writer.records[-len(scheduled):])
                corrections.update(learning.audit_corrections(work, purpose, scheduled, replay))
                for row, game in zip(scheduled, replay, strict=True):
                    require(all(step['policy_version'] == (version if side == row['learner_side'] else opponent.version)
                                for side, stream in enumerate(game['trajectories']) for step in stream),
                            'Reference policy version changed')
                    scores.append((game['rewards'][row['learner_side']]+1)/2)
        writer.finish()
        learning.checked_index(out/'games', rows)
        return {'scores': scores, 'index': binding(out/'games/games.json'), 'policy_version': version,
                'opponent_version': opponent.version, 'corrections': corrections, 'seconds': time.perf_counter()-started,
                'helper_calls': helper.calls if helper else 0, 'helper_failures': helper.failures if helper else 0}
    finally:
        if helper is not None:
            helper.close()


def run(out, spent_plan):
    started = time.perf_counter()
    deadline = started+1800
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    fast_path.enable()
    source = archive.strict_json(spent_plan)
    teams = source['teams']
    aliases, denied = reserved()
    require(not aliases.intersection(teams['families'].values()) and not denied.intersection(teams['ids']),
            'Reference timing only admits spent families')
    parent, dex, corpora, work, pin = settings()
    _, accepted, _, _ = assets()
    model = OccupiedTargetHeuristic(dex)
    require(model.version == source['learner_version'], 'Target rule differs from its development version')
    work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    rows = {seed: [r for mode in ('cts','ots') for r in [q for q in sched if q['mode'] == mode][:ROWS_PER_SHEET]]
            for seed, sched in source['rows'].items()}
    require(all(len(group) == 2*ROWS_PER_SHEET for group in rows.values()), 'Incomplete matched sheet timing schedule')
    out = fresh_output(out)
    out.mkdir(parents=True)
    plan = out/'plan.json'
    paths = ('scripts/selfplay_occupied_reference_bench.py', 'src/doubles/selfplay/occupied_target_policy.py',
             'src/doubles/selfplay/helper_opponent.py', 'scripts/selfplay_reference_env.js')
    write_json(plan, {'spent_scope': binding(spent_plan), 'rows': rows, 'engine': work['build'],
                      'sources': {name: file_hash(ROOT/name) for name in paths}, 'final_family_games': 0,
                      'learner': model.version, 'incumbent': source['incumbent'], 'opponents': list(OPPONENTS),
                      'goal': 'pinned-reference runtime and semantic coverage'})
    results = {}
    for name in OPPONENTS:
        folder = out/name
        folder.mkdir()
        results[name] = {}
        for seed, schedule in rows.items():
            scope = folder/seed
            scope.mkdir()
            selected = [dict(row, opponent='heuristic' if name == 'helper' else name) for row in schedule]
            control, _, _ = stage_models(parent, accepted, int(seed), 'final')
            pools.typeless(control)
            rule = play(scope/'filtered', selected, work, pin, corpora, dex, name, deadline, rule=model)
            p3bs = play(scope/'p3bs', selected, work, pin, corpora, dex, name, deadline, model=control['learner'])
            results[name][seed] = {'filtered': rule, 'p3bs': p3bs}
        print(f'{name}: {sum(len(row["filtered"]["scores"]) for row in results[name].values())} reference pairs', flush=True)
    path = out/'report.json'
    write_json(path, {'plan': binding(plan), 'opponents': results, 'final_family_games': 0,
                      'wall_seconds': time.perf_counter()-started})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--spent-plan', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out, args.spent_plan), flush=True)
