"""Check occupied target selection against the repeatable damage opponent on spent teams."""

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
from scripts.selfplay_m4_capacity_battles import HelperCollector  # noqa: E402
from scripts.selfplay_native_teacher import settings  # noqa: E402
from scripts.selfplay_occupied_targets import ActorCollector, _analysis  # noqa: E402
from scripts.selfplay_train_loop import make_pool, pikapro_corrections  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path, tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage, VISIBLE_GENDER_VERSION  # noqa: E402
from src.doubles.selfplay.occupied_target_policy import OccupiedTargetHeuristic  # noqa: E402
from src.doubles.selfplay.pikapro_env import load_pikapro  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402


SOURCES = (
    'scripts/selfplay_m4_occupied_helper.py', 'scripts/selfplay_m4_capacity_battles.py',
    'scripts/selfplay_occupied_targets.py', 'src/doubles/selfplay/occupied_target_policy.py',
    'src/doubles/selfplay/helper_opponent.py', 'src/battle_helper/spec.py', 'src/battle_helper/contracts.py',
    'src/battle_helper/damage.py', 'src/battle_helper/engine/context.py', 'src/battle_helper/engine/client.py',
    'tools/champions_engine/engine_worker.js', 'tools/champions_engine/sim_support.js',
)


def play(out, rows, work, pin, corpora, dex, deadline, *, rule=None, model=None):
    """Evaluate either arm with an independent instance of the same damage opponent."""
    require((rule is None) != (model is None), 'Exactly one evaluation policy is required')
    start = time.perf_counter()
    out.mkdir()
    version = rule.version if rule is not None else parameter_hash(model)
    writer = learning.GameWriter(out/'games', rows, version)
    helper = HelperMaxDamage(dex, visible_gender=True)
    scores, timing, corrections = [], [], Counter()
    try:
        with make_pool('pikapro', work, pin, corpora) as pool:
            for offset in range(0, len(rows), 64):
                part = rows[offset:offset+64]
                if rule is not None:
                    batch = ActorCollector(pool, part, rule, helper)
                else:
                    batch = HelperCollector(pool, pool.ids, {'learner': model}, part, dex=dex, helper=helper)
                games = batch.finish(deadline, failure_path=out/f'failure-{offset:06}')
                writer.append(part, games)
                stored = learning.read_batch(out/'games', part, writer.records[-len(part):])
                corrections.update(pikapro_corrections(work, 'train', part, stored))
                for row, game in zip(part, stored, strict=True):
                    for side, stream in enumerate(game['trajectories']):
                        expected = version if side == row['learner_side'] else helper.version
                        require(all(step['policy_version'] == expected for step in stream), 'Opponent or policy changed')
                    scores.append((game['rewards'][row['learner_side']]+1)/2)
                if rule is not None:
                    timing.extend(batch.policy.decision_seconds)
        writer.finish()
        learning.checked_index(out/'games', rows)
        return {'scores': scores, 'index': binding(out/'games/games.json'), 'policy_version': version,
                'opponent_version': helper.version, 'corrections': corrections, 'helper_calls': helper.calls,
                'helper_failures': helper.failures, 'seconds': time.perf_counter()-start,
                'decision_p95_ms': 1000*float(np.quantile(timing, .95)) if timing else None}
    finally:
        helper.close()


def run(out, screen):
    start = time.perf_counter()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    out = fresh_output(out)
    prior = archive.strict_json(screen/'plan.json')
    require(prior['design']['schedule'] == 'side-swapped' and prior['final_family_games'] == 0,
            'This recheck needs the spent-family side-swapped screen')
    score_path = screen/'heuristic'/'scores.json'
    primary = _analysis(archive.strict_json(score_path), prior)
    design = prior['design']
    require(primary['candidate']['lower95'] > design['minimum_primary_lower']
            and primary['paired']['lower95'] > design['minimum_paired_lower'], 'Primary strength gates must pass first')
    teams = prior['teams']
    aliases, reserved = long_ppo.reserved()
    require(not reserved & set(teams['ids']) and not aliases & set(teams['families'].values()),
            'Helper recheck crossed the development reservation')
    for value in prior['incumbent'].values():
        archive.checked(value)
    load_pikapro()
    fast_path.enable()
    parent, dex, corpora, work, pin = settings()
    work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    _, accepted, _, _ = assets()
    rule = OccupiedTargetHeuristic(dex)
    require(rule.version == prior['learner_version'], 'Rule changed after the primary screen')
    require(all(file_hash(ROOT/name) == sha for name, sha in prior['sources'].items()), 'Primary screen source changed')
    deadline = start + design['wall_seconds']
    out.mkdir(parents=True)
    plan_path = out/'plan.json'
    plan = {'design': design | {'opponents': ['helper']}, 'teams': teams, 'rows': prior['rows'],
            'primary_plan': binding(screen/'plan.json'), 'primary_score_receipt': binding(score_path),
            'incumbent': prior['incumbent'], 'learner_version': rule.version, 'opponent': VISIBLE_GENDER_VERSION,
            'engine': prior['engine'], 'sources': {name: file_hash(ROOT/name) for name in SOURCES},
            'final_family_games': 0}
    write_json(plan_path, plan)
    results = {}
    for seed, rows in plan['rows'].items():
        folder = out/seed
        folder.mkdir()
        scheduled = [dict(row, opponent='heuristic') for row in rows]
        filtered = play(folder/'filtered', scheduled, work, pin, corpora, dex, deadline, rule=rule)
        models, _, _ = stage_models(parent, accepted, int(seed), 'final')
        pools.typeless(models)
        p3bs = play(folder/'p3bs', scheduled, work, pin, corpora, dex, deadline, model=models['learner'])
        results[seed] = {'filtered': filtered, 'p3bs': p3bs}
        print(f'{seed} vs {VISIBLE_GENDER_VERSION}: filtered {np.mean(filtered["scores"]):.3f}, '
              f'P3BS {np.mean(p3bs["scores"]):.3f}', flush=True)
    write_json(out/'scores.json', results)
    stats = _analysis(results, plan)
    report = out/'report.json'
    write_json(report, {'plan': binding(plan_path), 'scores': binding(out/'scores.json'), 'stats': stats,
                        'secondary_pass': stats['paired']['lower95'] >= design['secondary_lower'],
                        'final_family_games': 0, 'wall_seconds': time.perf_counter()-start})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--screen', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out, args.screen))
