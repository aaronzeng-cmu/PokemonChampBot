"""Compare the wider imitation recipe with teacher-512 after matched PPO on spent teams."""

import argparse
from collections import Counter
from pathlib import Path
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from scripts import selfplay_m3_pools as pools  # noqa: E402
from scripts import selfplay_m4_capacity as capacity  # noqa: E402
from scripts import selfplay_m4_baseline_variance as big_batch  # noqa: E402
from scripts import selfplay_m4_long_ppo as long_ppo  # noqa: E402
from scripts import selfplay_m4_teacher as teacher  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402
from scripts.selfplay_train_loop import make_pool, pikapro_corrections  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path, parallel_training  # noqa: E402
from src.doubles.selfplay import tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.batched_pilot import optimizer_for  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash, seed_runtime  # noqa: E402
from src.doubles.selfplay.smoke_ppo import rng_state, restore_rng  # noqa: E402
from src.doubles.selfplay.tactical_model import TypedDexModel  # noqa: E402
from src.doubles.selfplay.tactical_supervision import warm_start  # noqa: E402
from src.doubles.selfplay.three_team_pilot_audit import optimizer_check  # noqa: E402

SEEDS = (2026103001, 2026103002, 2026103003)
ARMS = ('teacher-512', 'wider-teacher')
OPPONENTS = ('heuristic', 'variant', 'helper')
DESIGN = {
    'ancestries': list(SEEDS), 'teacher_samples': 49152, 'dataset_ancestry': SEEDS[0],
    'teacher_steps': 2048, 'teacher_batch': 64, 'teacher_microbatch': 64,
    'teacher_sample_seed': 2026112685, 'width_override': capacity.SIZES['scratch-128'],
    'initialization_seeds': [capacity.SEED, capacity.SEED + 1, capacity.SEED + 2],
    'ppo_rounds': 24, 'ppo_games': 64, 'ppo_epochs': 2, 'ppo_microbatch': 64,
    'ppo_mixture': pools.DESIGN['opponent_cycle'], 'workers': 6, 'pool_width': 11,
    'eval_contexts_per_opponent': 384, 'bootstrap_seed': 2026112711,
    'max_wall_seconds': 7200, 'pure_diagnostic': True,
    'gates': {'primary_gain': .05, 'primary_lower': 0., 'independent_lower': -.05,
              'variant_lower': -.05, 'positive_ancestries': 2, 'absolute_primary_lower': .50},
}
SOURCES = (
    'scripts/selfplay_m4_capacity_battles.py', 'scripts/selfplay_m4_capacity.py',
    'scripts/selfplay_m4_teacher.py', 'scripts/selfplay_m4_teacher_strength.py',
    'scripts/selfplay_m4_baseline_variance.py', 'scripts/pikapro_view_bridge.js',
    'src/doubles/selfplay/parallel_training.py', 'src/doubles/selfplay/fast_path.py',
    'src/doubles/selfplay/helper_opponent.py', 'src/doubles/selfplay/pikapro_env.py',
)


def _fit(out, samples, control, dex, learner, index):
    cfg = dict(control.config)
    cfg.pop('public_dex_codec')
    cfg.update(DESIGN['width_override'])
    init_seed = DESIGN['initialization_seeds'][index]
    seed_runtime(init_seed)
    model = TypedDexModel(cfg, control.vocabulary, dex).to(next(control.parameters()).device).eval()
    pools.typeless({'learner': model})
    warm_config = {key: DESIGN[key] for key in ('teacher_steps', 'teacher_batch', 'teacher_microbatch')}
    warm_config['teacher_seed'] = DESIGN['teacher_sample_seed'] + index
    stage = warm_start(model, optimizer_for(model, learner), samples, warm_config)
    write_json(out / 'imitation.json', stage)
    print(f'imitation {init_seed}: {stage["seconds"]:.1f}s, validation '
          f'{stage["post"]["validation"]["top_tie_set_accuracy"]:.3f}', flush=True)
    return model, stage['seconds']


class HelperCollector(learning.TacticalCollector):
    def __init__(self, *args, helper, **kwargs):
        self.helper = helper
        super().__init__(*args, **kwargs)

    def _fill(self):
        self.policy.special['heuristic'] = self.helper
        super()._fill()


def _play(out, models, work, pin, corpora, dex, rows, opponent, deadline):
    start = time.perf_counter()
    out.mkdir()
    version = parameter_hash(models['learner'])
    writer = learning.GameWriter(out / 'games', rows, version)
    helper = HelperMaxDamage(dex) if opponent == 'helper' else None
    scores, corrections = [], Counter()
    try:
        with make_pool('pikapro', work, pin, corpora) as pool:
            for offset in range(0, len(rows), 64):
                part = rows[offset:offset+64]
                if helper is None:
                    batch = learning.TacticalCollector(pool, pool.ids, models, part, dex=dex)
                    typeless_opponents(batch.policy)
                else:
                    batch = HelperCollector(pool, pool.ids, models, part, dex=dex, helper=helper)
                games = batch.finish(deadline, failure_path=out / f'failure-{offset:06}')
                writer.append(part, games)
                stored = learning.read_batch(out / 'games', part, writer.records[-len(part):])
                corrections.update(pikapro_corrections(work, 'train', part, stored))
                for row, game in zip(part, stored, strict=True):
                    for side, stream in enumerate(game['trajectories']):
                        expected = version if side == row['learner_side'] else batch.policy.version(row['opponent'])
                        require(all(step['policy_version'] == expected for step in stream), 'Evaluation opponent drift')
                    scores.append((game['rewards'][row['learner_side']] + 1) / 2)
        writer.finish()
        learning.checked_index(out / 'games', rows)
        return {'scores': scores, 'index': binding(out/'games'/'games.json'), 'policy_version': version,
                'opponent_version': batch.policy.version(rows[0]['opponent']), 'corrections': corrections,
                'helper_calls': helper.calls if helper else 0, 'helper_failures': helper.failures if helper else 0,
                'seconds': time.perf_counter()-start}
    finally:
        if helper is not None:
            helper.close()


def _stats(teams, schedules, results):
    report = {}
    for opponent in OPPONENTS:
        rows = []
        strata = {'cts': [], 'ots': []}
        for seed in SEEDS:
            schedule = schedules[str(seed)]['eval']
            teacher_scores = results[str(seed)][ARMS[0]][opponent]['scores']
            wider_scores = results[str(seed)][ARMS[1]][opponent]['scores']
            for row, control, candidate in zip(schedule, teacher_scores, wider_scores, strict=True):
                rows.append({'seed': seed, 'learner_side': row['learner_side'],
                             'families': [teams['families'][teams['ids'][i]] for i in row['teams']],
                             'control': control, 'candidate': candidate, 'delta': candidate-control})
                strata[row['mode']].append((control, candidate))
        interval = {}
        for key in ('control', 'candidate', 'delta'):
            bounds = family_interval([dict(row, value=row[key]) for row in rows], seed=DESIGN['bootstrap_seed'])
            interval[key] = {k: bounds[k] for k in ('mean', 'lower95', 'upper95', 'per_seed')}
        report[opponent] = interval | {'paired_contexts': len(rows), 'sheets': {
            mode: {'control': sum(a for a, _ in values) / len(values),
                   'candidate': sum(b for _, b in values) / len(values)} for mode, values in strata.items()}}
    gates = DESIGN['gates']
    primary = report['heuristic']['delta']
    checks = {
        'paired_primary': primary['mean'] >= gates['primary_gain'] and primary['lower95'] > gates['primary_lower'],
        'seed_consistency': sum(delta > 0 for delta in primary['per_seed'].values()) >= gates['positive_ancestries'],
        'variant': report['variant']['delta']['lower95'] >= gates['variant_lower'],
        'independent': report['helper']['delta']['lower95'] >= gates['independent_lower'],
        'absolute_primary': report['heuristic']['candidate']['lower95'] > gates['absolute_primary_lower'],
    }
    return {'opponents': report, 'gates': checks, 'qualifies_for_prospective_test': all(checks.values())}


def _plan(out, work, pin):
    old = ROOT / 'tmp/selfplay-m4-longppo-01/basis'
    _, teams, _ = long_ppo.load(old)
    aliases, reserved = long_ppo.reserved()
    ids = work['pool']['selected']['train']
    require(not reserved & (set(ids) | set(teams['ids'])) and not aliases & set(teams['families'].values()),
            'Reserved development panel overlap')
    schedules = {}
    total = DESIGN['ppo_rounds'] * DESIGN['ppo_games']
    for seed in SEEDS:
        train = pools.balanced(contexts(seed, 'm4-capacity-ppo-v1', ids, total))
        for index, (row, role) in enumerate(zip(train, pools.opponents(DESIGN['ppo_mixture'], total), strict=True)):
            row.update(id=index % DESIGN['ppo_games'], opponent=role)
        evaluation = contexts(seed, 'm4-capacity-spent-battles-v1', teams['ids'], DESIGN['eval_contexts_per_opponent'])
        schedules[str(seed)] = {'ppo': train, 'eval': evaluation}
    plan = {
        'schema': 'm4-wider-teacher-battle-plan-v1', 'design': DESIGN, 'engine': 'pikapro-0.2.0',
        'training_basis': pin, 'eval_teams': teams, 'training_teams': ids, 'rows': schedules,
        'teacher_inputs': binding(big_batch.RUN / 'runs' / f'ancestry-{DESIGN["dataset_ancestry"]}' / 'run-manifest.json'),
        'control_imitation': {str(seed): binding(long_ppo.TEACHER / 'warm' / f'ancestry-{seed}' / 'run-manifest.json') for seed in SEEDS},
        'sources': {name: file_hash(ROOT / name) for name in SOURCES}, 'final_family_games': 0,
        'reservation': binding(long_ppo.RESERVED),
    }
    write_json(out / 'plan.json', plan)
    return teams, schedules, digest(plan)


def run(out):
    start = time.perf_counter()
    deadline = start + DESIGN['max_wall_seconds']
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    out = fresh_output(out)
    out.mkdir(parents=True)
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex']))
    _, _, _, _, _, _, work, m, _ = teacher.candidate_context(SEEDS[0], long_ppo.TEACHER/'warm'/f'ancestry-{SEEDS[0]}')
    pin = binding(pools.PLAN)
    teams, schedules, plan_hash = _plan(out, work, pin)
    work = work | {'design': work['design'] | {'pool_width': DESIGN['pool_width'], 'maximum_inference_batch': 64}}
    m = m | {'design': work['design'],
             'learner': m['learner'] | {'epochs': DESIGN['ppo_epochs'], 'microbatch': DESIGN['ppo_microbatch']}}
    eval_work = pools.pool_with(work, 'train', teams['ids'], teams['families'])
    eval_work['design'] = work['design'] | {'pool_width': 64}
    fast_path.enable()
    fast_path.enable_encoding_cache()

    base, _, _, _ = teacher.warmed(SEEDS[0], long_ppo.TEACHER/'warm'/f'ancestry-{SEEDS[0]}', parent, accepted)
    label_time = time.perf_counter()
    samples, games_read = capacity.bigbatch_samples(DESIGN['dataset_ancestry'], base['learner'], dex, DESIGN['teacher_samples'])
    require(len(samples) == DESIGN['teacher_samples'], 'Insufficient wider teacher states')
    write_json(out / 'teacher-inputs.json', {'states': len(samples), 'games_read': games_read,
        'partitions': Counter(sample.partition for sample in samples),
        'sample_digest': digest([[s.episode_id, s.partition, s.canonical_sha256, s.target.index(1.)] for s in samples]),
        'seconds':time.perf_counter()-label_time})
    print(f'labelled {len(samples)} states from {games_read} archived games in {time.perf_counter()-label_time:.0f}s', flush=True)
    del base

    results = {}
    measured_unit = None
    for i, seed in enumerate(SEEDS):
        begin = time.perf_counter()
        cohort = out / str(seed)
        cohort.mkdir()
        warm_dir = long_ppo.TEACHER/'warm'/f'ancestry-{seed}'
        models, optimizer, steps, _ = teacher.warmed(seed, warm_dir, parent, accepted)
        original_rng = rng_state()
        wider_folder = cohort / ARMS[1]
        wider_folder.mkdir()
        candidate, fit_seconds = _fit(wider_folder, samples, models['learner'], dex, m['learner'], i)
        if measured_unit is None:
            # Per ancestry: two PPO arms and six latest-checkpoint evaluations.
            measured_unit = fit_seconds + 680 + 600
        require(time.perf_counter() + (len(SEEDS)-i)*measured_unit-fit_seconds+120 < deadline,
                'Three-lineage study exceeds the two-hour forecast')
        original_models = models
        results[str(seed)] = {}
        for arm in ARMS:
            folder = cohort / arm
            if arm == ARMS[0]:
                folder.mkdir()
                models, opt, cursor = original_models, optimizer, {'games': 0, 'steps': steps}
            else:
                models = original_models | {'learner': candidate, 'current': candidate}
                opt, cursor = optimizer_for(candidate, m['learner']), {'games': 0, 'steps': 0}
            restore_rng(original_rng)
            ct = learning.contract(m, teacher.PROPOSAL, seed, 'typed-teacher-mixed',
                                   diagnostic=True, warm=binding(warm_dir/'run-manifest.json') if arm==ARMS[0] else None)
            ct |= {'capacity_plan_sha256': plan_hash, 'arm_name': arm}
            initial = binding(learning.checkpoint.save(folder/'before-ppo', models, opt, None, ct, cursor))
            rounds = []
            rows = schedules[str(seed)]['ppo']
            n = DESIGN['ppo_games']
            with parallel_training.Workers(DESIGN['workers'], seed, work, pin, m['learner'], models) as workers:
                for j in range(DESIGN['ppo_rounds']):
                    require(time.perf_counter()+120 < deadline, 'Local capacity study time budget exhausted')
                    round_start = time.perf_counter()
                    r = parallel_training.rollout(folder/f'round-{j:03}', workers, models, opt, rows[j*n:(j+1)*n],
                                                  m, ct, cursor, dex)
                    cursor = r['cursor']
                    rounds.append({'checkpoint': r['checkpoint'], 'cursor': cursor, 'seconds':time.perf_counter()-round_start})
                    if j % 4 == 3:
                        print(f'{seed} {arm}: {j+1} rounds, {cursor["games"]} games', flush=True)
            final = rounds[-1]['checkpoint']
            if arm == ARMS[0]:
                live, restored_cursor = learning.restore(archive.checked(final), models, opt, None, ct, dex, config=m['learner'])
            else:
                live, restored_cursor = learning.checkpoint.load(archive.checked(final), final['sha256'], models, opt, None, ct)
                optimizer_check(opt.state_dict(), m['learner'], restored_cursor['steps'])
            require(live is None and restored_cursor == cursor, 'Capacity checkpoint cursor drift')
            write_json(folder/'training.json', {'start': initial, 'final': final, 'rounds': rounds})
            result = {}
            for opp in OPPONENTS:
                role = 'heuristic' if opp == 'helper' else opp
                ev = [dict(row, opponent=role) for row in schedules[str(seed)]['eval']]
                result[opp] = _play(folder/opp, {'learner': models['learner']}, eval_work, pin, corpora, dex, ev, opp, deadline)
                print(f'{seed} {arm} vs {opp}: {sum(result[opp]["scores"])/len(ev):.3f}', flush=True)
            write_json(folder/'scores.json', result)
            results[str(seed)][arm] = result
        measured_unit = time.perf_counter()-begin
        print(f'finished ancestry {seed} in {measured_unit:.0f}s', flush=True)
    report = _stats(teams, schedules, results)
    report['wall_seconds'] = time.perf_counter() - start
    report['evaluation_receipts'] = {seed: {arm: binding(out/seed/arm/'scores.json') for arm in ARMS} for seed in results}
    report['plan'] = binding(out/'plan.json')
    report['final_family_games'] = 0
    write_json(out/'report.json', report)
    return out/'report.json'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out))
