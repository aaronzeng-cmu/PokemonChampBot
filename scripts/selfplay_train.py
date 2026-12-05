"""Train teacher-512 on Pikapro, cold-resume a round, and evaluate the saved model."""

import argparse
from collections import Counter
from pathlib import Path
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools, selfplay_m4_long_ppo as long_ppo  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402
from scripts.selfplay_train_loop import make_pool, pikapro_corrections  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path, parallel_training  # noqa: E402
from src.doubles.selfplay import tactical_learning as learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402

DEFAULTS = {
    'ancestry': 2026103001, 'rounds': 4, 'games_per_round': 64, 'workers': 6,
    'pool_width': 11, 'maximum_inference_batch': 64, 'microbatch': 64, 'evaluation_games': 64,
}
SOURCES = (
    'scripts/selfplay_train.py', 'scripts/selfplay_train_loop.py', 'scripts/selfplay_m4_long_ppo.py',
    'scripts/selfplay_m4_teacher_strength.py', 'scripts/pikapro_view_bridge.js',
    'src/doubles/selfplay/parallel_training.py', 'src/doubles/selfplay/fast_path.py',
    'src/doubles/selfplay/pikapro_env.py',
)
RESUME_SCHEMA = 'pikapro-parallel-resume-v1'


def configuration(overrides):
    require(type(overrides) is dict and set(overrides) <= DEFAULTS.keys(), 'Unknown parallel training setting')
    cfg = DEFAULTS | overrides
    require(all(type(value) is int and value >= 1 for value in cfg.values()), 'Positive integer training settings required')
    require(cfg['workers'] <= cfg['games_per_round'], 'Workers cannot exceed games per round')
    require((cfg['games_per_round'] + cfg['workers'] - 1) // cfg['workers'] <= 64,
            'Worker audit supports at most 64 games per share')
    return cfg


def _schedule(cfg, work):
    team_ids = work['pool']['selected']['train']
    _, reserved = long_ppo.reserved()
    require(not (reserved & set(team_ids)), 'Reserved development team in training pool')
    n = cfg['games_per_round'] * cfg['rounds']
    rows = pools.balanced(contexts(cfg['ancestry'], 'm2b-profile', team_ids, n))
    opponents = pools.opponents(pools.DESIGN['opponent_cycle'], n)
    for i, (row, opponent) in enumerate(zip(rows, opponents, strict=True)):
        row.update(id=i % cfg['games_per_round'], opponent=opponent)
    return rows


def _publish(path, payload):
    partial = path.with_suffix('.partial')
    write_json(partial, payload | {'manifest_sha256': digest(payload)})
    partial.replace(path)
    return path


def _checkpoint(folder, plan, rounds, result):
    return _publish(folder / 'resume.json', {
        'schema': RESUME_SCHEMA, 'plan': binding(plan), 'completed_rounds': rounds,
        'model': result['checkpoint'], 'states': result.get('states'),
    })


def _read_resume(path):
    resume = archive.envelope(archive.local(path))
    require(resume['schema'] == RESUME_SCHEMA, 'Unknown training resume schema')
    plan = archive.strict_json(archive.checked(resume['plan']))
    return resume, plan


def evaluate(folder, model, work, pin, corpora, seed, dex, count, *, rows=None):
    """Evaluate the frozen model on common rows and verify the stored results."""
    start = time.perf_counter()
    folder.mkdir()
    if rows is None:
        rows = pools.balanced(contexts(seed, 'm2-evaluation', work['pool']['selected']['train'], count))
        rows = [dict(row, opponent='heuristic') for row in rows]
    require(len(rows) == count, 'Exact evaluation schedule required')
    write_json(folder / 'rows.json', rows)
    version = parameter_hash(model)
    writer = learning.GameWriter(folder / 'games', rows, version)
    strata = {}
    totals = Counter()
    corrections = Counter()
    eval_work = work | {'design': work['design'] | {'pool_width': min(64, count)}}
    with make_pool('pikapro', eval_work, pin, corpora) as pool:
        for start_row in range(0, count, 64):
            share = rows[start_row:start_row+64]
            collector = learning.TacticalCollector(pool, pool.ids, {'learner': model}, share, dex=dex)
            typeless_opponents(collector.policy)
            finished = collector.finish(failure_path=folder / f'failure-{start_row:06}')
            writer.append(share, finished)
            stored = learning.read_batch(folder / 'games', share, writer.records[-len(share):])
            corrections.update(pikapro_corrections(eval_work, 'train', share, stored))
            for row, game in zip(share, stored, strict=True):
                key = f'{row["mode"]}-p{1+row["learner_side"]}'
                result = ('losses', 'draws', 'wins')[1+game['rewards'][row['learner_side']]]
                strata.setdefault(key, Counter())[result] += 1
                totals[result] += 1
    writer.finish()
    learning.checked_index(folder / 'games', rows)
    return {
        'games': count, 'wins': totals['wins'], 'draws': totals['draws'], 'losses': totals['losses'],
        'score': (totals['wins'] + .5*totals['draws']) / count, 'strata': strata,
        'decisions': sum(row['actor_decisions'] for row in writer.records),
        'correction_replays': corrections, 'game_index': binding(folder / 'games' / 'games.json'),
        'artifact_version': version, 'seconds': time.perf_counter()-start,
    }


def run(out, overrides=None, *, resume_path=None, pause=None, pause_round=None):
    started = time.perf_counter()
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    resume, old_plan = _read_resume(resume_path) if resume_path is not None else (None, None)
    cfg = configuration(old_plan['config'] if old_plan is not None else overrides)
    if overrides is not None:
        require(configuration(overrides) == cfg, 'Resume configuration drift')
    history = [] if resume is None else resume['completed_rounds'].copy()
    start_round = len(history)
    require(start_round <= cfg['rounds'], 'Resume checkpoint exceeds the schedule')
    if pause is not None:
        pause_round = start_round if pause_round is None else pause_round
        require(type(pause) is int and pause > 0 and start_round <= pause_round < cfg['rounds'],
                'Pause requires positive ticks in a remaining round')
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex']))
    models, optimizer, base_cursor, ct, work, m, teacher = long_ppo.teacher_final(
        cfg['ancestry'], parent, accepted, corpora, dex)
    pools.typeless(models)
    fast_path.enable()
    fast_path.enable_encoding_cache()
    pin = binding(pools.PLAN)
    work = work | {'design': work['design'] | {key: cfg[key] for key in ('pool_width', 'maximum_inference_batch')}}
    m = m | {'design': work['design'], 'learner': m['learner'] | {'microbatch': cfg['microbatch']}}
    rows = _schedule(cfg, work)
    plan = {
        'config': cfg, 'round_rows': rows, 'pool': work['pool']['selected']['train'],
        'sources': {name: file_hash(ROOT / name) for name in SOURCES}, 'engine': 'pikapro-0.2.0',
        'base': teacher['final_checkpoint'], 'base_cursor': base_cursor, 'training_basis': pin,
        'evaluation_phase': 'm2-evaluation',
    }
    cursor = base_cursor
    states = None
    report = {'config': cfg, 'rounds': [], 'sources': plan['sources']}
    ct = ct | {'parallel_plan_sha256': digest(plan)}
    if resume is not None:
        require(old_plan == plan, 'Training plan, pool or source drift')
        for receipt in history:
            report['rounds'].append(archive.strict_json(archive.checked(receipt)))
        states = resume['states']
        require(states is None or (start_round < cfg['rounds'] and len(states) == cfg['workers']),
                'Resume worker layout drift')
        if states is not None:
            for shard in states:
                archive.checked(shard['state'])
        collector, cursor = learning.restore(archive.checked(resume['model']), models, optimizer, None, ct, dex,
                                            config=m['learner'])
        require(collector is None and cursor['games'] == base_cursor['games'] + start_round*cfg['games_per_round']
                and cursor == (report['rounds'][-1]['cursor'] if start_round else base_cursor),
                'Resume training cursor drift')
        report['resumed_from'] = binding(resume_path)

    out = fresh_output(out)
    out.mkdir(parents=True)
    plan_path = out / 'plan.json'
    write_json(plan_path, plan)
    final = None if resume is None else resume['model']
    report['setup_seconds'] = time.perf_counter() - started
    if start_round < cfg['rounds']:
        setup = time.perf_counter()
        with parallel_training.Workers(cfg['workers'], cfg['ancestry'], work, pin, m['learner'], models) as workers:
            report['setup_seconds'] += time.perf_counter() - setup
            n = cfg['games_per_round']
            for i in range(start_round, cfg['rounds']):
                folder = out / f'round-{i:03}'
                before = parameter_hash(models['learner'])
                begin = time.perf_counter()
                result = parallel_training.rollout(folder, workers, models, optimizer, rows[i*n:(i+1)*n],
                                                   m, ct, cursor, dex, saved=states, pause=pause if i == pause_round else None)
                states = None
                if 'states' in result:
                    path = _checkpoint(folder, plan_path, history, result)
                    print(f'paused round {i} with {sum(x["pending"] for x in result["states"])} live games', flush=True)
                    return path
                result.update(round=i, wall_seconds=time.perf_counter()-begin,
                              changed_parameters=parameter_hash(models['learner']) != before)
                receipt = folder / 'rollout.json'
                write_json(receipt, result)
                report['rounds'].append(result)
                history.append(binding(receipt))
                _checkpoint(folder, plan_path, history, result)
                cursor, final = result['cursor'], result['checkpoint']
                print(f'round {i}: {result["games"]} games, {result["wall_seconds"]:.2f}s, {cursor["steps"]} total steps', flush=True)

    collector, final_cursor = learning.restore(archive.checked(final), models, optimizer, None, ct, dex, config=m['learner'])
    require(collector is None and cursor == final_cursor, 'Evaluation checkpoint cursor drift')
    report['evaluation'] = evaluate(out / 'evaluation', models['learner'], work, pin, corpora, cfg['ancestry'],
                                    dex, cfg['evaluation_games']) | {'artifact': final}
    steady = [r for r in report['rounds'] if r['round'] > 0] or report['rounds']
    report['summary'] = {
        'games': sum(x['games'] for x in report['rounds']),
        'games_per_hour_steady': 3600*sum(x['games'] for x in steady) / sum(x['wall_seconds'] for x in steady),
        'actor_decisions_per_second_collection': sum(x['actor_decisions'] for x in steady)
        / sum(x['timing']['collection'] for x in steady),
        'wall_seconds_this_process': time.perf_counter()-started,
    }
    write_json(out / 'report.json', report)
    return out / 'report.json'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume-from', type=Path)
    parser.add_argument('--pause-after-ticks', type=int)
    parser.add_argument('--pause-round', type=int)
    args = parser.parse_args()
    if not (args.config or args.resume_from):
        parser.error('--config or --resume-from is required')
    if args.pause_round is not None and args.pause_after_ticks is None:
        parser.error('--pause-round requires --pause-after-ticks')
    print(run(args.out, archive.strict_json(args.config) if args.config else None, resume_path=args.resume_from,
              pause=args.pause_after_ticks, pause_round=args.pause_round))


if __name__ == '__main__':
    main()
