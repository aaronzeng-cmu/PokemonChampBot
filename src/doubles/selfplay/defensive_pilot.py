"""Matched teacher fits, PPO updates, development games and exact cold recovery."""
import copy
from collections import Counter
from pathlib import Path
import time

import numpy as np
import torch

from . import archival_contract as archive, experiment_checkpoint as checkpoint, rollout_storage
from .batched_pilot import gpu_memory, semantic_game
from .campaign_preparation import binding, seal
from .competence_assets import historical_assets
from .competence_learning import audit_round, contract, initialize
from .competence_supervision import fit
from .defensive_evidence import fixed_actors, historical_proposal
from .defensive_parity import correction_prefix, load_fixture
from .defensive_pilot_plan import ARMS, ENDPOINTS, pilot_rows
from .defensive_tactics import DefensiveTeacher, protect_choices
from .diverse_design import runtime_fingerprint
from .diverse_statistics import crossed_interval
from .experiment_storage import GameWriter, checked_index, read_batch
from .learning_experiment import audit_update, population_rng, target
from .provenance import digest, write_json
from .restricted_capability import require
from .session_checkpoint import source_guard
from .smoke_model import from_json, parameter_hash
from .smoke_ppo import rng_state, state_hash, update
from .tactical_campaign import check_recovery, outcome_rows
from .tactical_corrections import audit_corrections
from .tactical_learning import TacticalCollector, pack_and_audit, restore
from .tactical_protocol import TacticalPool
from .tactical_supervision import pack_labels
from .tactical_teacher import label


class InferenceTimer:
    """Time the unchanged collector's policy calls, including sampling and DTO encoding."""

    def __init__(self, policy):
        self.policy = policy
        self.seconds = 0.

    def select_many(self, requests):
        start = time.perf_counter()
        result = self.policy.select_many(requests)
        self.seconds += time.perf_counter() - start
        return result

    def __getattr__(self, name):
        return getattr(self.policy, name)


def workspace(plan, plan_path):
    original = historical_proposal()
    parent, accepted, corpora = historical_assets()
    require(runtime_fingerprint(original['design']) == plan['runtime'], 'Pilot runtime fingerprint changed')
    require(plan['parent_checkpoints'] == original['parent_checkpoints'], 'Pilot ancestry changed')
    schedule = archive.strict_json(Path(plan_path).parent / 'schedule.json')
    require(schedule == pilot_rows(original), 'Pilot schedules drifted')
    corpora = {key: corpora[key] for key in ('train', 'development')}
    pool = original['pool']
    work = original | {
        'sources': plan['sources'], 'source_digest': plan['source_digest'],
        'pool': pool | {'selected': {k: pool['selected'][k] for k in corpora},
                        'corpora': {k: pool['corpora'][k] for k in corpora},
                        'teams': {team: value for team, value in pool['teams'].items() if value['split'] in corpora}},
        'design': original['design'] | {
            'arms': list(ARMS), 'teacher_steps': plan['teacher_steps_per_fit'],
            'evaluation_opponents': ['heuristic'], 'gpu_reserved_bytes': plan['gpu_reserved_bytes']},
    }
    return work, parent, accepted, corpora, schedule


def sample_sets(plan, m, dex):
    manifest = archive.manifest(archive.checked(plan['teacher_data']))
    rows = [row for pin in manifest['chunks'] for row in rollout_storage.loads(archive.checked(pin).read_bytes())]
    require(len(rows) == manifest['samples'] and {r['source']['seed'] for r in rows} == set(plan['training_seeds']),
            'Incomplete three-ancestry teacher corpus')
    teacher = DefensiveTeacher(dex)
    train_teams = set(m['pool']['selected']['train'])
    counts = Counter()
    adjusted = []
    for row in rows:
        require(set(row['source']['team_ids']) <= train_teams, 'Supervision left the training split')
        actor = from_json(row['actor'])
        if protect_choices(actor, teacher.moves).alternatives:
            new = label(actor, teacher)
            require(new['state_sha256'] == row['state_sha256']
                    and new['to_canonical'] == row['to_canonical'], 'Teacher altered the actor coordinates')
            row = row | new
            counts[row['partition']] += 1
        adjusted.append(row)
    require(counts['train'] > 0 and counts['validation'] > 0, 'Empty intervention sample split')
    config = m['learner']['model']
    return {'standard': pack_labels(rows, config), 'protect': pack_labels(adjusted, config)}, dict(counts)


def collect(folder, pool, models, rows, dex, deadline, *, live=None):
    start = time.perf_counter()
    metrics_before = dict(pool.metrics)
    batch = TacticalCollector(pool, pool.ids, models, rows, dex=dex)
    batch.policy = InferenceTimer(batch.policy)
    checkpoint_seconds = 0.
    if live is not None:
        optimizer, ct, cursor = live
        for _ in range(2):
            batch.tick()
        require(batch.sessions and optimizer.state, 'Cold recovery must start with pending games and AdamW state')
        checkpoint_start = time.perf_counter()
        checkpoint.save(folder / 'live', models, optimizer, batch, ct, cursor)
        checkpoint_seconds = time.perf_counter() - checkpoint_start
    games = batch.finish(deadline, failure_path=folder / 'failure')
    timing = {
        'collection': time.perf_counter() - start - checkpoint_seconds,
        'inference_and_sampling_within_collection': batch.policy.seconds,
        'simulator_and_projection_within_collection': sum(
            pool.metrics[k] - metrics_before[k] for k in ('step_seconds', 'reset_seconds')),
        'live_checkpoint': checkpoint_seconds,
    }
    return batch, games, timing


def store_games(folder, batch, games):
    start = time.perf_counter()
    writer = GameWriter(folder / 'games', batch.rows, parameter_hash(batch.policy.models['learner']))
    writer.append(batch.rows, games)
    records = writer.finish()
    return records, time.perf_counter()-start


def update_batch(folder, m, batch, games, models, optimizer, cursor):
    records, serialization = store_games(folder, batch, games)
    start = time.perf_counter()
    games = read_batch(folder / 'games', batch.rows, records)
    samples, errors = pack_and_audit(models, batch.policy, games, batch.rows, m['learner'])
    corrections = audit_corrections(m, 'train', batch.rows, games)
    packing = time.perf_counter()-start
    player_rng = population_rng(batch.policy)
    before = copy.deepcopy(models['learner']).eval()
    start = time.perf_counter()
    metrics = update(models['learner'], optimizer, samples, m['learner'])
    optimization = time.perf_counter()-start
    start = time.perf_counter()
    audit = audit_update(metrics, samples, before, models['learner'], m['learner'])
    auditing = time.perf_counter()-start
    after = {'games': cursor['games']+len(games), 'steps': cursor['steps']+metrics['optimizer_steps']}
    return {
        'games': len(games), 'boundaries': sum(g['boundaries'] for g in games),
        'samples': len(samples), 'learning': metrics, 'update_audit': audit, 'behavior_errors': errors,
        'target': target(models, optimizer, player_rng), 'cursor': after,
        'hashes': [r['storage']['sha256'] for r in records], 'primary_training_credit': 0,
        'reference_correction_replays': corrections, 'gpu_peak': gpu_memory('cuda'),
        'gpu_reserved_limit': m['design']['gpu_reserved_bytes'],
        'timing': {'serialization': serialization, 'packing_and_behavior_audit': packing,
                   'optimizer': optimization, 'boundary_audit': auditing},
    }


def guard_opportunities(rows, games, dex_moves, *, keep_actors):
    counts = Counter()
    fixed = []
    for row, game in zip(rows, games, strict=True):
        for t in game['trajectories'][row['learner_side']]:
            if t['phase'] != 'move':
                continue
            counts['move_states'] += 1
            actor = from_json(t['actor'])
            alternatives = protect_choices(actor, dex_moves).alternatives
            if alternatives:
                candidates = sorted({guard for _, guard in alternatives.values()})
                counts['eligible_states'] += 1
                counts['eligible_protect_chosen'] += t['candidate'] in candidates
                if keep_actors:
                    fixed.append((actor, candidates))
    return dict(counts), fixed


def evaluate(folder, m, pin, corpora, models, rows, dex, dex_moves, seed, arm, deadline, *, fixed=None):
    folder.mkdir()
    rng_before = state_hash(rng_state())
    with TacticalPool(m, pin, corpora, purpose='development') as pool:
        batch, games, timing = collect(folder, pool, models, rows, dex, deadline)
    records, timing['serialization'] = store_games(folder, batch, games)
    start = time.perf_counter()
    games = read_batch(folder / 'games', rows, checked_index(folder / 'games', rows))
    _, errors = pack_and_audit(models, batch.policy, games, rows, m['learner'], for_ppo=False)
    corrections = audit_corrections(m, 'development', rows, games)
    timing['packing_and_behavior_audit'] = time.perf_counter()-start
    start = time.perf_counter()
    counts, parent_states = guard_opportunities(rows, games, dex_moves, keep_actors=fixed is None)
    if fixed is None:
        fixed = parent_states
    require(fixed, 'Matched parent development actors contain no eligible Protect decision')
    predictions = fixed_actors(models['learner'], [actor for actor, _ in fixed])
    mass = [float(np.exp(lp[guards]).sum()) for (_, guards), (lp, _) in zip(fixed, predictions, strict=True)]
    timing['fixed_actor_behavior'] = time.perf_counter()-start
    require(rng_before == state_hash(rng_state()), 'Evaluation changed global learner RNG')
    outcomes = outcome_rows(rows, games, pool.ids, m, seed, arm, 'development', 'heuristic', batch.policy.selection_law)
    write_json(folder / 'outcomes.json', outcomes)
    receipt = {'games': len(records), 'boundaries': sum(g['boundaries'] for g in games),
               'parameters': parameter_hash(models['learner']), 'fixed_actor_count': len(fixed),
               'mean_protect_mass': float(np.mean(mass)), 'actual_choices': counts,
               'behavior_errors': errors, 'reference_correction_replays': corrections, 'timing': timing}
    write_json(folder / 'evaluation.json', receipt)
    return outcomes, receipt, fixed


def cached_parity(folder, m, pin, corpora, models, rows, dex, deadline):
    folder.mkdir()
    outputs = []
    for optimized in (False, True):
        path = folder / ('cached' if optimized else 'raw')
        path.mkdir()
        with TacticalPool(m, pin, corpora, purpose='development', optimized=optimized) as pool:
            batch, games, timing = collect(path, pool, models, rows, dex, deadline)
        records, timing['serialization'] = store_games(path, batch, games)
        _, errors = pack_and_audit(models, batch.policy, games, rows, m['learner'], for_ppo=False)
        corrections = audit_corrections(m, 'development', rows, games)
        outputs.append({'semantic_hashes': [digest(semantic_game(g)) for g in games],
                        'games': len(records), 'boundaries': sum(g['boundaries'] for g in games),
                        'errors': errors, 'reference_correction_replays': corrections, 'timing': timing})
    require(outputs[0]['semantic_hashes'] == outputs[1]['semantic_hashes'],
            'Cached/raw full trajectories or rewards diverged')
    return {'raw': outputs[0], 'cached': outputs[1]}


def recovery_path(plan):
    return Path(plan['run_root']) / 'results' / str(plan['training_seeds'][0]) / 'protect' / 'round'


def run_recovery(plan, plan_path):
    pin = binding(plan_path)
    m, parent, accepted, corpora, schedule = workspace(plan, plan_path)
    seed = plan['training_seeds'][0]
    models, optimizer, _ = initialize(m, parent, accepted, seed)
    dex = archive.strict_json(archive.checked(m['dex']))
    folder = recovery_path(plan)
    out = folder / 'replay'
    out.mkdir()
    begin = time.perf_counter()
    fixture_state, build, corpus = load_fixture(plan['correction_fixture'])
    saved_prefix = rollout_storage.loads((Path(plan['run_root']) / 'results/held-prefix.json.gz').read_bytes())
    require(saved_prefix == fixture_state, 'Producer did not preserve the held correction prefix')
    _, correction = correction_prefix(saved_prefix, build, corpus, optimized=True)
    fixture_seconds = time.perf_counter()-begin
    ct = contract(m, plan_path, seed, 'protect', models, diagnostic=True,
                  warm=binding(folder.parent / 'teacher-fit.json'))
    with TacticalPool(m, pin, corpora) as pool:
        begin = time.perf_counter()
        batch, cursor = restore(folder / 'live/run-manifest.json', models, optimizer, pool, ct, dex, config=m['learner'])
        require(batch is not None and batch.rows == schedule[str(seed)]['train'] and optimizer.state,
                'Live recovery schedule or learner state changed')
        prefixes = sum(len(s.history) for s in batch.sessions.values())
        restore_seconds = time.perf_counter()-begin
        begin = time.perf_counter()
        batch.policy = InferenceTimer(batch.policy)
        games = batch.finish(begin + plan['cold_caps']['wall_seconds'], failure_path=out / 'failure')
        timing = {'collection_after_restore': time.perf_counter()-begin, 'checkpoint_restore': restore_seconds,
                  'inference_and_sampling_within_collection': batch.policy.seconds,
                  'simulator_and_projection_including_restore': pool.metrics['step_seconds']+pool.metrics['reset_seconds'],
                  'held_prefix_replay': fixture_seconds}
    replay = update_batch(out, m, batch, games, models, optimizer, cursor)
    replay['timing'].update(timing)
    return seal(out, replay | {'schema': 'defensive-pilot-cold-recovery-v1', 'plan': pin, 'held_choice': correction,
                              'prefix_boundaries': prefixes, 'complete_replays': len(games)})


def compare(outcomes, gates):
    def match(a, b):
        lhs = {(r['seed'], r['context_id']): r for r in outcomes if r['arm'] == a}
        rhs = {(r['seed'], r['context_id']): r for r in outcomes if r['arm'] == b}
        require(lhs.keys() == rhs.keys() and len(lhs) == 96, 'Paired development coverage changed')
        rows = []
        for key, row in lhs.items():
            control = rhs[key]
            require(all(row[k] == control[k] for k in ('families', 'teams', 'mode', 'learner_side', 'opponent', 'law')),
                    'Development opponent, action law or family coordinates changed')
            rows.append(row | {'value': (row['reward'] - control['reward']) / 2})
        paired = crossed_interval(rows, seed=2026111821, contrast=True)
        paired['counts'] = {str(seed): {
            'improved': sum(r['value'] > 0 for r in rows if r['seed'] == seed),
            'worsened': sum(r['value'] < 0 for r in rows if r['seed'] == seed),
            'tied': sum(r['value'] == 0 for r in rows if r['seed'] == seed)}
            for seed in sorted({r['seed'] for r in rows})}
        return paired

    require(len(outcomes) == len({(r['arm'], r['seed'], r['context_id']) for r in outcomes}) == 576,
            'Incomplete or duplicated development outcomes')
    scores = {stage: crossed_interval([r for r in outcomes if r['arm'] == stage], seed=2026111821)
              for stage in ENDPOINTS}
    pairs = {'protect_vs_standard': match('protect', 'standard'), 'protect_vs_warm': match('protect', 'protect-fit'),
             'standard_vs_warm': match('standard', 'standard-fit'), 'protect_vs_continuation': match('protect', 'continuation'),
             'matched_continuation_vs_parent': match('continuation', 'parent'),
             'protect_fit_vs_standard_fit': match('protect-fit', 'standard-fit')}
    go = all(pairs[name]['mean'] >= gates[f'{name}_min_paired_gain']
             and min(pairs[name]['per_seed'].values()) > 0
             and pairs[name]['lower95'] >= gates['minimum_paired_lower95']
             for name in ('protect_vs_standard', 'protect_vs_warm'))
    return {'scores': scores, 'pairs': pairs, 'paired_score_gate_pass': go}


def execute(plan, plan_path, recover_child):
    pin = binding(plan_path)
    begin = time.perf_counter()
    deadline = begin + plan['worker_caps']['wall_seconds']
    out = Path(plan['run_root']) / 'results'
    out.mkdir()
    m, parent, accepted, corpora, schedule = workspace(plan, plan_path)
    dex = archive.strict_json(archive.checked(m['dex']))
    dex_moves = {row['id']: row for row in dex['moves']}
    samples, adjustments = sample_sets(plan, m, dex)
    fixture_state, build, corpus = load_fixture(plan['correction_fixture'])
    raw_prefix, raw_correction = correction_prefix(fixture_state, build, corpus, optimized=False)
    saved_prefix, cached_correction = correction_prefix(fixture_state, build, corpus, optimized=True)
    require(saved_prefix == raw_prefix == fixture_state and raw_correction == cached_correction,
            'Original/cached correction or held-choice replay drift')
    (out / 'held-prefix.json.gz').write_bytes(rollout_storage.dumps(saved_prefix))
    setup_seconds = time.perf_counter()-begin
    summary, outcomes = {}, []
    for seed in plan['training_seeds']:
        base = out / str(seed)
        base.mkdir()
        rows = schedule[str(seed)]
        models, optimizer, parent_steps = initialize(m, parent, accepted, seed)
        args = (m, pin, corpora, models, rows['development'], dex, dex_moves, seed)
        result, parent_ev, fixed = evaluate(base / 'parent', *args, 'parent', deadline)
        outcomes.extend(result)
        if seed == plan['training_seeds'][0]:
            parity = cached_parity(out / 'projection-parity', m, pin, corpora, models, rows['parity'], dex, deadline)
        evaluations = {'parent': parent_ev}
        arm_metrics = {}
        del args, models, optimizer
        for arm in ARMS:
            start = time.perf_counter()
            models, optimizer, inherited_steps = initialize(m, parent, accepted, seed)
            require(inherited_steps == parent_steps and parameter_hash(models['learner']) == parent_ev['parameters'],
                    'PPO arms did not start at the same accepted parameters and AdamW clock')
            case = base / arm
            case.mkdir()
            warm = None
            if arm != 'continuation':
                metrics, teacher_optimizer = fit(models, optimizer, m, samples[arm])
                write_json(case / 'teacher-fit.json', metrics)
                warm = binding(case / 'teacher-fit.json')
                torch.save(teacher_optimizer.state_dict(), case / 'teacher-optimizer.pt')
                del teacher_optimizer
                name = arm + '-fit'
                result, evaluations[name], _ = evaluate(base / name, m, pin, corpora, models, rows['development'],
                                                        dex, dex_moves, seed, name, deadline, fixed=fixed)
                outcomes.extend(result)
            ct = contract(m, plan_path, seed, arm, models, diagnostic=True, warm=warm)
            cursor = {'games': 0, 'steps': inherited_steps}
            initial = checkpoint.save(case / 'initial', models, optimizer, None, ct, cursor)
            folder = case / 'round'
            folder.mkdir()
            needs_recovery = folder == recovery_path(plan)
            with TacticalPool(m, pin, corpora) as pool:
                batch, games, timing = collect(folder, pool, models, rows['train'], dex, deadline,
                                               live=(optimizer, ct, cursor) if needs_recovery else None)
            run = update_batch(folder, m, batch, games, models, optimizer, cursor)
            run['timing'].update(timing)
            del batch, games
            check_start = time.perf_counter()
            saved = checkpoint.save(folder / 'after', models, optimizer, None, ct, run['cursor'])
            run['timing']['post_update_checkpoint'] = time.perf_counter()-check_start
            run['checkpoint'] = binding(saved)
            write_json(folder / 'rollout.json', run)
            require(run['learning']['optimizer_steps'] <= plan['maximum_ppo_steps_per_arm']
                    and run['gpu_peak']['reserved_bytes'] <= plan['gpu_reserved_bytes'], 'Pilot learning/resource cap exceeded')
            if needs_recovery:
                recovery_command = recover_child(plan, plan_path)
                replay = archive.manifest(folder / 'replay/run-manifest.json')
                check_recovery(replay, run)
                require(replay['plan'] == pin and replay['held_choice'] == cached_correction
                        and replay['reference_correction_replays'] == run['reference_correction_replays'],
                        'Cold recovery did not preserve correction accounting')
                restoration = {'command': recovery_command, 'replay': binding(folder / 'replay/run-manifest.json'),
                               'timing': replay['timing'], 'ppo_steps': replay['learning']['optimizer_steps'],
                               'replayed_prefix_boundaries': replay['prefix_boundaries'], 'gpu_peak': replay['gpu_peak']}
            audit_start = time.perf_counter()
            _, audited_cursor = audit_round(folder, m, models, optimizer, ct, rows['train'], initial, inherited_steps, dex)
            require(audited_cursor == run['cursor'], 'Independent update-boundary audit changed learner cursor')
            passive_seconds = time.perf_counter()-audit_start
            result, evaluations[arm], _ = evaluate(base / (arm+'-evaluation'), m, pin, corpora, models,
                rows['development'], dex, dex_moves, seed, arm, deadline, fixed=fixed)
            outcomes.extend(result)
            arm_metrics[arm] = {'wall_seconds': time.perf_counter()-start, 'training': run,
                                'passive_update_audit_seconds': passive_seconds, 'teacher_fit': warm}
            del models, optimizer
            write_json(out / 'progress.json', {'seed': seed, 'arm': arm, 'complete_development_games': len(outcomes)})
            print(f'ancestry={seed} arm={arm} development_games={len(outcomes)}', flush=True)
        steps = {row['training']['learning']['optimizer_steps'] for row in arm_metrics.values()}
        require(len(steps) == 1, 'PPO optimizer step budget differed within an ancestry')
        standard_indices = archive.strict_json(Path(arm_metrics['standard']['teacher_fit']['path']))['steps']
        protect_indices = archive.strict_json(Path(arm_metrics['protect']['teacher_fit']['path']))['steps']
        require([s['indices'] for s in standard_indices] == [s['indices'] for s in protect_indices],
                'Teacher minibatch sampling changed')
        summary[str(seed)] = {'evaluations': evaluations, 'arms': arm_metrics}
    write_json(out / 'outcomes.json', outcomes)
    stats = compare(outcomes, plan['go_gates'])
    lift = {seed: {stage: row['evaluations'][p]['mean_protect_mass']-row['evaluations'][s]['mean_protect_mass']
                   for stage, p, s in (('post_fit', 'protect-fit', 'standard-fit'), ('post_PPO', 'protect', 'standard'))}
            for seed, row in summary.items()}
    source_guard(plan)
    return seal(out, {'schema': 'defensive-development-pilot-result-v1', 'passed': True, 'plan': pin,
        'ancestries': summary, 'statistics': stats, 'protect_mass_lift': lift, 'modified_labels': adjustments,
        'mechanism_gate_pass': all(min(row.values()) >= plan['go_gates']['protect_mass_lift_each_ancestry']
                                   for row in lift.values()),
        'cached_raw_parity': parity, 'held_choice_parity': cached_correction | {'partial_fixture_runs': 3},
        'recovery': restoration, 'producer_training_games': 576, 'development_games': len(outcomes),
        'cold_replay_games': 64, 'projection_control_games': 8, 'campaign_credit': 0,
        'optimizer_steps': sum(arm['training']['learning']['optimizer_steps']
                               for a in summary.values() for arm in a['arms'].values()),
        'teacher_optimizer_steps': plan['teacher_steps_per_fit']*2*len(summary),
        'gpu_worker_peak': gpu_memory('cuda'), 'setup_seconds': setup_seconds,
        'worker_before_seal_seconds': time.perf_counter()-begin, 'final_family_evaluation_games': 0,
    })
