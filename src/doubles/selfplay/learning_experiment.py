"""Review-gated configurable three-team experiment, recovery, evaluation and audit.

This is a new learning contract. The accepted 144-game executable is immutable.
No larger PPO run is authorized by its acceptance or by runtime admission alone.
"""
from __future__ import annotations

import copy
from pathlib import Path
import sys
import time

import numpy as np
import torch

from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .batched_pilot import optimizer_for, write_games, semantic_game, gpu_memory
from .campaign_preparation import binding, fresh_output, seal
from .coordinate_policy import CoordinateModel
from .experiment_design import authority, opponents, worker_claim
from .experiment_population import PopulationCollector, learner_samples
from .experiment_evaluation import final_statistics, select_checkpoint
from .experiment_storage import GameWriter, checked_index, read_batch, chunk_size
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import seed_runtime, parameter_hash
from .smoke_ppo import update, state_hash, rng_state, evaluate_samples
from .smoke_pilot import environment
from .three_team_adapter import ThreeTeamTrainingPool
from .three_team_learner import assets
from .three_team_learner_diagnostic import run_child
from .three_team_pilot_audit import load_group, exact_manifest, optimizer_check, normal_exit, finite_tree, validate_stream, learning_check


def make_models(m, seed):
    seed_runtime(seed)
    if m['design']['device'] == 'cuda':
        torch.cuda.set_per_process_memory_fraction(min(1., m['design']['gpu_reserved_bytes']/torch.cuda.get_device_properties(0).total_memory))
    model = CoordinateModel(m['learner']['model'], m['vocabulary']).to(m['design']['device']).eval()
    return {'learner': model, 'current': model, 'initial': copy.deepcopy(model).eval(), 'previous': copy.deepcopy(model).eval()}


def reviewed_runtime(design):
    seed_runtime(design['training_seeds'][0])
    return environment(design['device'])


def population_rng(population):
    state = population.state()
    return digest({'uniform': state['uniform'], 'banks': {k: v['generators'] for k, v in state['banks'].items()}})


def target(models, optimizer, rng):
    return {'versions': {k: parameter_hash(v) for k, v in models.items()},
        'optimizer': state_hash(optimizer.state_dict()), 'global_rng': state_hash(rng_state()), 'player_rng': rng}


def audit_behavior(models, population, games, rows, config):
    """Re-evaluate both roles; frozen opponents remain outside the optimizer."""
    from .actor_coordinates import canonical
    from .smoke_model import from_json, encode
    from .smoke_ppo import Sample
    require(len(games) == len(rows), 'Behavior schedule length differs')
    groups = {k: [] for k in models}
    for game, row in zip(games, rows, strict=True):
        versions = population.versions(row)
        for side in range(2):
            role = 'learner' if side == row['learner_side'] else row['opponent']
            stream = validate_stream(game, side, versions[side])
            for t in stream:
                actor = from_json(t['actor'])
                if role == 'uniform':
                    import math
                    n = len(actor.preview_orders if actor.phase == 'preview' else actor.pairs)
                    require(t['old_value'] == 0 and abs(t['old_log_probability']+math.log(n)) < 1e-12, 'Uniform behavior drift')
                else:
                    chart = canonical(actor)
                    groups[role].append(Sample(encode(chart.actor, config['model']), chart.to_canonical[t['candidate']],
                        t['old_log_probability'], t['old_value'], 0., 0., t['phase'], side, t['policy_version']))
    for role, samples in groups.items():
        if not samples: continue
        logs, values, _ = evaluate_samples(models[role], samples, config['microbatch'])
        require(np.max(np.abs(logs-[s.log_probability for s in samples])) <= 5e-4
            and np.max(np.abs(values-[s.old_value for s in samples])) <= 5e-4, 'Stored role probability/value mismatch')


def audit_update(metrics, samples, before_model, after_model, config):
    """Recompute the complete initial/final PPO boundary on learner-only samples.

    Intermediate epoch gradients/losses are not replayed here. Their records
    must be finite, ordered and consistent with the KL stopping rule. Exact
    optimizer replay is separately required for one rollout per arm/seed.
    """
    summary = learning_check(metrics, samples, before_model, after_model, config)
    epochs = metrics['epochs']
    require(type(metrics['stopped_for_kl']) is bool
        and all(e['post_update_approximate_kl'] <= config['target_kl'] for e in epochs[:-1])
        and (len(epochs) == config['epochs'] or metrics['stopped_for_kl']),
        'PPO epoch count/KL stopping rule changed')
    return summary | {'scope': 'Learner-only pre-update behavior, phase/player counts, advantage mean/std, entropy and value errors; changed parameters and final KL/value MSE recomputed. Intermediate gradients/losses not independently replayed.'}


def evaluation_records(rows, games, seed, arm, phase, completed, baseline):
    return [{k: row[k] for k in ('context_id', 'teams', 'mode', 'learner_side')} |
            {'training_seed': seed, 'arm': arm, 'phase': phase, 'checkpoint': completed,
             'baseline': baseline, 'reward': game['rewards'][row['learner_side']]}
            for row, game in zip(rows, games, strict=True)]


def collect_evaluation_chunk(writer, pool, ids, models, rows, seed, arm, phase, completed, c, deadline, failure):
    # This scope owns all trajectories, collector state and policy generators.
    # Returning compact data releases them before the next chunk is constructed.
    batch = PopulationCollector(pool, ids, models, rows, maximum_batch=c['maximum_inference_batch'],
        maximum_boundaries=c['maximum_boundaries'], training=False)
    start = time.perf_counter(); games = batch.finish(deadline, failure_path=failure)
    collection = time.perf_counter()-start; start = time.perf_counter()
    writer.append(rows, games)
    baseline = rows[0]['opponent']
    result = evaluation_records(rows, games, seed, arm, phase, completed, baseline)
    return result, {'collection_seconds': collection, 'serialization_seconds': time.perf_counter()-start,
        'complete_games': len(games), 'boundaries': sum(g['boundaries'] for g in games),
        'opponent_parameters': batch.policy.version(baseline)}


def evaluate(folder, pool, ids, models, rows, seed, arm, phase, completed, c, deadline):
    folder.mkdir(); records = []; width = chunk_size(c)
    for baseline in c['baselines']:
        scheduled = [dict(r, opponent=baseline) for r in rows]
        writer = GameWriter(folder/baseline, scheduled, parameter_hash(models['learner']))
        chunks = []; start = time.perf_counter()
        for offset in range(0, len(scheduled), width):
            result, timing = collect_evaluation_chunk(writer, pool, ids, models, scheduled[offset:offset+width],
                seed, arm, phase, completed, c, deadline, folder/f'{baseline}-chunk-{offset}-failure')
            records += result; chunks.append(timing)
        writer.finish()
        write_json(folder/(baseline+'-timing.json'), {
            'collection_seconds': sum(t['collection_seconds'] for t in chunks),
            'serialization_seconds': sum(t['serialization_seconds'] for t in chunks),
            'total_seconds': time.perf_counter()-start, 'complete_games': len(rows),
            'boundaries': sum(t['boundaries'] for t in chunks), 'chunk_games': width,
            'maximum_resident_completed_games': max(t['complete_games'] for t in chunks),
            'chunks': chunks, 'learner_parameters': parameter_hash(models['learner']),
            'opponent_parameters': chunks[0]['opponent_parameters']})
    write_json(folder/'outcomes.json', records)
    return records


def parity(folder, cap, models, rows, c, deadline):
    from scripts.check_selfplay_runtime import ReferenceAdapter
    folder.mkdir(); reference = ReferenceAdapter(cap); reference.width = c['pool_width']
    scheduled = [dict(r, opponent='initial') for r in rows]; results = {}; gamesets = {}
    try:
        with ThreeTeamTrainingPool(cap, c['pool_width']) as native:
            for name, pool in (('native', native), ('reference', reference)):
                batch = PopulationCollector(pool, cap.team_ids, models, scheduled,
                    maximum_batch=c['maximum_inference_batch'], maximum_boundaries=c['maximum_boundaries'])
                games = batch.finish(deadline, failure_path=folder/(name+'-failure')); gamesets[name] = games
                results[name] = write_games(folder/name, scheduled, games, parameter_hash(models['learner']))
        require([r['semantic_sha256'] for r in results['native']] == [r['semantic_sha256'] for r in results['reference']],
                'Learned population/reference semantic parity failed')
        errors = {k: max(abs(a[k]-b[k]) for ga, gb in zip(gamesets['native'], gamesets['reference'], strict=True)
            for sa, sb in zip(ga['trajectories'], gb['trajectories'], strict=True) for a, b in zip(sa, sb, strict=True))
            for k in ('old_log_probability', 'old_value')}
        require(max(errors.values()) <= 5e-4, 'Learned native/reference probability/value drift')
        write_json(folder/'parity.json', {'passed': True, 'errors': errors, 'backend_executions': 2*len(rows)})
    finally: reference.close()


def recover(out, proposal, sha, review, review_sha, root, saved, saved_sha, contract_path):
    m = authority(proposal, sha, review, review_sha, root)
    root, out = Path(root).resolve(), fresh_output(Path(out))
    ct = archive.strict_json(contract_path)
    require(Path(contract_path).resolve().is_relative_to(root) and out == Path(saved).resolve().parent/'replay'
        and ct['proposal'] == binding(Path(proposal)) and ct['source_digest'] == m['source_digest'], 'Recovery must belong to approved run')
    models = make_models(m, ct['training_seed']); optimizer = optimizer_for(models['learner'], m['learner'])
    _, _, _, cap, adm, _, _, _ = assets(); out.mkdir()
    with ThreeTeamTrainingPool(cap, m['design']['pool_width'], admission=adm) as pool:
        batch, cursor = checkpoint.load(saved, saved_sha, models, optimizer, pool, ct)
        require(batch is not None and optimizer.state and cursor['round'] == m['design']['recovery_rollout'], 'Nonempty live recovery required')
        prefixes = sum(len(s.history) for s in batch.sessions.values()); games = batch.finish(failure_path=out/'collection-failure')
        rng = population_rng(batch.policy); receipts = write_games(out/'games', batch.rows, games, parameter_hash(models['learner']))
        samples = learner_samples(games, batch.rows, batch.policy, m['learner'])
        models['previous'] = copy.deepcopy(models['learner']).eval()
        learning = update(models['learner'], optimizer, samples, m['learner'])
    return seal(out, {'schema': 'population-recovery-v1', 'target': target(models, optimizer, rng), 'learning': learning,
        'hashes': [r['storage']['sha256'] for r in receipts], 'prefix_boundaries': prefixes,
        'complete_replays': len(games), 'new_training_credit': 0})


def execute(proposal, sha, review, review_sha, out, *, already_claimed=False):
    out = fresh_output(Path(out)); m = authority(proposal, sha, review, review_sha, out); c = m['design']
    require(already_claimed, 'Experiment must execute inside the guarded canonical host')
    worker_claim(m)
    # Runtime environment is separately reviewed with the proposal diagnostics.
    accepted = archive.manifest(Path(review))
    require(accepted['runtime'] == reviewed_runtime(c), 'Reviewed learner environment drift')
    _, _, _, cap, adm, _, _, _ = assets(); schedules = archive.strict_json(archive.checked(m['schedule']))
    out.mkdir(); begin = time.perf_counter(); deadline = begin+c['wall_seconds']; summaries = []; holdout = []
    for seed in c['training_seeds']:
        for arm in c['arms']:
            folder = out/f'{seed}-{arm}'; folder.mkdir(); models = make_models(m, seed)
            optimizer = optimizer_for(models['learner'], m['learner']); steps = 0; rounds = []; development = []
            ct = {'schema': 'population-learning-contract-v1', 'proposal': binding(Path(proposal)),
                'sources': m['sources'], 'source_digest': m['source_digest'], 'training_seed': seed,
                'arm': arm, 'runtime': environment(c['device']), 'team_ids': m['team_ids'], 'design': c}
            write_json(folder/'contract.json', ct)
            checkpoint.save(folder/'checkpoint-0', models, optimizer, None, ct, {'round': 0, 'games': 0, 'steps': 0})
            with ThreeTeamTrainingPool(cap, c['pool_width'], admission=adm) as pool:
                for i, start in enumerate(range(0, c['games_per_arm_seed'], c['games_per_rollout'])):
                    require(time.perf_counter() < deadline, 'Experiment deadline; no continuation')
                    part = opponents(schedules[str(seed)]['train'][start:start+c['games_per_rollout']], arm, c['population_weights'])
                    batch = PopulationCollector(pool, cap.team_ids, models, part,
                        maximum_batch=c['maximum_inference_batch'], maximum_boundaries=c['maximum_boundaries'], training=True)
                    t = time.perf_counter(); pause = None
                    if i == c['recovery_rollout']:
                        for _ in range(2): batch.tick()
                        require(batch.sessions and optimizer.state, 'Live/nonempty recovery preconditions')
                        pause = checkpoint.save(folder/'live', models, optimizer, batch, ct, {'round': i, 'games': start, 'steps': steps})
                    games = batch.finish(deadline, failure_path=folder/f'round-{i}-failure'); collection = time.perf_counter()-t
                    rng = population_rng(batch.policy); t = time.perf_counter()
                    receipts = write_games(folder/f'round-{i}', part, games, parameter_hash(models['learner']))
                    serialization = time.perf_counter()-t; t = time.perf_counter()
                    samples = learner_samples(games, part, batch.policy, m['learner']); packing = time.perf_counter()-t
                    # This prior rollout model becomes the next frozen previous opponent.
                    models['previous'] = copy.deepcopy(models['learner']).eval(); t = time.perf_counter()
                    learning = update(models['learner'], optimizer, samples, m['learner']); elapsed_update = time.perf_counter()-t
                    steps += learning['optimizer_steps']; done = start+len(games)
                    current = {'round': i, 'games': len(games), 'boundaries': sum(g['boundaries'] for g in games),
                        'all_decisions': sum(g['actor_decisions'] for g in games), 'learner_samples': len(samples),
                        'collection_seconds': collection, 'serialization_seconds': serialization, 'packing_seconds': packing,
                        'update_seconds': elapsed_update, 'population_metrics': {k: dict(v.metrics) for k,v in batch.policy.banks.items()},
                        'learning': learning, 'target': target(models, optimizer, rng),
                        'hashes': [r['storage']['sha256'] for r in receipts], 'opponents': dict(__import__('collections').Counter(r['opponent'] for r in part))}
                    rounds.append(current)
                    checkpoint.save(folder/f'checkpoint-{done}', models, optimizer, None, ct, {'round': i+1, 'games': done, 'steps': steps})
                    if pause is not None:
                        args = [sys.executable, '-u', str(ROOT/'scripts/selfplay_learning_experiment.py'), 'recover',
                            '--proposal', str(Path(proposal).resolve()), '--sha256', sha, '--review', str(Path(review).resolve()),
                            '--review-sha256', review_sha, '--out', str(pause.parent/'replay'), '--root', str(out),
                            '--checkpoint', str(pause), '--checkpoint-sha256', file_hash(pause), '--contract', str(folder/'contract.json')]
                        run_child(args, folder/'recovery-command', max(1, deadline-time.perf_counter()))
                        replay = archive.manifest(pause.parent/'replay/run-manifest.json')
                        require(all(replay[k] == current[k] for k in ('target', 'learning', 'hashes')), 'Fresh-process population recovery diverged')
                    if done in c['checkpoint_games']:
                        development += evaluate(folder/f'development-{done}', pool, cap.team_ids, models,
                            schedules[str(seed)]['development'], seed, arm, 'development', done, c, deadline)
                    write_json(folder/'progress.json', {'completed_games': done, 'optimizer_steps': steps, 'rounds': rounds})
                    del games, samples, batch
                selection = select_checkpoint([r for r in development if r['baseline'] == 'initial'], c['checkpoint_games'])
                write_json(folder/'development-selection.json', selection)
                holdout += evaluate(folder/'holdout', pool, cap.team_ids, models, schedules[str(seed)]['holdout'],
                    seed, arm, 'holdout', c['games_per_arm_seed'], c, deadline)
                parity(folder/'parity', cap, models, schedules[str(seed)]['parity'], c, deadline)
            write_json(folder/'rounds.json', rounds)
            summaries.append({'training_seed': seed, 'arm': arm, 'games': c['games_per_arm_seed'],
                'optimizer_steps': steps, 'final_parameters': parameter_hash(models['learner']), 'selection': selection})
            write_json(out/'progress.json', {'completed_runs': summaries})
            del optimizer, models
            if torch.cuda.is_available(): torch.cuda.empty_cache()
    write_json(out/'holdout-outcomes.json', holdout)
    statistics = final_statistics(holdout, schedules, c); write_json(out/'statistics.json', statistics)
    source_guard(m)
    return seal(out, {'schema': 'restricted-learning-experiment-result-v1', 'proposal': binding(Path(proposal)),
        'review': binding(Path(review)), 'runs': summaries, 'statistics': statistics,
        'seconds': time.perf_counter()-begin, 'gpu_peak': gpu_memory(c['device']),
        'pipeline_complete': True, 'artifact_audit_complete': False, 'training_teams_admitted': 3, 'strength': 'unmeasured'})


def audit(proposal, sha, result, out):
    """Recompute learner-only behavior, returns, outcomes, steps and fixed gates."""
    from .experiment_design import load
    m = load(proposal, sha); c = m['design']; result = Path(result); release = exact_manifest(result)
    require(release['proposal'] == binding(Path(proposal)) and release['pipeline_complete'] is True, 'Wrong/incomplete experiment')
    root = result.parent; schedules = archive.strict_json(archive.checked(m['schedule'])); counts = {'games': 0, 'decisions': 0, 'evaluation': 0, 'parity': 0, 'replays': 0}
    outcomes = []; learning_audits = []
    for seed in c['training_seeds']:
        for arm in c['arms']:
            folder = root/f'{seed}-{arm}'; ct = archive.strict_json(folder/'contract.json')
            models = make_models(m, seed); initial = parameter_hash(models['learner'])
            optimizer = optimizer_for(models['learner'], m['learner']); previous_steps = 0; development = []
            rounds = archive.strict_json(folder/'rounds.json')
            require(len(rounds) == c['games_per_arm_seed']//c['games_per_rollout'], 'Missing rollout')
            for i, start in enumerate(range(0, c['games_per_arm_seed'], c['games_per_rollout'])):
                _, cursor = checkpoint.load(folder/f'checkpoint-{start}/run-manifest.json', file_hash(folder/f'checkpoint-{start}/run-manifest.json'),
                    models, optimizer, None, ct)
                require(cursor == {'round': i, 'games': start, 'steps': previous_steps}
                    and parameter_hash(models['initial']) == initial and parameter_hash(models['current']) == parameter_hash(models['learner'])
                    and (i > 0 or parameter_hash(models['learner']) == initial), 'Initial/frozen/cursor checkpoint drift')
                optimizer_check(optimizer.state_dict(), m['learner'], previous_steps)
                rows = opponents(schedules[str(seed)]['train'][start:start+c['games_per_rollout']], arm, c['population_weights'])
                records, games = load_group(folder/f'round-{i}', rows)
                from .experiment_population import Population
                pop = Population(models, rows, c['maximum_inference_batch'])
                samples = learner_samples(games, rows, pop, m['learner'])
                audit_behavior(models, pop, games, rows, m['learner'])
                # Multinomial consumes the same stream for a fixed candidate
                # count. Reproduce consumption independently of probabilities.
                for game, row in zip(games, rows, strict=True):
                    for side in range(2):
                        key = (row['id'], side); role = pop.role(key)
                        generator = pop.uniform[key] if role == 'uniform' else pop.banks[role].generators[key]
                        for t in game['trajectories'][side]:
                            actor = t['actor']; n = len(actor['preview_orders'] if actor['phase'] == 'preview' else actor['pairs'])
                            torch.multinomial(torch.ones(n, device=pop.device), 1, generator=generator)
                require(population_rng(pop) == rounds[i]['target']['player_rng'], 'Player stream consumption drift')
                # Independent expanded GAE; validates the selected same-player clock.
                offset = 0
                for game, row in zip(games, rows, strict=True):
                    stream = game['trajectories'][row['learner_side']]
                    for n, t in enumerate(stream):
                        expanded = sum(cast['reward']+(0 if cast['terminated'] else stream[j+1]['old_value'])-cast['old_value']
                            if j == n else (m['learner']['gae_lambda']**(j-n))*(cast['reward']+
                            (0 if cast['terminated'] else stream[j+1]['old_value'])-cast['old_value'])
                            for j, cast in enumerate(stream[n:], n))
                        require(abs(samples[offset].advantage-expanded) < 1e-10, 'Expanded masked GAE mismatch'); offset += 1
                r = rounds[i]; require(r['hashes'] == [v['storage']['sha256'] for v in records]
                    and r['learner_samples'] == len(samples) and r['learning']['samples'] == len(samples)
                    and r['learning']['behavior_version'] == parameter_hash(models['learner'])
                    and r['games'] == len(games) and r['boundaries'] == sum(g['boundaries'] for g in games)
                    and r['all_decisions'] == sum(g['actor_decisions'] for g in games) and finite_tree(r)
                    and 1 <= r['learning']['optimizer_steps'] <= c['epochs']
                    and r['learning']['optimizer_steps'] == len(r['learning']['epochs']), 'Rollout receipt/count drift')
                before = parameter_hash(models['learner'])
                before_model = copy.deepcopy(models['learner']).eval()
                previous_steps += r['learning']['optimizer_steps']
                done = start+c['games_per_rollout']
                checkpoint.load(folder/f'checkpoint-{done}/run-manifest.json', file_hash(folder/f'checkpoint-{done}/run-manifest.json'),
                    models, optimizer, None, ct)
                require(parameter_hash(models['previous']) == before and parameter_hash(models['initial']) == initial
                    and r['learning']['parameter_before'] == before and r['learning']['parameter_after'] == parameter_hash(models['learner'])
                    and r['target']['versions'] == {k: parameter_hash(v) for k,v in models.items()}
                    and r['target']['optimizer'] == state_hash(optimizer.state_dict())
                    and r['target']['global_rng'] == state_hash(rng_state()), 'Updated/frozen model lineage drift')
                optimizer_check(optimizer.state_dict(), m['learner'], previous_steps)
                learning_audits.append({'training_seed': seed, 'arm': arm, 'round': i} |
                    audit_update(r['learning'], samples, before_model, models['learner'], m['learner']))
                del before_model
                counts['games'] += len(games); counts['decisions'] += len(samples)
                if i == c['recovery_rollout']:
                    normal_exit(archive.strict_json(folder/'recovery-command/command.json'))
                    replay = exact_manifest(folder/'live/replay/run-manifest.json')
                    require(all(replay[k] == r[k] for k in ('learning','target','hashes')) and replay['new_training_credit'] == 0
                        and replay['prefix_boundaries'] > 0 and replay['complete_replays'] == c['games_per_rollout'], 'Recovery evidence drift')
                    counts['replays'] += replay['complete_replays']
                if done in c['checkpoint_games']:
                    development += audit_evaluation(folder/f'development-{done}', models, schedules[str(seed)]['development'],
                        m, seed, arm, 'development', done)
                    counts['evaluation'] += len(schedules[str(seed)]['development'])*len(c['baselines'])
            checkpoint.load(folder/f'checkpoint-{c["games_per_arm_seed"]}/run-manifest.json',
                file_hash(folder/f'checkpoint-{c["games_per_arm_seed"]}/run-manifest.json'), models, optimizer, None, ct)
            optimizer_check(optimizer.state_dict(), m['learner'], previous_steps)
            require(archive.strict_json(folder/'development-selection.json') == json_roundtrip(select_checkpoint(
                [r for r in development if r['baseline'] == 'initial'], c['checkpoint_games'])), 'Development selection drift')
            saved = audit_evaluation(folder/'holdout', models, schedules[str(seed)]['holdout'], m, seed, arm, 'holdout', c['games_per_arm_seed'])
            counts['evaluation'] += len(saved)
            parity_rows = [dict(r, opponent='initial') for r in schedules[str(seed)]['parity']]
            ng, native = load_group(folder/'parity/native', parity_rows); rg, reference = load_group(folder/'parity/reference', parity_rows)
            require([r['semantic_sha256'] for r in ng] == [r['semantic_sha256'] for r in rg], 'Saved parity trajectory mismatch')
            from .experiment_population import Population
            for games in (native, reference): audit_behavior(models, Population(models, parity_rows, c['maximum_inference_batch']), games, parity_rows, m['learner'])
            counts['parity'] += 2*len(parity_rows)
            outcomes += saved
    statistics = final_statistics(outcomes, schedules, c)
    require(statistics == release['statistics'] == archive.strict_json(root/'statistics.json')
        and outcomes == archive.strict_json(root/'holdout-outcomes.json'), 'Statistical reproduction failed')
    out = fresh_output(Path(out)); out.mkdir()
    write_json(out/'learning-audits.json', learning_audits)
    return seal(out, {'schema': 'learning-experiment-audit-v1', 'result': binding(result), 'proposal': binding(Path(proposal)),
        'verified_counts': counts,
        'verified_updates': len(learning_audits), 'update_audit_scope': 'Initial/final learner-only PPO boundaries; no claim of full intermediate gradient replay',
        'statistics': statistics, 'passed': True, 'strength': 'unmeasured'})


def json_roundtrip(value):
    import json
    return json.loads(json.dumps(value))


def audit_evaluation_chunk(folder, models, rows, records, m, seed, arm, phase, completed, baseline):
    from .experiment_population import Population
    games = read_batch(folder, rows, records)
    audit_behavior(models, Population(models, rows, m['design']['maximum_inference_batch']), games, rows, m['learner'])
    return evaluation_records(rows, games, seed, arm, phase, completed, baseline)


def audit_evaluation(folder, models, rows, m, seed, arm, phase, completed):
    saved = archive.strict_json(folder/'outcomes.json'); expected = []
    width = chunk_size(m['design'])
    for baseline in m['design']['baselines']:
        scheduled = [dict(r, opponent=baseline) for r in rows]
        index = checked_index(folder/baseline, scheduled)
        for offset in range(0, len(scheduled), width):
            expected += audit_evaluation_chunk(folder/baseline, models, scheduled[offset:offset+width],
                index[offset:offset+width], m, seed, arm, phase, completed, baseline)
    require(saved == expected, 'Evaluation outcome/stratum differs from stored games')
    return saved
