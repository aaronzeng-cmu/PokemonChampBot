"""Complete three-arm execution, shared exact baselines, recovery and passive audits."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import time
import os
import torch
from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .campaign_preparation import binding, fresh_output, seal
from .diverse_host import run_owned
from .experiment_design import worker_claim
from .experiment_storage import GameWriter, checked_index, read_batch
from .provenance import write_json
from .restricted_capability import require
from .smoke_model import parameter_hash
from .smoke_ppo import state_hash, rng_state
from .learning_experiment import target, population_rng
from .tactical_protocol import load, authority, opponent_rows, TacticalPool,supervised
from .tactical_features import for_model
from .tactical_learning import initialize, contract, restore, warm, rollout, audit_round, TacticalCollector, TacticalPopulation, pack_and_audit
from .tactical_supervision import checked_labels, pack_labels, warm_start
from .tactical_statistics import statistics
from .batched_pilot import optimizer_for, gpu_memory
from .session_checkpoint import source_guard
from .tactical_corrections import audit_corrections
from .three_team_pilot_audit import exact_manifest, normal_exit


def evaluation(folder, pool, models, rows, m, seed, arm, phase, deadline, *, deterministic=False):
    folder.mkdir(); outcomes = []; timings = []; dex = archive.strict_json(archive.checked(m['dex']))
    for opponent in m['design']['evaluation_opponents']:
        scheduled = opponent_rows(rows, opponent); path = folder/opponent
        writer = GameWriter(path, scheduled, ('canonical-argmax-evaluation-v1:' if deterministic else '') + parameter_hash(models['learner']))
        for start in range(0, len(rows), m['design']['evaluation_chunk_games']):
            part = scheduled[start:start+m['design']['evaluation_chunk_games']]; begin = time.perf_counter()
            batch = TacticalCollector(pool, pool.ids, models, part, dex=dex, deterministic=deterministic)
            games = batch.finish(deadline, failure_path=path/f'failure-{start}')
            collect_time = time.perf_counter()-begin; begin = time.perf_counter(); writer.append(part, games)
            serial = time.perf_counter()-begin; begin = time.perf_counter()
            _, errors = pack_and_audit(models, batch.policy, games, part, m['learner'], for_ppo=False)
            correction_replays = audit_corrections(m, phase, part, games)
            audit_time = time.perf_counter()-begin
            outcomes += outcome_rows(part, games, pool.ids, m, seed, arm, phase, opponent, batch.policy.selection_law)
            timings.append({'games': len(games), 'opponent': opponent, 'collection': collect_time,
                'serialization': serial, 'behavior_audit': audit_time, 'errors': errors,
                'reference_correction_replays': correction_replays})
            del games, batch
        writer.finish()
    write_json(folder/'outcomes.json', outcomes); write_json(folder/'timings.json', timings)
    return outcomes


def outcome_rows(rows, games, ids, m, seed, arm, phase, opponent, law):
    return [dict(context_id=r['context_id'], teams=r['teams'], mode=r['mode'], learner_side=r['learner_side'],
        families=[m['pool']['teams'][ids[t]]['family_id'] for t in r['teams']], seed=seed, arm=arm,
        phase=phase, opponent=opponent, selected_opponent=r['opponent'], law=law,
        reward=g['rewards'][r['learner_side']]) for r, g in zip(rows, games, strict=True)]


def audit_evaluation(folder, m, models, rows, ids, seed, arm, phase, *, deterministic=False):
    result = []; dex = archive.strict_json(archive.checked(m['dex'])); width = m['design']['evaluation_chunk_games']
    for opponent in m['design']['evaluation_opponents']:
        selected = opponent_rows(rows, opponent); path = folder/opponent; index = checked_index(path, selected)
        expected_version = ('canonical-argmax-evaluation-v1:' if deterministic else '') + parameter_hash(models['learner'])
        require(all(r['behavior_version'] == expected_version for r in index), 'Evaluation action-law/version alias')
        for start in range(0, len(rows), width):
            part = selected[start:start+width]; games = read_batch(path, part, index[start:start+width])
            pop = TacticalPopulation(models, part, m['design']['maximum_inference_batch'], dex, deterministic=deterministic)
            pack_and_audit(models, pop, games, part, m['learner'], for_ppo=False)
            audit_corrections(m, phase, part, games)
            result += outcome_rows(part, games, ids, m, seed, arm, phase, opponent, pop.selection_law)
            del games, pop
    require(result == archive.strict_json(folder/'outcomes.json'), 'Tactical evaluation compact outcomes drift')
    return result


def session_contract(m, proposal, seed, arm, folder, diagnostic):
    warm_pin = binding(folder/'warm/run-manifest.json') if supervised(arm) else None
    if warm_pin is not None: archive.manifest(archive.checked(warm_pin))
    return contract(m, proposal, seed, arm, diagnostic=diagnostic, warm=warm_pin)


def recovery(proposal, sha, review, approval, root, saved, out, *, diagnostic=False):
    m, base, corpora = load(proposal, sha) if diagnostic else authority(proposal, sha, review, approval, root)
    root, saved, out = Path(root).resolve(), Path(saved).resolve(), fresh_output(Path(out))
    ct = archive.envelope(saved)['contract']; seed, arm = ct['seed'], ct['arm']
    require(saved == root/str(seed)/arm/'round-1/live/run-manifest.json' and out == saved.parent/'replay',
        'Only original tactical live checkpoint may recover;copied/fresh retries rejected')
    if not diagnostic:
        import psutil
        born = archive.strict_json(root.parent/(root.name+'.host/child.json'))
        require(os.getppid() == born['pid'] and psutil.Process(born['pid']).create_time() == born['created'], 'Recovery requires original worker birth')
    models, optimizer, _ = initialize(m, seed, arm)
    require(ct == session_contract(m, proposal, seed, arm, saved.parents[2], diagnostic), 'Cold tactical session/runtime drift')
    dex = archive.strict_json(archive.checked(m['dex'])); out.mkdir()
    with TacticalPool(m, binding(Path(proposal)), corpora, review=None if diagnostic else review) as pool:
        batch, cursor = restore(saved, models, optimizer, pool, ct, dex, config=m['learner'])
        require(batch is not None and optimizer.state and cursor['games'] == 64, 'Exact nonempty tactical recovery boundary')
        prefixes = sum(len(s.history) for s in batch.sessions.values()); games = batch.finish(failure_path=out/'failure')
        writer = GameWriter(out/'games', batch.rows, parameter_hash(models['learner'])); writer.append(batch.rows, games); records = writer.finish()
        samples, _ = pack_and_audit(models, batch.policy, games, batch.rows, m['learner'])
        audit_corrections(m, 'train', batch.rows, games)
        replayed_rng = population_rng(batch.policy)  # Frozen collection boundary,before PPO changes weights.
        metrics = __import__('src.doubles.selfplay.smoke_ppo', fromlist=['update']).update(models['learner'], optimizer, samples, m['learner'])
        return seal(out, {'schema': 'tactical-live-recovery-v1', 'target': target(models, optimizer, replayed_rng),
            'learning': metrics, 'hashes': [r['storage']['sha256'] for r in records], 'prefix_boundaries': prefixes,
            'complete_replays': len(games), 'primary_training_credit': 0, 'proposal': binding(Path(proposal)),
            'gpu_peak': gpu_memory(m['design']['device'])})


def recover_child(proposal, sha, review, approval, root, live, *, diagnostic=False):
    args = [sys.executable, '-u', str(Path(__file__).resolve().parents[3]/'scripts/selfplay_tactical_learning.py'), '_recover',
        '--proposal', str(Path(proposal).resolve()), '--sha256', sha, '--root', str(Path(root).resolve()),
        '--saved', str(live/'run-manifest.json'), '--out', str(live/'replay')]
    if diagnostic: args += ['--diagnostic']
    else: args += ['--integration', review['path'], '--integration-sha256', review['sha256'],
        '--approval', approval['path'], '--approval-sha256', approval['sha256']]
    c = run_owned(args, live.parent/'recovery-command', {'wall_seconds': 900, 'cpu_seconds': 1800,
        'rss_bytes': 8*2**30, 'output_bytes': 4*2**30}, [live/'replay'])
    require(c['normal_completion'], 'Tactical recovery failed;preserve without retry')
    return exact_manifest(live/'replay/run-manifest.json')


def check_recovery(replay, r):
    require(all(replay[k] == r[k] for k in ('target', 'learning', 'hashes'))
        and replay['prefix_boundaries'] > 0 and replay['complete_replays'] == r['games'] == 64
        and replay['primary_training_credit'] == 0, 'Exact tactical recovery mismatch')
    require(replay['gpu_peak']['reserved_bytes'] + r['gpu_peak']['reserved_bytes'] <= r['gpu_reserved_limit'],
        'Aggregate tactical recovery GPU cap exceeded')


def audit_warm(folder, m, proposal, seed, samples, *, diagnostic=False, suite=None,arm='teacher-mixed', objective_labels=None):
    r = exact_manifest(folder/'run-manifest.json'); models, ppo, _ = initialize(m, seed,arm)
    require(r['proposal'] == binding(Path(proposal)) and r['seed'] == seed and r['arm']==arm and r['dataset'] == m['dataset']
        and r['migration']==getattr(models['learner'],'migration',None), 'Warm-start lineage drift')
    before = state_hash(ppo.state_dict()); sup = optimizer_for(models['learner'], m['learner'])
    samples=for_model(samples,models['learner'])
    actual = warm_start(models['learner'], sup, samples, m['design'])
    require({k: v for k, v in actual.items() if k != 'seconds'} == {k: v for k, v in r['metrics'].items() if k != 'seconds'}
        and before == state_hash(ppo.state_dict()) == r['ppo_optimizer_before'] == r['ppo_optimizer_after']
        and r['ppo_steps_added'] == 0 and r['teacher_optimizer_sha256'] == state_hash(sup.state_dict()),
        'Supervised replay/objective/PPO moment isolation mismatch')
    saved = torch.load(archive.checked(r['artifacts']['teacher-optimizer.pt']), map_location='cpu', weights_only=True)
    require(state_hash(saved) == state_hash(sup.state_dict()), 'Supervised optimizer state mismatch')
    ck = archive.manifest(folder/'after/run-manifest.json')
    require(ck['contract'] == contract(m, proposal, seed, arm, diagnostic=diagnostic)
        and ck['versions'] == {k: parameter_hash(v) for k, v in models.items()} and ck['cursor'] == {'games': 0, 'steps': 256},
        'Warm checkpoint/model/step attribution drift')
    state = torch.load(archive.checked(ck['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state_hash(state) == ck['state_sha256'] and state['contract'] == ck['contract']
        and state['cursor'] == ck['cursor'] and state_hash(state['optimizer']) == before
        and state_hash(state['rng']) == actual['global_rng_after']
        and state_hash(state['models']) == state_hash({k: v.state_dict() for k, v in models.items()})
        and r['primary_training_games'] == 0 and r['teacher_optimizer_steps'] == actual['optimizer_steps'],
        'Warm checkpoint optimizer/RNG/tensor state mismatch')
    result = {'seed': seed, 'supervised_steps': actual['optimizer_steps'], 'ppo_steps': 0, 'replayed_exactly': True}
    if suite is not None:
        from .tactical_diagnostic import suite_metrics
        result['replayed_suite_metrics'] = suite_metrics(models, suite, m['learner']['model'])
    if objective_labels is not None:
        from .tactical_preflight import corrected_learner_controls
        result['replayed_corrected_learner_controls'] = corrected_learner_controls(m, objective_labels, models)
    return result


def execute(proposal, sha, review, approval, out):
    m, base, corpora = authority(proposal, sha, review, approval, out); worker_claim(m)
    out = fresh_output(Path(out)); out.mkdir(); c = m['design']; schedule = archive.strict_json(archive.checked(m['schedule']))
    dex = archive.strict_json(archive.checked(m['dex'])); labels = checked_labels(Path(m['dataset']['path']), m, base, Path(m['base_result']['path']).parent)
    samples = pack_labels(labels, m['learner']['model']); del labels
    begin = time.perf_counter(); deadline = begin+c['wall_seconds']; results = []; summaries = []
    # Parent evaluation is identical for all treatments, so execute it once per
    # ancestry, bind once, and reuse its compact rows in every paired contrast.
    for seed in c['training_seeds']:
        seed_folder = out/str(seed); seed_folder.mkdir(); models, _, _ = initialize(m, seed)
        models['learner'] = models['predecessor']
        for split in ('train', 'development', 'final'):
            with TacticalPool(m, binding(Path(proposal)), corpora, purpose=split, review=review) as pool:
                results += evaluation(seed_folder/('parent-'+split), pool, models, schedule[str(seed)][split], m, seed, 'parent', split, deadline)
        del models
        for arm in c['arms']:
            folder = seed_folder/arm; folder.mkdir(); models, optimizer, steps = initialize(m, seed,arm)
            if supervised(arm): warm(folder/'warm', m, proposal, seed, models, optimizer, samples,arm=arm)
            ct = session_contract(m, proposal, seed, arm, folder, False); cursor = {'games': 0, 'steps': steps}
            checkpoint.save(folder/'initial', models, optimizer, None, ct, cursor); rounds = []
            with TacticalPool(m, binding(Path(proposal)), corpora, review=review) as pool:
                for i, start in enumerate(range(0, c['games_per_seed_arm'], 64)):
                    rows = schedule[str(seed)][arm][start:start+64]
                    r = rollout(folder/f'round-{i}', pool, models, optimizer, rows, m, ct, cursor, deadline, training=True, pause=i == 1)
                    cursor = r['cursor']; rounds.append(r)
                    if i == 1: check_recovery(recover_child(proposal, sha, review, approval, out, folder/'round-1/live'), r)
                    write_json(folder/'rounds.json', rounds); write_json(out/'progress.json', {'seed': seed, 'arm': arm,
                        'primary_games_this_case': cursor['games'], 'ppo_steps_this_case': cursor['steps']-steps, 'completed_cases': summaries})
            for split in ('train', 'development', 'final'):
                with TacticalPool(m, binding(Path(proposal)), corpora, purpose=split, review=review) as pool:
                    results += evaluation(folder/(split+'-evaluation'), pool, models, schedule[str(seed)][split], m, seed, arm, split, deadline)
            from .tactical_diagnostic import learned_control
            learned_control(folder/'learned-control', m, proposal, corpora, models, seed, arm, deadline, count=128)
            summaries.append({'seed': seed, 'arm': arm, 'games': cursor['games'], 'ppo_steps': cursor['steps']-steps,
                'supervised_steps': c['teacher_steps'] if supervised(arm) else 0, 'parameters': parameter_hash(models['learner'])})
            del models, optimizer
    from .tactical_diagnostic import deterministic_ablation
    deterministic_ablation(out/'deterministic-ablation', m, proposal, corpora, deadline)
    write_json(out/'outcomes.json', results); report = statistics(results, m, schedule); write_json(out/'statistics.json', report)
    source_guard(m)
    return seal(out, {'schema': 'tactical-learning-result-v1', 'proposal': binding(Path(proposal)), 'integration': review,
        'approval': approval, 'cases': summaries, 'statistics': report, 'execution_complete': True,
        'seconds': time.perf_counter()-begin, 'native_training_teams': 3, 'reference_training_teams': 32,
        'competitive_strength_claim': False})


def audit(proposal, sha, result, out):
    m, base, _ = load(proposal, sha); root = Path(result).parent; r = exact_manifest(result)
    require(r['schema'] == 'tactical-learning-result-v1' and r['execution_complete'] is True
        and r['proposal'] == binding(Path(proposal)), 'Wrong tactical result')
    schedule = archive.strict_json(archive.checked(m['schedule'])); c = m['design']; dex = archive.strict_json(archive.checked(m['dex']))
    samples = pack_labels(checked_labels(Path(m['dataset']['path']), m, base, Path(m['base_result']['path']).parent), m['learner']['model'])
    records = []; updates = []; warm_audits = []; counts = {k: 0 for k in ('primary_training_games',
        'treatment_evaluation_games', 'shared_baseline_evaluation_games', 'recovery_replays', 'learned_reference_controls')}
    from .tactical_diagnostic import audit_learned_control, audit_ablation
    for seed in c['training_seeds']:
        models, _, _ = initialize(m, seed); models['learner'] = models['predecessor']
        for split in ('train', 'development', 'final'):
            part = audit_evaluation(root/str(seed)/('parent-'+split), m, models, schedule[str(seed)][split],
                m['pool']['selected'][split], seed, 'parent', split)
            records += part; counts['shared_baseline_evaluation_games'] += len(part)
        for arm in c['arms']:
            folder = root/str(seed)/arm
            if supervised(arm): warm_audits.append(audit_warm(folder/'warm', m, proposal, seed, samples,arm=arm))
            models, optimizer, steps = initialize(m, seed,arm); ct = session_contract(m, proposal, seed, arm, folder, False)
            for i, start in enumerate(range(0, c['games_per_seed_arm'], 64)):
                before = folder/('initial' if i == 0 else f'round-{i-1}/after')/'run-manifest.json'
                checked, cursor = audit_round(folder/f'round-{i}', m, models, optimizer, ct, schedule[str(seed)][arm][start:start+64], before, steps, dex)
                steps = cursor['steps']; updates.append({'seed': seed, 'arm': arm, 'round': i, 'audit': checked}); counts['primary_training_games'] += 64
                if i == 1:
                    normal_exit(archive.strict_json(folder/'round-1/recovery-command/command.json'), outer=True)
                    check_recovery(exact_manifest(folder/'round-1/live/replay/run-manifest.json'), archive.strict_json(folder/'round-1/rollout.json'))
                    counts['recovery_replays'] += 64
            for split in ('train', 'development', 'final'):
                part = audit_evaluation(folder/(split+'-evaluation'), m, models, schedule[str(seed)][split], m['pool']['selected'][split], seed, arm, split)
                records += part; counts['treatment_evaluation_games'] += len(part)
            counts['learned_reference_controls'] += audit_learned_control(folder/'learned-control', m, models, seed, arm, count=128)
    counts['deterministic_ablation_games'] = audit_ablation(root/'deterministic-ablation', m)
    counts['new_teacher_collection_games'] = 0
    require(all(m['budget'][k] == v for k, v in counts.items()), 'Tactical execution floors')
    report = statistics(records, m, schedule)
    require(records == archive.strict_json(root/'outcomes.json') and report == r['statistics']
        == archive.strict_json(root/'statistics.json'), 'Tactical statistics/outcomes drift')
    out = fresh_output(Path(out)); out.mkdir(); write_json(out/'ppo-audits.json', updates); write_json(out/'supervised-audits.json', warm_audits)
    return seal(out, {'schema': 'tactical-learning-audit-v1', 'passed': True, 'proposal': binding(Path(proposal)),
        'result': binding(Path(result)), 'counts': counts, 'verified_ppo_updates': len(updates),
        'verified_supervised_replays': len(warm_audits), 'statistics': report, 'competitive_strength_claim': False})
