"""Two live typed arms, frozen warm/parent endpoints and exact cold recovery."""
from pathlib import Path
import copy
import os
import sys
import time
import torch

from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .campaign_preparation import binding, fresh_output, seal
from .competence_protocol import load, authority, execution_counts, CompetencePool
from .competence_learning import initialize, contract, warm, session_contract, audit_warm, audit_round
from .competence_supervision import checked_labels
from .competence_statistics import statistics, family_outcomes
from .diverse_host import run_owned
from .experiment_design import worker_claim
from .experiment_storage import GameWriter, checked_index, read_batch
from .learning_experiment import target, population_rng
from .provenance import write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import parameter_hash
from .tactical_campaign import evaluation, audit_evaluation, check_recovery
from .tactical_learning import rollout, restore, pack_and_audit
from .tactical_supervision import pack_labels
from .tactical_corrections import audit_corrections
from .three_team_pilot_audit import exact_manifest, normal_exit
from .batched_pilot import gpu_memory


def recovery(proposal, sha, review, approval, root, saved, out, *, diagnostic=False):
    m, parent, result, corpora = load(proposal, sha) if diagnostic else authority(proposal, sha, review, approval, root)
    root, saved, out = Path(root).resolve(), Path(saved).resolve(), fresh_output(Path(out))
    ck = archive.manifest(saved); ct = ck['contract']; seed, arm = ct['seed'], ct['arm']
    require(saved == root/str(seed)/arm/'round-1/live/run-manifest.json' and out == saved.parent/'replay',
            'Only original reserved live checkpoint may cold-recover')
    if not diagnostic:
        import psutil
        born = archive.strict_json(root.parent/(root.name+'.host/child.json'))
        require(os.getppid() == born['pid'] and psutil.Process(born['pid']).create_time() == born['created'],
                'Cold recovery requires original execution worker birth')
    models, optimizer, _ = initialize(m, parent, result, seed)
    require(ct == session_contract(m, proposal, seed, arm, saved.parents[2], models, diagnostic=diagnostic),
            'Cold competence session lineage drift')
    out.mkdir(); dex = archive.strict_json(archive.checked(m['dex']))
    with CompetencePool(m, binding(Path(proposal)), corpora, review=None if diagnostic else review) as pool:
        batch, cursor = restore(saved, models, optimizer, pool, ct, dex, config=m['learner'])
        require(batch is not None and optimizer.state and cursor['games'] == 64 and 305 <= cursor['steps'] <= 306,
                'Exact continuing nonempty AdamW/live boundary required')
        prefixes = sum(len(s.history) for s in batch.sessions.values()); games = batch.finish(failure_path=out/'failure')
        writer = GameWriter(out/'games', batch.rows, parameter_hash(models['learner']))
        writer.append(batch.rows, games); records = writer.finish()
        samples, _ = pack_and_audit(models, batch.policy, games, batch.rows, m['learner'])
        corrections = audit_corrections(m, 'train', batch.rows, games); player_rng = population_rng(batch.policy)
        from .smoke_ppo import update
        metrics = update(models['learner'], optimizer, samples, m['learner'])
        return seal(out, {'schema': 'competence-live-recovery-v1', 'target': target(models, optimizer, player_rng),
            'learning': metrics, 'hashes': [r['storage']['sha256'] for r in records], 'prefix_boundaries': prefixes,
            'complete_replays': len(games), 'primary_training_credit': 0, 'proposal': binding(Path(proposal)),
            'reference_correction_replays': corrections, 'gpu_peak': gpu_memory(m['design']['device'])})


def recover_child(proposal, sha, review, approval, root, live, *, diagnostic):
    args = [sys.executable, '-u', str(ROOT/'scripts/selfplay_competence_campaign.py'), '_recover',
            '--proposal', str(proposal), '--sha256', sha, '--root', str(root),
            '--saved', str(live/'run-manifest.json'), '--out', str(live/'replay')]
    if diagnostic: args += ['--diagnostic']
    else: args += ['--integration', review['path'], '--integration-sha256', review['sha256'],
                  '--approval', approval['path'], '--approval-sha256', approval['sha256']]
    actual = run_owned(args, live.parent/'recovery-command', {'wall_seconds': 900, 'cpu_seconds': 1800,
        'rss_bytes': 8*2**30, 'output_bytes': 4*2**30}, [live/'replay'])
    normal_exit(actual, outer=True); require(actual['normal_completion'], 'Cold recovery failed;preserve without retry')
    return exact_manifest(live/'replay/run-manifest.json')


def fixed_law_ablations(folder, m, proposal, corpora, parent, result, deadline, *, audit=False):
    from .diverse_design import contexts
    local = copy.deepcopy(m); local['design']['evaluation_opponents'] = ['heuristic']; outcomes = []
    if not audit: folder.mkdir()
    for seed in m['design']['training_seeds']:
        models, _, _ = initialize(m, parent, result, seed)
        rows = contexts(seed, 'p3bt-fixed-law-ablation', m['pool']['selected']['development'], 32)
        for name, deterministic in (('stochastic', False), ('argmax', True)):
            path = folder/f'{seed}-{name}'
            if audit:
                outcomes += audit_evaluation(path, local, models, rows, m['pool']['selected']['development'],
                                            seed, name, 'development', deterministic=deterministic)
            else:
                with CompetencePool(m, binding(Path(proposal)), corpora, purpose='development') as pool:
                    outcomes += evaluation(path, pool, models, rows, local, seed, name, 'development', deadline,
                                           deterministic=deterministic)
    if audit: require(outcomes == archive.strict_json(folder/'outcomes.json'), 'Fixed action-law ablation drift')
    else: write_json(folder/'outcomes.json', outcomes)
    return len(outcomes)


def execute(proposal, sha, review, approval, out):
    m, parent, result, corpora = authority(proposal, sha, review, approval, out); worker_claim(m)
    out = fresh_output(Path(out)); out.mkdir(); c = m['design']
    schedule = archive.strict_json(archive.checked(m['schedule']))
    samples = pack_labels(checked_labels(archive.checked(m['dataset']), m), m['learner']['model'])
    begin = time.perf_counter(); deadline = begin+c['wall_seconds']; outcomes = []; summaries = []
    for seed in c['training_seeds']:
        base = out/str(seed); base.mkdir(); models, _, _ = initialize(m, parent, result, seed)
        for split in ('train', 'development', 'final'):
            with CompetencePool(m, binding(Path(proposal)), corpora, purpose=split, review=review) as pool:
                outcomes += evaluation(base/('parent-'+split), pool, models, schedule[str(seed)][split],
                                       m, seed, 'parent', split, deadline)
        for arm in c['arms']:
            case = base/arm; case.mkdir(); models, optimizer, steps = initialize(m, parent, result, seed)
            if arm == 'candidate':
                warm(case/'warm', m, proposal, seed, models, optimizer, samples, diagnostic=False)
                for split in ('train', 'development', 'final'):
                    with CompetencePool(m, binding(Path(proposal)), corpora, purpose=split, review=review) as pool:
                        outcomes += evaluation(base/('warm-only-'+split), pool, models, schedule[str(seed)][split],
                                               m, seed, 'warm-only', split, deadline)
            ct = session_contract(m, proposal, seed, arm, case, models, diagnostic=False)
            cursor = {'games': 0, 'steps': steps}; checkpoint.save(case/'initial', models, optimizer, None, ct, cursor)
            with CompetencePool(m, binding(Path(proposal)), corpora, review=review) as pool:
                for i, start in enumerate(range(0, c['games_per_seed_arm'], 64)):
                    rows = schedule[str(seed)][arm][start:start+64]
                    r = rollout(case/f'round-{i}', pool, models, optimizer, rows, m, ct, cursor,
                                deadline, training=True, pause=i == 1); cursor = r['cursor']
                    if i == 1:
                        check_recovery(recover_child(proposal, sha, review, approval, out, case/'round-1/live', diagnostic=False), r)
                    write_json(out/'progress.json', {'seed': seed, 'arm': arm, 'primary_games_this_case': cursor['games'],
                        'ppo_steps_this_case': cursor['steps']-steps, 'completed_cases': summaries})
            for split in ('train', 'development', 'final'):
                with CompetencePool(m, binding(Path(proposal)), corpora, purpose=split, review=review) as pool:
                    outcomes += evaluation(case/(split+'-evaluation'), pool, models, schedule[str(seed)][split],
                                           m, seed, arm, split, deadline)
            from .tactical_diagnostic import learned_control
            learned_control(case/'learned-control', m, proposal, corpora, models, seed, arm, deadline, count=128)
            summaries.append({'seed': seed, 'arm': arm, 'games': cursor['games'], 'ppo_steps': cursor['steps']-304,
                              'supervised_steps': 512 if arm == 'candidate' else 0, 'parameters': parameter_hash(models['learner'])})
    fixed_law_ablations(out/'fixed-law-ablations', m, proposal, corpora, parent, result, deadline)
    write_json(out/'outcomes.json', outcomes); report = statistics(outcomes, m, schedule); write_json(out/'statistics.json', report)
    write_json(out/'family-outcomes.json', family_outcomes(outcomes))
    source_guard(m)
    return seal(out, {'schema': 'competence-learning-result-v1', 'execution_complete': True,
        'proposal': binding(Path(proposal)), 'integration': review, 'approval': approval,
        'statistics': report, 'cases': summaries, 'seconds': time.perf_counter()-begin,
        'preparation_teacher_data': m['dataset'], 'native_training_teams': 3, 'reference_training_teams': 32,
        'competitive_strength_claim': False})


def audit(proposal, sha, result_path, out):
    m, parent, historical, corpora = load(proposal, sha); r = exact_manifest(result_path); root = Path(result_path).parent
    require(r['schema'] == 'competence-learning-result-v1' and r['execution_complete'] is True
            and r['proposal'] == binding(Path(proposal)), 'Wrong competence result')
    schedule = archive.strict_json(archive.checked(m['schedule'])); c = m['design']
    labels = checked_labels(archive.checked(m['dataset']), m); samples = pack_labels(labels, m['learner']['model'])
    dex = archive.strict_json(archive.checked(m['dex'])); outcomes = []; updates = []; fits = []
    counts = {k: 0 for k in execution_counts(m)}
    for seed in c['training_seeds']:
        base = root/str(seed); models, _, _ = initialize(m, parent, historical, seed)
        for split in ('train', 'development', 'final'):
            part = audit_evaluation(base/('parent-'+split), m, models, schedule[str(seed)][split],
                                    m['pool']['selected'][split], seed, 'parent', split)
            outcomes += part; counts['frozen_parent_evaluation_games'] += len(part)
        for arm in c['arms']:
            case = base/arm; models, optimizer, steps = initialize(m, parent, historical, seed)
            if arm == 'candidate':
                models, optimizer, fit_audit = audit_warm(case/'warm', m, proposal, seed, parent, historical,
                                                       samples, diagnostic=False); fits.append(fit_audit)
                for split in ('train', 'development', 'final'):
                    part = audit_evaluation(base/('warm-only-'+split), m, models, schedule[str(seed)][split],
                                            m['pool']['selected'][split], seed, 'warm-only', split)
                    outcomes += part; counts['frozen_warm_only_evaluation_games'] += len(part)
            ct = session_contract(m, proposal, seed, arm, case, models, diagnostic=False)
            for i, start in enumerate(range(0, c['games_per_seed_arm'], 64)):
                before = case/('initial' if i == 0 else f'round-{i-1}/after')/'run-manifest.json'
                checked, cursor = audit_round(case/f'round-{i}', m, models, optimizer, ct,
                    schedule[str(seed)][arm][start:start+64], before, steps, dex)
                steps = cursor['steps']; counts['primary_training_games'] += 64
                updates.append({'seed': seed, 'arm': arm, 'round': i, 'audit': checked})
                if i == 1:
                    normal_exit(archive.strict_json(case/'round-1/recovery-command/command.json'), outer=True)
                    check_recovery(exact_manifest(case/'round-1/live/replay/run-manifest.json'),
                                   archive.strict_json(case/'round-1/rollout.json')); counts['recovery_replays'] += 64
            for split in ('train', 'development', 'final'):
                part = audit_evaluation(case/(split+'-evaluation'), m, models, schedule[str(seed)][split],
                                        m['pool']['selected'][split], seed, arm, split)
                outcomes += part; counts['treatment_evaluation_games'] += len(part)
            from .tactical_diagnostic import audit_learned_control
            counts['learned_reference_controls'] += audit_learned_control(case/'learned-control', m, models, seed, arm, count=128)
    counts['fixed_law_ablations'] = fixed_law_ablations(root/'fixed-law-ablations', m, proposal, corpora, parent, historical, None, audit=True)
    report = statistics(outcomes, m, schedule)
    require(counts == execution_counts(m) and outcomes == archive.strict_json(root/'outcomes.json')
            and report == r['statistics'] == archive.strict_json(root/'statistics.json')
            and family_outcomes(outcomes) == archive.strict_json(root/'family-outcomes.json'),
            'Complete competence count/statistic audit failed')
    require(len(updates) == 288 and len(fits) == 3, 'Competence objective audit floors')
    source_guard(m); out = fresh_output(Path(out)); out.mkdir()
    write_json(out/'ppo-audits.json', updates); write_json(out/'teacher-replays.json', fits)
    return seal(out, {'schema': 'competence-learning-audit-v1', 'passed': True,
        'proposal': binding(Path(proposal)), 'result': binding(Path(result_path)), 'counts': counts,
        'verified_ppo_updates': len(updates), 'verified_supervised_replays': len(fits), 'statistics': report,
        'competitive_strength_claim': False})
