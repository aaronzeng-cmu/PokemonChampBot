"""Bounded memory-repair validation; no long-run claim, PPO or team admission.

Uses a hash-pinned historical checkpoint solely as a frozen diagnostic policy.
Fresh diagnostic contexts have no learning/evaluation credit in either campaign.
"""
from pathlib import Path
import argparse
import copy
import os
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('proposal', 'checkpoint', 'historical-proposal', 'legacy-evaluation', 'out'):
        p.add_argument('--'+name, type=Path, required=True)
    for name in ('sha256', 'checkpoint-sha256', 'historical-proposal-sha256'):
        p.add_argument('--'+name, required=True)
    a = p.parse_args()
    import psutil
    import torch
    from src.doubles.selfplay import archival_contract as archive, experiment_checkpoint as checkpoint
    from src.doubles.selfplay import learning_experiment as run
    from src.doubles.selfplay.experiment_design import load, schedule, parity_schedule
    from src.doubles.selfplay.experiment_diagnostic import synthetic_warmup
    from src.doubles.selfplay.experiment_storage import checked_index, read_batch
    from src.doubles.selfplay.experiment_population import PopulationCollector
    from src.doubles.selfplay.batched_pilot import write_games, optimizer_for
    from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal
    from src.doubles.selfplay.provenance import file_hash, write_json
    from src.doubles.selfplay.smoke_model import parameter_hash
    from src.doubles.selfplay.smoke_ppo import state_hash
    from src.doubles.selfplay.three_team_adapter import ThreeTeamTrainingPool
    from src.doubles.selfplay.three_team_learner import assets
    from src.doubles.selfplay.three_team_learner_diagnostic import run_child
    from src.doubles.selfplay.three_team_pilot_audit import exact_manifest
    from src.doubles.selfplay.session_checkpoint import source_guard
    from src.doubles.selfplay.restricted_capability import require

    m = load(a.proposal, a.sha256); c = m['design']
    old = archive.manifest(archive.checked({'path': str(a.historical_proposal.resolve()), 'sha256': a.historical_proposal_sha256}))
    cm = archive.manifest(archive.checked({'path': str(a.checkpoint.resolve()), 'sha256': a.checkpoint_sha256}))
    require(cm['schema'] == 'population-checkpoint-v1' and cm['contract']['proposal'] == binding(a.historical_proposal)
            and cm['contract']['sources'] == old['sources'] and cm['contract']['source_digest'] == old['source_digest'],
            'Historical fixture must belong to the pinned failed proposal')
    state = torch.load(archive.checked(cm['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state['contract'] == cm['contract'] and state_hash(state) == cm['state_sha256'], 'Historical checkpoint state changed')
    models = run.make_models(m, cm['contract']['training_seed'])
    for name, model in models.items(): model.load_state_dict(state['models'][name], strict=True)
    require({k: parameter_hash(v) for k, v in models.items()} == cm['versions'], 'Historical fixture policy mismatch')
    del state
    out = fresh_output(a.out); out.mkdir(); begin = time.perf_counter(); deadline = begin+1800
    stages = []
    def mark(name):
        row = {'stage': name, 'seconds': time.perf_counter()-begin,
               'rss_bytes': psutil.Process().memory_info().rss, 'at_unix_ns': time.time_ns()}
        stages.append(row); write_json(out/'progress.json', {'stages': stages})
        require(row['rss_bytes'] < c['rss_bytes'] and time.perf_counter() < deadline, 'Diagnostic resource cap')
    _, _, _, cap, _, _, _, _ = assets()
    rows = schedule(2026102719, 'diagnostic', 576)
    write_json(out/'schedule.json', rows)
    # Small unchunked control is intentionally bounded; it is the old collection
    # order without retaining a full 576-game baseline. Compare every trajectory.
    control = out/'control'; control.mkdir(); controls = {}
    mark('paired-control-start')
    with ThreeTeamTrainingPool(cap, c['pool_width']) as pool:
        for baseline in c['baselines']:
            scheduled = [dict(r, opponent=baseline) for r in rows[:72]]
            batch = PopulationCollector(pool, cap.team_ids, models, scheduled,
                maximum_batch=c['maximum_inference_batch'], maximum_boundaries=c['maximum_boundaries'])
            games = batch.finish(deadline, failure_path=control/(baseline+'-failure'))
            controls[baseline] = write_games(control/baseline, scheduled, games, parameter_hash(models['learner']))
            del games, batch
        mark('paired-bounded-start')
        small = run.evaluate(out/'paired', pool, cap.team_ids, models, rows[:72], 2026102719,
            'memory-diagnostic', 'diagnostic', 4096, c, deadline)
        parity_errors = {'old_log_probability': 0., 'old_value': 0.}
        for baseline in c['baselines']:
            scheduled = [dict(r, opponent=baseline) for r in rows[:72]]
            actual = checked_index(out/'paired'/baseline, scheduled)
            require([r['semantic_sha256'] for r in actual] == [r['semantic_sha256'] for r in controls[baseline]],
                    'Chunked collection changed a semantic trajectory')
            for offset in range(0, len(scheduled), 64):
                part = scheduled[offset:offset+64]
                left = read_batch(control/baseline, part, controls[baseline][offset:offset+64])
                right = read_batch(out/'paired'/baseline, part, actual[offset:offset+64])
                for ga, gb in zip(left, right, strict=True):
                    for sa, sb in zip(ga['trajectories'], gb['trajectories'], strict=True):
                        for ta, tb in zip(sa, sb, strict=True):
                            for key in parity_errors: parity_errors[key] = max(parity_errors[key], abs(ta[key]-tb[key]))
                del left, right
        require(max(parity_errors.values()) <= 5e-4, 'Chunked collection changed behavior probabilities/values')
        mark('full-576-context-evaluation-start')
        result = run.evaluate(out/'full', pool, cap.team_ids, models, rows, 2026102719,
            'memory-diagnostic', 'diagnostic', 4096, c, deadline)
    mark('full-evaluation-audit-start')
    require(run.audit_evaluation(out/'full', models, rows, m, 2026102719, 'memory-diagnostic', 'diagnostic', 4096) == result,
            'Complete bounded evaluation audit changed outcomes')
    require(run.audit_evaluation(out/'paired', models, rows[:72], m, 2026102719, 'memory-diagnostic', 'diagnostic', 4096) == small,
            'Paired bounded evaluation audit changed outcomes')
    mark('learned-native-reference-start')
    run.parity(out/'parity', cap, models, parity_schedule(2026102720), c, deadline)
    mark('historical-read-only-audit-start')
    # Complete stored first-case holdout; never execute/resume the failed run.
    first = a.legacy_evaluation.parent/'checkpoint-4096/run-manifest.json'
    first_manifest = archive.manifest(first)
    require(first_manifest['contract']['proposal'] == binding(a.historical_proposal), 'Wrong legacy evaluation fixture')
    first_state = torch.load(archive.checked(first_manifest['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state_hash(first_state) == first_manifest['state_sha256'], 'Legacy checkpoint state changed')
    for name, model in models.items(): model.load_state_dict(first_state['models'][name], strict=True)
    del first_state
    legacy_rows = archive.strict_json(archive.checked(old['schedule']))['2026102601']['holdout']
    legacy = run.audit_evaluation(a.legacy_evaluation, models, legacy_rows, m, 2026102601, 'latest', 'holdout', 4096)
    require(len(legacy) == 1152, 'Complete historical holdout audit required')
    mark('recovery-and-native-reference-start')
    models = run.make_models(m, 2026102717); optimizer = optimizer_for(models['learner'], m['learner'])
    synthetic_warmup(models, optimizer)
    ct = {'schema': 'population-diagnostic-contract-v1', 'proposal': binding(a.proposal),
          'sources': m['sources'], 'source_digest': m['source_digest'], 'training_seed': 2026102717}
    write_json(out/'contract.json', ct)
    recovery_rows = [dict(r, opponent='previous') for r in schedule(2026102717, 'diagnostic', 36)]
    with ThreeTeamTrainingPool(cap, c['pool_width']) as pool:
        batch = PopulationCollector(pool, cap.team_ids, models, recovery_rows,
            maximum_batch=c['maximum_inference_batch'], maximum_boundaries=c['maximum_boundaries'])
        for _ in range(2): batch.tick()
        saved = checkpoint.save(out/'live', models, optimizer, batch, ct, {'diagnostic': True})
        games = batch.finish(deadline, failure_path=out/'recovery-main-failure')
        receipts = write_games(out/'recovery-main', recovery_rows, games, parameter_hash(models['learner']))
        target = run.target(models, optimizer, run.population_rng(batch.policy))
        del games, batch
    run_child([sys.executable, '-u', str(ROOT/'scripts/selfplay_learning_experiment.py'), 'diagnostic-recover',
        '--proposal', str(a.proposal.resolve()), '--sha256', a.sha256, '--out', str(out/'recovery'),
        '--checkpoint', str(saved), '--checkpoint-sha256', file_hash(saved), '--contract', str(out/'contract.json')],
        out/'recovery-command', max(1, deadline-time.perf_counter()))
    replay = exact_manifest(out/'recovery/run-manifest.json')
    require(replay['target'] == target and replay['hashes'] == [r['storage']['sha256'] for r in receipts]
            and replay['new_training_credit'] == 0, 'Fresh-process recovery differs')
    source_guard(m); mark('complete')
    path = seal(out, {'schema': 'learning-experiment-memory-diagnostic-v1', 'proposal': binding(a.proposal),
        'historical_proposal': binding(a.historical_proposal), 'historical_checkpoint': binding(a.checkpoint),
        'legacy_checkpoint': binding(first), 'legacy_outcomes': binding(a.legacy_evaluation/'outcomes.json'),
        'fresh_backend_executions': 1584, 'historical_evaluation_games_audited': len(legacy),
        'fresh_evaluation_games_audited': len(result)+len(small), 'paired_control_games': 144,
        'maximum_evaluation_chunk_games': c['evaluation_chunk_games'], 'paired_semantic_parity': True,
        'paired_errors': parity_errors, 'fresh_process_recovery_pass': True, 'native_reference_strata': 36,
        'battle_ppo_steps': 0, 'new_training_credit': 0, 'new_team_admissions': 0,
        'validation_wall_seconds': 1800, 'seconds': time.perf_counter()-begin, 'passed': True, 'strength': 'unmeasured'})
    print(path)


if __name__ == '__main__': main()
