"""Bounded vertical slice, with synthetic optimizer fixture and zero battle PPO.

Runs both population arms, stored behavior/GAE, fresh-process live recovery,
native/reference parity and a32-family reference-only cohort. These diagnostics
cannot consume an experiment launch approval or issue new training admission.
"""
from __future__ import annotations

from pathlib import Path
import copy
import math
import sys
import time

import numpy as np
import torch

from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .batched_pilot import optimizer_for, write_games, gpu_memory, semantic_game
from .campaign_preparation import binding, fresh_output, seal
from .coordinate_policy import CoordinatePolicy
from .experiment_design import load, schedule, opponents, parity_schedule
from .experiment_population import PopulationCollector, learner_samples
from .learning_experiment import make_models, target, population_rng, parity
from .provenance import digest, file_hash, write_json
from .reference_cohort import ReferenceCohortAdapter
from .restricted_capability import ROOT, require
from .restricted_collector import UniformPolicy, collect_game
from .session_checkpoint import source_guard
from .smoke_model import from_json, encode, parameter_hash
from .smoke_ppo import evaluate_samples
from .smoke_pilot import environment
from .actor_coordinates import canonical
from .three_team_adapter import ThreeTeamTrainingPool
from .three_team_learner import assets
from .three_team_learner_diagnostic import run_child
from .three_team_pilot_audit import load_group, exact_manifest, validate_stream


def synthetic_warmup(models, optimizer):
    """Initialize AdamW without any battle sample; one deterministic test step."""
    optimizer.zero_grad(set_to_none=True)
    loss = sum(p.square().mean() for p in models['learner'].parameters())*.001
    loss.backward(); optimizer.step()


def recovery(out, proposal, sha, saved, saved_sha, contract_path):
    m = load(proposal, sha); ct = archive.strict_json(contract_path)
    require(ct['schema'] == 'population-diagnostic-contract-v1' and ct['proposal'] == binding(Path(proposal))
        and ct['source_digest'] == m['source_digest'], 'Exact diagnostic contract required')
    out = fresh_output(Path(out)); models = make_models(m, ct['training_seed'])
    optimizer = optimizer_for(models['learner'], m['learner']); _, _, _, cap, _, _, _, _ = assets(); out.mkdir()
    with ThreeTeamTrainingPool(cap, m['design']['pool_width']) as pool:
        batch, cursor = checkpoint.load(saved, saved_sha, models, optimizer, pool, ct)
        require(optimizer.state and batch is not None and batch.sessions, 'Nonempty optimizer/live fixture required')
        prefixes = sum(len(s.history) for s in batch.sessions.values()); games = batch.finish(failure_path=out/'collection-failure')
        receipts = write_games(out/'games', batch.rows, games, parameter_hash(models['learner']))
        value = target(models, optimizer, population_rng(batch.policy))
    return seal(out, {'schema': 'population-diagnostic-recovery-v1', 'target': value,
        'hashes': [r['storage']['sha256'] for r in receipts], 'prefix_boundaries': prefixes,
        'complete_games': len(games), 'new_training_credit': 0, 'new_optimizer_steps': 0})


class CodecUniform(UniformPolicy):
    def __init__(self, seed, config):
        super().__init__(seed); self.config = config; self.actors = 0; self.maximum_chunks = 0

    def select(self, actor):
        encoded = encode(canonical(actor).actor, self.config)
        self.actors += 1; self.maximum_chunks = max(self.maximum_chunks, len(encoded.context))
        return super().select(actor)


def cohort_validation(folder, cohort, sha, m, deadline):
    folder.mkdir(); env = ReferenceCohortAdapter(cohort, sha); count = len(env.team_ids)
    rows = schedule(2026102605, 'diagnostic', 4*count, teams=count)
    for i, row in enumerate(rows):
        row['teams'] = [i % count, (i+1) % count]
        row['mode'] = ('cts', 'ots')[(i//count) % 2]; row['learner_side'] = (i//(2*count)) % 2
    games = []; start = time.perf_counter(); actors = 0; max_chunks = 0
    try:
        try: env.reset_training(0, list(env.team_ids[:2]), rows[0]['seed'])
        except ValueError: blocked = True
        else: blocked = False
        require(blocked, 'Unadmitted reference training reset unexpectedly succeeded')
        stored = []; uniform_folder = folder/'uniform'; uniform_folder.mkdir()
        for row in rows:
            require(time.perf_counter() < deadline, 'Cohort diagnostic wall cap')
            policies = [CodecUniform(s, m['learner']['model']) for s in row['policy_seeds']]
            game = collect_game(env, 0, [env.team_ids[t] for t in row['teams']], row['seed'], policies,
                information_mode=row['mode'], permutations=row['permutations'], maximum_boundaries=512)
            from .rollout_storage import write
            name = f'game-{row["id"]}.json.gz'
            receipt = write(uniform_folder/name, game)
            stored.append({'id': row['id'], 'file': name, 'storage': receipt, 'behavior_version': 'uniform-diagnostic-v1',
                'complete': game['complete'], 'boundaries': game['boundaries'], 'actor_decisions': game['actor_decisions'],
                'rewards': game['rewards'], 'semantic_sha256': digest(semantic_game(game))})
            write_json(uniform_folder/'games.json', stored)
            require(game['complete'] and not game['truncated'], 'Cohort game incomplete; preserve without replacement')
            for side in range(2): validate_stream(game, side, 'uniform-diagnostic-v1')
            actors += sum(p.actors for p in policies); max_chunks = max(max_chunks, *(p.maximum_chunks for p in policies))
            games.append(game)
            write_json(folder/'progress.json', {'complete_games': len(games), 'boundaries': sum(g['boundaries'] for g in games)})
        seconds = time.perf_counter()-start
        # Every selected team also passes actual model inference in both modes.
        neural_rows = schedule(2026102606, 'diagnostic', count, teams=count)
        for i, row in enumerate(neural_rows):
            row['teams'] = [(2*i) % count, (2*i+1) % count]; row['mode'] = ('cts', 'ots')[(i//(count//2)) % 2]
            row['opponent'] = 'initial'
        models = make_models(m, 2026102606); start = time.perf_counter()
        batch = PopulationCollector(env, env.team_ids, models, neural_rows,
            maximum_batch=m['design']['maximum_inference_batch'])
        neural = batch.finish(deadline, failure_path=folder/'neural-failure'); neural_seconds = time.perf_counter()-start
        write_games(folder/'neural', neural_rows, neural, parameter_hash(models['learner']))
        samples = learner_samples(neural, neural_rows, batch.policy, m['learner'])
        logs, values, _ = evaluate_samples(models['learner'], samples, 16)
        require(np.max(np.abs(logs-[s.log_probability for s in samples])) <= 5e-4
            and np.max(np.abs(values-[s.old_value for s in samples])) <= 5e-4, 'Cohort neural probability drift')
        write_json(folder/'schedule.json', {'uniform': rows, 'neural': neural_rows})
        return {'teams': count, 'new_families': count, 'uniform_complete_games': len(games), 'codec_actors': actors,
            'uniform_boundaries': sum(g['boundaries'] for g in games), 'uniform_seconds': seconds,
            'uniform_games_per_second': len(games)/seconds, 'maximum_context_chunks': max_chunks,
            'neural_complete_games': len(neural), 'neural_boundaries': sum(g['boundaries'] for g in neural),
            'neural_collection_seconds': neural_seconds, 'neural_games_per_second': len(neural)/neural_seconds,
            'learner_samples': len(samples), 'training_reset_rejected': blocked, 'training_admitted': False,
            'backend': 'reference-only', 'limitation': 'Adapter/model plumbing coverage, not a complete public-observer mechanics proof or cohort admission'}
    finally: env.close()


def run(proposal, sha, cohort, cohort_sha, out):
    out = fresh_output(Path(out)); m = load(proposal, sha); c = m['design']; _, _, _, cap, _, _, _, _ = assets()
    out.mkdir(); begin = time.perf_counter(); deadline = begin+840; results = []
    models = make_models(m, 2026102607); optimizer = optimizer_for(models['learner'], m['learner'])
    synthetic_warmup(models, optimizer)
    ct = {'schema': 'population-diagnostic-contract-v1', 'proposal': binding(Path(proposal)),
        'sources': m['sources'], 'source_digest': m['source_digest'], 'training_seed': 2026102607}
    write_json(out/'contract.json', ct)
    for arm in c['arms']:
        rows = opponents(schedule(2026102607, 'diagnostic', 36), arm, c['population_weights'])
        with ThreeTeamTrainingPool(cap, c['pool_width']) as pool:
            t = time.perf_counter(); batch = PopulationCollector(pool, cap.team_ids, models, rows,
                maximum_batch=c['maximum_inference_batch'])
            for _ in range(2): batch.tick()
            if arm == 'population': saved = checkpoint.save(out/'live', models, optimizer, batch, ct, {'diagnostic': True})
            games = batch.finish(deadline, failure_path=out/(arm+'-failure')); seconds = time.perf_counter()-t
            rng = population_rng(batch.policy); t = time.perf_counter()
            receipts = write_games(out/arm, rows, games, parameter_hash(models['learner'])); writing = time.perf_counter()-t
            t = time.perf_counter(); samples = learner_samples(games, rows, batch.policy, m['learner'])
            packing = time.perf_counter()-t; t = time.perf_counter()
            logs, values, _ = evaluate_samples(models['learner'], samples, 16); checking = time.perf_counter()-t
            errors = {'logp': float(np.max(np.abs(logs-[s.log_probability for s in samples]))),
                'value': float(np.max(np.abs(values-[s.old_value for s in samples])))}
            require(max(errors.values()) <= 5e-4, 'Population stored behavior/value drift')
            # Re-read serialized episodes and independently rebuild masked GAE.
            _, reread = load_group(out/arm, rows)
            rebuilt = learner_samples(reread, rows, batch.policy, m['learner'])
            require([(s.candidate, s.advantage, s.target, s.side) for s in rebuilt] ==
                [(s.candidate, s.advantage, s.target, s.side) for s in samples], 'Stored masked return reproduction failed')
            result = {'arm': arm, 'complete_games': len(games), 'boundaries': sum(g['boundaries'] for g in games),
                'learner_samples': len(samples), 'all_decisions': sum(g['actor_decisions'] for g in games),
                'collection_seconds': seconds, 'serialization_seconds': writing, 'packing_seconds': packing,
                'population_metrics': {k: dict(v.metrics) for k,v in batch.policy.banks.items()},
                'behavior_audit_seconds': checking, 'errors': errors, 'target': target(models, optimizer, rng),
                'hashes': [r['storage']['sha256'] for r in receipts]}
            results.append(result)
            if arm == 'population':
                args = [sys.executable, '-u', str(ROOT/'scripts/selfplay_learning_experiment.py'), 'diagnostic-recover',
                    '--proposal', str(Path(proposal).resolve()), '--sha256', sha, '--out', str(out/'recovery'),
                    '--checkpoint', str(saved), '--checkpoint-sha256', file_hash(saved), '--contract', str(out/'contract.json')]
                run_child(args, out/'recovery-command', max(1, deadline-time.perf_counter()))
                replay = exact_manifest(out/'recovery/run-manifest.json')
                require(replay['target'] == result['target'] and replay['hashes'] == result['hashes'], 'Diagnostic population recovery mismatch')
    parity(out/'parity', cap, models, parity_schedule(2026102608, c['parity_contexts_per_arm_seed']), c, deadline)
    cohort_result = cohort_validation(out/'cohort', cohort, cohort_sha, m, deadline)
    source_guard(m)
    return seal(out, {'schema': 'learning-experiment-diagnostic-v1', 'proposal': binding(Path(proposal)),
        'cohort': binding(Path(cohort)), 'runtime': environment(c['device']), 'arms': results,
        'cohort_result': cohort_result, 'fresh_process_recovery': binding(out/'recovery/run-manifest.json'),
        'synthetic_parameter_norm_steps': 1, 'battle_ppo_steps': 0, 'new_training_games': 0,
        'new_team_admissions': 0, 'seconds': time.perf_counter()-begin,
        'gpu_peak': gpu_memory(c['device']), 'passed': True, 'strength': 'unmeasured'})
