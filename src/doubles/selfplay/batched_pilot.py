"""Bounded batching, unfinished-session resume and PPO systems validation.

This is a separate learner contract over unchanged admitted runtime sources.
It is not admission expansion, architecture replication or a strength campaign.
"""
from __future__ import annotations

import copy
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

from . import archival_contract as archive
from . import rollout_storage as storage
from . import session_checkpoint
from .batched_rollout import BatchedCollector
from .campaign_preparation import binding, fresh_output, seal
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .smoke_model import SmokeModel, encode, collate, parameter_hash, seed_runtime
from .smoke_pilot import assets, environment, evaluate, EXTRA as OLD_EXTRA
from .smoke_ppo import prepare_game, update, save_checkpoint, state_hash, rng_state
from .training_adapter import RestrictedTrainingPool
from .validation_sources import import_closure

CONFIG = 'config/selfplay/ppo_batch_pilot.json'
EXTRA = {CONFIG, 'src/doubles/selfplay/rollout_storage.py', 'src/doubles/selfplay/batched_rollout.py',
    'src/doubles/selfplay/session_checkpoint.py', 'src/doubles/selfplay/batched_pilot.py',
    'scripts/train_selfplay_batch.py', 'tests/selfplay/test_batched_rollout.py',
    'tests/selfplay/test_rollout_storage.py', 'tests/selfplay/test_session_checkpoint.py'}


def configuration():
    c = archive.strict_json(ROOT / CONFIG)
    require(c['schema'] == 'restricted-batched-ppo-pilot-v1' and c['rounds'] == 4
            and c['games_per_round'] == 64 and c['pool_width'] == 8 and c['maximum_inference_batch'] == 16
            and c['pause_after_ticks'] == 5 and c['maximum_boundaries'] == 512, 'Bounded batch design changed')
    return c


def schedules(c):
    rng = random.Random(c['seed'])
    def row(i):
        return {'id': i, 'teams': list(((0, 0), (1, 0), (0, 1), (1, 1))[i % 4]),
            'mode': ('cts', 'ots')[(i // 4) % 2], 'seed': [rng.randrange(65536) for _ in range(4)],
            'permutations': [rng.sample(list(range(6)), 6) for _ in range(2)],
            'policy_seeds': [rng.randrange(2 ** 31) for _ in range(2)]}
    train = [row(i) for i in range(c['rounds'] * c['games_per_round'])]
    calibration = [row(20000 + i) for i in range(16)]
    ev = [row(30000 + i) | {'learner_side': (i // 8) % 2} for i in range(c['evaluation_games_per_baseline'])]
    require(len({tuple(r['seed']) for r in train + calibration + ev}) == len(train + calibration + ev), 'Repeated seed')
    return train, calibration, ev


def source_contract(cap):
    names = import_closure(ROOT, set(cap._document['sources']) | OLD_EXTRA | EXTRA)
    hashes = {name: file_hash(ROOT / name) for name in sorted(names)}
    return hashes


def optimizer_for(model, c):
    return torch.optim.AdamW(model.parameters(), lr=c['learning_rate'], weight_decay=c['weight_decay'],
        betas=tuple(c['adam_betas']), eps=c['adam_epsilon'])


def semantic_game(game):
    return dict(game, trajectories=[[{k: v for k, v in t.items() if k not in
        ('episode', 'old_log_probability', 'old_value')} for t in rows] for rows in game['trajectories']])


def gpu_memory(device):
    if device != 'cuda': return {'device': device, 'allocated_bytes': 0, 'reserved_bytes': 0}
    torch.cuda.synchronize()
    return {'device': device, 'allocated_bytes': torch.cuda.max_memory_allocated(),
            'reserved_bytes': torch.cuda.max_memory_reserved()}


def write_games(folder, rows, games, version):
    folder.mkdir()
    records = []
    for row, game in zip(rows, games, strict=True):
        path = folder / f'game-{row["id"]}.json.gz'
        receipt = storage.write(path, game)
        records.append({'id': row['id'], 'file': path.name, 'storage': receipt, 'behavior_version': version,
            'complete': game['complete'], 'boundaries': game['boundaries'], 'actor_decisions': game['actor_decisions'],
            'rewards': game['rewards'], 'semantic_sha256': digest(semantic_game(game))})
    write_json(folder / 'games.json', records)
    return records


def benchmark(out):
    out = fresh_output(out)
    c = configuration(); old, cap, admission, admrow, dex, vocab = assets()
    _, rows, _ = schedules(c)
    sources = source_contract(cap)
    out.mkdir(); write_json(out / 'schedule.json', rows)
    results, comparisons = [], []
    for device in (['cpu', 'cuda'] if torch.cuda.is_available() else ['cpu']):
        previous = None
        for width in (1, c['pool_width']):
            seed_runtime(c['seed']); model = SmokeModel(old['model'], vocab).to(device).eval()
            if device == 'cuda': torch.cuda.reset_peak_memory_stats()
            with RestrictedTrainingPool(cap, width, admission=admission) as pool:
                collector = BatchedCollector(pool, cap.team_ids, model, rows,
                    maximum_batch=c['maximum_inference_batch'], training=False)
                warm = encode(collector.sessions[0].views[0].actor, model.config)
                for _ in range(3):
                    with torch.no_grad(): model(collate([warm], device))
                if device == 'cuda': torch.cuda.synchronize()
                begin = time.perf_counter(); games = collector.finish(); seconds = time.perf_counter() - begin
            require(all(g['complete'] for g in games), 'Calibration cutoff; do not launch training')
            case = f'{device}-width-{width}'
            records = write_games(out / case, rows, games, collector.policy.version)
            samples = [s for g in games for s in prepare_game(g, old['model'], collector.policy.version)]
            batch = collate([s.encoded for s in samples[:old['microbatch']]], device)
            begin = time.perf_counter()
            for _ in range(4):
                model.zero_grad(set_to_none=True)
                lp, value, entropy = model(batch)
                (-lp[:, 0].mean() + value.square().mean() - .01 * entropy.mean()).backward()
            if device == 'cuda': torch.cuda.synchronize()
            backward = (time.perf_counter() - begin) / 4
            result = {'case': case, 'device': device, 'width': width, 'games': len(games),
                'boundaries': sum(g['boundaries'] for g in games), 'collection_seconds': seconds,
                'games_per_collection_second': len(games) / seconds, 'model': dict(collector.policy.metrics),
                'microbatch16_forward_backward_seconds': backward, 'gpu_peak': gpu_memory(device),
                'projected_round_seconds': seconds * 4 + backward * (64 * sum(g['actor_decisions'] for g in games) / len(games) / 16) * 2,
                'projection_scope': '64-game collection plus two accumulated-gradient passes; excludes packing/storage/audits'}
            results.append(result)
            if previous is not None:
                prior_games, prior_records = previous
                require([r['semantic_sha256'] for r in records] == [r['semantic_sha256'] for r in prior_records],
                        'Batch width changed calibration actions/actors/results')
                errors = {k: max(abs(a[k] - b[k]) for ga, gb in zip(prior_games, games, strict=True)
                    for sa, sb in zip(ga['trajectories'], gb['trajectories'], strict=True)
                    for a, b in zip(sa, sb, strict=True)) for k in ('old_log_probability', 'old_value')}
                require(max(errors.values()) < old['no_update_log_ratio_tolerance'], 'Batched policy numerical mismatch')
                comparisons.append({'device': device, 'actions_actors_journals_rewards_identical': True,
                    'maximum_absolute_error': errors})
            previous = games, records
            # The same full trajectory is encoded in both storage formats, then decoded exactly.
            import gzip
            from .provenance import canonical_bytes
            sizes = []; times = []
            for game in games[-4:]:
                begin = time.perf_counter(); legacy = gzip.compress(canonical_bytes(game), compresslevel=1, mtime=0)
                legacy_time = time.perf_counter() - begin
                begin = time.perf_counter(); compact = storage.dumps(game); compact_time = time.perf_counter() - begin
                require(storage.loads(compact) == json.loads(gzip.decompress(legacy)), 'Lossless storage mismatch')
                times.append([legacy_time, compact_time]); sizes.append([len(legacy), len(compact)])
            result['storage'] = {'games': 4, 'legacy_seconds': sum(t[0] for t in times),
                'compact_seconds': sum(t[1] for t in times), 'legacy_bytes': sum(s[0] for s in sizes),
                'compact_bytes': sum(s[1] for s in sizes), 'exact_roundtrip': True}
            write_json(out / 'progress.json', {'cases': results, 'comparisons': comparisons})
    selected = min(results, key=lambda r: r['projected_round_seconds'])
    session_checkpoint.source_guard({'sources': sources, 'source_digest': digest(sources)})
    return seal(out, {'schema': 'batched-ppo-benchmark-v1', 'sources': sources, 'source_digest': digest(sources),
        'capability': binding(cap.path), 'admission': admrow, 'dex': binding(dex), 'config': binding(ROOT / CONFIG),
        'measurements': results, 'comparisons': comparisons, 'recommended_device': selected['device'],
        'recommended_width': selected['width'], 'host': environment('calibration'), 'pipeline_pass': True,
        'unique_calibration_contexts': len(rows), 'executions': len(rows) * len(results),
        'optimizer_steps': 0, 'training_credit': 0, 'strength': 'unmeasured'})


def resume(out, checkpoint, checkpoint_sha, contract_path):
    out = fresh_output(out); out.mkdir()
    contract = archive.strict_json(contract_path)
    c = contract['batch_config']; old, cap, admission, _, _, vocab = assets()
    device = contract['runtime']['device']; seed_runtime(c['seed'])
    require(environment(device) == contract['runtime'], 'Resume execution environment changed')
    model = SmokeModel(old['model'], vocab).to(device).eval(); optimizer = optimizer_for(model, old)
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    with RestrictedTrainingPool(cap, contract['pool_width'], admission=admission) as pool:
        collector, cursor = session_checkpoint.load(checkpoint, checkpoint_sha, model, optimizer, pool, contract)
        prefix_boundaries = sum(len(s.history) for s in collector.sessions.values())
        games = collector.finish()
    collection_seconds = time.perf_counter() - begin
    receipts = write_games(out / 'games', collector.rows, games, collector.policy.version)
    samples = [s for g in games if g['complete'] for s in prepare_game(g, model.config, collector.policy.version)]
    metrics = update(model, optimizer, samples, old)
    target = {'model': parameter_hash(model), 'optimizer': state_hash(optimizer.state_dict()),
        'rng': state_hash(rng_state()), 'player_generators': digest(collector.policy.state()['generators'])}
    return seal(out, {'schema': 'batched-ppo-fresh-process-resume-v1', 'checkpoint': binding(checkpoint),
        'contract': binding(contract_path), 'cursor': cursor, 'target': target, 'learning': metrics,
        'games': len(games), 'complete_games': sum(g['complete'] for g in games), 'prefix_replay_boundaries': prefix_boundaries,
        'collection_with_replay_seconds': collection_seconds, 'game_hashes': [r['storage']['sha256'] for r in receipts],
        'gpu_peak': gpu_memory(device), 'optimizer_replay_steps': metrics['optimizer_steps'], 'new_training_credit': 0})


def run(out, benchmark_path, wall_seconds=900):
    import psutil
    out = fresh_output(out); c = configuration(); old, cap, admission, admrow, dex, vocab = assets()
    b = archive.manifest(benchmark_path)
    require(b['schema'] == 'batched-ppo-benchmark-v1' and b['pipeline_pass'], 'Passing production batch preflight required')
    require(b['sources'] == source_contract(cap), 'Benchmark source drift')
    require(psutil.virtual_memory().available > 6 * 2**30 and shutil.disk_usage(ROOT).free > 3 * 2**30, 'Insufficient pilot resources')
    device, width = b['recommended_device'], b['recommended_width']
    train, _, ev = schedules(c); seed_runtime(c['seed'])
    sources = source_contract(cap)
    contract = {'schema': 'restricted-batched-learner-contract-v1', 'batch_config': c, 'learner_config': old,
        'sources': sources, 'source_digest': digest(sources), 'capability': binding(cap.path), 'admission': admrow,
        'dex': binding(dex), 'vocabulary': vocab, 'runtime': environment(device), 'pool_width': width,
        'benchmark': binding(benchmark_path), 'train_schedule_sha256': digest(train), 'evaluation_schedule_sha256': digest(ev),
        'feature_version': 'typed-actor-smoke-v1', 'action_version': 'conditional-request-slot-v2+ordered-four-ar-v1',
        'storage_version': storage.SCHEMA, 'collector_version': 'synchronous-batched-collector-v1',
        'initialization': 'from scratch; new contract, no old checkpoint import'}
    out.mkdir(); write_json(out / 'contract.json', contract); write_json(out / 'train-schedule.json', train)
    write_json(out / 'evaluation-schedule.json', ev)
    for name in sources:
        target = out / 'source' / name; target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(ROOT / name, target)
    begin = time.perf_counter(); cpu = time.process_time(); deadline = begin + wall_seconds
    model = SmokeModel(old['model'], vocab).to(device).eval(); initial = copy.deepcopy(model).eval()
    optimizer = optimizer_for(model, old); rounds = []; steps = 0; pause = None; resume_target = None
    save_checkpoint(out / 'checkpoint-initial', model, optimizer, contract, {'round': 0, 'games': 0, 'optimizer_steps': 0})
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    with RestrictedTrainingPool(cap, width, admission=admission) as pool:
        for i in range(c['rounds']):
            part = train[i*c['games_per_round']:(i+1)*c['games_per_round']]
            collector = BatchedCollector(pool, cap.team_ids, model, part,
                maximum_batch=c['maximum_inference_batch'], maximum_boundaries=c['maximum_boundaries'], training=True)
            start = time.perf_counter(); pause_seconds = 0.
            for tick in range(c['pause_after_ticks']): collector.tick()
            if i == 1:
                pending = len(collector.sessions)
                require(pending > 0 and optimizer.state, 'Resume test requires unfinished games and nonempty optimizer')
                paused_at = time.perf_counter()
                pause = session_checkpoint.save(out / 'checkpoint-live', model, optimizer, collector, contract,
                    {'round': i, 'games_before_round': i*c['games_per_round'], 'optimizer_steps': steps})
                pause_seconds = time.perf_counter() - paused_at
            while not collector.done:
                require(time.perf_counter() < deadline, 'Batch pilot wall cap reached; no extension')
                collector.tick()
            games = [collector.completed[r['id']] for r in part]
            collection_seconds = time.perf_counter() - start - pause_seconds
            start = time.perf_counter(); receipts = write_games(out / f'round-{i}', part, games, collector.policy.version)
            writing = time.perf_counter() - start
            start = time.perf_counter()
            samples = [s for g in games if g['complete'] for s in prepare_game(g, model.config, collector.policy.version)]
            packing = time.perf_counter() - start
            start = time.perf_counter(); learning = update(model, optimizer, samples, old); learning_seconds = time.perf_counter() - start
            steps += learning['optimizer_steps']
            rounds.append({'round': i, 'complete_games': sum(g['complete'] for g in games),
                'discarded_cutoffs': sum(not g['complete'] for g in games), 'boundaries': sum(g['boundaries'] for g in games),
                'actor_decisions': sum(g['actor_decisions'] for g in games), 'model': dict(collector.policy.metrics),
                'collection_seconds': collection_seconds, 'serialization_and_hash_seconds': writing,
                'packing_seconds': packing, 'update_seconds': learning_seconds, 'pause_checkpoint_seconds': pause_seconds,
                'game_hashes': [r['storage']['sha256'] for r in receipts], 'learning': learning})
            if i == 1:
                resume_target = {'target': {'model': parameter_hash(model), 'optimizer': state_hash(optimizer.state_dict()),
                    'rng': state_hash(rng_state()), 'player_generators': digest(collector.policy.state()['generators'])},
                    'game_hashes': rounds[-1]['game_hashes'], 'learning': learning}
                write_json(out / 'resume-target.json', resume_target)
            save_checkpoint(out / f'checkpoint-{i+1}', model, optimizer, contract,
                {'round': i+1, 'games': (i+1)*c['games_per_round'], 'optimizer_steps': steps})
            write_json(out / 'progress.json', {'phase': 'training', 'completed_rounds': i+1, 'rounds': rounds})
            del samples
        primary_gpu = gpu_memory(device)
        # A real separate process loads the complete learner and unfinished native sessions.
        args = [sys.executable, '-u', str(ROOT / 'scripts/train_selfplay_batch.py'), '--mode', 'resume',
            '--out', str(out / 'fresh-process-resume'), '--checkpoint', str(pause), '--checkpoint-sha', file_hash(pause),
            '--contract', str(out / 'contract.json')]
        write_json(out / 'resume-invocation.json', {'args': args, 'cwd': str(ROOT)})
        started = time.perf_counter()
        with (out / 'resume-stdout.txt').open('xb') as so, (out / 'resume-stderr.txt').open('xb') as se:
            child = subprocess.Popen(args, cwd=ROOT, stdout=so, stderr=se)
            write_json(out / 'resume-process.json', {'pid': child.pid})
            try: code = child.wait(timeout=max(1, deadline-time.perf_counter()))
            except subprocess.TimeoutExpired:
                child.kill(); code = child.wait()
                write_json(out / 'resume-exit.json', {'actual_exit': code, 'timeout': True, 'seconds': time.perf_counter()-started})
                raise
        write_json(out / 'resume-exit.json', {'actual_exit': code, 'timeout': False, 'seconds': time.perf_counter()-started})
        require(code == 0, 'Fresh-process resume command failed')
        resumed = archive.manifest(out / 'fresh-process-resume/run-manifest.json')
        require(all(resumed[k] == resume_target[k] for k in ('target', 'learning', 'game_hashes')), 'Resume diverged')
        evresult = evaluate(out / 'evaluation', pool, cap, model, initial, ev, old, deadline)
    session_checkpoint.source_guard(contract)
    require(sum(r['complete_games'] for r in rounds) == 256 and not any(r['discarded_cutoffs'] for r in rounds),
            'Prospective complete-game target failed; do not extend')
    return seal(out, {'schema': 'restricted-batched-ppo-pilot-v1', 'contract': binding(out / 'contract.json'),
        'source_count': len(sources), 'source_digest': digest(sources), 'admission': admrow, 'capability': binding(cap.path),
        'parameter_count': sum(p.numel() for p in model.parameters()), 'rounds': rounds, 'optimizer_steps': steps,
        'unique_training_games': 256, 'training_boundaries': sum(r['boundaries'] for r in rounds),
        'learner_decisions': sum(r['actor_decisions'] for r in rounds), 'discarded_cutoffs': 0,
        'fresh_process_resume': binding(out / 'fresh-process-resume/run-manifest.json'), 'resume_pass': True,
        'evaluation': evresult, 'primary_training_gpu_peak': primary_gpu, 'full_parent_gpu_peak': gpu_memory(device),
        'child_gpu_peak': resumed['gpu_peak'], 'parent_gpu_scope': 'Training+evaluation in parent; separate child process has its own measured allocator peak',
        'seconds': time.perf_counter()-begin, 'parent_cpu_seconds': time.process_time()-cpu,
        'pipeline_pass': True, 'strength': 'unmeasured', 'admitted_teams': 2,
        'limitation': 'Bounded systems validation; no league, recurrence, broad diversity or competitive evaluation'})
