"""Collect and re-verify contiguous on-policy PPO shards in separate processes."""

from contextlib import ExitStack
import copy
import io
import multiprocessing as mp
from pathlib import Path
import time

import psutil
import torch

from . import archival_contract as archive, fast_path, rollout_storage, tactical_learning as learning
from .batched_pilot import gpu_memory, semantic_game
from .campaign_preparation import binding
from .coordinate_policy import CoordinateModel
from .diverse_scope import SplitCorpus
from .provenance import digest, write_json
from .restricted_capability import require
from .smoke_model import parameter_hash, seed_runtime
from .tactical_model import TypedDexModel


def shards(rows, workers):
    require(0 < workers <= len(rows), 'Every worker needs a nonempty share')
    return [rows[len(rows)*i//workers:len(rows)*(i+1)//workers] for i in range(workers)]


def _model_specs(models):
    specs, aliases, owners = {}, {}, {}
    for role, model in models.items():
        owner = owners.setdefault(id(model), role)
        if owner != role:
            aliases[role] = owner
            continue
        require(type(model) in (CoordinateModel, TypedDexModel), 'Unsupported worker model')
        specs[role] = (type(model), model.config, model.vocabulary)
    return specs, aliases


def _make_models(specs, aliases, dex, device):
    models = {}
    for role, (kind, config, vocabulary) in specs.items():
        args = (config, vocabulary, dex) if kind is TypedDexModel else (config, vocabulary)
        models[role] = kind(*args).to(device).eval()
    return models | {name: models[owner] for name, owner in aliases.items()}


def _write_games(folder, rows, games, version):
    records = []
    for row, game in zip(rows, games, strict=True):
        path = folder / f'game-{row["id"]}.json.gz'
        records.append({
            'id': row['id'], 'file': path.name, 'storage': rollout_storage.write(path, game),
            'behavior_version': version, 'complete': game['complete'],
            'boundaries': game['boundaries'], 'actor_decisions': game['actor_decisions'],
            'rewards': game['rewards'], 'semantic_sha256': digest(semantic_game(game)),
        })
    return records


def _save_shard(folder, index, collector):
    path = folder / f'worker-{index:02}.json.gz'
    receipt = rollout_storage.write(path, collector.state())
    return {'state': {'path': str(path.resolve()), 'sha256': receipt['sha256']},
            'ticks': collector.ticks, 'pending': len(collector.sessions), 'completed': len(collector.completed),
            'held': sum(choice is not None for s in collector.sessions.values() for choice in s.held)}


def _collect(pool, models, dex, rows, index, folder, saved, pause):
    from scripts.selfplay_m4_teacher_strength import typeless_opponents

    if saved is None:
        batch = learning.TacticalCollector(pool, pool.ids, models, rows, dex=dex)
    else:
        state = rollout_storage.read(Path(saved['state']['path']), saved['state']['sha256'])
        require(state['rows'] == rows and state['team_ids'] == list(pool.ids)
                and state['maximum_batch'] == pool.m['design']['maximum_inference_batch']
                and state['maximum_boundaries'] == pool.m['design']['maximum_boundaries']
                and state['training'] is False, 'Worker schedule or pool drift')
        batch = learning.TacticalCollector.recover(pool, models, state, dex)
        require((batch.ticks, len(batch.sessions), len(batch.completed),
                 sum(choice is not None for s in batch.sessions.values() for choice in s.held))
                == (saved['ticks'], saved['pending'], saved['completed'], saved['held']),
                'Worker pause counts drift')
    typeless_opponents(batch.policy)
    if pause is not None:
        require(batch.done or pause > batch.ticks, 'Pause must follow the restored tick')
        while batch.ticks < pause and not batch.done:
            batch.tick()
        return None, _save_shard(folder, index, batch)
    games = batch.finish(failure_path=folder.parent / f'failure-worker-{index:02}')
    records = _write_games(folder, rows, games, parameter_hash(models['learner']))
    generators = {role: {key: gen.get_state() for key, gen in bank.generators.items()}
                  for role, bank in batch.policy.banks.items()}
    return batch.policy, (records, generators)


def _worker(conn, index, seed, work, pin, learner, specs, aliases):
    from scripts.selfplay_train_loop import make_pool, pikapro_corrections
    from scripts.selfplay_m3_pools import typeless

    seed_runtime(seed)
    fast_path.enable()
    fast_path.enable_encoding_cache()
    device = work['design']['device']
    if device == 'cuda':
        total = torch.cuda.get_device_properties(0).total_memory
        limit = work['design']['gpu_reserved_bytes'] / work['design']['maximum_cuda_processes']
        torch.cuda.set_per_process_memory_fraction(min(1., limit / total))
    build = archive.envelope(archive.checked(work['build']))
    cp = work['pool']['corpora']['train']
    corpora = {'train': SplitCorpus(archive.checked(cp), cp['sha256'], build['engine']['tree_sha256'], 'train')}
    dex = archive.strict_json(archive.checked(work['dex']))
    models = _make_models(specs, aliases, dex, device)
    typeless(models)
    with make_pool('pikapro', work, pin, corpora) as pool:
        conn.send('ready')
        policy = None
        for message in iter(conn.recv, None):
            command, *args = message
            started = time.perf_counter()
            if command == 'collect':
                weights, rows, folder, saved, pause = args
                for role, weights_for_role in torch.load(io.BytesIO(weights), weights_only=True).items():
                    models[role].load_state_dict(weights_for_role)
                policy, result = _collect(pool, models, dex, rows, index, Path(folder), saved, pause)
                conn.send((result, time.perf_counter()-started))
            elif command == 'audit':
                folder, rows, records = args
                require(policy is not None and policy.rows == rows, 'Audit requires the collected shard')
                games = learning.read_batch(Path(folder), rows, records)
                samples, errors = learning.pack_and_audit(models, policy, games, rows, learner)
                corrections = pikapro_corrections(work, 'train', rows, games)
                conn.send((samples, errors, corrections, gpu_memory(device)))
                policy = None
            else:
                raise ValueError(f'Unknown collection worker command {command!r}')


def _serve(conn, *args):
    with conn:
        try:
            _worker(conn, *args)
        except EOFError:
            pass  # The coordinator exited and closed the pipe.
        except Exception as exc:
            try:
                conn.send(('error', repr(exc)))
            except (BrokenPipeError, EOFError, OSError):
                pass
            raise


class Workers:
    """A fixed layout so a cold restart preserves batching and RNG streams."""

    def __init__(self, count, seed, work, pin, learner, models):
        self.count, self.device = count, work['design']['device']
        self.specs, aliases = _model_specs(models)
        self.setup = seed, work, pin, learner, self.specs, aliases
        self.connections, self.processes = [], []

    def __enter__(self):
        context = mp.get_context('spawn')
        try:
            for index in range(self.count):
                coordinator, worker = context.Pipe()
                process = context.Process(target=_serve, args=(worker, index, *self.setup), daemon=True)
                try:
                    process.start()
                except BaseException:
                    coordinator.close()
                    raise
                finally:
                    worker.close()
                self.connections.append(coordinator)
                self.processes.append(process)
            require(self._receive() == ['ready'] * self.count, 'Worker readiness drift')
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, *exc):
        with ExitStack() as cleanup:
            for conn, proc in zip(self.connections, self.processes, strict=True):
                cleanup.callback(proc.close)
                cleanup.callback(self._join, proc)
                try:
                    conn.send(None)
                except OSError:
                    pass
                finally:
                    conn.close()
        self.connections.clear()
        self.processes.clear()

    @staticmethod
    def _join(process):
        process.join(timeout=5)
        if process.is_alive():
            process.terminate()
            process.join()

    def _receive(self):
        replies = []
        for index, conn in enumerate(self.connections):
            try:
                reply = conn.recv()
            except (EOFError, OSError) as exc:
                raise RuntimeError(f'Collection worker {index} exited without a reply') from exc
            if isinstance(reply, tuple) and reply[0] == 'error':
                raise RuntimeError(f'Collection worker {index} failed: {reply[1]}')
            replies.append(reply)
        return replies

    def collect(self, models, rows, folder, *, saved=None, pause=None):
        share = shards(rows, self.count)
        states = [None] * self.count if saved is None else saved
        require(len(states) == self.count, 'Worker count drift')
        # Send CPU weights so the worker protocol also works without CUDA IPC.
        buffer = io.BytesIO()
        torch.save({role: {k: v.detach().cpu() for k, v in models[role].state_dict().items()}
                    for role in self.specs}, buffer)
        weights = buffer.getvalue()
        for conn, part, state in zip(self.connections, share, states, strict=True):
            conn.send(('collect', weights, part, str(folder), state, pause))
        results = self._receive()
        return [r[0] for r in results], [r[1] for r in results]

    def audit(self, folder, rows, records):
        offset = 0
        for conn, part in zip(self.connections, shards(rows, self.count), strict=True):
            conn.send(('audit', str(folder), part, records[offset:offset+len(part)]))
            offset += len(part)
        results = self._receive()
        samples, errors, corrections, memory = [], {}, {}, []
        for batch, behavior, counts, gpu in results:
            samples.extend(batch)
            for role, error in behavior.items():
                errors[role] = max(errors.get(role, 0.), error)
            for name, count in counts.items():
                corrections[name] = corrections.get(name, 0) + count
            memory.append(gpu)
        return samples, errors, corrections, memory


def _player_rng(models, rows, m, dex, results):
    pop = learning.TacticalPopulation(models, rows, m['design']['maximum_inference_batch'], dex)
    for _, banks in results:
        for role, states in banks.items():
            for key, state in states.items():
                pop.banks[role].generators[key].set_state(state)
    return learning.population_rng(pop)


def rollout(folder, workers, models, optimizer, rows, m, contract, cursor, dex, *, saved=None, pause=None):
    """Publish either resumable worker prefixes or one audited PPO update."""
    folder.mkdir()
    version = parameter_hash(models['learner'])
    require(len({r['id'] for r in rows}) == len(rows), 'Unique training game IDs required')
    start = time.perf_counter()
    if pause is not None:
        states, worker_seconds = workers.collect(models, rows, folder, saved=saved, pause=pause)
        checkpoint = learning.checkpoint.save(folder / 'before', models, optimizer, None, contract, cursor)
        return {'checkpoint': binding(checkpoint), 'states': states, 'cursor': cursor,
                'worker_collection_seconds': worker_seconds, 'wall_seconds': time.perf_counter()-start}

    games = folder / 'games'
    games.mkdir()
    collected, worker_seconds = workers.collect(models, rows, games, saved=saved)
    collection = time.perf_counter() - start
    player_rng = _player_rng(models, rows, m, dex, collected)
    records = [record for recs, _ in collected for record in recs]
    start = time.perf_counter()
    require(len(rows) == len(records)
            and all(r['id'] == x['id'] and x['behavior_version'] == version
                    for r, x in zip(rows, records, strict=True)), 'Exact policy-versioned game index required')
    write_json(games / 'games.json', records)
    learning.checked_index(games, rows)
    serialization = time.perf_counter() - start
    start = time.perf_counter()
    samples, errors, corrections, worker_gpu = workers.audit(games, rows, records)
    require(samples and {sample.version for sample in samples} == {version}, 'Learner-only PPO version')
    packing = time.perf_counter() - start
    before = copy.deepcopy(models['learner']).eval()
    start = time.perf_counter()
    metrics = learning.update(models['learner'], optimizer, samples, m['learner'])
    gradient = time.perf_counter() - start
    start = time.perf_counter()
    audit = learning.audit_update(metrics, samples, before, models['learner'], m['learner'])
    audit_seconds = time.perf_counter() - start
    next_cursor = {'games': cursor['games']+len(rows), 'steps': cursor['steps']+metrics['optimizer_steps']}
    start = time.perf_counter()
    checkpoint = learning.checkpoint.save(folder / 'after', models, optimizer, None, contract, next_cursor)
    result = {
        'games': len(rows), 'boundaries': sum(x['boundaries'] for x in records),
        'actor_decisions': sum(x['actor_decisions'] for x in records), 'samples': len(samples),
        'learning': metrics, 'update_audit': audit, 'behavior_errors': errors,
        'target': learning.target(models, optimizer, player_rng), 'hashes': [x['storage']['sha256'] for x in records],
        'checkpoint': binding(checkpoint), 'cursor': next_cursor, 'reference_correction_replays': corrections,
        'gpu_peak': gpu_memory(workers.device), 'worker_gpu_peaks': worker_gpu,
        'rss_bytes': psutil.Process().memory_info().rss,
        'timing': {'collection': collection, 'serialization': serialization, 'packing_and_behavior_audit': packing,
                   'optimizer': gradient, 'boundary_audit': audit_seconds, 'checkpoint': time.perf_counter()-start},
        'worker_collection_seconds': worker_seconds,
    }
    write_json(folder / 'rollout.json', result)
    return result
