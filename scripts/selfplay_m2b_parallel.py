"""Milestone 2b prototype: parallel collection workers feeding one learner.

Each worker process owns its own Pikapro engine, Node view bridge, typed policy copy and pool. Every round, the
main process sends the current weights and a contiguous share of the round's rows. Each worker plays its games with
the same per-game RNG streams (seeded per row and side). It writes each game file and receipt exactly as
``GameWriter.append`` does, and returns the receipts and its generator states. The main process writes the index
in schedule order and checks it. Each worker then re-reads its share from the stored files and re-verifies it
(``pack_and_audit`` and the correction replay audit) with the same weights. The main process concatenates the samples
in schedule order and runs the unchanged PPO update, update audit and checkpoint. The rollout receipt has the same
fields, and its player-RNG digest is rebuilt from the workers' generator states.

Same workload and rows as ``scripts/selfplay_m2b_profile.py`` (teacher-512 of one original ancestry, historical 32
teams, standard opponent cycle, phase 'm2b-profile'), so games can be compared choice for choice with its runs.
A worker's inference batches hold only its own games, so behavior log-probabilities differ from the single-process
path by float rounding, as with any change of pool width. Live mid-round checkpoints are not supported here; use
the single-process path for those. Plays no development, reserved or final family.
"""
import argparse
import copy
import json
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _context(seed, width, batch, microbatch):
    from src.doubles.selfplay import archival_contract as archive
    from src.doubles.selfplay.preview_study import assets
    import scripts.selfplay_m4_long_ppo as LP
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, optimizer, cursor, ct, work_arm, m_arm, _ = LP.teacher_final(seed, parent, accepted, corpora, dex)
    work_arm = work_arm | {'design':work_arm['design'] | {'pool_width':width, 'maximum_inference_batch':batch}}
    if microbatch:
        m_arm = m_arm | {'learner':m_arm['learner'] | {'microbatch':microbatch}}
    return parent, corpora, dex, models, optimizer, cursor, ct, work_arm, m_arm


def worker(conn, seed, width, batch, microbatch):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    from src.doubles.selfplay import fast_path
    from src.doubles.selfplay.campaign_preparation import binding
    from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool
    from src.doubles.selfplay.tactical_learning import TacticalCollector
    import scripts.selfplay_m3_pools as M3
    from src.doubles.selfplay import experiment_storage, rollout_storage, tactical_learning as TL
    from src.doubles.selfplay.batched_pilot import semantic_game
    from src.doubles.selfplay.restricted_capability import require
    from src.doubles.selfplay.smoke_model import parameter_hash
    from scripts.selfplay_train_loop import pikapro_corrections
    fast_path.enable(); fast_path.enable_encoding_cache(); TL.audit_corrections = pikapro_corrections
    _, corpora, dex, models, _, _, _, work_arm, m_arm = _context(seed, width, batch, microbatch)
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train'); conn.send('ready')
    try:
        while True:
            msg = conn.recv()
            if msg is None:
                break
            if msg[0] == 'audit':
                # Re-verify this worker's share from the stored files, exactly as rollout does after its re-read.
                _, folder, rows, records = msg
                stored = TL.read_batch(Path(folder), rows, records)
                samples, errors = TL.pack_and_audit(models, pop, stored, rows, m_arm['learner'])
                conn.send((samples, errors, TL.audit_corrections(m_arm, 'train', rows, stored), sum(g['boundaries'] for g in stored)))
                continue
            _, states, rows, folder = msg
            for k, sd in states.items():
                models[k].load_state_dict(sd)
            t = time.perf_counter(); batch_ = TacticalCollector(pool, pool.ids, models, rows, dex=dex); games = batch_.finish(float('inf'))
            pop = batch_.policy
            # GameWriter.append's per-game work, done here for this share: the same files and the same receipts.
            version = parameter_hash(models['learner']); recs = []
            for row, game in zip(rows, games, strict=True):
                require(game['complete'] is True and game['terminated'] is True and game['truncated'] is False,
                        'Incomplete evaluation game; preserve without replacement')
                path = Path(folder)/f'game-{row["id"]}.json.gz'; receipt = rollout_storage.write(path, game)
                recs.append({'id':row['id'], 'file':path.name, 'storage':receipt, 'behavior_version':version, 'complete':game['complete'],
                             'boundaries':game['boundaries'], 'actor_decisions':game['actor_decisions'], 'rewards':game['rewards'],
                             'semantic_sha256':experiment_storage.digest(semantic_game(game))})
            gens = {'banks':{role:{key:g.get_state() for key, g in bank.generators.items()} for role, bank in pop.banks.items()},
                    'uniform':{key:g.get_state() for key, g in pop.uniform.items()}}
            conn.send((recs, gens, time.perf_counter()-t))
    finally:
        pool.close()


class Workers:
    def __init__(self, k, seed, width, batch, microbatch):
        ctx = mp.get_context('spawn'); self.conns, self.procs = [], []
        for _ in range(k):
            a, b = ctx.Pipe(); p = ctx.Process(target=worker, args=(b, seed, width, batch, microbatch), daemon=True); p.start()
            self.conns.append(a); self.procs.append(p)
        for c in self.conns:
            assert c.recv() == 'ready'

    def collect(self, models, rows, folder):
        states = {k:v.state_dict() for k, v in models.items()}; k = len(self.conns)
        # Contiguous shares: re-verified samples concatenate back in the single-process order.
        cut = [len(rows)*i//k for i in range(k+1)]; shares = [rows[cut[i]:cut[i+1]] for i in range(k)]; self.shares = shares
        for c, share in zip(self.conns, shares):
            c.send(('collect', states, share, str(folder)))
        results = [c.recv() for c in self.conns]
        by_id = {}; gens = {'banks':{}, 'uniform':{}}
        for share, (recs, g, _) in zip(shares, results):
            by_id.update({r['id']:rec for r, rec in zip(share, recs, strict=True)})
            for role, d in g['banks'].items():
                gens['banks'].setdefault(role, {}).update({key:v for key, v in d.items() if key[0] in {r['id'] for r in share}})
            gens['uniform'].update({key:v for key, v in g['uniform'].items() if key[0] in {r['id'] for r in share}})
        return [by_id[r['id']] for r in rows], gens, [x[2] for x in results]

    def audit(self, folder, records):
        offset = 0
        for c, share in zip(self.conns, self.shares):
            c.send(('audit', str(folder), share, records[offset:offset+len(share)])); offset += len(share)
        results = [c.recv() for c in self.conns]
        samples = [x for r in results for x in r[0]]; errors = {}
        for r in results:
            for role, e in r[1].items():
                errors[role] = max(errors.get(role, 0.), e)
        corr = {}
        for r in results:
            for key, v in r[2].items():
                corr[key] = corr.get(key, 0) + v
        return samples, errors, corr, sum(r[3] for r in results)

    def close(self):
        for c in self.conns:
            c.send(None)
        for p in self.procs:
            p.join(timeout=60)


def parallel_rollout(folder, workers, models, optimizer, rows, m, ct, cursor, dex):
    """``tactical_learning.rollout`` with collection done by the workers; the rest is the same code path."""
    from src.doubles.selfplay import tactical_learning as TL
    from src.doubles.selfplay.batched_pilot import gpu_memory
    from src.doubles.selfplay.campaign_preparation import binding
    from src.doubles.selfplay.provenance import write_json
    from src.doubles.selfplay.restricted_capability import require
    from src.doubles.selfplay.smoke_model import parameter_hash
    folder.mkdir(); begin = time.perf_counter()
    (folder/'games').mkdir(); records, gens, worker_seconds = workers.collect(models, rows, folder/'games'); collection = time.perf_counter()-begin
    pop = TL.TacticalPopulation(models, rows, m['design']['maximum_inference_batch'], dex)
    for role, d in gens['banks'].items():
        for key, state in d.items():
            pop.banks[role].generators[key].set_state(state)
    for key, state in gens['uniform'].items():
        pop.uniform[key].set_state(state)
    player_rng = TL.population_rng(pop); begin = time.perf_counter()
    # The index GameWriter leaves after its last append: every record in schedule order.
    require(len({r['id'] for r in rows}) == len(rows) == len(records) and [x['id'] for x in records] == [r['id'] for r in rows]
            and all(x['behavior_version'] == parameter_hash(models['learner']) for x in records), 'Exact worker game index required')
    write_json(folder/'games'/'games.json', records); TL.checked_index(folder/'games', rows)
    serialization = time.perf_counter()-begin; begin = time.perf_counter()
    samples, errors, correction_replays, boundaries = workers.audit(folder/'games', records)
    require(samples and {s.version for s in samples} == {parameter_hash(models['learner'])}, 'Learner-only PPO version')
    packing = time.perf_counter()-begin; before = copy.deepcopy(models['learner']).eval(); begin = time.perf_counter()
    metrics = TL.update(models['learner'], optimizer, samples, m['learner']); gradient = time.perf_counter()-begin
    begin = time.perf_counter(); audit = TL.audit_update(metrics, samples, before, models['learner'], m['learner']); audit_seconds = time.perf_counter()-begin
    next_cursor = {'games':cursor['games']+len(rows), 'steps':cursor['steps']+metrics['optimizer_steps']}
    ck = TL.checkpoint.save(folder/'after', models, optimizer, None, ct, next_cursor)
    r = {'games':len(rows), 'boundaries':boundaries, 'samples':len(samples), 'learning':metrics, 'update_audit':audit,
         'behavior_errors':errors, 'target':TL.target(models, optimizer, player_rng), 'hashes':[x['storage']['sha256'] for x in records],
         'checkpoint':binding(ck), 'cursor':next_cursor, 'live':None, 'primary_training_credit':0, 'reference_correction_replays':correction_replays,
         'gpu_peak':gpu_memory(m['design']['device']), 'gpu_reserved_limit':m['design']['gpu_reserved_bytes'],
         'timing':{'collection':collection, 'serialization':serialization, 'packing_and_behavior_audit':packing, 'optimizer':gradient,
                   'boundary_audit':audit_seconds}, 'worker_collection_seconds':worker_seconds}
    write_json(folder/'rollout.json', r); return r


def run(seed, rounds, games, k, width, batch, microbatch, out):
    from src.doubles.selfplay import archival_contract as archive, fast_path, tactical_learning
    from src.doubles.selfplay.campaign_preparation import fresh_output, seal
    from src.doubles.selfplay.diverse_design import contexts
    from src.doubles.selfplay.provenance import write_json
    from src.doubles.selfplay.restricted_capability import require
    import scripts.selfplay_m3_pools as M3
    import scripts.selfplay_m4_long_ppo as LP
    from scripts.selfplay_train_loop import pikapro_corrections
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    fast_path.enable(); tactical_learning.audit_corrections = pikapro_corrections
    parent, corpora, dex, models, optimizer, cursor, ct, work_arm, m_arm = _context(seed, width, batch, microbatch)
    t3 = archive.strict_json(archive.checked(archive.manifest(M3.ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']))
    _, team_ids = LP.reserved(); require(not (team_ids & set(t3['historical'])), 'Reserved team in PPO pool')
    n = games*rounds; rows = M3.balanced(contexts(seed, 'm2b-profile', list(t3['historical']), n))
    for i, (r, o) in enumerate(zip(rows, M3.opponents(M3.DESIGN['opponent_cycle'], n))):
        r.update(id=i % games, opponent=o)
    workers = Workers(k, seed, width, batch, microbatch); setup = time.perf_counter()-started; report = []
    try:
        for j in range(rounds):
            t = time.perf_counter()
            r = parallel_rollout(out/f'round-{j:03}', workers, models, optimizer, rows[games*j:games*(j+1)], m_arm, ct, cursor, dex)
            wall = time.perf_counter()-t; cursor = r['cursor']
            report.append({'round':j, 'games':r['games'], 'wall_seconds':wall, 'games_per_hour':3600*r['games']/wall, 'timing':r['timing'],
                           'worker_collection_seconds':r['worker_collection_seconds']})
            print(f'parallel {seed} k={k} round {j} wall={wall:.1f}s gph={3600*r["games"]/wall:.0f} timing={json.dumps({a:round(b, 2) for a, b in r["timing"].items()})}', flush=True)
    finally:
        workers.close()
    steady = report[1:] or report
    summary = {'games_per_hour_steady':3600*sum(x['games'] for x in steady)/sum(x['wall_seconds'] for x in steady)}
    write_json(out/'profile.json', {'config':{'ancestry':seed, 'rounds':rounds, 'games':games, 'workers':k, 'pool_width':width,
                                              'maximum_inference_batch':batch, 'microbatch':m_arm['learner']['microbatch']},
                                    'setup_seconds':setup, 'rounds':report, 'summary':summary})
    print(json.dumps(summary), flush=True)
    return seal(out, {'schema':'m2b-parallel-collection-v1', 'ancestry':seed, 'seconds':time.perf_counter()-started, 'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ancestry', type=int, default=2026103001); p.add_argument('--rounds', type=int, default=4); p.add_argument('--games', type=int, default=64)
    p.add_argument('--workers', type=int, default=4); p.add_argument('--width', type=int, default=16); p.add_argument('--batch', type=int, default=64)
    p.add_argument('--microbatch', type=int, default=64); p.add_argument('--out', required=True, type=Path)
    a = p.parse_args(); print(run(a.ancestry, a.rounds, a.games, a.workers, a.width, a.batch, a.microbatch, a.out))


if __name__ == '__main__':
    main()
