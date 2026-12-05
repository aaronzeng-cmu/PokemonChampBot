"""Milestone 2b: stage-level profile of the real learner loop (teacher-512 continuing PPO on Pikapro).

Runs ``tactical_learning.rollout`` rounds exactly as the long-PPO and big-batch diagnostics do (teacher-512 final of
one original ancestry, milestone 3 control law, historical 32 teams, standard opponent cycle, fresh rows on spent
training families), with timers wrapped around each stage. Times are inclusive (a stage contains its children):

  rollout > collection > {policy.select_many > {typed/coordinate bank > {canonical, encode, collate, forward},
                                                scripted decisions}, session.advance > pool.step > game.step/views >
                                                {bridge ops, live_records}, projector}
          > serialization > read_batch > pack_and_audit > {encode, evaluate_samples} > ppo.update > audit_update
          > checkpoint.save

Bridge calls also record request and response bytes per operation. ``--width`` and ``--batch`` override the pool's
concurrent games and the inference batch cap so a speed change can be timed on the same workload; the default is the
archived design. ``--fast`` enables ``src/doubles/selfplay/fast_path.py`` (byte-identical storage and digests). Plays no development, reserved or final family.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import queue
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import (archival_contract as archive, experiment_checkpoint, experiment_population, experiment_storage,  # noqa: E402
                                  pikapro_env, smoke_ppo, tactical_corrections, tactical_learning, tactical_model, diverse_scope,
                                  diverse_projector, diverse_opponents, coordinate_policy, learning_experiment)
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_long_ppo as LP  # noqa: E402


class Profiler:
    def __init__(self):
        self.reset()

    def reset(self):
        self.seconds, self.calls, self.bytes_out, self.bytes_in = defaultdict(float), defaultdict(int), defaultdict(int), defaultdict(int)
        self.batches = defaultdict(list)

    def wrap(self, owner, name, label, size=None):
        original = getattr(owner, name); prof = self

        def timed(*a, **k):
            t = time.perf_counter()
            try:
                return original(*a, **k)
            finally:
                prof.seconds[label] += time.perf_counter()-t; prof.calls[label] += 1
                if size is not None:
                    prof.batches[label].append(size(*a, **k))
        timed.__wrapped__ = original
        setattr(owner, name, timed)

    def table(self):
        return {k:{'seconds':self.seconds[k],'calls':self.calls[k]} | ({'bytes_out':self.bytes_out[k],'bytes_in':self.bytes_in[k]} if k in self.bytes_out else {})
                | ({'mean_batch':float(np.mean(self.batches[k])),'max_batch':int(max(self.batches[k]))} if self.batches.get(k) else {})
                for k in sorted(self.seconds)}


P = Profiler()
PARSE = [json.loads]


def bridge_call(self, op):
    """ViewBridge.call with the same protocol, timed and byte-counted per operation."""
    t = time.perf_counter(); label = 'bridge.'+op.get('op', '?')
    with self._lock:
        text = json.dumps({'operations':[op]}, separators=(',', ':'))+'\n'
        self.process.stdin.write(text); self.process.stdin.flush()
        try:
            line = self._lines.get(timeout=self.timeout)
        except queue.Empty:
            self.close(); raise TimeoutError('Pikapro view bridge timeout') from None
        require(line is not None, 'Pikapro view bridge ended: '+''.join(self._stderr[-8:]))
        result = PARSE[0](line); require('error' not in result, str(result.get('error')))
        r = result['results'][0]
        P.seconds[label] += time.perf_counter()-t; P.calls[label] += 1; P.bytes_out[label] += len(text); P.bytes_in[label] += len(line)
        if not r['ok']:
            raise ValueError(r['error'])
        return r['result']


def instrument():
    pikapro_env.ViewBridge.call = bridge_call
    w = P.wrap
    w(tactical_learning, 'rollout', 'rollout')
    w(tactical_learning.TacticalCollector, 'finish', 'collection')
    w(tactical_learning.TacticalPopulation, 'select_many', 'collection.select_many', size=lambda self, req: len(req))
    w(tactical_model.TypedBank, 'select_many', 'select.typed_bank', size=lambda self, req: len(req))
    w(diverse_opponents.FastCoordinateBank, 'select_many', 'select.coordinate_bank', size=lambda self, req: len(req))
    w(diverse_opponents.JointHeuristic, 'decision', 'select.heuristic')
    w(tactical_learning.TacticalTeacher, 'decision', 'select.variant')
    w(tactical_model, 'canonical', 'select.canonical'); w(tactical_model, 'encode', 'select.encode'); w(tactical_model, 'collate', 'select.collate')
    w(tactical_model.TypedDexModel, 'forward', 'model.typed_forward')
    w(coordinate_policy.CoordinateModel, 'forward', 'model.coordinate_forward')
    w(tactical_corrections.CorrectionSession, 'advance', 'collection.advance')
    w(tactical_corrections.CorrectionSession, 'requests', 'collection.requests')
    w(tactical_learning.TacticalCollector, '_fill', 'collection.fill_reset')
    w(pikapro_env.PikaproReferencePool, 'step', 'pool.step'); w(pikapro_env.PikaproReferencePool, 'call', 'pool.reset_close')
    w(pikapro_env.PikaproGame, 'step', 'game.step'); w(pikapro_env.PikaproGame, 'views', 'game.views')
    w(pikapro_env, 'live_records', 'game.live_records')
    w(diverse_projector.Projector, '__call__', 'projector')
    w(experiment_storage.GameWriter, 'append', 'serialization'); w(tactical_learning, 'read_batch', 'read_batch')
    w(tactical_learning, 'pack_and_audit', 'pack_and_audit'); w(tactical_learning, 'encode', 'pack.encode')
    w(tactical_learning, 'evaluate_samples', 'pack.evaluate_samples'); w(tactical_learning, 'update', 'ppo.update')
    w(tactical_learning, 'audit_update', 'audit_update'); w(experiment_checkpoint, 'save', 'checkpoint.save')
    from scripts.selfplay_train_loop import pikapro_corrections
    tactical_learning.audit_corrections = pikapro_corrections; w(tactical_learning, 'audit_corrections', 'audit_corrections')


def run(seed, rounds, games, width, batch, out, fast=False, check_restart=False, cache=False, microbatch=0):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    t3 = archive.strict_json(archive.checked(archive.manifest(M3.ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']))
    _, team_ids = LP.reserved(); require(not (team_ids & set(t3['historical'])), 'Reserved team in PPO pool')
    models, optimizer, cursor, ct, work_arm, m_arm, _ = LP.teacher_final(seed, parent, accepted, corpora, dex)
    design = work_arm['design'] | ({'pool_width':width} if width else {}) | ({'maximum_inference_batch':batch} if batch else {})
    work_arm = work_arm | {'design':design}
    if microbatch:
        m_arm = m_arm | {'learner':m_arm['learner'] | {'microbatch':microbatch}}
    n = games*rounds; rows = M3.balanced(contexts(seed, 'm2b-profile', list(t3['historical']), n))
    for i, (r, o) in enumerate(zip(rows, M3.opponents(M3.DESIGN['opponent_cycle'], n))):
        r.update(id=i % games, opponent=o)
    if games > experiment_storage.MAX_EVALUATION_CHUNK:
        from scripts.selfplay_m4_big_batch import ChunkedWriter, _read
        tactical_learning.GameWriter = ChunkedWriter; tactical_learning.read_batch = _read
    if fast:
        from src.doubles.selfplay import fast_path
        fast_path.enable(); PARSE[0] = fast_path._json_loads
    if cache:
        from src.doubles.selfplay import fast_path
        fast_path.enable_encoding_cache()
    instrument()
    setup = time.perf_counter()-started; pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train'); report = []
    try:
        for k in range(rounds):
            P.reset(); t = time.perf_counter()
            r = tactical_learning.rollout(out/f'round-{k:03}', pool, models, optimizer, rows[games*k:games*(k+1)], m_arm, ct, cursor, float('inf'),
                                          pause=check_restart and k == 0)
            wall = time.perf_counter()-t; cursor = r['cursor']
            decisions = sum(rec['actor_decisions'] for rec in archive.strict_json(out/f'round-{k:03}'/'games'/'games.json'))
            report.append({'round':k,'games':r['games'],'samples':r['samples'],'decisions':decisions,'wall_seconds':wall,
                           'games_per_hour':3600*r['games']/wall,'rollout_timing':r['timing'],'stages':P.table(),'checkpoint':r['checkpoint'],'live':r['live']})
            hits = ''
            if cache:
                from src.doubles.selfplay import fast_path
                hits = f' cache_hits={fast_path._CACHE["hits"]} misses={fast_path._CACHE["misses"]}'
            print(f'profile {seed} round {k} games={r["games"]} decisions={decisions} wall={wall:.1f}s gph={3600*r["games"]/wall:.0f}{hits}', flush=True)
    finally:
        pool.close()
    restart = None
    if check_restart:
        # Interrupted/resumed collection: restore the live checkpoint taken two ticks into round 0 into fresh models
        # and a fresh pool of the same width, finish the round and compare the stored games byte for byte.
        fresh, fopt, _, _, _, _, _ = LP.teacher_final(seed, parent, accepted, corpora, dex)
        pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train')
        try:
            collector, live_cursor = tactical_learning.restore(archive.checked(report[0]['live']), fresh, fopt, pool, ct, dex, config=m_arm['learner'])
            finished = collector.finish(float('inf'))
            writer = tactical_learning.GameWriter(out/'restart-games', rows[:games], parameter_hash(fresh['learner'])); writer.append(rows[:games], finished)
            restored = [x['storage']['sha256'] for x in writer.finish()]
        finally:
            pool.close()
        original = [x['storage']['sha256'] for x in archive.strict_json(out/'round-000'/'games'/'games.json')]
        restart = {'identical_games':restored == original,'games':len(restored),'cursor':live_cursor}
        print('restart', restart, flush=True)
    steady = report[1:] or report
    summary = {'games_per_hour_steady':3600*sum(x['games'] for x in steady)/sum(x['wall_seconds'] for x in steady),
               'decisions_per_second_collection':sum(x['decisions'] for x in steady)/sum(x['stages']['collection']['seconds'] for x in steady),
               'stage_share_steady':{k:sum(x['stages'][k]['seconds'] for x in steady if k in x['stages'])/sum(x['wall_seconds'] for x in steady)
                                     for k in steady[-1]['stages']}}
    import torch
    write_json(out/'profile.json', {'config':{'ancestry':seed,'rounds':rounds,'games':games,'pool_width':design['pool_width'],
                                              'maximum_inference_batch':design['maximum_inference_batch'],'device':m_arm['design']['device'],'fast_path':fast,'encoding_cache':cache,'microbatch':m_arm['learner']['microbatch']},
                                    'setup_seconds':setup,'rounds':report,'summary':summary,'restart':restart,
                                    'gpu_peak_bytes':torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None})
    print(json.dumps(summary, indent=1)[:3000], flush=True)
    return seal(out, {'schema':'m2b-learner-profile-v1','ancestry':seed,'seconds':time.perf_counter()-started,'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ancestry', type=int, default=2026103001); p.add_argument('--rounds', type=int, default=4)
    p.add_argument('--games', type=int, default=64); p.add_argument('--width', type=int, default=0); p.add_argument('--batch', type=int, default=0); p.add_argument('--fast', action='store_true'); p.add_argument('--check-restart', action='store_true'); p.add_argument('--cache', action='store_true'); p.add_argument('--microbatch', type=int, default=0)
    p.add_argument('--out', required=True, type=Path)
    a = p.parse_args(); print(run(a.ancestry, a.rounds, a.games, a.width, a.batch, a.out, a.fast, a.check_restart, a.cache, a.microbatch))


if __name__ == '__main__':
    main()
