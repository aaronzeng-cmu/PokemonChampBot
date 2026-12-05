"""Milestone 2: one config-driven P3BS training and evaluation loop on Pikapro or the reference engine.

From a P3BS final checkpoint (models, PPO optimizer moments, RNG) it runs PPO rounds on the
P3BS training schedule law with the project's own rollout. Each round collects, re-verifies
behavior, applies GAE and PPO, audits the update and checkpoints. It then evaluates the saved
artifact against the original heuristic, scoring draws as half. Built-in checks:

  no-update   epochs 0 on Pikapro reproduces the same round on the reference byte for byte
  restart     a live mid-collection checkpoint restored into fresh models finishes identically
  update      a real round changes parameters, with finite objectives and a passing update audit

Config (JSON): {"ancestry": 2026103001, "engine": "pikapro", "rounds": 1, "games_per_round": 64,
                "epochs": 2, "evaluation_games": 64, "check_no_update": true, "check_restart": true}
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, tactical_learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.competence_assets import PROPOSAL, stage_models  # noqa: E402
from src.doubles.selfplay.defensive_pilot import collect, store_games  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import PikaproReferencePool, pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
from src.doubles.selfplay.tactical_corrections import CorrectionAdapter, CorrectionSession, validate_corrections  # noqa: E402
from src.doubles.selfplay.tactical_protocol import TacticalPool  # noqa: E402

PLAN = ROOT/'tmp/selfplay-p3cc-play-01/basis/run-manifest.json'
SOURCES = ['scripts/selfplay_train_loop.py','src/doubles/selfplay/pikapro_env.py','scripts/pikapro_view_bridge.js',
           'src/doubles/selfplay/tactical_learning.py','src/doubles/selfplay/smoke_ppo.py']


def pikapro_corrections(m, purpose, rows, games):
    """audit_corrections with the corrected games replayed on Pikapro, the engine that produced them."""
    from types import SimpleNamespace
    from src.doubles.selfplay.diverse_scope import SplitCorpus
    targets = [(r, g) for r, g in zip(rows, games, strict=True) if validate_corrections(g)]
    counts = {'games':0,'corrections':0,'boundaries':0}
    if not targets:
        return counts
    build = json.loads(Path(m['build']['path']).read_text()); cb = m['pool']['corpora'][purpose]
    corpus = SplitCorpus(cb['path'], cb['sha256'], build['engine']['tree_sha256'], purpose)
    scope = SimpleNamespace(_corpus=corpus, build_path=Path(m['build']['path']), validate_reset=lambda ids, mode: None)
    adapter = CorrectionAdapter(scope); adapter.pool.close(); adapter.pool = PikaproReferencePool(build['engine_root'])
    ids = m['pool']['selected'][purpose]
    try:
        for row, game in targets:
            versions = [next(t['policy_version'] for t in s) for s in game['trajectories']]
            state = {'schema':'committed-native-session-v1','spec':row,'team_ids':[ids[t] for t in row['teams']],'version':versions,
                     'maximum_boundaries':m['design']['maximum_boundaries'],'training':False,'history':game['reference_corrections']['history']}
            assert CorrectionSession.recover(adapter, 0, state).game==game, 'Corrected game differs on Pikapro replay'
            counts['games'] += 1; counts['corrections'] += validate_corrections(game); counts['boundaries'] += game['boundaries']
    finally:
        adapter.close()
    return counts


def schedule_rows(parent, seed, start, count):
    table = archive.strict_json(archive.checked(parent['schedule']))[str(seed)]
    rows = [r for phase in (table.values() if isinstance(table, dict) else [table]) for r in (phase if isinstance(phase, list) else [])]
    picked = [dict(r) for r in rows[start:start+count]]
    for i, r in enumerate(picked):
        r['id'] = i
    return picked


def make_pool(engine, work, pin, corpora, purpose='train'):
    return pikapro_tactical_pool(work, pin, corpora, purpose=purpose) if engine=='pikapro' else TacticalPool(work, pin, corpora, purpose=purpose)


def evaluate(folder, engine, work, pin, corpora, model, seed, dex, games):
    folder.mkdir()
    rows = contexts(seed, 'm2-evaluation', work['pool']['selected']['train'], games)
    for i, r in enumerate(rows):
        r.update(id=i, opponent='heuristic')
    pool = make_pool(engine, work, pin, corpora); start = time.perf_counter()
    try:
        batch, done, _ = collect(folder, pool, {'learner':model}, rows, dex, float('inf'))
        index, _ = store_games(folder, batch, done)
    finally:
        pool.close()
    rewards = [g['rewards'][r['learner_side']] for r, g in zip(rows, done)]
    complete = [g for g in done if g['complete']]
    return {'games':len(rows),'complete':len(complete),'score':sum((x+1)/2 for x in rewards)/len(rewards),
            'wins':rewards.count(1),'draws':rewards.count(0),'losses':rewards.count(-1),
            'seconds':time.perf_counter()-start,'decisions':sum(r['actor_decisions'] for r in index)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path); p.add_argument('--out', required=True, type=Path)
    a = p.parse_args(); cfg = json.loads(a.config.read_text())
    out = fresh_output(a.out); out.mkdir(parents=True); write_json(out/'config.json', cfg)
    started = time.perf_counter(); proc = psutil.Process(); peak_rss = 0
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    plan = archive.manifest(PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    pin = binding(PLAN); dex = archive.strict_json(archive.checked(proposal['dex'])); seed = cfg['ancestry']
    m = parent | {'learner':parent['learner'] | {'epochs':cfg['epochs']}}
    ct = tactical_learning.contract(m, PROPOSAL, seed, 'typed-teacher-mixed')
    if cfg['engine']=='pikapro':
        tactical_learning.audit_corrections = pikapro_corrections
    report = {'config':cfg,'sources':{n:file_hash(ROOT/n) for n in SOURCES},'rounds':[],'checks':{}}
    models, optimizer, steps = stage_models(parent, accepted, seed, 'final')
    report['parent_version'] = parameter_hash(models['learner']); cursor = {'games':0,'steps':steps}
    games_per_round = cfg['games_per_round']
    if cfg.get('check_no_update'):
        hashes = {}
        for engine in ('reference', cfg['engine']):
            frozen, opt, _ = stage_models(parent, accepted, seed, 'final')
            rows = schedule_rows(parent, seed, 0, games_per_round)
            pool = make_pool(engine, work, pin, corpora); begin = time.perf_counter()
            try:
                batch = tactical_learning.TacticalCollector(pool, pool.ids, frozen, rows, dex=dex)
                done = batch.finish(float('inf')); collection = time.perf_counter()-begin
                writer = tactical_learning.GameWriter(out/f'no-update-{engine}', rows, parameter_hash(frozen['learner']))
                writer.append(rows, done); records = writer.finish()
                samples, errors = tactical_learning.pack_and_audit(frozen, batch.policy, done, rows, m['learner'])
            finally:
                pool.close()
            hashes[engine] = [x['storage']['sha256'] for x in records]
            report['checks'].setdefault('no_update', {})[engine] = {
                'parameters_unchanged':parameter_hash(frozen['learner'])==report['parent_version'],'behavior_errors':errors,
                'samples':len(samples),'collection_seconds':collection,'decisions':sum(x['actor_decisions'] for x in records)}
        report['checks']['no_update']['identical_games'] = hashes['reference']==hashes[cfg['engine']]
        print('no-update', json.dumps(report['checks']['no_update'])[:600], flush=True)
    for k in range(cfg['rounds']):
        rows = schedule_rows(parent, seed, k*games_per_round, games_per_round)
        pool = make_pool(cfg['engine'], work, pin, corpora); begin = time.perf_counter()
        before = parameter_hash(models['learner'])
        try:
            r = tactical_learning.rollout(out/f'round-{k:03}', pool, models, optimizer, rows, m, ct, cursor, float('inf'),
                                          pause=bool(cfg.get('check_restart')) and k==0)
        finally:
            pool.close()
        peak_rss = max(peak_rss, proc.memory_info().rss)
        r['wall_seconds'] = time.perf_counter()-begin; r['changed_parameters'] = parameter_hash(models['learner'])!=before
        report['rounds'].append({x:r[x] for x in ('games','boundaries','samples','learning','update_audit','behavior_errors','cursor',
                                                  'timing','gpu_peak','wall_seconds','changed_parameters','checkpoint','live')})
        cursor = r['cursor']
        print(f'round {k} games={r["games"]} samples={r["samples"]} steps={r["learning"]["optimizer_steps"]} changed={r["changed_parameters"]} '
              f'wall={r["wall_seconds"]:.1f}s timing={json.dumps(r["timing"])}', flush=True)
        if k==0 and cfg.get('check_restart'):
            fresh, opt, _ = stage_models(parent, accepted, seed, 'final')
            pool = make_pool(cfg['engine'], work, pin, corpora)
            try:
                collector, live_cursor = tactical_learning.restore(archive.checked(r['live']), fresh, opt, pool, ct, dex, config=m['learner'])
                finished = collector.finish(float('inf'))
                from src.doubles.selfplay.experiment_storage import GameWriter
                writer = GameWriter(out/'restart-games', rows, parameter_hash(fresh['learner'])); writer.append(rows, finished)
                restored = [x['storage']['sha256'] for x in writer.finish()]
            finally:
                pool.close()
            report['checks']['restart'] = {'identical_games':restored==r['hashes'],'games':len(restored),'cursor':live_cursor}
            print('restart', report['checks']['restart'], flush=True)
    report['checks']['update'] = {'changed_parameters':all(x['changed_parameters'] for x in report['rounds']) if cfg['epochs'] else None,
                                  'finite':all(all(isinstance(v,(int,float)) and v==v for v in x['learning'].values()
                                                   if isinstance(v,(int,float))) for x in report['rounds'])}
    final_ck = report['rounds'][-1]['checkpoint'] if report['rounds'] else None
    if final_ck and cfg.get('evaluation_games'):
        fresh, opt, _ = stage_models(parent, accepted, seed, 'final')
        pool = make_pool(cfg['engine'], work, pin, corpora)
        try:
            tactical_learning.restore(archive.checked(final_ck), fresh, opt, pool, ct, dex, config=m['learner'])
        finally:
            pool.close()
        report['evaluation'] = evaluate(out/'evaluation', cfg['engine'], work, pin, corpora, fresh['learner'], seed, dex, cfg['evaluation_games'])
        report['evaluation']['artifact'] = final_ck; report['evaluation']['artifact_version'] = parameter_hash(fresh['learner'])
        print('evaluation', json.dumps(report['evaluation'])[:400], flush=True)
    peak_rss = max(peak_rss, proc.memory_info().rss)
    report['wall_seconds'] = time.perf_counter()-started; report['peak_rss_bytes'] = peak_rss
    report['gpu_peak_bytes'] = torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None
    write_json(out/'report.json', report)
    print(out/'report.json')


if __name__=='__main__':
    main()
