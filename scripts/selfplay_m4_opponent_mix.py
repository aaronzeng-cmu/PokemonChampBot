"""Milestone 4 teacher development, diagnostic: does a heuristic-heavy PPO opponent mix add strength?

From each original ancestry's teacher-512 final (24 rounds): 24 more PPO rounds with the opponent cycle changed to
heuristic 32 / self 16 / prior-0 6, prior-1 5, prior-2 5 per 64 games (everything else as the milestone 3 control law).
Compared, at the same total budget, with the long-PPO diagnostic's round-48 checkpoint (standard cycle 12 heuristic /
40 self / 4 x priors) on exactly that study's evaluation contexts (96 spent families, both opponents, Pikapro).
The variant result guards against overfitting to the heuristic. The reserved panel is not used. Diagnostic only.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, tactical_learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_long_ppo as LP  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402

LONG = ROOT/'tmp/selfplay-m4-longppo-01'
CYCLE = {'current':16,'heuristic':32,'prior-0':6,'prior-1':5,'prior-2':5}; ROUNDS = 24


def train(seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    t3 = archive.strict_json(archive.checked(archive.manifest(M3.ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']))
    _, team_ids = LP.reserved(); require(not (team_ids & set(t3['historical'])), 'Reserved team in PPO pool')
    models, optimizer, cursor, ct, work_arm, m_arm, run = LP.teacher_final(seed, parent, accepted, corpora, dex)
    n = 64*ROUNDS; rows = M3.balanced(contexts(seed, 'm4-opponent-mix', list(t3['historical']), n))
    for i, (r, o) in enumerate(zip(rows, M3.opponents(CYCLE, n))):
        r.update(id=i % 64, opponent=o)
    from scripts.selfplay_train_loop import pikapro_corrections
    tactical_learning.audit_corrections = pikapro_corrections
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train'); log = []
    try:
        for k in range(ROUNDS):
            r = tactical_learning.rollout(out/f'round-{24+k:03}', pool, models, optimizer, rows[64*k:64*(k+1)], m_arm, ct, cursor, float('inf'))
            cursor = r['cursor']; log.append({x:r[x] for x in ('games','samples','learning','timing','checkpoint','cursor')})
            print(f'mix {seed} round {24+k} steps={cursor["steps"]} {time.perf_counter()-started:.0f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'rounds.json', log)
    return seal(out, {'schema':'m4-opponent-mix-training-v1','ancestry':seed,'cycle':CYCLE,'contract':ct,'final_checkpoint':log[-1]['checkpoint'],
                      'final_version':parameter_hash(models['learner']),'seconds':time.perf_counter()-started,'final_family_games':0})


def evaluate(seed, run_dir, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = LP.load(LONG/'basis'); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    models, optimizer, _, _, work_arm, m_arm, _ = LP.teacher_final(seed, parent, accepted, corpora, dex)
    tm = archive.manifest(Path(run_dir)/'run-manifest.json')
    pool = pikapro_tactical_pool(work_arm, binding(M3.PLAN), corpora, purpose='train')
    try:
        tactical_learning.restore(archive.checked(tm['final_checkpoint']), models, optimizer, pool, tm['contract'], dex, config=m_arm['learner'])
    finally:
        pool.close()
    require(parameter_hash(models['learner']) == tm['final_version'], 'Mix final drift')
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    pool = pikapro_tactical_pool(M3.pool_with(work, 'train', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='train'); scores = {}
    try:
        for opp in LP.DESIGN['opponents']:
            ev = rows[opp]; got = []
            for i in range(0, len(ev), 64):
                part = ev[i:i+64]; batch = TacticalCollector(pool, pool.ids, {'learner':models['learner']}, part, dex=dex)
                typeless_opponents(batch.policy); games = batch.finish(float('inf'))
                got += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
            scores[f'mix-48|{opp}'] = got; print(f'{seed} mix-48 vs {opp} score={np.mean(got):.4f}', flush=True)
    finally:
        pool.close()
    write_json(out/'scores.json', scores)
    return seal(out, {'schema':'m4-opponent-mix-play-v1','ancestry':seed,'contexts':binding(LONG/'basis'/'run-manifest.json'),
                      'seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(root, out):
    out = fresh_output(out); out.mkdir(parents=True); _, teams, rows = LP.load(LONG/'basis'); sc = {}
    for s in sorted(rows):
        base = archive.strict_json(archive.checked(archive.manifest(LONG/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        new = archive.strict_json(archive.checked(archive.manifest(root/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        sc[s] = base | new
    report = {'absolute':{f'{a}|{o}':float(np.mean([x for s in sc for x in sc[s][f'{a}|{o}']])) for a in ('parent','round-24','round-48','mix-48')
                          for o in LP.DESIGN['opponents']}}
    for opp in LP.DESIGN['opponents']:
        for a, b in (('mix-48', 'round-48'), ('mix-48', 'round-24'), ('mix-48', 'parent')):
            units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                      'context_id':r['context_id'],'value':x-y} for s in sc for r, x, y in zip(rows[s][opp], sc[s][f'{a}|{opp}'], sc[s][f'{b}|{opp}'])]
            iv = family_interval(units, seed=2026112663); report[f'{a}_minus_{b}|{opp}'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-opponent-mix-report-v1','final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('train'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('evaluate'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--run', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--root', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'train':
        print(train(a.ancestry, a.out))
    elif a.action == 'evaluate':
        print(evaluate(a.ancestry, a.run.resolve(), a.out))
    else:
        print(analyze(a.root.resolve(), a.out))


if __name__ == '__main__':
    main()
