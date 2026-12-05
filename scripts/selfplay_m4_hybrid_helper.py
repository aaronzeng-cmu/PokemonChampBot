"""Milestone 4 teacher development, diagnostic: does the preview hybrid hold against the independent helper player?

The hybrid plays the original heuristic's preview rule, so its gain against that heuristic could be a mirror effect.
This plays the same policies against helper-max-damage-v1 (live battle-helper damage engine, never used in training,
no code shared with the heuristic or the teachers). Arms: parent (P3BS), round-24 (teacher-512), round-24+hp,
round-48 and round-48+hp, on the long-PPO diagnostic's heuristic contexts (96 spent families, 384 per ancestry,
Pikapro), with the helper replacing the opponent's decisions. Informs the independent-opponent floor for a later
preregistered test. The reserved panel is not used. Diagnostic only.
"""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_crossplay as X  # noqa: E402
import scripts.selfplay_m4_errors as E  # noqa: E402
import scripts.selfplay_m4_long_ppo as LP  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402

LONG = ROOT/'tmp/selfplay-m4-longppo-01'; ARMS = ('parent', 'round-24', 'round-24+hp', 'round-48', 'round-48+hp')


def play(seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = LP.load(LONG/'basis'); rows = rows[str(seed)]['heuristic']
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    pols = {a:LP.policy(seed, a, LONG, parent, accepted, corpora, dex) for a in ('parent', 'round-24', 'round-48')}
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    pool = pikapro_tactical_pool(M3.pool_with(work, 'train', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='train')
    helper = HelperMaxDamage(dex); results = {}
    try:
        for arm in ARMS:
            t0 = time.perf_counter(); scores = []; tally = {}; hd = 0
            for i in range(0, len(rows), 64):
                part = rows[i:i+64]; batch = TacticalCollector(pool, pool.ids, {'learner':pols[arm.split('+')[0]]}, part, dex=dex)
                typeless_opponents(batch.policy)
                inner = E.Swap(batch.policy, 'preview' if arm.endswith('+hp') else 'p3bs', tally)
                batch.policy = X.HelperSide(inner, helper); games = batch.finish(float('inf')); hd += batch.policy.decisions
                scores += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
            results[arm] = {'scores':scores,'helper_decisions':hd,'changed':sum(t['changed'] for t in tally.values()),'seconds':time.perf_counter()-t0}
            print(f'{seed} {arm} vs helper score={np.mean(scores):.4f} {time.perf_counter()-t0:.0f}s', flush=True)
    finally:
        pool.close(); stats = {'helper_calls':helper.calls,'helper_failures':helper.failures}; helper.close()
    write_json(out/'results.json', results | {'_helper':stats})
    return seal(out, {'schema':'m4-hybrid-helper-play-v1','ancestry':seed,'contexts':binding(LONG/'basis'/'run-manifest.json'),
                      'wall_seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(root, out):
    out = fresh_output(out); out.mkdir(parents=True); _, teams, rows = LP.load(LONG/'basis'); res = {}
    for s in sorted(rows):
        res[s] = archive.strict_json(archive.checked(archive.manifest(root/'runs'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['results.json']))
    report = {'helper':{s:res[s]['_helper'] for s in res},'absolute':{a:float(np.mean([x for s in res for x in res[s][a]['scores']])) for a in ARMS}}
    for a, b in (('round-24+hp', 'round-24'), ('round-48+hp', 'round-48'), ('round-48+hp', 'round-24'), ('round-48+hp', 'parent'),
                 ('round-24', 'parent'), ('round-24+hp', 'parent')):
        units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                  'context_id':r['context_id'],'value':x-y} for s in res for r, x, y in zip(rows[s]['heuristic'], res[s][a]['scores'], res[s][b]['scores'])]
        iv = family_interval(units, seed=2026112666); report[f'{a}_minus_{b}'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-hybrid-helper-report-v1','final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('play'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--root', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'play':
        print(play(a.ancestry, a.out))
    else:
        print(analyze(a.root.resolve(), a.out))


if __name__ == '__main__':
    main()
