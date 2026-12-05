"""Milestone 4 teacher development, diagnostic: does playing the heuristic's own preview rule lift the best PPO checkpoints?

The teacher-512 localization put the largest single-phase gap at preview (+3.8 points when the heuristic picks the
preview order), and preview imitation could not learn that rule. This plays the hybrid directly: the learned policy for
every decision except team preview, where the original heuristic's preview order is played. Arms: the long-PPO
diagnostic's round-24 (teacher-512) and round-48 checkpoints, each with the heuristic preview, on exactly that study's
evaluation contexts (96 spent families, both opponents, Pikapro), paired with its stored unswapped scores.
The reserved panel is not used. Diagnostic only.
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
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_errors as E  # noqa: E402
import scripts.selfplay_m4_long_ppo as LP  # noqa: E402
from scripts.selfplay_m4_teacher_strength import typeless_opponents  # noqa: E402

LONG = ROOT/'tmp/selfplay-m4-longppo-01'; BASES = ('round-24', 'round-48')


def evaluate(seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = LP.load(LONG/'basis'); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True); dex = archive.strict_json(archive.checked(proposal['dex']))
    pols = {a:LP.policy(seed, a, LONG, parent, accepted, corpora, dex) for a in BASES}
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    pool = pikapro_tactical_pool(M3.pool_with(work, 'train', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='train')
    scores, tallies = {}, {}
    try:
        for arm in BASES:
            for opp in LP.DESIGN['opponents']:
                ev = rows[opp]; got = []; tally = {}
                for i in range(0, len(ev), 64):
                    part = ev[i:i+64]; batch = TacticalCollector(pool, pool.ids, {'learner':pols[arm]}, part, dex=dex)
                    typeless_opponents(batch.policy); batch.policy = E.Swap(batch.policy, 'preview', tally)
                    games = batch.finish(float('inf'))
                    got += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
                scores[f'{arm}+hp|{opp}'] = got; tallies[f'{arm}+hp|{opp}'] = [tally[r['id']] for r in ev]
                print(f'{seed} {arm}+hp vs {opp} score={np.mean(got):.4f} changed={sum(t["changed"] for t in tally.values())}', flush=True)
    finally:
        pool.close()
    write_json(out/'scores.json', scores); write_json(out/'tallies.json', tallies)
    return seal(out, {'schema':'m4-preview-hybrid-play-v1','ancestry':seed,'contexts':binding(LONG/'basis'/'run-manifest.json'),
                      'seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(root, out):
    out = fresh_output(out); out.mkdir(parents=True); _, teams, rows = LP.load(LONG/'basis'); sc = {}
    for s in sorted(rows):
        base = archive.strict_json(archive.checked(archive.manifest(LONG/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        new = archive.strict_json(archive.checked(archive.manifest(root/'evaluation'/f'ancestry-{s}'/'run-manifest.json')['artifacts']['scores.json']))
        sc[s] = base | new
    arms = ('parent', 'round-24', 'round-48', 'round-24+hp', 'round-48+hp')
    report = {'absolute':{f'{a}|{o}':float(np.mean([x for s in sc for x in sc[s][f'{a}|{o}']])) for a in arms for o in LP.DESIGN['opponents']}}
    for opp in LP.DESIGN['opponents']:
        for a, b in (('round-24+hp', 'round-24'), ('round-48+hp', 'round-48'), ('round-48+hp', 'round-24'), ('round-48+hp', 'parent')):
            units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                      'context_id':r['context_id'],'value':x-y} for s in sc for r, x, y in zip(rows[s][opp], sc[s][f'{a}|{opp}'], sc[s][f'{b}|{opp}'])]
            iv = family_interval(units, seed=2026112664); report[f'{a}_minus_{b}|{opp}'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
        units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                  'context_id':r['context_id'],'value':x} for s in sc for r, x in zip(rows[s][opp], sc[s][f'round-48+hp|{opp}'])]
        iv = family_interval(units, seed=2026112665); report[f'round-48+hp|{opp}|absolute'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-preview-hybrid-report-v1','final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('evaluate'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--root', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'evaluate':
        print(evaluate(a.ancestry, a.out))
    else:
        print(analyze(a.root.resolve(), a.out))


if __name__ == '__main__':
    main()
