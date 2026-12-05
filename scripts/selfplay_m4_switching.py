"""Milestone 4 diagnostic: does P3BS's collapse away from voluntary switching cost games? (prepare -> play x3 -> analyze)

P3BS puts about 1e-13 probability on voluntary switches; its pre-teacher learner (the P3BS 'pre-fit' stage of the
same ancestry) puts about 6%. Arms on common contexts against the original heuristic (training families, Pikapro):
  p3bs        unchanged
  restored    P3BS, except at move requests with a legal switch: with the pre-fit learner's own total switch
              probability (seeded per decision), play a switch drawn from the pre-fit learner's switch distribution
  prefit      the pre-fit learner itself (reference)
Diagnostic only: no promotion, no development or final family.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.defensive_evidence import fixed_actors  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_value as V  # noqa: E402

ARMS = ('p3bs', 'restored', 'prefit')
DESIGN = {'schema':'m4-switching-diagnostic-v1','families':'the value diagnostic 96 training families','games':384,
          'opponent':'heuristic','arms':list(ARMS),
          'restored':'with the pre-fit learner total switch probability s (uniform from a per-decision digest), play a switch '
                     'sampled from the pre-fit switch distribution; otherwise the P3BS action',
          'decision':'diagnostic; a restored - p3bs lower 95% bound above 0 makes switch restoration the next single-change candidate',
          'engine':'pikapro-0.2.0','final_family_games':0}
SOURCES = ['scripts/selfplay_m4_switching.py']


def switch_codes(pair):
    return any(1 <= int(c) <= 6 for c in pair)


def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, _, _, _ = assets(open_corpora=True); _, vt, _ = V.load(V.ROOT/'tmp/selfplay-m4-value-01/basis')
    rows = {str(s):[r | {'opponent':'heuristic'} for r in contexts(s, 'm4-switching', vt['ids'], DESIGN['games'])]
            for s in parent['design']['training_seeds']}
    write_json(out/'teams.json', {'ids':vt['ids'],'families':vt['families']}); write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-switching-basis-v1','design':DESIGN,'sources':{n:file_hash(ROOT/n) for n in SOURCES},'final_family_games':0})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json'); require(m['design'] == DESIGN, 'Switching design changed')
    return m, archive.strict_json(archive.checked(m['artifacts']['teams.json'])), archive.strict_json(archive.checked(m['artifacts']['rows.json']))


class Restore(V.Delegate):
    def __init__(self, inner, prefit, seed, tally):
        super().__init__(inner); self.prefit, self.seed, self.tally = prefit, seed, tally

    def select_many(self, requests):
        result = self.inner.select_many(requests)
        moves = [(k, a) for k, a in requests if k[1] == self.inner.specs[k[0]]['learner_side'] and a.phase == 'move'
                 and any(switch_codes(p) for p in a.pairs.tolist())]
        if moves:
            for (key, actor), (logp, _) in zip(moves, fixed_actors(self.prefit, [a for _, a in moves]), strict=True):
                p = np.exp(logp); mask = np.array([switch_codes(x) for x in actor.pairs.tolist()]); mass = float(p[mask].sum())
                h = int(digest(['m4-switch', self.seed, key[0], actor.revision])[:15], 16)/16**15
                t = self.tally.setdefault(key[0], {'eligible':0,'switched':0}); t['eligible'] += 1
                if h < mass:
                    q = np.where(mask, p, 0.); q /= q.sum(); u = int(digest(['m4-switch-pick', self.seed, key[0], actor.revision])[:15], 16)/16**15
                    pick = int(np.searchsorted(np.cumsum(q), u*q.sum(), side='right')); pick = min(pick, len(q)-1)
                    while not mask[pick]:
                        pick -= 1
                    result[key] = replace(result[key], candidate=pick); t['switched'] += 1
        return result


def play(basis, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = load(basis); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    dex = archive.strict_json(archive.checked(proposal['dex']))
    final, _, _ = stage_models(parent, accepted, seed, 'final'); M3.typeless(final)
    pre, _, _ = stage_models(parent, accepted, seed, 'pre-fit'); M3.typeless(pre)
    pool = pikapro_tactical_pool(M3.pool_with(work, 'train', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='train')
    results = {}
    try:
        for arm in ARMS:
            t0 = time.perf_counter(); tally = {}; scores = []
            models = {'learner':pre['learner'] if arm == 'prefit' else final['learner']}
            for i in range(0, len(rows), 64):
                part = rows[i:i+64]; batch = TacticalCollector(pool, pool.ids, models, part, dex=dex)
                if arm == 'restored':
                    batch.policy = Restore(batch.policy, pre['learner'], seed, tally)
                games = batch.finish(float('inf')); scores += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
            results[arm] = {'scores':scores,'eligible':sum(t['eligible'] for t in tally.values()),
                            'switched':sum(t['switched'] for t in tally.values()),'seconds':time.perf_counter()-t0}
            print(f'{seed} {arm} score={np.mean(scores):.4f} switched={results[arm]["switched"]}/{results[arm]["eligible"]} {time.perf_counter()-t0:.0f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'results.json', results)
    return seal(out, {'schema':'m4-switching-play-v1','basis':binding(basis/'run-manifest.json'),'seed':seed,
                      'seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(basis, runs, out):
    out = fresh_output(out); out.mkdir(parents=True); _, teams, rows = load(basis); res = {}
    for s in sorted(rows):
        r = archive.manifest(runs/f'ancestry-{s}'/'run-manifest.json'); res[s] = archive.strict_json(archive.checked(r['artifacts']['results.json']))
    report = {'absolute':{a:float(np.mean([x for s in res for x in res[s][a]['scores']])) for a in ARMS},
              'switch_rate':{s:res[s]['restored']['switched']/max(1, res[s]['restored']['eligible']) for s in res}}
    for a, b in (('restored', 'p3bs'), ('prefit', 'p3bs'), ('restored', 'prefit')):
        units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                  'context_id':r['context_id'],'value':x-y} for s in res for r, x, y in zip(rows[s], res[s][a]['scores'], res[s][b]['scores'])]
        iv = family_interval(units, seed=2026112591); report[f'{a}_minus_{b}'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
    report['candidate'] = report['restored_minus_p3bs']['lower95'] > 0
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-switching-report-v1','basis':binding(basis/'run-manifest.json'),'candidate':report['candidate'],'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('prepare'); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('play'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--runs', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        print(prepare(a.out))
    elif a.action == 'play':
        print(play(a.basis.resolve(), a.ancestry, a.out))
    else:
        print(analyze(a.basis.resolve(), a.runs.resolve(), a.out))


if __name__ == '__main__':
    main()
