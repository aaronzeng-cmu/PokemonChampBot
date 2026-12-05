"""Milestone 4, persistent policy errors: where does P3BS lose to the original heuristic? (prepare -> play x3 -> analyze)

The original heuristic beats P3BS (P3BS scores about 42-45%). Each arm plays the same contexts against the
heuristic, with P3BS acting except in one phase, where the learner's decision is replaced by the heuristic's own
choice from the same view. The paired whole-game change against unswapped P3BS localizes the gap.

Arms: p3bs (none swapped), preview, replacement (forced and pivot switches), opening, middle and endgame move
requests (the value diagnostic's phases), heuristic (all). Neither player ever switches voluntarily in a move request
(0 of 16,856 P3BS and 0 of 5,720 heuristic move decisions in the value diagnostic), so no voluntary-switch arm is needed.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m4_value as V  # noqa: E402
import scripts.selfplay_m4_critic as C  # noqa: E402
from scripts.selfplay_m3_pools import PLAN, pool_with  # noqa: E402

ARMS = ('p3bs','preview','replacement','opening','middle','endgame','heuristic')
DESIGN = {'schema':'m4-policy-error-localization-v1','families':'the value diagnostic 96 training families','games':384,
          'opponent':'heuristic','arms':list(ARMS),
          'swap':'learner decision replaced by the original heuristic decision on the same actor view; P3BS keeps sampling its RNG',
          'phases':'value diagnostic categories',
          'selection':{'rule':'largest paired gain over p3bs among phase arms with lower 95% bound above 0',
                       'candidates':['preview','replacement','opening','middle','endgame']},
          'engine':'pikapro-0.2.0','final_family_games':0,'budget_minutes':120}
SOURCES = ['scripts/selfplay_m4_errors.py','scripts/selfplay_m4_value.py','src/doubles/selfplay/pikapro_env.py']


def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, accepted, proposal, corpora = V.assets(open_corpora=True)
    _, vt, _ = V.load(V.ROOT/'tmp/selfplay-m4-value-01/basis')
    rows = {str(s):[r | {'opponent':'heuristic'} for r in contexts(s, 'm4-errors', vt['ids'], DESIGN['games'])]
            for s in parent['design']['training_seeds']}
    write_json(out/'teams.json', {'ids':vt['ids'],'families':vt['families']}); write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-policy-error-basis-v1','design':DESIGN,'plan':binding(PLAN),
                      'sources':{n:file_hash(ROOT/n) for n in SOURCES},'final_family_games':0,'scope':'training-corpus families only'})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json'); require(m['design'] == DESIGN, 'Error design changed after freezing')
    return m, archive.strict_json(archive.checked(m['artifacts']['teams.json'])), archive.strict_json(archive.checked(m['artifacts']['rows.json']))


class Swap(V.Delegate):
    def __init__(self, inner, arm, tally):
        super().__init__(inner); self.arm, self.tally = arm, tally; self.heuristic = inner.special['heuristic']

    def wanted(self, actor, h):
        if self.arm == 'heuristic':
            return True
        if self.arm == 'preview':
            return actor.phase == 'preview'
        if self.arm == 'replacement':
            return actor.phase not in ('preview', 'move')
        if actor.phase != 'move':
            return False
        return V.category(actor.as_json()) == self.arm

    def select_many(self, requests):
        result = self.inner.select_many(requests)
        for key, actor in requests:
            rid, side = key
            if side != self.inner.specs[rid]['learner_side']:
                continue
            t = self.tally.setdefault(rid, {'decisions':0,'swapped':0,'changed':0}); t['decisions'] += 1
            if self.arm == 'p3bs':
                continue
            h = self.heuristic.decision(actor)
            if self.wanted(actor, h):
                t['swapped'] += 1; t['changed'] += int(h.candidate != result[key].candidate)
                result[key] = replace(result[key], candidate=h.candidate)
        return result


def play(basis, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m, teams, rows = load(basis); rows = rows[str(seed)]
    parent, proposal, corpora, work, dex, models, steps = C.context(seed)
    pool = pikapro_tactical_pool(pool_with(work, 'train', teams['ids'], teams['families']), binding(PLAN), corpora, purpose='train')
    results = {}
    try:
        for arm in ARMS:
            t0 = time.perf_counter(); tally = {}; scores = []
            for i in range(0, len(rows), 64):
                part = rows[i:i+64]
                batch = TacticalCollector(pool, pool.ids, models, part, dex=dex); batch.policy = Swap(batch.policy, arm, tally)
                games = batch.finish(float('inf'))
                scores += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
            results[arm] = {'scores':scores,'tally':[tally[r['id']] for r in rows],'seconds':time.perf_counter()-t0}
            print(f'{seed} {arm} score={sum(scores)/len(scores):.4f} swapped={sum(t["swapped"] for t in tally.values())} '
                  f'{time.perf_counter()-t0:.0f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'results.json', results)
    return seal(out, {'schema':'m4-policy-error-play-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,
                      'wall_seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(basis, runs, out):
    out = fresh_output(out); out.mkdir(parents=True)
    m, teams, rows = load(basis); res = {}
    for s in sorted(rows):
        r = archive.manifest(runs/f'ancestry-{s}'/'run-manifest.json')
        res[s] = archive.strict_json(archive.checked(r['artifacts']['results.json']))
    report = {'absolute':{a:sum(x for s in res for x in res[s][a]['scores'])/sum(len(res[s][a]['scores']) for s in res) for a in ARMS}}
    for arm in ARMS[1:]:
        units = []; swapped = decisions = changed = 0
        for s in sorted(rows):
            for row, x, y, t in zip(rows[s], res[s][arm]['scores'], res[s]['p3bs']['scores'], res[s][arm]['tally'], strict=True):
                units.append({'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in row['teams']],
                              'learner_side':row['learner_side'],'context_id':row['context_id'],'value':x-y})
                swapped += t['swapped']; decisions += t['decisions']; changed += t['changed']
        report[arm] = V.interval(units, 2026112541) | {'swapped_fraction':swapped/decisions,'changed_fraction':changed/decisions,
                                                      'changed_per_game':changed/len(units)}
    cands = [a for a in DESIGN['selection']['candidates'] if report[a]['lower95'] > 0]
    report['selected'] = max(cands, key=lambda a: report[a]['mean']) if cands else None
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-policy-error-report-v1','basis':binding(basis/'run-manifest.json'),'selected':report['selected'],
                      'final_family_games':0})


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
