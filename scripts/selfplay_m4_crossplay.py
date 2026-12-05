"""Milestone 4 deliverable: development cross-play panel (descriptive; prepare -> play x3 -> analyze)

Policies: the P3BS parent, milestone 3's control and candidate finals, and the heuristic-teacher warm start and
candidate. Opponents: the original heuristic, its conservative variant, the independent helper max-damage player
(never used in training), and the frozen P3BS parent of the same ancestry. Every cell plays the same contexts
on Pikapro. The panel reuses the 64 development families already spent on milestone 3's and the teacher's
evaluations, so it informs, and decides nothing; the 26 unused development families and the 55 final families
are untouched.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, tactical_learning  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.competence_assets import PROPOSAL, stage_models  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.helper_opponent import HelperMaxDamage  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_teacher as T  # noqa: E402
import scripts.selfplay_m4_value as V  # noqa: E402

TEACHER = ROOT/'tmp/selfplay-m4-teacher-01'
POLICIES = ('parent','m3_control','m3_candidate','teacher_warm','teacher_candidate')
OPPONENTS = ('heuristic','variant','helper','p3bs')
DESIGN = {'schema':'m4-crossplay-panel-v1','policies':list(POLICIES),'opponents':list(OPPONENTS),'contexts':128,
          'families':'64 development families already used by milestone 3 and the teacher evaluation (descriptive only)',
          'opponent_provenance':{'heuristic':'original actor-joint-heuristic-v1 (P3BN); primary evaluation opponent; teacher of the teacher arms',
                                 'variant':'conservative TacticalTeacher (P3BS teacher lineage)',
                                 'helper':'helper-max-damage-v1: live battle-helper damage engine, actor-only, never used in training',
                                 'p3bs':'frozen P3BS final of the same ancestry'},
          'team_selection':'one team per family by the earlier panels\' digest rule; owner team on the learner side; '
                           'mode and side by the milestone 3 index law',
          'engine':'pikapro-0.2.0','decision':'none (descriptive)','final_family_games':0}
SOURCES = ['scripts/selfplay_m4_crossplay.py','src/doubles/selfplay/helper_opponent.py','scripts/selfplay_m4_teacher.py']


def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    t3 = archive.strict_json(archive.checked(archive.manifest(M3.ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']))
    tt = archive.strict_json(archive.checked(archive.manifest(TEACHER/'basis'/'run-manifest.json')['artifacts']['teams.json']))
    ids = list(t3['evaluation']) + list(tt['evaluation']); families = {t:(t3['families'] | tt['families'])[t] for t in ids}
    require(len(set(families.values())) == 64, 'Sixty-four distinct spent development families')
    rows = {}
    for seed in parent['design']['training_seeds']:
        ev = M3.balanced(contexts(seed, 'm4-crossplay', ids, DESIGN['contexts']))
        for i, r in enumerate(ev):
            r.update(id=i)
        rows[str(seed)] = ev
    write_json(out/'teams.json', {'ids':ids,'families':families}); write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-crossplay-basis-v1','design':DESIGN,'sources':{n:file_hash(ROOT/n) for n in SOURCES},'final_family_games':0})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json'); require(m['design'] == DESIGN, 'Cross-play design changed')
    return m, archive.strict_json(archive.checked(m['artifacts']['teams.json'])), archive.strict_json(archive.checked(m['artifacts']['rows.json']))


class HelperSide(V.Delegate):
    """Rows name the heuristic role; the opponent's decision is replaced by the independent helper's."""

    def __init__(self, inner, helper):
        super().__init__(inner); self.helper = helper; self.decisions = 0

    def select_many(self, requests):
        result = self.inner.select_many(requests)
        for key, actor in requests:
            rid, side = key
            if side != self.inner.specs[rid]['learner_side']:
                result[key] = replace(result[key], candidate=self.helper.decision(actor).candidate); self.decisions += 1
        return result


def policies(seed, parent, accepted, proposal, corpora, dex):
    """All five policies for one ancestry, each restored under its exact lineage contract."""
    contracts = {}
    _, _, _, _, _, _, _, m_arm, ct_teacher = T.candidate_context(seed, TEACHER/'warm'/f'ancestry-{seed}')
    for arm in ('control', 'candidate'):
        _, _, _, _, _, _, _, work_arm = M3.arm_context(M3.ROOT/'tmp/selfplay-m3-pools-01/basis', arm)
        ma = parent | {'learner':parent['learner'] | {'epochs':M3.DESIGN['epochs']}, 'pool':work_arm['pool']}
        contracts[arm] = (ma, tactical_learning.contract(ma, PROPOSAL, seed, 'typed-teacher-mixed'), work_arm)
    strip = lambda c: {k:v for k, v in c.items() if k != 'runtime'}
    out = {}
    for name in POLICIES:
        if name.startswith('teacher'):
            models, optimizer, steps, _ = T.warmed(seed, TEACHER/'warm'/f'ancestry-{seed}', parent, accepted)
        else:
            models, optimizer, steps = stage_models(parent, accepted, seed, 'final'); M3.typeless(models)
        if name in ('parent', 'teacher_warm'):
            out[name] = models['learner']; continue
        if name == 'teacher_candidate':
            run = archive.manifest(TEACHER/'runs'/f'ancestry-{seed}'/'run-manifest.json'); ma, want = m_arm, ct_teacher
            work = M3.arm_context(M3.ROOT/'tmp/selfplay-m3-pools-01/basis', 'control')[-1]
        else:
            arm = name.split('_')[1]; run = archive.manifest(M3.ROOT/'tmp/selfplay-m3-pools-01/runs'/f'{arm}-{seed}'/'run-manifest.json')
            ma, want, work = contracts[arm]
        saved = archive.manifest(archive.checked(run['final_checkpoint']))['contract']
        require(strip(saved) == strip(want), f'{name} lineage changed')
        pool = pikapro_tactical_pool(work, binding(M3.PLAN), corpora, purpose='train')
        try:
            tactical_learning.restore(archive.checked(run['final_checkpoint']), models, optimizer, pool, saved, dex, config=ma['learner'])
        finally:
            pool.close()
        require(parameter_hash(models['learner']) == run['final_version'], f'{name} version mismatch')
        out[name] = models['learner']
    return out


def play(basis, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m, teams, rows = load(basis); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex']))
    pol = policies(seed, parent, accepted, proposal, corpora, dex)
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    pool = pikapro_tactical_pool(M3.pool_with(work, 'development', teams['ids'], teams['families']), binding(M3.PLAN), corpora, purpose='development')
    helper = HelperMaxDamage(dex); results = {}
    try:
        for name in POLICIES:
            for opp in OPPONENTS:
                t0 = time.perf_counter(); scores = []; hd = 0
                role = 'heuristic' if opp == 'helper' else opp
                for i in range(0, len(rows), 64):
                    part = [r | {'opponent':role} for r in rows[i:i+64]]
                    batch = TacticalCollector(pool, pool.ids, {'learner':pol[name],'p3bs':pol['parent']}, part, dex=dex)
                    if opp == 'helper':
                        batch.policy = HelperSide(batch.policy, helper)
                    games = batch.finish(float('inf'))
                    if opp == 'helper':
                        hd += batch.policy.decisions
                    scores += [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(part, games, strict=True)]
                results[f'{name}|{opp}'] = {'scores':scores,'helper_decisions':hd,'seconds':time.perf_counter()-t0}
                print(f'{seed} {name} vs {opp} score={np.mean(scores):.4f} {time.perf_counter()-t0:.0f}s', flush=True)
    finally:
        pool.close(); stats = {'helper_calls':helper.calls,'helper_failures':helper.failures}; helper.close()
    write_json(out/'results.json', results | {'_helper':stats})
    return seal(out, {'schema':'m4-crossplay-play-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,
                      'versions':{k:parameter_hash(v) for k, v in pol.items()},'wall_seconds':time.perf_counter()-started,'final_family_games':0})


def analyze(basis, runs, out):
    out = fresh_output(out); out.mkdir(parents=True)
    m, teams, rows = load(basis); res = {}
    for s in sorted(rows):
        r = archive.manifest(runs/f'ancestry-{s}'/'run-manifest.json'); res[s] = archive.strict_json(archive.checked(r['artifacts']['results.json']))
    report = {'helper':{s:res[s]['_helper'] for s in res}, 'cells':{}}
    for name in POLICIES:
        for opp in OPPONENTS:
            key = f'{name}|{opp}'; allv = [x for s in res for x in res[s][key]['scores']]
            cell = {'score':float(np.mean(allv)),
                    'by_mode':{mode:float(np.mean([x for s in res for r, x in zip(rows[s], res[s][key]['scores']) if r['mode'] == mode])) for mode in ('cts','ots')},
                    'per_seed':{s:float(np.mean(res[s][key]['scores'])) for s in res}}
            if name != 'parent':
                units = [{'seed':int(s),'families':[teams['families'][teams['ids'][k]] for k in r['teams']],'learner_side':r['learner_side'],
                          'context_id':r['context_id'],'value':x-y}
                         for s in res for r, x, y in zip(rows[s], res[s][key]['scores'], res[s][f'parent|{opp}']['scores'])]
                iv = family_interval(units, seed=2026112561); cell['vs_parent'] = {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
            report['cells'][key] = cell
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-crossplay-report-v1','basis':binding(basis/'run-manifest.json'),'final_family_games':0})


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
