"""Prospective replication of the heuristic teacher on 9 new independent lineages (owner decision of 2026-11-25).

prepare   Freeze seeds (3 cohorts x 3 lineages), each parent's common PPO schedule, its teacher-state rows and the
          rotated evaluation panel on the 26 reserved development families, plus the owner's gates. Plays nothing.
          Lineages are trained by scripts/selfplay_lineage.py (p3bm -> p3bo -> cohort -> dataset -> p3bs).
control   One new parent: milestone 3's control PPO (24 rounds x 64, historical 32 teams, same opponent law).
teacher   One new parent: original-heuristic warm start on 4,096 of its own visited training states, then the same PPO.
play      One lineage: parent, control and teacher against the original heuristic and the conservative variant
          on the pinned reference.
analyze   Crossed lineage/family interval, cohort sensitivity and the frozen gates over all nine lineages.
LAUNCHING ANY STAGE BEYOND prepare REQUIRES THE OWNER'S FUNDING DECISION (logical experiment > 2 h).
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, tactical_learning  # noqa: E402
from src.doubles.selfplay.batched_pilot import optimizer_for  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.competence_assets import PROPOSAL  # noqa: E402
from src.doubles.selfplay.defensive_pilot import collect, store_games  # noqa: E402
from src.doubles.selfplay.diverse_coordinates import canonical  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.diverse_opponents import JointHeuristic  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import from_json, parameter_hash  # noqa: E402
from src.doubles.selfplay.smoke_ppo import state_hash  # noqa: E402
from src.doubles.selfplay.tactical_features import encode  # noqa: E402
from src.doubles.selfplay.tactical_protocol import TacticalPool  # noqa: E402
from src.doubles.selfplay.tactical_supervision import TeacherSample, episode_partition, warm_start  # noqa: E402
import scripts.selfplay_lineage as L  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_teacher as T  # noqa: E402

ARM = 'typed-teacher-mixed'
PPO_GAMES, STATE_GAMES = 1536, 512   # module constants so a smoke can shrink them
COHORTS = [[2026112601+3*c+j for j in range(3)] for c in range(3)]           # P3BM seeds
P3BO = [[s+100 for s in c] for c in COHORTS]                                   # 2026112701..
P3BS = [[s+200 for s in c] for c in COHORTS]                                   # 2026112801..
DESIGN = {'schema':'m4-teacher-replication-design-v1','cohorts':{'p3bm':COHORTS,'p3bo':P3BO,'p3bs':P3BS},
          'lineage_recipe':L.RECIPE,'teacher':T.DESIGN['teacher'] | {'state_games':512,'states':'own parent, 128 milestone 3 pool families'},
          'ppo':'milestone 3 control schedule law per parent (24 rounds x 64, 2 epochs, historical 32 teams, opponent cycle '
                'current 40 / heuristic 12 / prior-0,1,2 4 each); control and teacher share each parent\'s rows',
          'evaluation':{'families':'the 26 reserved development families','heuristic_contexts':384,'variant_contexts':384,
                        'rotation':'q = c div 26; owner c mod 26; opposing family offset 1+(7q+3*lineage) mod 25; '
                                   'side (q+lineage) mod 2; sheet mode (q div 2 + lineage div 2) mod 2','policies':['parent','control','teacher'],'engine':'pinned reference'},
          'interval':{'primary':'crossed lineage x owner x opposing family bootstrap (lineage = resampling unit, 9)',
                      'sensitivity':'cohort as the resampling unit (3): reported, not gated'},
          'gates':{'primary':{'opponent':'heuristic','gain':.05,'lower95':0.},'secondary':{'opponent':'variant','gain':.02,'lower95':-.05},
                   'consistency':'at least 6 of 9 lineages positive on each opponent','floor':'no lineage below -5 points on either opponent',
                   'parent':'teacher above parent against the heuristic'},
          'reopen':'teacher development reopens only if every gate passes','budget_hours':9,'final_family_games':0,
          'funding':'required before any stage beyond prepare'}


def flat(groups):
    return [s for g in groups for s in g]


def eval_rows(seed, lineage, ids, n, opponent, start):
    rows = []
    for c in range(n):
        # Side and sheet mode change by cycle (with 26 families, c mod 2 would fix each owner's side).
        q = c//len(ids); owner = c % len(ids); k = 1+(q*7+3*lineage) % (len(ids)-1); opp = (owner+k) % len(ids)
        side = (q+lineage) % 2; mode = ('cts', 'ots')[(q//2+lineage//2) % 2]
        rng = random.Random(int(digest(['m4r-eval', seed, opponent, c]), 16)); teams = [owner, opp] if side == 0 else [opp, owner]
        rows.append({'id':start+c,'context_id':digest(['m4r-eval', seed, opponent, c]),'teams':teams,'mode':mode,'learner_side':side,
                     'phase':'m4r-'+opponent,'seed':[rng.randrange(65536) for _ in range(4)],
                     'permutations':[rng.sample(range(6), 6) for _ in range(2)],'policy_seeds':[rng.randrange(2**31) for _ in range(2)],
                     'ensemble_member':rng.randrange(6),'opponent':opponent})
    return rows


def prepare(out, *, eval_ids=None):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    m3 = archive.manifest(M3.ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json'); t3 = archive.strict_json(archive.checked(m3['artifacts']['teams.json']))
    tb = archive.manifest(T.ROOT/'tmp/selfplay-m4-teacher-01/basis/run-manifest.json'); tt = archive.strict_json(archive.checked(tb['artifacts']['teams.json']))
    dev = M3.corpus_teams(proposal, 'development'); family = {t['semantic_team_id']:t['family_id'] for t in dev}
    used = {family[t] for t in proposal['pool']['selected']['development']} | {family[t] for t in t3['evaluation']} | {family[t] for t in tt['evaluation']}
    if eval_ids is None:
        by = {}
        for t in dev:
            if t['family_id'] not in used:
                by.setdefault(t['family_id'], []).append(t['semantic_team_id'])
        eval_ids = [min(by[f], key=lambda t: digest(['m4r-eval-team', t])) for f in sorted(by, key=lambda f: digest(['m4r-eval-family', f]))]
        require(len(eval_ids) == 26, 'Exactly the 26 reserved development families')
    seeds = flat(P3BS); rows = {}
    for li, seed in enumerate(seeds):
        ppo = M3.balanced(contexts(seed, 'm4r-train', list(t3['historical']), PPO_GAMES))
        for i, (r, o) in enumerate(zip(ppo, M3.opponents(M3.DESIGN['opponent_cycle'], PPO_GAMES))):
            r.update(id=i % 64, opponent=o)
        states = [r | {'opponent':'heuristic' if r['id']//128 < 2 else 'current'} for r in contexts(seed, 'm4r-teacher-states', list(t3['candidate']), STATE_GAMES)]
        rows[str(seed)] = {'ppo':ppo,'states':states,
                           'heuristic':eval_rows(seed, li, eval_ids, DESIGN['evaluation']['heuristic_contexts'], 'heuristic', 0),
                           'variant':eval_rows(seed, li, eval_ids, DESIGN['evaluation']['variant_contexts'], 'variant', 0)}
    write_json(out/'teams.json', {'evaluation':eval_ids,'families':{t:family.get(t, t) for t in eval_ids},
                                  'historical':t3['historical'],'states_pool':t3['candidate'],'state_families':t3['families']})
    write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-teacher-replication-basis-v1','design':DESIGN,'sources':{n:file_hash(ROOT/n) for n in (
                      'scripts/selfplay_m4_replication.py','scripts/selfplay_lineage.py','scripts/selfplay_m4_teacher.py')},
                      'played':0,'final_family_games':0})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json'); require(m['design'] == DESIGN, 'Replication design changed after freezing')
    return m, archive.strict_json(archive.checked(m['artifacts']['teams.json'])), archive.strict_json(archive.checked(m['artifacts']['rows.json']))


def cohort_of(seed):
    for c, group in enumerate(P3BS):
        if seed in group:
            return c, group
    raise ValueError('Unknown replication lineage')


def parent(seed, lineages):
    """A new lineage's P3BS final with its PPO optimizer moments, restored under its own saved contract."""
    c, group = cohort_of(seed); root = Path(lineages)
    pm = archive.manifest(root/f'p3bs-{seed}'/'run-manifest.json')
    m, _ = L.p3bs_manifests(root/f'cohort-{c}', group); m['dataset'] = pm['dataset']
    models, optimizer, steps = tactical_learning.initialize(m, seed, ARM); M3.typeless(models)
    dex = archive.strict_json(archive.checked(m['dex']))
    tactical_learning.restore(archive.checked(pm['final_checkpoint']), models, optimizer, None, pm['contract'], dex, config=m['learner'])
    require(parameter_hash(models['learner']) == pm['parameters'] and models['current'] is models['learner'], 'New parent drift')
    return m, models, optimizer, pm['cursor']


def teacher_samples(seed, m, models, rows, teams, out, dex, corpora):
    """4,096 original-heuristic one-hot labels on the parent's own visited training states (episode split)."""
    work = M3.pool_with(m, 'train', teams['states_pool'], teams['state_families'])
    pool = pikapro_tactical_pool(work, binding(PROPOSAL), corpora, purpose='train'); raw, eps = [], []
    try:
        for i in range(0, len(rows), 64):
            chunk = out/f'states-{i:04}'; chunk.mkdir(parents=True)
            batch, games, _ = collect(chunk, pool, models, rows[i:i+64], dex, float('inf')); store_games(chunk, batch, games)
            for r, g in zip(rows[i:i+64], games, strict=True):
                for s in [r['learner_side']] + ([1-r['learner_side']] if r['opponent'] == 'current' else []):
                    for t in g['trajectories'][s]:
                        raw.append(t['actor']); eps.append((r['context_id'], s, t['boundary']))
    finally:
        pool.close()
    order = sorted(range(len(raw)), key=lambda k: digest(['m4r-teacher-state', seed, *eps[k]]))
    heuristic = JointHeuristic(dex); out_, seen = [], {}; t = DESIGN['teacher']
    for k in order:
        actor = from_json(raw[k]); chart = canonical(actor); h = heuristic.decision(actor).candidate
        n = len(chart.actor.preview_orders if chart.actor.phase == 'preview' else chart.actor.pairs); q = [0.]*n; q[chart.to_canonical[h]] = 1.
        part = episode_partition(eps[k][0], t['seed'], t['validation_modulus']); key = digest(chart.actor.as_json())
        if seen.setdefault(key, part) != part:
            continue
        out_.append(TeacherSample(encode(chart.actor, models['learner'].config), tuple(q), eps[k][0], part, key))
        if len(out_) >= t['samples']:
            break
    return out_


def train(basis, seed, lineages, arm, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = load(basis); rows = rows[str(seed)]
    _, _, _, corpora = assets(open_corpora=True)
    m, models, optimizer, cursor = parent(seed, lineages); dex = archive.strict_json(archive.checked(m['dex']))
    m_arm = m | {'learner':m['learner'] | {'epochs':M3.DESIGN['epochs']}}; warm_pin = None; meta = {}
    if arm == 'teacher':
        samples = teacher_samples(seed, m, models, rows['states'], teams, out, dex, corpora); t = DESIGN['teacher']
        before = state_hash(optimizer.state_dict()); supervised = optimizer_for(models['learner'], m['learner'])
        metrics = warm_start(models['learner'], supervised, samples, {'teacher_steps':t['steps'],'teacher_batch':t['batch'],
                             'teacher_microbatch':t['microbatch'],'teacher_seed':t['seed']})
        require(state_hash(optimizer.state_dict()) == before, 'Teacher loss changed PPO moments')
        (out/'warm').mkdir(); write_json(out/'warm'/'metrics.json', {k:v for k, v in metrics.items() if k != 'steps'} | {'samples':len(samples)})
        warm_pin = binding(seal(out/'warm', {'schema':'m4r-warm-v1','seed':seed,'warm_version':parameter_hash(models['learner'])}))
        meta = {'warm':warm_pin}
    ct = tactical_learning.contract(m_arm, PROPOSAL, seed, ARM, warm=warm_pin) | {'replication_arm':arm}
    from scripts.selfplay_train_loop import pikapro_corrections
    tactical_learning.audit_corrections = pikapro_corrections
    pool = pikapro_tactical_pool(m_arm, binding(PROPOSAL), corpora, purpose='train'); log = []
    try:
        for k in range(len(rows['ppo'])//64):
            r = tactical_learning.rollout(out/f'round-{k:03}', pool, models, optimizer, rows['ppo'][64*k:64*(k+1)], m_arm, ct, cursor, float('inf'))
            cursor = r['cursor']; log.append({x:r[x] for x in ('games','samples','learning','timing','checkpoint','cursor')})
            print(f'{arm} {seed} round {k} steps={cursor["steps"]} {time.perf_counter()-started:.0f}s', flush=True)
    finally:
        pool.close()
    write_json(out/'rounds.json', log)
    return seal(out, {'schema':'m4r-arm-v1','basis':binding(basis/'run-manifest.json'),'seed':seed,'arm':arm,'contract':ct,
                      'final_checkpoint':log[-1]['checkpoint'],'final_version':parameter_hash(models['learner']),'cursor':cursor,
                      'seconds':time.perf_counter()-started,'final_family_games':0} | meta)


def policy(seed, lineages, arms, which):
    m, models, optimizer, _ = parent(seed, lineages)
    if which == 'parent':
        return models['learner']
    run = archive.manifest(Path(arms)/f'{which}-{seed}'/'run-manifest.json'); dex = archive.strict_json(archive.checked(m['dex']))
    tactical_learning.restore(archive.checked(run['final_checkpoint']), models, optimizer, None, run['contract'], dex, config=m['learner'])
    require(parameter_hash(models['learner']) == run['final_version'], f'{which} final drift')
    return models['learner']


def play(basis, seed, lineages, arms, out):
    """One lineage: parent, control and teacher against both opponents on the pinned reference."""
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    _, teams, rows = load(basis); _, _, proposal, corpora = assets(open_corpora=True)
    plan = archive.manifest(M3.PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    work_eval = M3.pool_with(work, 'development', teams['evaluation'], teams['families'])
    dex = archive.strict_json(archive.checked(proposal['dex'])); scores = {}
    for which in ('parent', 'control', 'teacher'):
        model = policy(seed, lineages, arms, which)
        for opp in ('heuristic', 'variant'):
            ev = rows[str(seed)][opp]; folder = out/opp/which; folder.mkdir(parents=True); done = []
            pool = TacticalPool(work_eval, binding(M3.PLAN), corpora, purpose='development')
            try:
                for i in range(0, len(ev), 32):
                    chunk = folder/f'games-{i:04}'; chunk.mkdir()
                    batch, part, _ = collect(chunk, pool, {'learner':model}, ev[i:i+32], dex, float('inf')); store_games(chunk, batch, part); done += part
            finally:
                pool.close()
            scores[f'{which}|{opp}'] = [(g['rewards'][r['learner_side']]+1)/2 for r, g in zip(ev, done)]
            print(f'{opp} {seed} {which} score={np.mean(scores[f"{which}|{opp}"]):.4f}', flush=True)
    write_json(out/'scores.json', scores)
    return seal(out, {'schema':'m4r-play-v1','basis':binding(basis/'run-manifest.json'),'seed':seed,'seconds':time.perf_counter()-started,
                      'final_family_games':0})


def analyze(basis, plays, out, seeds=None):
    out = fresh_output(out); out.mkdir(parents=True)
    _, teams, rows = load(basis); seeds = seeds or flat(P3BS); scores = {}
    for seed in seeds:
        pm = archive.manifest(Path(plays)/f'play-{seed}'/'run-manifest.json')
        require(pm['basis']['sha256'] == binding(basis/'run-manifest.json')['sha256'], 'Play from another basis')
        for k, v in archive.strict_json(archive.checked(pm['artifacts']['scores.json'])).items():
            w, o = k.split('|'); scores[(seed, w, o)] = v
    def contrast(a, b, opp, unit='lineage'):
        pairs = [{'seed':(seed if unit == 'lineage' else cohort_of(seed)[0]),'families':[teams['families'][teams['evaluation'][k]] for k in r['teams']],
                  'learner_side':r['learner_side'],'context_id':r['context_id'],'value':x-y}
                 for seed in seeds for r, x, y in zip(rows[str(seed)][opp], scores[(seed, a, opp)], scores[(seed, b, opp)])]
        iv = family_interval(pairs, seed=2026112581)
        return {k:iv[k] for k in ('mean','lower95','upper95','per_seed')}
    report = {'absolute':{f'{w}|{o}':float(np.mean([v for s in seeds for v in scores[(s, w, o)]])) for w in ('parent','control','teacher') for o in ('heuristic','variant')}}
    for opp in ('heuristic', 'variant'):
        report[opp] = {'teacher_vs_control':contrast('teacher', 'control', opp),'teacher_vs_parent':contrast('teacher', 'parent', opp),
                       'control_vs_parent':contrast('control', 'parent', opp)}
        if len({cohort_of(s)[0] for s in seeds}) >= 3:
            report[opp]['teacher_vs_control_by_cohort'] = contrast('teacher', 'control', opp, unit='cohort')
    g = DESIGN['gates']; need = int(np.ceil(2*len(seeds)/3))
    def gate(opp, rule):
        c = report[opp]['teacher_vs_control']; per = list(c['per_seed'].values())
        return {'gain':c['mean'] >= rule['gain'],'lower95':c['lower95'] > rule['lower95'],
                'consistency':sum(x > 0 for x in per) >= need,'floor':min(per) >= -.05}
    report['screens'] = {'primary':gate('heuristic', g['primary']),'secondary':gate('variant', g['secondary']),
                         'parent':report['heuristic']['teacher_vs_parent']['mean'] > 0}
    report['decision'] = ('reopen teacher development' if all(report['screens']['primary'].values())
                          and all(report['screens']['secondary'].values()) and report['screens']['parent'] else 'keep the teacher line parked')
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4r-evaluation-v1','basis':binding(basis/'run-manifest.json'),'decision':report['decision'],'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('prepare'); c.add_argument('--out', required=True, type=Path)
    for name in ('control', 'teacher'):
        c = sub.add_parser(name); c.add_argument('--basis', required=True, type=Path); c.add_argument('--seed', required=True, type=int)
        c.add_argument('--lineages', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('play'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--seed', required=True, type=int)
    c.add_argument('--lineages', required=True, type=Path); c.add_argument('--arms', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--plays', required=True, type=Path)
    c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        print(prepare(a.out))
    elif a.action in ('control', 'teacher'):
        print(train(a.basis.resolve(), a.seed, a.lineages.resolve(), a.action, a.out))
    elif a.action == 'play':
        print(play(a.basis.resolve(), a.seed, a.lineages.resolve(), a.arms.resolve(), a.out))
    else:
        print(analyze(a.basis.resolve(), a.plays.resolve(), a.out))

if __name__ == '__main__':
    main()
