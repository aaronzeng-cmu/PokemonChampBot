"""Milestone 4 diagnostic: is the frozen P3BS critic a usable value estimate? (prepare -> collect x3 -> analyze)

prepare   Freeze the design: 96 fresh training-corpus families (none in the historical 32 or the
          milestone 3 pool) in four 24-family folds, game rows per ancestry, root targets and gates.
collect   One ancestry on Pikapro. Part A plays 768 games of the frozen P3BS final (384 against the
          original heuristic, 384 against itself) with both teams from one fold and records every learner
          decision. During heuristic games it snapshots one scheduled simultaneous move root per game.
          Part B forks 96 selected roots, plays up to four sibling joint actions from each root, and
          continues each sibling in eight independently seeded streams to the end.
analyze   Brier error on terminal outcomes by phase for the frozen critic and a fold-held-out public-state
          baseline, then sibling-action ranking on opposite continuation halves, then the frozen decision.
"""
import argparse
from dataclasses import replace
import gzip
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.defensive_evidence import fixed_actors  # noqa: E402
from src.doubles.selfplay.defensive_pilot import store_games  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import PikaproReferencePool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.protect_branches import family_interval  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.tactical_learning import TacticalCollector  # noqa: E402
from src.doubles.selfplay.tactical_protocol import TacticalPool  # noqa: E402
from scripts.selfplay_m3_pools import PLAN, corpus_teams, pool_with, typeless  # noqa: E402

M3_BASIS = ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json'
M3_EVALUATION = ROOT/'tmp/selfplay-m3-pools-01/evaluation-02'
PHASES = ('preview', 'replacement', 'opening', 'middle', 'endgame')
DESIGN = {'schema':'m4-value-diagnostic-design-v1','families':96,'folds':4,'games_per_fold':192,
          'opponents':'heuristic in cycles 0-3, frozen self (current) in cycles 4-7 of each fold',
          'phases':list(PHASES),'opening_max_turn':2,'endgame_max_remaining':4,
          'root_phases':['opening','middle','endgame'],'roots_per_phase':32,'candidates':4,'streams':8,
          'halves':[[0,1,2,3],[4,5,6,7]],'chunk':{'games':64,'continuations':384},
          'baseline':{'model':'logistic regression per phase on soft terminal scores, fitted on the other three folds',
                      'features':['own_alive','foe_alive','own_hp','foe_hp','turn','open_sheets','side'],'l2':1.0},
          'critic':'P3BS final value v at the decision; win probability (v+1)/2 (gamma 1)',
          'gates':{'ranking':{'concordance_lower95':.5,'selection_gain_lower95':0.,
                              'baseline_better_lower95':0.},
                   'brier':{'overall_upper95':0.,'phase_lower95':0.}},
          'engine':'pikapro-0.2.0','final_family_games':0,'budget_minutes':120}
SOURCES = ['scripts/selfplay_m4_value.py','src/doubles/selfplay/pikapro_env.py','scripts/pikapro_view_bridge.js',
           'scripts/selfplay_m3_pools.py']


# ---------------------------------------------------------------- public state and phases

def features(actor, side):
    """Material and tempo from the acting player's own view (own exact HP, foe public HP)."""
    o = actor['observation']; turn, ots = int(o['field'][0]), int(o['field'][1])
    if actor['phase'] == 'preview':
        return {'own_alive':4,'foe_alive':4,'own_hp':4.,'foe_hp':4.,'turn':0,'open_sheets':ots,'side':side}
    brought = [r for r in o['own'] if r[8] == 1]
    require(len(brought) == 4, 'Four brought members expected after preview')
    own_alive = sum(1 for r in brought if r[6] > 0)
    own_hp = sum(r[6]/r[7] for r in brought if r[7] > 0)
    standing = [r for r in o['foe'] if r[5] != 1]
    foe_alive = 4 - sum(1 for r in o['foe'] if r[5] == 1)
    foe_hp = sum(r[2]/100 if r[2] >= 0 else 1. for r in standing) + max(0, 4-len(o['foe']))
    return {'own_alive':own_alive,'foe_alive':foe_alive,'own_hp':own_hp,'foe_hp':foe_hp,'turn':turn,
            'open_sheets':ots,'side':side}


def category(actor, f=None):
    if actor['phase'] == 'preview':
        return 'preview'
    if actor['phase'] != 'move':
        return 'replacement'
    f = f or features(actor, 0)
    if f['turn'] <= DESIGN['opening_max_turn']:
        return 'opening'
    if f['own_alive']+f['foe_alive'] <= DESIGN['endgame_max_remaining']:
        return 'endgame'
    return 'middle'


def design_matrix(rows, phase):
    if phase == 'preview':
        return np.array([[1., r['open_sheets'], r['side']] for r in rows])
    return np.array([[1., r['own_alive']/4, r['foe_alive']/4, r['own_hp']/4, r['foe_hp']/4, min(r['turn'], 20)/10,
                      r['open_sheets'], r['side']] for r in rows])


def logistic(x, y, l2):
    """Penalized Newton fit on soft labels (intercept unpenalized)."""
    w = np.zeros(x.shape[1]); pen = np.full(x.shape[1], l2); pen[0] = 0.
    for _ in range(50):
        p = 1/(1+np.exp(-np.clip(x@w, -30, 30)))
        g = x.T@(p-y) + pen*w
        h = (x*(p*(1-p))[:, None]).T@x + np.diag(pen) + 1e-9*np.eye(x.shape[1])
        step = np.linalg.solve(h, g); w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def predict(w, x):
    return 1/(1+np.exp(-np.clip(x@w, -30, 30)))


# ---------------------------------------------------------------- prepare

def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    m3 = archive.manifest(M3_BASIS); m3_teams = archive.strict_json(archive.checked(m3['artifacts']['teams.json']))
    train_rows = corpus_teams(proposal, 'train')
    family = {t['semantic_team_id']:t['family_id'] for t in train_rows}
    used = {family[t] for t in m3_teams['candidate']}
    by_family = {}
    for t in train_rows:
        if t['family_id'] not in used:
            by_family.setdefault(t['family_id'], []).append(t['semantic_team_id'])
    chosen = sorted(by_family, key=lambda f: digest(['m4-value-family', f]))[:DESIGN['families']]
    ids = [min(by_family[f], key=lambda t: digest(['m4-value-team', t])) for f in chosen]
    k = DESIGN['families']//DESIGN['folds']
    folds = [ids[i*k:(i+1)*k] for i in range(DESIGN['folds'])]
    require(len({family[t] for t in ids}) == len(ids) == DESIGN['families'] and not ({family[t] for t in ids} & used),
            'Fresh distinct training families required')
    rows = {}
    for seed in parent['design']['training_seeds']:
        out_rows = []
        for f, fold in enumerate(folds):
            for r in contexts(seed, f'm4-value-fold{f}', fold, DESIGN['games_per_fold']):
                cycle = r['id']//k
                r = r | {'teams':[t + f*k for t in r['teams']],'fold':f,
                         'opponent':'heuristic' if cycle < 4 else 'current','id':len(out_rows)}
                out_rows.append(r)
        heuristic = sorted((r for r in out_rows if r['opponent'] == 'heuristic'), key=lambda r: digest(['m4-root-order', seed, r['context_id']]))
        for rank, r in enumerate(heuristic):
            r['root_target'] = DESIGN['root_phases'][rank % 3]; r['root_rank'] = rank
        rows[str(seed)] = out_rows
    write_json(out/'teams.json', {'ids':ids,'folds':folds,'families':{t:family[t] for t in ids}})
    write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-value-diagnostic-basis-v1','design':DESIGN,'plan':binding(PLAN),
                      'm3_basis':binding(M3_BASIS),'sources':{n:file_hash(ROOT/n) for n in SOURCES},
                      'final_family_games':0,'scope':'training-corpus families only'})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json')
    require(m['design'] == DESIGN, 'Milestone 4 value design changed after freezing')
    teams = archive.strict_json(archive.checked(m['artifacts']['teams.json']))
    rows = archive.strict_json(archive.checked(m['artifacts']['rows.json']))
    return m, teams, rows


# ---------------------------------------------------------------- forked Pikapro pool

class ForkingPool(PikaproReferencePool):
    """Pikapro pool that can start a scheduled row from a stored snapshot instead of a fresh battle."""

    def __init__(self, engine_root):
        super().__init__(engine_root); self.snapshots, self.forks = {}, {}

    def release(self, token):
        snap = self.snapshots.pop(token, None)
        if snap is not None:
            self.bridge.call({'op':'close','id':snap.gid})

    def call(self, op):
        if op['op'] == 'reset' and tuple(op['seed']) in self.forks:
            token, seed = self.forks.pop(tuple(op['seed']))
            require(op['id'] not in self.games, 'Environment id already exists')
            game = self.snapshots[token].snapshot(op['id'], seed=seed)
            self.games[op['id']] = game
            return {'views':game.views()}
        return super().call(op)


def forking_pool(m, corpora):
    pool = TacticalPool(m, binding(PLAN), corpora, purpose='train', optimized=True)
    build = json.loads(Path(m['build']['path']).read_text())
    pool.adapter.pool.close(); pool.adapter.pool = ForkingPool(build['engine_root']); pool.engine = 'pikapro-0.2.0'
    return pool


class Delegate:
    def __init__(self, inner):
        self.inner = inner

    def __getattr__(self, name):
        return getattr(self.inner, name)


class RootCapture(Delegate):
    """Reservoir-sample one qualifying simultaneous move root per targeted game (state known at the root only)."""

    def __init__(self, inner, batch, pool, state):
        super().__init__(inner); self.batch, self.pool, self.state = batch, pool, state

    def select_many(self, requests):
        fpool = self.pool.adapter.pool; marks = []
        sessions = {s.spec['id']:s for s in self.batch.sessions.values()}
        for key, actor in requests:
            rid, side = key; session = sessions[rid]; row = session.spec
            if 'root_target' not in row or side != row['learner_side']:
                continue
            other = session.views[1-side]; js = actor.as_json()
            if not (actor.phase == 'move' and len(actor.pairs) >= 2 and session.held == [None, None]
                    and other.action_count and other.actor.phase == 'move' and category(js) == row['root_target']):
                continue
            k = self.state['count'].get(rid, 0)+1; self.state['count'][rid] = k
            if int(digest(['m4-reservoir', self.state['seed'], rid, k])[:15], 16)/16**15*k < 1:
                game = fpool.games[self.pool.adapter.ids[session.index]]
                token = f'root-{self.state["seed"]}-{rid}-{k}'
                fpool.snapshots[token] = game.snapshot(token)
                if rid in self.state['roots']:
                    fpool.release(self.state['roots'][rid]['token'])
                self.state['roots'][rid] = {'row_id':rid,'token':token,'ordinal':k,'boundary':len(session.history),
                    'phase':row['root_target'],'turn':int(js['observation']['field'][0]),'actor_sha256':digest(js),
                    'opposing_actor_sha256':digest(other.actor.as_json())}
                self.state['actors'][rid] = actor; marks.append((key, rid))
        result = self.inner.select_many(requests)
        for key, rid in marks:
            self.state['roots'][rid]['sampled'] = result[key].candidate
        return result


class ForcedRoot(Delegate):
    """At a forked root the learner plays the scheduled sibling; every other decision is ordinary."""

    def __init__(self, inner):
        super().__init__(inner); self.seen = set()

    def select_many(self, requests):
        result = self.inner.select_many(requests)
        for key, actor in requests:
            rid, side = key; row = self.inner.specs[rid]
            if (rid, side) in self.seen:
                continue
            self.seen.add((rid, side))
            if side == row['learner_side']:
                require(digest(actor.as_json()) == row['m4_actor_sha256'], 'Forked root learner view changed')
                result[key] = replace(result[key], candidate=row['m4_candidate'])
            else:
                require(digest(actor.as_json()) == row['m4_opposing_sha256'], 'Forked root opposing view changed')
        return result


def run(pool, models, rows, dex, wrap):
    batch = TacticalCollector(pool, pool.ids, models, rows, dex=dex)
    batch.policy = wrap(batch)
    return batch, batch.finish(float('inf'))


def decision_records(seed, rows, games, families, ids):
    out = []
    for r, g in zip(rows, games, strict=True):
        s = r['learner_side']; score = (g['rewards'][s]+1)/2
        for t in g['trajectories'][s]:
            f = features(t['actor'], s)
            out.append({'ancestry':seed,'row':r['id'],'context_id':r['context_id'],'fold':r['fold'],'opponent':r['opponent'],
                        'families':[families[ids[k]] for k in r['teams']],'learner_side':s,'boundary':t['boundary'],
                        'phase':category(t['actor'], f),'value':t['old_value'],'correction':bool(t.get('request_correction')),
                        'score':score,'features':f})
    return out


def candidates(seed, root, logp, actor):
    chosen = [root['sampled']]
    best = int(np.argmax(logp))
    if best not in chosen:
        chosen.append(best)
    rng = np.random.default_rng(int(digest(['m4-siblings', seed, root['row_id']])[:15], 16))
    keys = logp + rng.gumbel(size=len(logp))
    for i in np.argsort(-keys, kind='stable'):
        if len(chosen) >= DESIGN['candidates']:
            break
        if int(i) not in chosen:
            chosen.append(int(i))
    return [{'candidate':c,'codes':actor.pairs[c].tolist(),'parent_logp':float(logp[c])} for c in chosen]


def four(*key):
    rng = random.Random(int(digest(list(key)), 16))
    return [rng.randrange(65536) for _ in range(4)]


def collect(basis, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter(); timing = {}
    m, teams, rows = load(basis); rows = rows[str(seed)]
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    plan = archive.manifest(PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    work = pool_with(work, 'train', teams['ids'], teams['families'])
    dex = archive.strict_json(archive.checked(proposal['dex']))
    models, _, steps = stage_models(parent, accepted, seed, 'final'); typeless(models)
    model = models['learner']
    pool = forking_pool(work, corpora)
    state = {'seed':seed,'count':{},'roots':{},'actors':{}}; decisions = []
    try:
        t0 = time.perf_counter(); g = DESIGN['chunk']['games']
        for i in range(0, len(rows), g):
            part = rows[i:i+g]; chunk = out/'games'/f'chunk-{i:04}'; chunk.mkdir(parents=True)
            batch, games = run(pool, models, part, dex, lambda b: RootCapture(b.policy, b, pool, state))
            store_games(chunk, batch, games)
            decisions.extend(decision_records(seed, part, games, teams['families'], teams['ids']))
            print(f'{seed} part A {i+len(part)}/{len(rows)} roots={len(state["roots"])} {time.perf_counter()-t0:.0f}s', flush=True)
        timing['part_a'] = time.perf_counter()-t0
        fpool = pool.adapter.pool; by_id = {r['id']:r for r in rows}
        selected = []
        for phase in DESIGN['root_phases']:
            ranked = sorted((r for r in rows if r.get('root_target') == phase), key=lambda r: r['root_rank'])
            selected += [state['roots'][r['id']] for r in ranked if r['id'] in state['roots']][:DESIGN['roots_per_phase']]
        keep = {r['token'] for r in selected}
        for r in list(state['roots'].values()):
            if r['token'] not in keep:
                fpool.release(r['token'])
        outputs = fixed_actors(model, [state['actors'][r['row_id']] for r in selected])
        for r, (logp, value) in zip(selected, outputs, strict=True):
            r['root_value'] = value; r['menu_size'] = len(logp)
            r['siblings'] = candidates(seed, r, logp, state['actors'][r['row_id']])
        t1 = time.perf_counter(); cont_rows = []
        for r in selected:
            src = by_id[r['row_id']]
            for j in range(DESIGN['streams']):
                battle = four('m4-stream', seed, r['row_id'], j)
                policy = [int(digest(['m4-policy', seed, r['row_id'], j, s])[:8], 16) % 2**31 for s in (0, 1)]
                for i, c in enumerate(r['siblings']):
                    cont_rows.append({k:src[k] for k in ('teams','mode','learner_side','permutations','context_id','fold')} |
                        {'id':len(cont_rows),'seed':four('m4-key', seed, r['row_id'], i, j),'battle_seed':battle,
                         'policy_seeds':policy,'opponent':'heuristic','m4_root':r['row_id'],'m4_choice':i,'m4_stream':j,
                         'm4_candidate':c['candidate'],'m4_actor_sha256':r['actor_sha256'],
                         'm4_opposing_sha256':r['opposing_actor_sha256'],'ensemble_member':0,'phase':'m4-continuation'})
        require(len({tuple(c['seed']) for c in cont_rows}) == len(cont_rows), 'Continuation key collision')
        continuations = []; c = DESIGN['chunk']['continuations']
        for i in range(0, len(cont_rows), c):
            part = cont_rows[i:i+c]
            for row in part:
                fpool.forks[tuple(row['seed'])] = (state['roots'][row['m4_root']]['token'], row['battle_seed'])
            batch, games = run(pool, models, part, dex, lambda b: ForcedRoot(b.policy))
            require(not fpool.forks, 'Unused fork registration')
            for row, game in zip(part, games, strict=True):
                s = row['learner_side']; traj = game['trajectories'][s]
                require(traj[0]['candidate'] == row['m4_candidate'], 'Forced sibling not played')
                leaf = traj[1] if len(traj) > 1 else None
                continuations.append({'root':row['m4_root'],'choice':row['m4_choice'],'stream':row['m4_stream'],
                    'score':(game['rewards'][s]+1)/2,'boundaries':game['boundaries'],
                    'root_rejected':bool(traj[0].get('request_correction')),'leaf_terminal':leaf is None,
                    'leaf_value':None if leaf is None else leaf['old_value'],
                    'leaf_features':None if leaf is None else features(leaf['actor'], s),
                    'leaf_phase':None if leaf is None else category(leaf['actor'])})
            print(f'{seed} part B {i+len(part)}/{len(cont_rows)} {time.perf_counter()-t1:.0f}s', flush=True)
        timing['part_b'] = time.perf_counter()-t1
    finally:
        pool.close()
    for r in selected:
        r.pop('token', None)
    write_json(out/'roots.json', selected)
    (out/'decisions.json.gz').write_bytes(gzip.compress(json.dumps(decisions).encode()))
    (out/'continuations.json.gz').write_bytes(gzip.compress(json.dumps(continuations).encode()))
    timing['total'] = time.perf_counter()-started
    write_json(out/'timing.json', timing)
    return seal(out, {'schema':'m4-value-collection-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,
                      'parent_steps':steps,'games':len(rows),'decisions':len(decisions),'roots':len(selected),
                      'continuations':len(continuations),'wall_seconds':timing['total'],'final_family_games':0})


# ---------------------------------------------------------------- analyze

def interval(units, seed):
    iv = family_interval(units, seed=seed)
    return {k:iv[k] for k in ('mean','lower95','upper95','per_seed')} | {'units':len(units)}


def unit(rec, value):
    return {'seed':rec['ancestry'],'families':rec['families'],'learner_side':rec['learner_side'],
            'context_id':rec['context_id'],'value':value}


def crossfit(decisions, l2):
    """Out-of-fold baseline and recalibrated-critic probabilities for every decision."""
    folds = sorted({d['fold'] for d in decisions}); models = {}
    for phase in PHASES:
        for f in folds:
            fit = [d for d in decisions if d['phase'] == phase and d['fold'] != f]
            y = np.array([d['score'] for d in fit])
            models[(phase, f)] = (logistic(design_matrix([d['features'] for d in fit], phase), y, l2),
                                  logistic(np.array([[1., d['value']] for d in fit]), y, l2), float(y.mean()))
    for d in decisions:
        base, cal, rate = models[(d['phase'], d['fold'])]
        d['p_baseline'] = float(predict(base, design_matrix([d['features']], d['phase']))[0])
        d['p_recalibrated'] = float(predict(cal, np.array([[1., d['value']]]))[0])
        d['p_rate'] = rate
        d['p_critic'] = min(1., max(0., (d['value']+1)/2))
    return models


def brier_tables(decisions, seed):
    out = {}
    groups = {'all':decisions} | {p:[d for d in decisions if d['phase'] == p] for p in PHASES}
    for name, part in groups.items():
        games = {}
        for d in part:
            games.setdefault((d['ancestry'], d['row']), []).append(d)
        diff = [unit(ds[0], float(np.mean([(x['p_critic']-x['score'])**2-(x['p_baseline']-x['score'])**2 for x in ds])))
                for ds in games.values()]
        row = {'decisions':len(part),'games':len(games)}
        for k in ('critic','baseline','recalibrated','rate'):
            row[k] = float(np.mean([(d['p_'+k]-d['score'])**2 for d in part])) if part else None
        row['critic_minus_baseline'] = interval(diff, seed) if diff else None
        out[name] = row
    return out


def ranking(roots, conts, models, seed_base):
    by_root = {}
    for c in conts:
        by_root.setdefault((c['ancestry'], c['root']), []).append(c)
    units = {k:[] for k in ('gain_critic','gain_baseline','gain_rollout','conc_critic','conc_baseline','conc_rollout',
                            'gain_critic_minus_baseline','conc_baseline_minus_critic')}
    excluded, by_phase = 0, {}
    def leaf_p(c, estimator, fold):
        if c['leaf_terminal']:
            return c['score']
        if estimator == 'critic':
            return min(1., max(0., (c['leaf_value']+1)/2))
        w = models[(c['leaf_phase'], fold)][0]
        return float(predict(w, design_matrix([c['leaf_features']], c['leaf_phase']))[0])
    for r in roots:
        cs = by_root[(r['ancestry'], r['row_id'])]
        if any(c['root_rejected'] for c in cs):
            excluded += 1; continue
        n = len(r['siblings']); table = {}
        for c in cs:
            table[(c['choice'], c['stream'])] = c
        result = {k:[] for k in ('critic','baseline','rollout')}; concord = {k:[] for k in result}
        for a, b in (DESIGN['halves'], DESIGN['halves'][::-1]):
            label = [np.mean([table[(i, j)]['score'] for j in b]) for i in range(n)]
            est = {'critic':[np.mean([leaf_p(table[(i, j)], 'critic', r['fold']) for j in a]) for i in range(n)],
                   'baseline':[np.mean([leaf_p(table[(i, j)], 'baseline', r['fold']) for j in a]) for i in range(n)],
                   'rollout':[np.mean([table[(i, j)]['score'] for j in a]) for i in range(n)]}
            for k, e in est.items():
                pick = max(range(n), key=lambda i: (round(e[i], 12), -i))
                result[k].append(label[pick]-label[0])
                pairs = [(i, h) for i in range(n) for h in range(i+1, n) if label[i] != label[h]]
                if pairs:
                    concord[k].append(np.mean([1. if (e[i]-e[h])*(label[i]-label[h]) > 0 else .5 if e[i] == e[h] else 0.
                                               for i, h in pairs]))
        rec = {'ancestry':r['ancestry'],'families':r['families'],'learner_side':r['learner_side'],'context_id':r['context_id']}
        g = {k:float(np.mean(v)) for k, v in result.items()}
        for k in ('critic','baseline','rollout'):
            units['gain_'+k].append(unit(rec, g[k]))
        units['gain_critic_minus_baseline'].append(unit(rec, g['critic']-g['baseline']))
        if concord['critic']:
            cc = {k:float(np.mean(v)) for k, v in concord.items()}
            for k in ('critic','baseline','rollout'):
                units['conc_'+k].append(unit(rec, cc[k]))
            units['conc_baseline_minus_critic'].append(unit(rec, cc['baseline']-cc['critic']))
        by_phase.setdefault(r['phase'], []).append(g | {'conc_critic':float(np.mean(concord['critic'])) if concord['critic'] else None})
    report = {k:interval(v, seed_base) for k, v in units.items()}
    report['excluded_rejected_roots'] = excluded
    report['by_phase'] = {p:{'roots':len(v),'gain_critic':float(np.mean([x['critic'] for x in v])),
                             'gain_baseline':float(np.mean([x['baseline'] for x in v])),
                             'gain_rollout':float(np.mean([x['rollout'] for x in v])),
                             'conc_critic':float(np.mean([x['conc_critic'] for x in v if x['conc_critic'] is not None]))}
                          for p, v in sorted(by_phase.items())}
    return report


def development_check(models_all, l2):
    """Descriptive: the same frozen critic and baseline on milestone 3's stored parent games (development families,
    pinned reference). The baseline is refitted on all milestone 4 decisions; no new games."""
    m3 = archive.manifest(M3_BASIS); teams = archive.strict_json(archive.checked(m3['artifacts']['teams.json']))
    rows = archive.strict_json(archive.checked(m3['artifacts']['rows.json'])); out = []
    for seed, panel in rows.items():
        folder = M3_EVALUATION/'primary'/f'parent-{seed}'
        for i in range(0, len(panel['primary']), 32):
            for r in panel['primary'][i:i+32]:
                g = json.loads(gzip.decompress((folder/f'games-{i:04}'/'games'/f'game-{r["id"]}.json.gz').read_bytes()))['payload']
                s = r['learner_side']; score = (g['rewards'][s]+1)/2
                for t in g['trajectories'][s]:
                    f = features(t['actor'], s)
                    out.append({'ancestry':int(seed),'row':r['id'],'context_id':r['context_id'],'learner_side':s,
                                'families':[teams['families'][teams['evaluation'][x]] for x in r['teams']],
                                'phase':category(t['actor'], f),'value':t['old_value'],'score':score,'features':f})
    for d in out:
        w = models_all[d['phase']]
        d['p_baseline'] = float(predict(w, design_matrix([d['features']], d['phase']))[0])
        d['p_critic'] = min(1., max(0., (d['value']+1)/2)); d['p_recalibrated'] = d['p_rate'] = float('nan')
    return out


def analyze(basis, runs, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m, teams, rows = load(basis); decisions, roots, conts, manifests = [], [], [], {}
    for seed in sorted(int(s) for s in rows):
        run_m = archive.manifest(runs/f'ancestry-{seed}'/'run-manifest.json'); manifests[seed] = binding(runs/f'ancestry-{seed}'/'run-manifest.json')
        require(run_m['basis']['sha256'] == binding(basis/'run-manifest.json')['sha256'], 'Collection from another basis')
        decisions += json.loads(gzip.decompress(archive.checked(run_m['artifacts']['decisions.json.gz']).read_bytes()))
        by_id = {r['id']:r for r in rows[str(seed)]}
        for r in archive.strict_json(archive.checked(run_m['artifacts']['roots.json'])):
            src = by_id[r['row_id']]
            roots.append(r | {'ancestry':seed,'fold':src['fold'],'learner_side':src['learner_side'],'context_id':src['context_id'],
                              'families':[teams['families'][teams['ids'][k]] for k in src['teams']]})
        conts += [c | {'ancestry':seed} for c in json.loads(gzip.decompress(
            archive.checked(run_m['artifacts']['continuations.json.gz']).read_bytes()))]
    l2 = DESIGN['baseline']['l2']; models = crossfit(decisions, l2)
    report = {'counts':{'decisions':len(decisions),'games':len({(d['ancestry'], d['row']) for d in decisions}),
                        'roots':len(roots),'continuations':len(conts),
                        'phases':{p:sum(d['phase'] == p for d in decisions) for p in PHASES},
                        'leaf_terminal':sum(c['leaf_terminal'] for c in conts)}}
    report['brier'] = brier_tables(decisions, 2026112511)
    report['brier_by_opponent'] = {o:brier_tables([d for d in decisions if d['opponent'] == o], 2026112512)
                                   for o in ('heuristic','current')}
    report['ranking'] = ranking(roots, conts, models, 2026112513)
    full = {p:logistic(design_matrix([d['features'] for d in decisions if d['phase'] == p], p),
                       np.array([d['score'] for d in decisions if d['phase'] == p]), l2) for p in PHASES}
    dev = development_check(full, l2)
    report['development_check'] = {k:{x:v[x] for x in ('decisions','games','critic','baseline','critic_minus_baseline')}
                                   for k, v in brier_tables(dev, 2026112514).items()}
    gr, gb = DESIGN['gates']['ranking'], DESIGN['gates']['brier']; rk, br = report['ranking'], report['brier']
    screens = {'concordance':rk['conc_critic']['lower95'] > gr['concordance_lower95'],
               'selection_gain':rk['gain_critic']['lower95'] > gr['selection_gain_lower95'],
               'baseline_not_better':not rk['conc_baseline_minus_critic']['lower95'] > gr['baseline_better_lower95'],
               'brier_overall':br['all']['critic_minus_baseline']['upper95'] < gb['overall_upper95'],
               'brier_no_phase_worse':all(br[p]['critic_minus_baseline'] is None or not br[p]['critic_minus_baseline']['lower95'] > gb['phase_lower95']
                                          for p in PHASES)}
    ranking_ok = screens['concordance'] and screens['selection_gain'] and screens['baseline_not_better']
    brier_ok = screens['brier_overall'] and screens['brier_no_phase_worse']
    report['screens'] = screens
    report['decision'] = ('value adequate: persistent policy errors branch' if ranking_ok and brier_ok else
                          'ranking adequate, calibration miss recorded: persistent policy errors branch' if ranking_ok else
                          'ranking weak: pooled public-feature critic versus inherited head, actor fixed')
    report['wall_seconds'] = time.perf_counter()-started
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-value-diagnostic-report-v1','basis':binding(basis/'run-manifest.json'),'collections':manifests,
                      'decision':report['decision'],'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('prepare'); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('collect'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int)
    c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--runs', required=True, type=Path)
    c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        print(prepare(a.out))
    elif a.action == 'collect':
        print(collect(a.basis.resolve(), a.ancestry, a.out))
    else:
        print(analyze(a.basis.resolve(), a.runs.resolve(), a.out))


if __name__ == '__main__':
    main()
