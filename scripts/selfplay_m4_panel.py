"""Milestone 4 fresh ranking panel for the frozen critics (prepare -> collect x3 -> score)

The critic comparison's selection-gain bound for critic B landed exactly on 0. This panel is the
roadmap's changed-budget resolution: 576 fresh sibling roots on 96 unused training families, decided on
this panel alone, with both critics frozen as fitted.

prepare   96 training families outside the diagnostic's 96 and the comparison's 128; 384 heuristic games
          per ancestry with root targets (opening, middle, endgame) by a fixed digest ordering.
collect   One ancestry: play the games with root capture, select 64 roots per phase, fork 4 siblings x 8 streams,
          and keep every leaf actor.
score     Frozen head, critic A, critic B and the 4-stream rollout on opposite halves; frozen gates.
"""
import argparse
import copy
import gzip
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, rollout_storage  # noqa: E402
from src.doubles.selfplay import public_critic as PC  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal  # noqa: E402
from src.doubles.selfplay.defensive_evidence import fixed_actors  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash  # noqa: E402
import scripts.selfplay_m4_value as V  # noqa: E402
import scripts.selfplay_m4_critic as C  # noqa: E402
from scripts.selfplay_m3_pools import corpus_teams, pool_with  # noqa: E402

FITS = ROOT/'tmp/selfplay-m4-critic-01/fits-02'
DESIGN = {'schema':'m4-ranking-panel-design-v1','families':96,'games':384,'opponent':'heuristic',
          'root_phases':['opening','middle','endgame'],'roots_per_phase':64,'candidates':4,'streams':8,
          'halves':[[0,1,2,3],[4,5,6,7]],'chunk':{'games':64,'continuations':384},
          'critics':'frozen fits-02 critics per ancestry (A inherited value-only, B pooled public features)',
          'primary':{'critic':'B','selection_gain_lower95':0.,'concordance_lower95':.5},
          'engine':'pikapro-0.2.0','final_family_games':0,'budget_minutes':120}
SOURCES = ['scripts/selfplay_m4_panel.py','scripts/selfplay_m4_value.py','scripts/selfplay_m4_critic.py',
           'src/doubles/selfplay/public_critic.py','src/doubles/selfplay/pikapro_env.py','scripts/pikapro_view_bridge.js']


def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, accepted, proposal, corpora = V.assets(open_corpora=True)
    _, vt, _ = V.load(V.ROOT/'tmp/selfplay-m4-value-01/basis'); _, ct, _ = C.load(C.ROOT/'tmp/selfplay-m4-critic-01/basis')
    used = set(vt['families'].values()) | set(ct['families'].values())
    train_rows = corpus_teams(proposal, 'train'); family = {t['semantic_team_id']:t['family_id'] for t in train_rows}
    by_family = {}
    for t in train_rows:
        if t['family_id'] not in used:
            by_family.setdefault(t['family_id'], []).append(t['semantic_team_id'])
    chosen = sorted(by_family, key=lambda f: digest(['m4-panel-family', f]))[:DESIGN['families']]
    ids = [min(by_family[f], key=lambda t: digest(['m4-panel-team', t])) for f in chosen]
    require(len({family[t] for t in ids}) == len(ids) == DESIGN['families'] and not ({family[t] for t in ids} & used),
            'Fresh panel families required')
    rows = {}
    for seed in parent['design']['training_seeds']:
        rs = [r | {'opponent':'heuristic','fold':0} for r in contexts(seed, 'm4-panel', ids, DESIGN['games'])]
        for rank, r in enumerate(sorted(rs, key=lambda r: digest(['m4-panel-root-order', seed, r['context_id']]))):
            r['root_target'] = DESIGN['root_phases'][rank % 3]; r['root_rank'] = rank
        rows[str(seed)] = rs
    write_json(out/'teams.json', {'ids':ids,'families':{t:family[t] for t in ids}})
    write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-ranking-panel-basis-v1','design':DESIGN,'critics':{s:binding(FITS/f'ancestry-{s}'/'run-manifest.json')
                      for s in parent['design']['training_seeds']},'sources':{n:file_hash(ROOT/n) for n in SOURCES},
                      'final_family_games':0,'scope':'training-corpus families only'})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json'); require(m['design'] == DESIGN, 'Panel design changed after freezing')
    return m, archive.strict_json(archive.checked(m['artifacts']['teams.json'])), archive.strict_json(archive.checked(m['artifacts']['rows.json']))


def collect(basis, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter(); timing = {}
    m, teams, rows = load(basis); rows = rows[str(seed)]
    parent, proposal, corpora, work, dex, models, steps = C.context(seed); model = models['learner']
    pool = V.forking_pool(pool_with(work, 'train', teams['ids'], teams['families']), corpora)
    state = {'seed':seed,'count':{},'roots':{},'actors':{}}; leaves = []
    try:
        t0 = time.perf_counter()
        for i in range(0, len(rows), DESIGN['chunk']['games']):
            V.run(pool, models, rows[i:i+DESIGN['chunk']['games']], dex, lambda b: V.RootCapture(b.policy, b, pool, state))
            print(f'{seed} panel games {i+DESIGN["chunk"]["games"]}/{len(rows)} roots={len(state["roots"])}', flush=True)
        timing['games'] = time.perf_counter()-t0
        fpool = pool.adapter.pool; by_id = {r['id']:r for r in rows}; selected = []
        for phase in DESIGN['root_phases']:
            ranked = sorted((r for r in rows if r['root_target'] == phase), key=lambda r: r['root_rank'])
            got = [state['roots'][r['id']] for r in ranked if r['id'] in state['roots']][:DESIGN['roots_per_phase']]
            require(len(got) == DESIGN['roots_per_phase'], f'Too few {phase} roots')
            selected += got
        keep = {r['token'] for r in selected}
        for r in list(state['roots'].values()):
            if r['token'] not in keep:
                fpool.release(r['token'])
        for r, (logp, value) in zip(selected, fixed_actors(model, [state['actors'][r['row_id']] for r in selected]), strict=True):
            r['root_value'] = value; r['menu_size'] = len(logp); r['siblings'] = V.candidates(seed, r, logp, state['actors'][r['row_id']])
        t1 = time.perf_counter(); cont = []
        for r in selected:
            src = by_id[r['row_id']]
            for j in range(DESIGN['streams']):
                battle = V.four('m4-panel-stream', seed, r['row_id'], j)
                policy = [int(digest(['m4-panel-policy', seed, r['row_id'], j, s])[:8], 16) % 2**31 for s in (0, 1)]
                for i, c in enumerate(r['siblings']):
                    cont.append({k:src[k] for k in ('teams','mode','learner_side','permutations','context_id','fold')} |
                        {'id':len(cont),'seed':V.four('m4-panel-key', seed, r['row_id'], i, j),'battle_seed':battle,'policy_seeds':policy,
                         'opponent':'heuristic','m4_root':r['row_id'],'m4_choice':i,'m4_stream':j,'m4_candidate':c['candidate'],
                         'm4_actor_sha256':r['actor_sha256'],'m4_opposing_sha256':r['opposing_actor_sha256'],'ensemble_member':0,
                         'phase':'m4-panel-continuation'})
        require(len({tuple(c['seed']) for c in cont}) == len(cont), 'Continuation key collision')
        records = []
        for i in range(0, len(cont), DESIGN['chunk']['continuations']):
            part = cont[i:i+DESIGN['chunk']['continuations']]
            for row in part:
                fpool.forks[tuple(row['seed'])] = (state['roots'][row['m4_root']]['token'], row['battle_seed'])
            _, games = V.run(pool, models, part, dex, lambda b: V.ForcedRoot(b.policy))
            require(not fpool.forks, 'Unused fork registration')
            for row, g in zip(part, games, strict=True):
                s = row['learner_side']; traj = g['trajectories'][s]
                require(traj[0]['candidate'] == row['m4_candidate'], 'Forced sibling not played')
                leaf = traj[1] if len(traj) > 1 else None
                records.append({'root':row['m4_root'],'choice':row['m4_choice'],'stream':row['m4_stream'],'score':(g['rewards'][s]+1)/2,
                                'root_rejected':bool(traj[0].get('request_correction')),'leaf_terminal':leaf is None,
                                'leaf_value':None if leaf is None else leaf['old_value']})
                leaves.append({'root':row['m4_root'],'choice':row['m4_choice'],'stream':row['m4_stream'],'side':s,
                               'actor':None if leaf is None else leaf['actor']})
            print(f'{seed} panel continuations {i+len(part)}/{len(cont)} {time.perf_counter()-t1:.0f}s', flush=True)
        timing['continuations'] = time.perf_counter()-t1
    finally:
        pool.close()
    for r in selected:
        r.pop('token', None)
    write_json(out/'roots.json', selected)
    (out/'continuations.json.gz').write_bytes(gzip.compress(json.dumps(records).encode(), mtime=0))
    (out/'leaf-actors.json.gz').write_bytes(rollout_storage.dumps(leaves))
    timing['total'] = time.perf_counter()-started; write_json(out/'timing.json', timing)
    return seal(out, {'schema':'m4-ranking-panel-collection-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,
                      'actor_version':parameter_hash(model),'roots':len(selected),'continuations':len(records),
                      'wall_seconds':timing['total'],'final_family_games':0})


def critics(seed, base, device):
    fm = archive.manifest(FITS/f'ancestry-{seed}'/'run-manifest.json')
    state = torch.load(archive.checked(fm['artifacts']['critics.pt']), map_location=device, weights_only=True)
    a = copy.deepcopy(base); a.load_state_dict(state['inherited']); a.eval()
    b = PC.PooledCritic(state['pooled_inputs']).to(device); b.load_state_dict(state['pooled']); b.eval()
    return a, b


def score(basis, runs, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m, teams, rows = load(basis); units = {}
    for seed in sorted(int(s) for s in rows):
        cm = archive.manifest(runs/f'ancestry-{seed}'/'run-manifest.json')
        require(cm['basis']['sha256'] == binding(basis/'run-manifest.json')['sha256'], 'Collection from another basis')
        parent, proposal, corpora, work, dex_doc, models, steps = C.context(seed)
        base = models['learner']; device = next(base.parameters()).device; dex = PC.DexIndex(dex_doc)
        require(parameter_hash(base) == cm['actor_version'], 'Actor changed')
        a, b = critics(seed, base, device)
        roots = archive.strict_json(archive.checked(cm['artifacts']['roots.json']))
        conts = json.loads(gzip.decompress(archive.checked(cm['artifacts']['continuations.json.gz']).read_bytes()))
        leaves = rollout_storage.loads(archive.checked(cm['artifacts']['leaf-actors.json.gz']).read_bytes())
        live = [(c, l) for c, l in zip(conts, leaves, strict=True) if not c['leaf_terminal']]
        require(all((c['root'], c['choice'], c['stream']) == (l['root'], l['choice'], l['stream']) and l['actor'] is not None for c, l in live),
                'Leaf actor alignment')
        pa = C.values(a, C.encoded(base, [l['actor'] for _, l in live]), device)
        pb = PC.predict(b, np.stack([PC.vector(l['actor'], l['side'], dex, V.category(l['actor'])) for _, l in live]), str(device))
        frozen = C.values(base, C.encoded(base, [l['actor'] for _, l in live[:64]]), device)
        require(np.allclose(frozen, [(c['leaf_value']+1)/2 for c, _ in live[:64]], atol=1e-5), 'Frozen head not reproduced')
        est = {}
        for (c, _), x, y in zip(live, pa, pb, strict=True):
            est[(c['root'], c['choice'], c['stream'])] = {'a':float(x),'b':float(y),'frozen':(c['leaf_value']+1)/2}
        by_id = {r['id']:r for r in rows[str(seed)]}; table = {}
        for c in conts:
            table[(c['root'], c['choice'], c['stream'])] = c
        for r in roots:
            src = by_id[r['row_id']]; n = len(r['siblings'])
            if any(table[(r['row_id'], i, j)]['root_rejected'] for i in range(n) for j in range(DESIGN['streams'])):
                units.setdefault('excluded', []).append(r['row_id']); continue
            rec = {'ancestry':seed,'families':[teams['families'][teams['ids'][k]] for k in src['teams']],
                   'learner_side':src['learner_side'],'context_id':src['context_id']}
            def leaf(i, j, k):
                c = table[(r['row_id'], i, j)]
                return c['score'] if c['leaf_terminal'] or k == 'rollout' else est[(r['row_id'], i, j)][k]
            gains, concs = {}, {}
            for ha, hb in (DESIGN['halves'], DESIGN['halves'][::-1]):
                label = [np.mean([table[(r['row_id'], i, j)]['score'] for j in hb]) for i in range(n)]
                pairs = [(i, h) for i in range(n) for h in range(i+1, n) if label[i] != label[h]]
                for k in ('frozen','a','b','rollout'):
                    e = [np.mean([leaf(i, j, k) for j in ha]) for i in range(n)]
                    pick = max(range(n), key=lambda i: (round(e[i], 12), -i)); gains.setdefault(k, []).append(label[pick]-label[0])
                    if pairs:
                        concs.setdefault(k, []).append(np.mean([1. if (e[i]-e[h])*(label[i]-label[h]) > 0 else .5 if e[i] == e[h] else 0.
                                                                for i, h in pairs]))
            for k, v in gains.items():
                units.setdefault('gain_'+k, []).append(V.unit(rec, float(np.mean(v))))
            for k, v in concs.items():
                units.setdefault('conc_'+k, []).append(V.unit(rec, float(np.mean(v))))
            units.setdefault('gain_b_minus_a', []).append(V.unit(rec, float(np.mean(gains['b'])-np.mean(gains['a']))))
            units.setdefault('by_phase', []).append({'phase':r['phase'],'ancestry':seed,**{k:float(np.mean(v)) for k, v in gains.items()}})
    report = {k:V.interval(v, 2026112531) for k, v in units.items() if k not in ('excluded','by_phase')}
    report['excluded_rejected_roots'] = len(units.get('excluded', []))
    report['by_phase'] = {p:{k:float(np.mean([u[k] for u in units['by_phase'] if u['phase'] == p])) for k in ('frozen','a','b','rollout')} |
                         {'roots':sum(u['phase'] == p for u in units['by_phase'])} for p in DESIGN['root_phases']}
    g = DESIGN['primary']
    report['screens'] = {'selection_gain':report['gain_b']['lower95'] > g['selection_gain_lower95'],
                         'concordance':report['conc_b']['lower95'] > g['concordance_lower95']}
    report['decision'] = ('critic B has the diagnostic gain: it earns the matched PPO play test' if all(report['screens'].values())
                          else 'critic B misses on the fresh panel: park the value line')
    report['wall_seconds'] = time.perf_counter()-started
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-ranking-panel-report-v1','basis':binding(basis/'run-manifest.json'),'decision':report['decision'],
                      'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('prepare'); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('collect'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('score'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--runs', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        print(prepare(a.out))
    elif a.action == 'collect':
        print(collect(a.basis.resolve(), a.ancestry, a.out))
    else:
        print(score(a.basis.resolve(), a.runs.resolve(), a.out))


if __name__ == '__main__':
    main()
