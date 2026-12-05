"""Milestone 4 critic comparison with the actor fixed (prepare -> collect x3 + replay x3 -> fit x3 -> analyze)

prepare   Freeze the design: the 128 milestone 3 training families (disjoint from the value diagnostic's 96),
          16 validation families, 2,048 rows per ancestry (half original heuristic, half frozen self).
collect   One ancestry: the frozen P3BS final plays its rows on Pikapro; full games are stored.
replay    One ancestry: rerun the value diagnostic's collection exactly, keeping each continuation's leaf actor.
          Its decision and continuation records must be byte-identical to the stored diagnostic.
fit       One ancestry: critic A (a copy of the inherited network, value loss only, every parameter) and
          critic B (pooled public features) on the same samples; small fixed learning-rate grids chosen on
          validation families; predictions for every diagnostic decision and leaf.
analyze   Brier by phase and sibling ranking for the frozen critic, the material baseline, A and B; frozen gates.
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
from src.doubles.selfplay.competence_assets import stage_models  # noqa: E402
from src.doubles.selfplay.defensive_pilot import collect as play, store_games  # noqa: E402
from src.doubles.selfplay.diverse_coordinates import canonical  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.pikapro_env import pikapro_tactical_pool  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import collate, from_json, parameter_hash  # noqa: E402
from src.doubles.selfplay.tactical_features import encode  # noqa: E402
import scripts.selfplay_m4_value as V  # noqa: E402
from scripts.selfplay_m3_pools import PLAN, pool_with, typeless  # noqa: E402

M4_BASIS = ROOT/'tmp/selfplay-m4-value-01/basis'
M4_RUNS = ROOT/'tmp/selfplay-m4-value-01/runs'
MICROBATCH = 32  # Execution detail only: gradient accumulation within the CUDA cap; the step is the frozen 128-sample mean.
DESIGN = {'schema':'m4-critic-comparison-design-v1','families':128,'validation_families':16,'games':2048,
          'opponents':'heuristic in cycles 0-7, frozen self (current) in cycles 8-15',
          'samples':'learner decisions in every game and both sides of self-play games; Monte Carlo terminal score (gamma 1)',
          'inherited':{'init':'P3BS final learner network','trainable':'every parameter','loss':'Brier on (v+1)/2',
                       'lr_grid':[3e-5,1e-4,3e-4],'batch':128,'epochs':12,'patience':3,'clip':1.0,
                       'selection':'best validation Brier over epochs, the unchanged start included (epoch -1)'},
          'pooled':{'model':'PooledCritic 2x256 GELU, dropout 0.1','loss':'Brier','lr_grid':[3e-4,1e-3],'batch':512,
                    'epochs':60,'patience':8,'weight_decay':1e-4},
          'evaluation':'value diagnostic decisions (2,304 games, 96 families) and its 9,216 continuation leaves',
          'gates':{'b_over_a_brier_upper95':0.,'diagnostic_gain':{'brier_vs_frozen_upper95':0.,'concordance_lower95':.5,
                                                                    'selection_gain_lower95':0.}},
          'engine':'pikapro-0.2.0','final_family_games':0,'budget_minutes':120}
SOURCES = ['scripts/selfplay_m4_critic.py','src/doubles/selfplay/public_critic.py','scripts/selfplay_m4_value.py',
           'src/doubles/selfplay/pikapro_env.py','scripts/pikapro_view_bridge.js']


def prepare(out):
    out = fresh_output(out); out.mkdir(parents=True)
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    m3 = archive.manifest(V.M3_BASIS); t3 = archive.strict_json(archive.checked(m3['artifacts']['teams.json']))
    _, vt, _ = V.load(M4_BASIS)
    ids = list(t3['candidate'])
    families = {t:(proposal['pool']['teams'][t]['family_id'] if t in proposal['pool']['teams'] else t3['families'][t]) for t in ids}
    require(len(set(families.values())) == DESIGN['families'] and not (set(families.values()) & set(vt['families'].values())),
            'Training families must be disjoint from the value diagnostic')
    validation = sorted(set(families.values()), key=lambda f: digest(['m4-critic-validation', f]))[:DESIGN['validation_families']]
    rows = {}
    for seed in parent['design']['training_seeds']:
        rows[str(seed)] = [r | {'opponent':'heuristic' if r['id']//len(ids) < 8 else 'current'}
                           for r in contexts(seed, 'm4-critic-train', ids, DESIGN['games'])]
    write_json(out/'teams.json', {'ids':ids,'families':families,'validation':validation})
    write_json(out/'rows.json', rows)
    return seal(out, {'schema':'m4-critic-comparison-basis-v1','design':DESIGN,'plan':binding(PLAN),
                      'value_basis':binding(M4_BASIS/'run-manifest.json'),'sources':{n:file_hash(ROOT/n) for n in SOURCES},
                      'final_family_games':0,'scope':'training-corpus families only'})


def load(basis):
    m = archive.manifest(basis/'run-manifest.json'); require(m['design'] == DESIGN, 'Critic design changed after freezing')
    return m, archive.strict_json(archive.checked(m['artifacts']['teams.json'])), archive.strict_json(archive.checked(m['artifacts']['rows.json']))


def context(seed):
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    plan = archive.manifest(PLAN); work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    dex = archive.strict_json(archive.checked(proposal['dex']))
    models, _, steps = stage_models(parent, accepted, seed, 'final'); typeless(models)
    return parent, proposal, corpora, work, dex, models, steps


def collect(basis, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    m, teams, rows = load(basis); rows = rows[str(seed)]
    parent, proposal, corpora, work, dex, models, steps = context(seed)
    pool = pikapro_tactical_pool(pool_with(work, 'train', teams['ids'], teams['families']), binding(PLAN), corpora, purpose='train')
    try:
        for i in range(0, len(rows), 64):
            chunk = out/f'games-{i:04}'; chunk.mkdir()
            batch, games, _ = play(chunk, pool, models, rows[i:i+64], dex, float('inf'))
            store_games(chunk, batch, games)
            print(f'{seed} train games {i+64}/{len(rows)} {time.perf_counter()-started:.0f}s', flush=True)
    finally:
        pool.close()
    return seal(out, {'schema':'m4-critic-training-games-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,
                      'version':parameter_hash(models['learner']),'games':len(rows),'wall_seconds':time.perf_counter()-started,
                      'final_family_games':0})


def replay(seed, out):
    """Rerun the diagnostic's collection unchanged, additionally keeping each continuation's leaf actor."""
    out = fresh_output(out); leaves = []; original = V.run
    def run(pool, models, rows, dex, wrap):
        batch, games = original(pool, models, rows, dex, wrap)
        if rows and 'm4_root' in rows[0]:
            for row, g in zip(rows, games, strict=True):
                traj = g['trajectories'][row['learner_side']]
                leaves.append({'root':row['m4_root'],'choice':row['m4_choice'],'stream':row['m4_stream'],
                               'side':row['learner_side'],'actor':traj[1]['actor'] if len(traj) > 1 else None})
        return batch, games
    V.run = run
    try:
        V.collect(M4_BASIS.resolve(), seed, out)
    finally:
        V.run = original
    (out/'leaf-actors.json.gz').write_bytes(rollout_storage.dumps(leaves))
    src = archive.manifest(M4_RUNS/f'ancestry-{seed}'/'run-manifest.json')
    # gzip headers carry a timestamp, so compressed records compare by content.
    def content(path):
        data = path.read_bytes()
        return gzip.decompress(data) if path.suffix == '.gz' else data
    same = {name:content(out/name) == content(archive.checked(src['artifacts'][name]))
            for name in ('decisions.json.gz','continuations.json.gz','roots.json')}
    require(all(same.values()), f'Replay differs from the stored diagnostic: {same}')
    write_json(out/'replay.json', {'identical':same,'source':binding(M4_RUNS/f'ancestry-{seed}'/'run-manifest.json')})
    return out/'replay.json'


# ---------------------------------------------------------------- samples

def read_game(path):
    g = rollout_storage.loads(path.read_bytes())
    return g.get('payload', g) if isinstance(g, dict) else g


def training_samples(train_dir, rows, teams, learner_version):
    out = []
    for i in range(0, len(rows), 64):
        for r in rows[i:i+64]:
            g = read_game(train_dir/f'games-{i:04}'/'games'/f'game-{r["id"]}.json.gz')
            sides = [r['learner_side']] + ([1-r['learner_side']] if r['opponent'] == 'current' else [])
            for s in sides:
                traj = g['trajectories'][s]
                require(all(t['policy_version'] == learner_version for t in traj), 'Sample from another policy')
                fam = teams['families'][teams['ids'][r['teams'][s]]]
                for t in traj:
                    out.append({'actor':t['actor'],'side':s,'score':(g['rewards'][s]+1)/2,'phase':V.category(t['actor']),
                                'validation':fam in teams['validation'],'value':t['old_value']})
    return out


def diagnostic_samples(seed):
    """The value diagnostic's learner decisions (in its record order) and its continuation leaves."""
    _, _, rows = V.load(M4_BASIS); rows = rows[str(seed)]
    src = archive.manifest(M4_RUNS/f'ancestry-{seed}'/'run-manifest.json')
    records = json.loads(gzip.decompress(archive.checked(src['artifacts']['decisions.json.gz']).read_bytes()))
    actors = []
    for i in range(0, len(rows), 64):
        for r in rows[i:i+64]:
            g = read_game(M4_RUNS/f'ancestry-{seed}'/'games'/f'chunk-{i:04}'/'games'/f'game-{r["id"]}.json.gz')
            actors += [(t['actor'], r['learner_side'], t['old_value']) for t in g['trajectories'][r['learner_side']]]
    require(len(actors) == len(records) and all(abs(a[2]-d['value']) < 1e-12 for a, d in zip(actors, records)),
            'Diagnostic decision order changed')
    return records, actors


# ---------------------------------------------------------------- critics

def encoded(model, actors):
    return [encode(canonical(from_json(a)).actor, model.config) for a in actors]


def values(model, rows, device, batch=64):
    model.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(rows), batch):
            _, v, _ = model(collate(rows[i:i+batch], device)); out.append(v.float().cpu().numpy())
    return (np.concatenate(out)+1)/2


def fit_inherited(base, x, y, xv, yv, lr, seed, cfg, device):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = copy.deepcopy(base); params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.)
    Y = torch.tensor(y, dtype=torch.float32, device=device)
    # The unchanged start is a candidate: retraining can only be chosen if it helps on validation families.
    best = float(np.mean((values(model, xv, device)-yv)**2)); state, curve, wait = copy.deepcopy(model.state_dict()), [best], 0
    for epoch in range(cfg['epochs']):
        model.train()
        for idx in np.array_split(rng.permutation(len(x)), max(1, len(x)//cfg['batch'])):
            # Gradient accumulation over microbatches: the same mean-loss step within the 2 GiB CUDA cap.
            opt.zero_grad()
            for part in np.array_split(idx, -(-len(idx)//MICROBATCH)):
                _, v, _ = model(collate([x[i] for i in part], device))
                loss = ((v+1)/2-Y[torch.tensor(part, device=device)]).square().sum()/len(idx); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg['clip']); opt.step()
        score = float(np.mean((values(model, xv, device)-yv)**2)); curve.append(score)
        if score < best-1e-5:
            best, wait = score, 0; state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= cfg['patience']:
                break
    model.load_state_dict(state); model.eval()
    if hasattr(model, 'check_static'):
        model.check_static()
    return model, {'lr':lr,'curve':curve,'best':best,'best_epoch':int(np.argmin(curve))-1}


def fit(basis, train_dir, replay_dir, seed, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter(); timing = {}
    m, teams, rows = load(basis); rows = rows[str(seed)]
    parent, proposal, corpora, work, dex_doc, models, steps = context(seed)
    base = models['learner']; device = next(base.parameters()).device; dex = PC.DexIndex(dex_doc)
    tm = archive.manifest(train_dir/'run-manifest.json'); require(tm['basis']['sha256'] == binding(basis/'run-manifest.json')['sha256'], 'Foreign games')
    samples = training_samples(train_dir, rows, teams, tm['version'])
    train = [s for s in samples if not s['validation']]; val = [s for s in samples if s['validation']]
    y, yv = np.array([s['score'] for s in train]), np.array([s['score'] for s in val])
    records, diag = diagnostic_samples(seed)
    leaves = rollout_storage.loads((replay_dir/'leaf-actors.json.gz').read_bytes())
    require(json.loads((replay_dir/'replay.json').read_text())['identical'] == {'decisions.json.gz':True,'continuations.json.gz':True,'roots.json':True},
            'Replay not identical')
    t0 = time.perf_counter()
    # Pooled public features.
    vec = lambda a, s, ph: PC.vector(a, s, dex, ph)
    xb = np.stack([vec(s['actor'], s['side'], s['phase']) for s in train]); xbv = np.stack([vec(s['actor'], s['side'], s['phase']) for s in val])
    xbd = np.stack([vec(a, side, r['phase']) for (a, side, _), r in zip(diag, records)])
    leaf_rows = [l for l in leaves if l['actor'] is not None]
    xbl = np.stack([vec(l['actor'], l['side'], V.category(l['actor'])) for l in leaf_rows]) if leaf_rows else None
    timing['pooled_features'] = time.perf_counter()-t0; t0 = time.perf_counter()
    cfg = DESIGN['pooled']; trials = []
    for lr in cfg['lr_grid']:
        model, info = PC.fit(xb, y, xbv, yv, seed=seed, epochs=cfg['epochs'], lr=lr, weight_decay=cfg['weight_decay'],
                             batch=cfg['batch'], patience=cfg['patience'], device=str(device))
        trials.append((info['best'], lr, model, info))
    best_b = min(trials, key=lambda t: (t[0], t[1])); pooled = best_b[2]
    timing['pooled_fit'] = time.perf_counter()-t0; t0 = time.perf_counter()
    # Inherited network, value loss only.
    xa, xav = encoded(base, [s['actor'] for s in train]), encoded(base, [s['actor'] for s in val])
    xad = encoded(base, [a for a, _, _ in diag]); xal = encoded(base, [l['actor'] for l in leaf_rows])
    timing['encoding'] = time.perf_counter()-t0; t0 = time.perf_counter()
    frozen_val = float(np.mean((values(base, xav, device)-yv)**2))
    ctrials = []
    for lr in DESIGN['inherited']['lr_grid']:
        model, info = fit_inherited(base, xa, y, xav, yv, lr, seed, DESIGN['inherited'], device)
        ctrials.append((info['best'], lr, model, info)); print(f'{seed} inherited lr={lr} best={info["best"]:.4f} epochs={len(info["curve"])}', flush=True)
    best_a = min(ctrials, key=lambda t: (t[0], t[1])); inherited = best_a[2]
    timing['inherited_fit'] = time.perf_counter()-t0
    require(parameter_hash(base) == tm['version'], 'Actor changed during critic fitting')
    pred = {'decisions':{'a':values(inherited, xad, device).tolist(),'b':PC.predict(pooled, xbd, str(device)).tolist(),
                         'frozen':values(base, xad, device).tolist()},
            'leaves':{'keys':[[l['root'], l['choice'], l['stream']] for l in leaf_rows],
                      'a':values(inherited, xal, device).tolist() if leaf_rows else [],
                      'b':PC.predict(pooled, xbl, str(device)).tolist() if leaf_rows else []}}
    require(np.allclose(pred['decisions']['frozen'], [(r['value']+1)/2 for r in records], atol=1e-5), 'Frozen critic not reproduced')
    (out/'predictions.json.gz').write_bytes(gzip.compress(json.dumps(pred).encode()))
    torch.save({'inherited':inherited.state_dict(),'pooled':pooled.state_dict(),'pooled_inputs':int(xb.shape[1])}, out/'critics.pt')
    timing['total'] = time.perf_counter()-started
    write_json(out/'fit.json', {'samples':{'train':len(train),'validation':len(val),'diagnostic':len(records),'leaves':len(leaf_rows)},
        'validation_brier':{'frozen':frozen_val,'inherited':[{'lr':t[1],**{k:v for k,v in t[3].items() if k!='lr'}} for t in ctrials],
                            'pooled':[{'lr':t[1],**t[3]} for t in trials]},
        'chosen':{'inherited_lr':best_a[1],'pooled_lr':best_b[1]},'timing':timing})
    return seal(out, {'schema':'m4-critic-fit-v1','basis':binding(basis/'run-manifest.json'),'ancestry':seed,
                      'games':binding(train_dir/'run-manifest.json'),'replay':binding(replay_dir/'replay.json'),
                      'actor_version':tm['version'],'final_family_games':0})


# ---------------------------------------------------------------- analyze

def analyze(basis, fits, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter()
    load(basis); vm, vteams, vrows = V.load(M4_BASIS)
    decisions, roots, conts, leafp = [], [], [], {}
    for seed in sorted(int(s) for s in vrows):
        src = archive.manifest(M4_RUNS/f'ancestry-{seed}'/'run-manifest.json')
        fm = archive.manifest(fits/f'ancestry-{seed}'/'run-manifest.json')
        pred = json.loads(gzip.decompress(archive.checked(fm['artifacts']['predictions.json.gz']).read_bytes()))
        recs = json.loads(gzip.decompress(archive.checked(src['artifacts']['decisions.json.gz']).read_bytes()))
        for r, a, b in zip(recs, pred['decisions']['a'], pred['decisions']['b'], strict=True):
            decisions.append(r | {'p_a':a,'p_b':b})
        for k, a, b in zip(pred['leaves']['keys'], pred['leaves']['a'], pred['leaves']['b'], strict=True):
            leafp[(seed, *k)] = (a, b)
        by_id = {r['id']:r for r in vrows[str(seed)]}
        for r in archive.strict_json(archive.checked(src['artifacts']['roots.json'])):
            s = by_id[r['row_id']]
            roots.append(r | {'ancestry':seed,'fold':s['fold'],'learner_side':s['learner_side'],'context_id':s['context_id'],
                              'families':[vteams['families'][vteams['ids'][k]] for k in s['teams']]})
        conts += [c | {'ancestry':seed} for c in json.loads(gzip.decompress(archive.checked(src['artifacts']['continuations.json.gz']).read_bytes()))]
    models = V.crossfit(decisions, V.DESIGN['baseline']['l2'])
    report = {'counts':{'decisions':len(decisions),'roots':len(roots),'continuations':len(conts)}}
    def table(key):
        groups = {'all':decisions} | {p:[d for d in decisions if d['phase'] == p] for p in V.PHASES}; res = {}
        for name, part in groups.items():
            row = {k:float(np.mean([(d['p_'+k]-d['score'])**2 for d in part])) for k in ('critic','baseline','rate','a','b')}
            games = {}
            for d in part:
                games.setdefault((d['ancestry'], d['row']), []).append(d)
            for x, y_ in key:
                units = [V.unit(ds[0], float(np.mean([(q['p_'+x]-q['score'])**2-(q['p_'+y_]-q['score'])**2 for q in ds]))) for ds in games.values()]
                row[f'{x}_minus_{y_}'] = V.interval(units, 2026112521)
            res[name] = row | {'decisions':len(part)}
        return res
    report['brier'] = table([('b','a'),('a','critic'),('b','critic'),('a','baseline'),('b','baseline')])
    # Ranking: swap each leaf estimate for A and B; terminal leaves keep their exact score.
    by_root = {}
    for c in conts:
        by_root.setdefault((c['ancestry'], c['root']), []).append(c)
    units = {k:[] for k in ('gain_a','gain_b','conc_a','conc_b','gain_b_minus_a','conc_b_minus_a')}
    for r in roots:
        cs = by_root[(r['ancestry'], r['row_id'])]; n = len(r['siblings'])
        table_ = {(c['choice'], c['stream']):c for c in cs}
        def leaf(c, which):
            return c['score'] if c['leaf_terminal'] else leafp[(r['ancestry'], c['root'], c['choice'], c['stream'])][which]
        gains, concs = {0:[], 1:[]}, {0:[], 1:[]}
        for a_half, b_half in (V.DESIGN['halves'], V.DESIGN['halves'][::-1]):
            label = [np.mean([table_[(i, j)]['score'] for j in b_half]) for i in range(n)]
            pairs = [(i, h) for i in range(n) for h in range(i+1, n) if label[i] != label[h]]
            for which in (0, 1):
                e = [np.mean([leaf(table_[(i, j)], which) for j in a_half]) for i in range(n)]
                pick = max(range(n), key=lambda i: (round(e[i], 12), -i)); gains[which].append(label[pick]-label[0])
                if pairs:
                    concs[which].append(np.mean([1. if (e[i]-e[h])*(label[i]-label[h]) > 0 else .5 if e[i] == e[h] else 0. for i, h in pairs]))
        rec = {'ancestry':r['ancestry'],'families':r['families'],'learner_side':r['learner_side'],'context_id':r['context_id']}
        ga, gb = float(np.mean(gains[0])), float(np.mean(gains[1]))
        units['gain_a'].append(V.unit(rec, ga)); units['gain_b'].append(V.unit(rec, gb)); units['gain_b_minus_a'].append(V.unit(rec, gb-ga))
        if concs[0]:
            ca, cb = float(np.mean(concs[0])), float(np.mean(concs[1]))
            units['conc_a'].append(V.unit(rec, ca)); units['conc_b'].append(V.unit(rec, cb)); units['conc_b_minus_a'].append(V.unit(rec, cb-ca))
    report['ranking'] = {k:V.interval(v, 2026112522) for k, v in units.items()}
    g = DESIGN['gates']; dg = g['diagnostic_gain']; br, rk = report['brier']['all'], report['ranking']
    def gain(x):
        return {'brier_vs_frozen':br[f'{x}_minus_critic']['upper95'] < dg['brier_vs_frozen_upper95'],
                'concordance':rk[f'conc_{x}']['lower95'] > dg['concordance_lower95'],
                'selection_gain':rk[f'gain_{x}']['lower95'] > dg['selection_gain_lower95']}
    report['screens'] = {'a':gain('a'),'b':gain('b'),'b_over_a_brier':br['b_minus_a']['upper95'] < g['b_over_a_brier_upper95'],
                         'a_over_b_brier':br['b_minus_a']['lower95'] > 0}
    qualified = [x for x in ('a','b') if all(report['screens'][x].values())]
    choice = ('b' if 'b' in qualified and (report['screens']['b_over_a_brier'] or 'a' not in qualified) else
              'a' if 'a' in qualified else None)
    report['decision'] = (f'critic {choice.upper()} earns the matched PPO play test' if choice else
                          'no critic earns a play test: keep the inherited head and park the value line')
    report['wall_seconds'] = time.perf_counter()-started
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-critic-comparison-report-v1','basis':binding(basis/'run-manifest.json'),
                      'fits':{s:binding(fits/f'ancestry-{s}'/'run-manifest.json') for s in sorted(vrows)},
                      'decision':report['decision'],'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); sub = p.add_subparsers(dest='action', required=True)
    c = sub.add_parser('prepare'); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('collect'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('replay'); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('fit'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--games', required=True, type=Path)
    c.add_argument('--replay', required=True, type=Path); c.add_argument('--ancestry', required=True, type=int); c.add_argument('--out', required=True, type=Path)
    c = sub.add_parser('analyze'); c.add_argument('--basis', required=True, type=Path); c.add_argument('--fits', required=True, type=Path); c.add_argument('--out', required=True, type=Path)
    a = p.parse_args()
    if a.action == 'prepare':
        print(prepare(a.out))
    elif a.action == 'collect':
        print(collect(a.basis.resolve(), a.ancestry, a.out))
    elif a.action == 'replay':
        print(replay(a.ancestry, a.out))
    elif a.action == 'fit':
        print(fit(a.basis.resolve(), a.games.resolve(), a.replay.resolve(), a.ancestry, a.out))
    else:
        print(analyze(a.basis.resolve(), a.fits.resolve(), a.out))


if __name__ == '__main__':
    main()
