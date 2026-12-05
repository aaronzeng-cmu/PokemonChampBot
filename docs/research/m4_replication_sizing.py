"""Size a prospective replication of the heuristic-teacher change (milestone 4) from archived evaluation games.

1. Variance components of paired outcome differences: lineage x treatment, family pair, and context residual.
   Sources are the teacher evaluation (candidate - control, both opponents) and milestone 3's evaluation
   (candidate - control and control - parent) for a pooled lineage term.
2. Monte Carlo power of the existing gates (+5 and LB > 0 against the heuristic; +2 and LB > -5 against the
   variant; at least two-thirds of lineages positive; no lineage below -5; candidate above parent) for designs
   with P new lineages on the 26 unused development families, with opposing families, sides and sheet modes
   rotated, using the same crossed-family and ancestry bootstrap as the studies.
Reads only stored games; plays nothing.
"""
import gzip, json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.doubles.selfplay.diverse_statistics import crossed_interval  # noqa: E402

def outcomes(folder, rows, arm, seed):
    out = []
    for i in range(0, len(rows), 32):
        for r in rows[i:i+32]:
            g = json.loads(gzip.decompress((folder/f'{arm}-{seed}'/f'games-{i:04}'/'games'/f'game-{r["id"]}.json.gz').read_bytes()))['payload']
            out.append((g['rewards'][r['learner_side']]+1)/2)
    return out

def panel(name, base, rows, teams, phase, a, b, families_key='evaluation'):
    recs = []
    for seed in (2026103001, 2026103002, 2026103003):
        ev = rows[str(seed)][phase]; x = outcomes(base/phase, ev, a, seed); y = outcomes(base/phase, ev, b, seed)
        for r, u, v in zip(ev, x, y):
            fam = [teams['families'][teams[families_key][k]] for k in r['teams']]
            recs.append({'seed':seed,'owner':fam[r['learner_side']],'opp':fam[1-r['learner_side']],'d':u-v,
                         'families':fam,'learner_side':r['learner_side'],'context_id':r['context_id'],'value':u-v})
    return recs

def components(recs):
    d = np.array([r['d'] for r in recs]); seeds = sorted({r['seed'] for r in recs})
    lm = np.array([np.mean([r['d'] for r in recs if r['seed'] == s]) for s in seeds])
    within = np.mean([np.var([r['d'] for r in recs if r['seed'] == s], ddof=1)/sum(r['seed'] == s for r in recs) for s in seeds])
    lineage = max(0., np.var(lm, ddof=1)-within)
    cells = defaultdict(list)
    for r in recs:
        cells[r['owner']].append(r['d'])
    fm = np.array([np.mean(v) for v in cells.values()]); n_f = np.mean([len(v) for v in cells.values()])
    resid = np.mean([np.var(v, ddof=1) for v in cells.values()])
    pair = max(0., np.var(fm, ddof=1)-resid/n_f)
    return {'mean':float(d.mean()),'lineage_means':lm.tolist(),'sd_context':float(np.sqrt(resid)),
            'sd_lineage':float(np.sqrt(lineage)),'sd_owner_pair':float(np.sqrt(pair)),'within_lineage_se':float(np.sqrt(within)),
            'contexts':len(recs),'families':len(cells)}

def simulate(P, n_ctx, sd, delta, rng, F=26, draws=1000):
    """One synthetic replication: P lineages x n_ctx rotated contexts on F families; returns crossed interval and per-lineage means."""
    fam = [f'f{i}' for i in range(F)]
    u = rng.normal(0, sd['family'], F); v = rng.normal(0, sd['family'], F); a = rng.normal(0, sd['lineage'], P)
    recs = []
    for l in range(P):
        for c in range(n_ctx):
            o = c % F; k = 1+(c//F+l) % (F-1); p = (o+k) % F           # rotate opposing families per lineage and cycle
            side = (c//(2*F)) % 2
            mu = delta+a[l]+u[o]+v[p]
            # Outcome differences live on {-1,...,1}; draw a scaled-noise difference with the fitted context SD.
            dval = float(np.clip(mu+rng.normal(0, sd['context']), -1, 1))
            fams = [fam[o], fam[p]] if side == 0 else [fam[p], fam[o]]
            recs.append({'seed':l,'families':fams,'learner_side':side,'context_id':f'{l}-{c}','value':dval})
    iv = crossed_interval(recs, seed=int(rng.integers(1 << 30)), draws=draws, contrast=True)
    per = [np.mean([r['value'] for r in recs if r['seed'] == l]) for l in range(P)]
    return iv, per

def power(P, n_ctx, sd, delta, gain, lower, reps, rng, floor=-.05):
    ok = {'gain':0,'lower':0,'consistency':0,'floor':0,'all':0}; widths = []
    for _ in range(reps):
        iv, per = simulate(P, n_ctx, sd, delta, rng)
        g = iv['mean'] >= gain; lb = iv['lower95'] > lower
        cons = sum(x > 0 for x in per) >= max(2, int(np.ceil(2*P/3))); fl = min(per) >= floor
        ok['gain'] += g; ok['lower'] += lb; ok['consistency'] += cons; ok['floor'] += fl; ok['all'] += g and lb and cons and fl
        widths.append(iv['upper95']-iv['lower95'])
    return {k:v/reps for k, v in ok.items()} | {'median_width':float(np.median(widths))}

if __name__ == '__main__':
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    tb = ROOT/'tmp/selfplay-m4-teacher-01'; trows = json.loads((tb/'basis'/'rows.json').read_text()); tteams = json.loads((tb/'basis'/'teams.json').read_text())
    mb = ROOT/'tmp/selfplay-m3-pools-01'; mrows = json.loads((mb/'basis'/'rows.json').read_text()); mteams = json.loads((mb/'basis'/'teams.json').read_text())
    sources = {'teacher_primary':panel('t', tb/'evaluation', trows, tteams, 'primary', 'candidate', 'control'),
               'teacher_secondary':panel('t', tb/'evaluation', trows, tteams, 'secondary', 'candidate', 'control'),
               'teacher_vs_parent':panel('t', tb/'evaluation', trows, tteams, 'primary', 'candidate', 'parent'),
               'teacher_control_vs_parent':panel('t', tb/'evaluation', trows, tteams, 'primary', 'control', 'parent'),
               'm3_candidate_vs_control':panel('m', mb/'evaluation-02', mrows, mteams, 'primary', 'candidate', 'control'),
               'm3_control_vs_parent':panel('m', mb/'evaluation-02', mrows, mteams, 'primary', 'control', 'parent')}
    comp = {k:components(v) for k, v in sources.items()}
    # Pooled lineage SD across the six contrasts (each 3 lineages, 2 df): a rough lineage x treatment term.
    pooled = float(np.sqrt(np.mean([c['sd_lineage']**2 for c in comp.values()])))
    report = {'components':comp,'pooled_sd_lineage':pooled}
    rng = np.random.default_rng(2026112571); designs = []
    for opp, key, gain, lower, delta in (('heuristic','teacher_primary',.05,0.,comp['teacher_primary']['mean']),
                                          ('variant','teacher_secondary',.02,-.05,comp['teacher_secondary']['mean'])):
        c = comp[key]
        for lineage_sd, label in ((pooled, 'pooled'), (c['sd_lineage'], 'own')):
            sd = {'context':c['sd_context'],'lineage':lineage_sd,'family':c['sd_owner_pair']/np.sqrt(1.5)}
            for P in (3, 6, 9, 12):
                for n_ctx in (192, 384):
                    r = power(P, n_ctx, sd, delta, gain, lower, 60, rng)
                    designs.append({'opponent':opp,'lineage_sd':label,'P':P,'contexts_per_lineage':n_ctx,'true_effect':delta} | r)
                    print(json.dumps(designs[-1]), flush=True)
    report['designs'] = designs; report['seconds'] = time.perf_counter()-t0
    (out/'report.json').write_text(json.dumps(report, indent=1))


def grid(out, reps=40):
    """Power over true effects for candidate designs; gates with and without the per-lineage -5 floor."""
    comp = json.loads((ROOT/'tmp/selfplay-m4-sizing-01'/'report.json').read_text()); pooled = comp['pooled_sd_lineage']; comp = comp['components']
    rng = np.random.default_rng(2026112572); rows = []
    for opp, key, gain, lower, effects, sizes in (('heuristic','teacher_primary',.05,0.,(.05,.08,.10),(384,576)),
                                                  ('variant','teacher_secondary',.02,-.05,(.02,.031,.05),(192,384))):
        c = comp[key]
        for label, lsd in (('pooled', pooled), ('own', c['sd_lineage'])):
            sd = {'context':c['sd_context'],'lineage':lsd,'family':c['sd_owner_pair']/np.sqrt(1.5)}
            for P in (6, 9, 12):
                for n in sizes:
                    for delta in effects:
                        acc = {'all':0,'no_floor':0}; w = []
                        for _ in range(reps):
                            iv, per = simulate(P, n, sd, delta, rng)
                            core = iv['mean'] >= gain and iv['lower95'] > lower and sum(x > 0 for x in per) >= max(2, int(np.ceil(2*P/3)))
                            acc['no_floor'] += core; acc['all'] += core and min(per) >= -.05; w.append(iv['upper95']-iv['lower95'])
                        rows.append({'opponent':opp,'lineage_sd':label,'P':P,'contexts':n,'effect':delta,
                                     'pass':acc['all']/reps,'pass_without_floor':acc['no_floor']/reps,'half_width':float(np.median(w))/2})
                        print(json.dumps(rows[-1]), flush=True)
    Path(out).mkdir(parents=True, exist_ok=False); (Path(out)/'grid.json').write_text(json.dumps(rows, indent=1))
