"""Size a reserved-panel test of the preview hybrid (milestone 4) from stored spent-family scores. Plays nothing.

Variance components (lineage, owner-family, context) come from the long-PPO and preview-hybrid diagnostics
(tmp/selfplay-m4-longppo-01, tmp/selfplay-m4-hybrid-01: 3 ancestries x 384 contexts per opponent on 96 spent
families). Monte Carlo then forecasts the crossed-family and lineage interval for 9 lineages on the 64 reserved
families with rotated opposing families, sides and contexts, for the development contrasts (hybrid - teacher-512)
and the absolute exit score against the heuristic. The lineage SD from three ancestries is crude, so the larger of
it and the replication sizing's pooled lineage SD is also used.
Usage: python docs/research/m4_hybrid_panel_sizing.py OUT_DIR
"""
import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from src.doubles.selfplay.diverse_statistics import crossed_interval  # noqa: E402

LONG = ROOT/'tmp/selfplay-m4-longppo-01'; HYB = ROOT/'tmp/selfplay-m4-hybrid-01'; SEEDS = ('2026103001', '2026103002', '2026103003')


def scores(root, s):
    m = json.loads((root/'evaluation'/f'ancestry-{s}'/'run-manifest.json').read_text())
    return json.loads((root/'evaluation'/f'ancestry-{s}'/'scores.json').read_text())


def records(a, b, opp):
    rows = json.loads((LONG/'basis'/'rows.json').read_text()); teams = json.loads((LONG/'basis'/'teams.json').read_text()); out = []
    for s in SEEDS:
        sc = scores(LONG, s) | scores(HYB, s)
        for r, x, y in zip(rows[s][opp], sc[f'{a}|{opp}'], sc[f'{b}|{opp}'] if b else [0.]*len(rows[s][opp])):
            fam = [teams['families'][teams['ids'][k]] for k in r['teams']]
            out.append({'seed':s,'owner':fam[r['learner_side']],'d':x-y})
    return out


def components(recs):
    d = np.array([r['d'] for r in recs]); seeds = sorted({r['seed'] for r in recs})
    lm = np.array([np.mean([r['d'] for r in recs if r['seed'] == s]) for s in seeds])
    within = np.mean([np.var([r['d'] for r in recs if r['seed'] == s], ddof=1)/sum(r['seed'] == s for r in recs) for s in seeds])
    cells = defaultdict(list)
    for r in recs:
        cells[r['owner']].append(r['d'])
    fm = np.array([np.mean(v) for v in cells.values()]); n_f = np.mean([len(v) for v in cells.values()])
    resid = np.mean([np.var(v, ddof=1) for v in cells.values()])
    return {'mean':float(d.mean()),'lineage_means':lm.tolist(),'sd_context':float(np.sqrt(resid)),
            'sd_lineage':float(np.sqrt(max(0., np.var(lm, ddof=1)-within)))},  float(np.sqrt(max(0., np.var(fm, ddof=1)-resid/n_f)))


def simulate(P, n, sd, delta, rng, F=64, lo=-1., hi=1.):
    fam = [f'f{i}' for i in range(F)]
    u = rng.normal(0, sd['family'], F); v = rng.normal(0, sd['family'], F); a = rng.normal(0, sd['lineage'], P); recs = []
    for l in range(P):
        for c in range(n):
            o = c % F; k = 1+(c//F+l) % (F-1); p = (o+k) % F; side = (c//(2*F)) % 2
            x = float(np.clip(delta+a[l]+u[o]+v[p]+rng.normal(0, sd['context']), lo, hi))
            recs.append({'seed':l,'families':[fam[o], fam[p]] if side == 0 else [fam[p], fam[o]],'learner_side':side,'context_id':f'{l}-{c}','value':x})
    iv = crossed_interval(recs, seed=int(rng.integers(1 << 30)), draws=1000, contrast=True)
    return iv, [np.mean([r['value'] for r in recs if r['seed'] == l]) for l in range(P)]


def main(out):
    out = Path(out); out.mkdir(parents=True, exist_ok=False); t0 = time.perf_counter()
    pooled = json.loads((ROOT/'tmp/selfplay-m4-sizing-01'/'report.json').read_text())['pooled_sd_lineage']
    specs = {'dev_heuristic_r48':('round-48+hp', 'round-24', 'heuristic'), 'dev_variant_r48':('round-48+hp', 'round-24', 'variant'),
             'dev_heuristic_r24':('round-24+hp', 'round-24', 'heuristic'), 'dev_variant_r24':('round-24+hp', 'round-24', 'variant'),
             'abs_heuristic_r48':('round-48+hp', None, 'heuristic'), 'abs_heuristic_r24':('round-24+hp', None, 'heuristic')}
    comp = {}
    for k, (a, b, o) in specs.items():
        c, fsd = components(records(a, b, o)); comp[k] = c | {'sd_owner_family':fsd}
    rng = np.random.default_rng(2026112667); designs = []
    gates = {'dev_heuristic':lambda iv, per: iv['mean'] >= .05 and iv['lower95'] > 0,
             'dev_heuristic_lb':lambda iv, per: iv['lower95'] > 0,
             'dev_variant':lambda iv, per: iv['mean'] >= .02 and iv['lower95'] > -.05,
             'abs_heuristic':lambda iv, per: iv['lower95'] > .5}
    for k, c in comp.items():
        kind = 'abs_heuristic' if k.startswith('abs') else ('dev_heuristic' if 'heuristic' in k else 'dev_variant')
        effects = (c['mean'], .55, .57) if kind == 'abs_heuristic' else (c['mean'], c['mean']/2)
        for lsd_label, lsd in (('own', c['sd_lineage']), ('max_pooled', max(c['sd_lineage'], pooled))):
            sd = {'context':c['sd_context'],'lineage':lsd,'family':c['sd_owner_family']/np.sqrt(1.5)}
            for n in (384, 576):
                for delta in effects:
                    acc = defaultdict(int); w = []
                    for _ in range(40):
                        iv, per = simulate(9, n, sd, delta, rng, lo=(0. if kind == 'abs_heuristic' else -1.))
                        w.append(iv['upper95']-iv['lower95'])
                        for g in ([kind, 'dev_heuristic_lb'] if kind == 'dev_heuristic' else [kind]):
                            acc[g] += gates[g](iv, per)
                    designs.append({'source':k,'lineage_sd':lsd_label,'contexts_per_lineage':n,'true':float(delta),
                                    'half_width':float(np.median(w))/2} | {g:v/40 for g, v in acc.items()})
                    print(json.dumps(designs[-1]), flush=True)
    (out/'report.json').write_text(json.dumps({'components':comp,'replication_pooled_sd_lineage':pooled,'designs':designs,
                                                'seconds':time.perf_counter()-t0}, indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
