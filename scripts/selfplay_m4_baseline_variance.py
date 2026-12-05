"""Milestone 4 diagnostic on archived PPO batches: would a public-information value estimate cut policy-gradient variance?

The owner's November 26 budget note asks, after a flat large-batch comparison, to "first test on archived batches
whether a value estimate based on public battle information reduces policy-gradient variance". This reads the
large-batch run's stored learner trajectories (tmp/selfplay-m4-bigbatch-02, three original ancestries, 24 rounds of
256 games each, teacher-512 continuing PPO on spent training families). It plays nothing and touches no
development, reserved or final family.

For every learner decision it compares four PPO advantage estimates, all with the trainer's own GAE (gamma 1,
lambda 0.95) and terminal rewards:

- ``inherited``: the value the trainer used (the frozen critic's ``old_value``);
- ``constant``: the cross-fitted mean outcome;
- ``public``: the value diagnostic's material and tempo baseline. Its features are the acting player's own exact HP
  and alive count, the foe's public HP and fainted count, the turn, the sheet mode and the side. It is a logistic fit
  per preview and non-preview phase, cross-fitted on game-disjoint folds, so no game is scored by a model that saw it.
- ``none``: the raw return.

The variance proxy is the mean squared advantage E[A^2]. A baseline that shrinks it shrinks the variance of the
score-function gradient term proportionally when the gradient norm is roughly independent of the advantage. The
report gives E[A^2] ratios against ``inherited``, with 95% bootstrap intervals over games clustered by ancestry, by
phase and overall, plus the Brier score of each value against outcomes.

Frozen reading (set before computing): the public estimate "reduces policy-gradient variance" if its overall
E[A^2] ratio against ``inherited`` has an upper 95% bound below 0.90 (a reduction of at least 10%). A point estimate
of 0.80 or less (20% or more) makes it worth a matched training test.
"""
import argparse
import hashlib
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import fresh_output, seal  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.experiment_storage import read_batch  # noqa: E402
from src.doubles.selfplay.provenance import write_json  # noqa: E402
from src.doubles.selfplay.smoke_ppo import gae  # noqa: E402
import scripts.selfplay_m3_pools as M3  # noqa: E402
import scripts.selfplay_m4_value as V  # noqa: E402

RUN = ROOT/'tmp/selfplay-m4-bigbatch-02'; SEEDS = (2026103001, 2026103002, 2026103003); GAMES = 256; ROUNDS = 24; FOLDS = 5; L2 = 1.0


def learner_rows(seed):
    t3 = archive.strict_json(archive.checked(archive.manifest(M3.ROOT/'tmp/selfplay-m3-pools-01/basis/run-manifest.json')['artifacts']['teams.json']))
    n = GAMES*ROUNDS; rows = M3.balanced(contexts(seed, 'm4-big-batch', list(t3['historical']), n))
    for i, (r, o) in enumerate(zip(rows, M3.opponents(M3.DESIGN['opponent_cycle'], n))):
        r.update(id=i % GAMES, opponent=o)
    return rows


def load(rounds):
    out = []
    for seed in SEEDS:
        rows = learner_rows(seed)
        for k in range(rounds):
            folder = RUN/'runs'/f'ancestry-{seed}'/f'big-{k:03}'/'games'; records = archive.strict_json(folder/'games.json')
            part = rows[GAMES*k:GAMES*(k+1)]
            for i in range(0, GAMES, 64):
                for row, game in zip(part[i:i+64], read_batch(folder, part[i:i+64], records[i:i+64]), strict=True):
                    side = row['learner_side']; stream = game['trajectories'][side]
                    fold = int(hashlib.sha256(f'{seed}-{k}-{row["id"]}'.encode()).hexdigest(), 16) % FOLDS
                    feats = [V.features(t['actor'], side) for t in stream]
                    out.append({'seed':seed, 'round':k, 'id':row['id'], 'fold':fold, 'z':game['rewards'][side],
                                'rewards':[t['reward'] for t in stream], 'terminated':[t['terminated'] for t in stream],
                                'old':[t['old_value'] for t in stream], 'preview':[t['actor']['phase'] == 'preview' for t in stream],
                                'phase':[V.category(t['actor'], f) for t, f in zip(stream, feats)], 'features':feats})
    return out


def crossfit(games):
    """Out-of-fold public values (2p-1) and constant values per decision."""
    for g in games:
        g['public'] = [0.]*len(g['old']); g['constant'] = [0.]*len(g['old'])
    for f in range(FOLDS):
        train = [g for g in games if g['fold'] != f]; test = [g for g in games if g['fold'] == f]
        mean = float(np.mean([g['z'] for g in train]))
        for preview in (True, False):
            phase = 'preview' if preview else 'move'
            rows = [(x, (g['z']+1)/2) for g in train for x, p in zip(g['features'], g['preview']) if p == preview]
            w = V.logistic(V.design_matrix([r for r, _ in rows], phase), np.array([y for _, y in rows]), L2)
            for g in test:
                idx = [i for i, p in enumerate(g['preview']) if p == preview]
                if idx:
                    p_ = V.predict(w, V.design_matrix([g['features'][i] for i in idx], phase))
                    for i, v in zip(idx, p_):
                        g['public'][i] = float(2*v-1)
        for g in test:
            g['constant'] = [mean]*len(g['old'])


def advantages(g, key):
    if key == 'none':
        return np.array([float(g['z'])]*len(g['old']))
    return gae(g['rewards'], g[key], g['terminated'], 1., .95)[0]


def summarize(games, seed=2026112673, draws=2000):
    keys = ('inherited', 'constant', 'public', 'none')
    for g in games:
        g['inherited'] = g['old']
        g['adv'] = {k:advantages(g, k) for k in keys}
    phases = ('all', 'preview', 'opening', 'middle', 'endgame', 'replacement')
    sums = {}
    for g in games:
        for ph in phases:
            mask = np.array([True]*len(g['old'])) if ph == 'all' else np.array([p == ph for p in g['phase']])
            s = sums.setdefault(ph, {'n':[], **{k:[] for k in keys}})
            s['n'].append(int(mask.sum()))
            for k in keys:
                s[k].append(float((g['adv'][k][mask]**2).sum()))
    rng = np.random.default_rng(seed); idx_by_seed = {s:[i for i, g in enumerate(games) if g['seed'] == s] for s in SEEDS}
    report = {'games':len(games), 'decisions':int(sum(len(g['old']) for g in games)), 'phases':{}}
    for ph in phases:
        s = {k:np.array(v) for k, v in sums[ph].items()}
        point = {k:float(s[k].sum()/max(1, s['n'].sum())) for k in keys}
        ratios = {k:[] for k in ('constant', 'public', 'none')}
        for _ in range(draws):
            # Cluster bootstrap: resample ancestries, then games within each drawn ancestry.
            pick = np.concatenate([rng.choice(idx_by_seed[a], size=len(idx_by_seed[a])) for a in rng.choice(SEEDS, size=len(SEEDS))])
            base = s['inherited'][pick].sum()
            for k in ratios:
                ratios[k].append(s[k][pick].sum()/base if base > 0 else np.nan)
        report['phases'][ph] = {'decisions':int(s['n'].sum()), 'mean_squared_advantage':point,
                                'ratio_to_inherited':{k:{'point':point[k]/point['inherited'] if point['inherited'] else None,
                                                         'lower95':float(np.nanquantile(v, .025)), 'upper95':float(np.nanquantile(v, .975))}
                                                      for k, v in ratios.items()}}
    brier = {}
    for k in ('inherited', 'constant', 'public'):
        err = [((v+1)/2-(g['z']+1)/2)**2 for g in games for v in g[k]]
        brier[k] = float(np.mean(err))
    report['brier'] = brier
    o = report['phases']['all']['ratio_to_inherited']['public']
    report['reading'] = {'reduces_variance':o['upper95'] < .90, 'worth_matched_training_test':o['point'] <= .80 and o['upper95'] < .90}
    return report


def run(rounds, out):
    out = fresh_output(out); out.mkdir(parents=True); started = time.perf_counter(); fast_path.enable()
    games = load(rounds); crossfit(games); report = summarize(games) | {'rounds_per_ancestry':rounds, 'seconds':time.perf_counter()-started}
    write_json(out/'report.json', report)
    return seal(out, {'schema':'m4-baseline-variance-v1', 'source':str(RUN.relative_to(ROOT)), 'final_family_games':0})


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--rounds', type=int, default=ROUNDS); p.add_argument('--out', required=True, type=Path)
    a = p.parse_args(); print(run(a.rounds, a.out))


if __name__ == '__main__':
    main()
