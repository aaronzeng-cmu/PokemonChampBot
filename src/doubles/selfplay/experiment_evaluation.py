"""Context-level paired evaluation and seed-level uncertainty; no action pseudo-n."""
from collections import Counter
import math
import numpy as np
from .restricted_capability import require


def strata(rows):
    return dict(Counter(f'{r["mode"]}:{r["teams"][0]}-{r["teams"][1]}:side{r["learner_side"]}' for r in rows))


def select_checkpoint(records, checkpoints):
    """Development-only selector. A final/holdout row here is a hard error."""
    require(records and all(r['phase'] == 'development' and r['baseline'] == 'initial' for r in records),
            'Checkpoint selection may read development-versus-initial only')
    scores = {}
    contexts = None
    for checkpoint in checkpoints:
        rows = [r for r in records if r['checkpoint'] == checkpoint]
        ids = [r['context_id'] for r in rows]
        require(rows and len(set(ids)) == len(ids) and all(r['reward'] in (-1, 0, 1) for r in rows), 'Invalid development cells')
        if contexts is None: contexts = set(ids)
        require(set(ids) == contexts, 'Checkpoint contexts differ')
        scores[checkpoint] = float(np.mean([(r['reward'] + 1)/2 for r in rows]))
    return {'selected': min(checkpoints, key=lambda c: (-scores[c], c)), 'scores': scores,
            'selection_scope': 'Development only; final checkpoint is the prespecified primary holdout endpoint'}


def hierarchical_interval(values, *, seed, draws=10000):
    """One row per independent training seed, one column per paired context.

    Context resampling stays within the sampled seed. Columns represent the
    same contexts in an arm contrast. No boundary or baseline duplication counts.
    """
    x = np.asarray(values, dtype=np.float64)
    require(x.ndim == 2 and x.shape[0] >= 3 and x.shape[1] > 0 and np.isfinite(x).all(), 'Three independent seed clusters required')
    require(type(draws) is int and draws >= 1000, 'Bootstrap precision floor')
    rng = np.random.default_rng(seed); estimates = np.empty(draws)
    for i in range(draws):
        selected = rng.integers(0, x.shape[0], x.shape[0])
        estimates[i] = np.mean([np.mean(x[s, rng.integers(0, x.shape[1], x.shape[1])]) for s in selected])
    lo, hi = np.quantile(estimates, [.025, .975])
    return {'mean': float(x.mean()), 'per_training_seed': x.mean(1).tolist(), 'lower95': float(lo), 'upper95': float(hi),
        'independent_training_seeds': x.shape[0], 'unique_contexts_per_seed': x.shape[1], 'bootstrap_draws': draws,
        'limitation': 'Only three seed clusters; interval is a restricted-domain estimate, not ladder evidence'}


def final_statistics(records, schedules, design):
    endpoint = design['games_per_arm_seed']; arrays = {}; report = {}
    expected_total = len(design['training_seeds'])*len(design['arms'])*len(design['baselines'])*design['holdout_contexts']
    require(len(records) == expected_total and all(r['phase'] == 'holdout' and r['checkpoint'] == endpoint for r in records),
            'Exact fixed-final holdout records required')
    for arm in design['arms']:
        arrays[arm] = {}
        for baseline in design['baselines']:
            values = []
            for seed in design['training_seeds']:
                expected = schedules[str(seed)]['holdout']
                rows = [r for r in records if (r['training_seed'], r['arm'], r['baseline']) == (seed, arm, baseline)]
                table = {r['context_id']: r for r in rows}
                require(len(table) == len(rows) == len(expected) >= 512 and set(table) == {r['context_id'] for r in expected},
                        'Missing/duplicated/foreign holdout context')
                for row in expected:
                    r = table[row['context_id']]
                    require(all(r[k] == row[k] for k in ('teams', 'mode', 'learner_side'))
                        and type(r['reward']) is int and r['reward'] in (-1, 0, 1), 'Holdout stratum/outcome drift')
                values.append([(table[r['context_id']]['reward']+1)/2 for r in expected])
            arrays[arm][baseline] = np.array(values)
            report[arm+':'+baseline] = hierarchical_interval(values, seed=design['bootstrap_seed'])
        gain = arrays[arm]['initial'] - .5
        ci = hierarchical_interval(gain, seed=design['bootstrap_seed'])
        ci['minimum_useful_score_gain'] = design['minimum_useful_score_gain']
        ci['verdict'] = 'useful-improvement' if ci['lower95'] > design['minimum_useful_score_gain'] else (
            'below-useful-threshold' if ci['upper95'] < design['minimum_useful_score_gain'] else 'inconclusive')
        report[arm+':primary-gain'] = ci
    report['population-minus-latest:paired-initial'] = hierarchical_interval(
        arrays['population']['initial'] - arrays['latest']['initial'], seed=design['bootstrap_seed'])
    report['strength_claim'] = False
    return report
