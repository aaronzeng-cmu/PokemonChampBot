"""One prespecified competent-opponent contrast; paired crossed-family inference."""
from .diverse_statistics import crossed_interval
from .restricted_capability import require


def statistics(records, m, schedules):
    c = m['design']; table = {}; expected = set()
    for r in records:
        key = (r['seed'], r['arm'], r['phase'], r['opponent'], r['context_id'])
        require(key not in table, 'Duplicated tactical outcome'); table[key] = r
    for seed in c['training_seeds']:
        for split in ('train', 'development', 'final'):
            ids = m['pool']['selected'][split]
            for arm in ['parent'] + c['arms']:
                for opponent in c['evaluation_opponents']:
                    for row in schedules[str(seed)][split]:
                        key = (seed, arm, split, opponent, row['context_id']); expected.add(key)
                        require(key in table, 'Missing paired tactical endpoint'); r = table[key]
                        require(all(r[k] == row[k] for k in ('teams', 'mode', 'learner_side'))
                            and r['families'] == [m['pool']['teams'][ids[t]]['family_id'] for t in row['teams']]
                            and r['selected_opponent'] == (f'prior-{row["ensemble_member"] % 3}' if opponent == 'ensemble' else opponent)
                            and r['law'] == 'stochastic-v1' and type(r['reward']) is int and r['reward'] in (-1, 0, 1),
                            'Tactical family/mode/law/outcome drift')
    require(expected == set(table), 'Foreign tactical endpoint')
    report = {}; draws = c['bootstrap_draws']; rng = c['bootstrap_seed']
    for split in ('train', 'development', 'final'):
        for arm in ['parent'] + c['arms']:
            for opponent in c['evaluation_opponents']:
                part = [r for r in records if (r['phase'], r['arm'], r['opponent']) == (split, arm, opponent)]
                ci = crossed_interval(part, seed=rng, draws=draws)
                ci['results'] = {n: sum(r['reward'] == v for r in part) for n, v in (('wins', 1), ('draws', 0), ('losses', -1))}
                report[f'{split}:{arm}:{opponent}'] = ci
    for arm in c['arms']:
        for opponent in c['evaluation_opponents']:
            pairs = []
            for seed in c['training_seeds']:
                for row in schedules[str(seed)]['final']:
                    a = table[(seed, arm, 'final', opponent, row['context_id'])]
                    b = table[(seed, 'parent', 'final', opponent, row['context_id'])]
                    pairs.append(dict(a, value=(a['reward']-b['reward'])/2))
            report[f'paired:{arm}:{opponent}'] = crossed_interval(pairs, seed=rng, draws=draws, contrast=True)
    # Matched-arm contrasts isolate exposure and supervision. They remain
    # declared secondaries rather than additional confirmatory discoveries.
    for arm, comparator in (('mixed', 'control'), ('teacher-mixed', 'control'), ('teacher-mixed', 'mixed'),
        ('typed-teacher-mixed','control'),('typed-teacher-mixed','mixed'),('typed-teacher-mixed','teacher-mixed')):
        for opponent in c['evaluation_opponents']:
            pairs = []
            for seed in c['training_seeds']:
                for row in schedules[str(seed)]['final']:
                    a = table[(seed, arm, 'final', opponent, row['context_id'])]
                    b = table[(seed, comparator, 'final', opponent, row['context_id'])]
                    pairs.append(dict(a, value=(a['reward']-b['reward'])/2))
            report[f'paired:{arm}-vs-{comparator}:{opponent}'] = crossed_interval(pairs, seed=rng, draws=draws, contrast=True)
    primary = dict(report[f'paired:{c["primary_arm"]}:{c["primary_opponent"]}'])
    primary['threshold'] = c['minimum_useful_paired_gain']
    primary['verdict'] = 'useful-improvement' if primary['lower95'] > primary['threshold'] else (
        'below-useful-threshold' if primary['upper95'] < primary['threshold'] else 'inconclusive')
    absolute = report[f'final:{c["primary_arm"]}:{c["primary_opponent"]}']
    ensemble = report[f'paired:{c["primary_arm"]}:ensemble']
    report['primary'] = primary
    report['absolute_competence'] = {'threshold': .5, 'point_estimate_reaches_threshold': absolute['mean'] >= .5,
        'lower95_reaches_threshold': absolute['lower95'] >= .5, 'score': absolute}
    report['neural_nonregression'] = {'margin': c['neural_nonregression_margin'],
        'passed': ensemble['lower95'] > -c['neural_nonregression_margin'], 'paired_increment': ensemble}
    # Mode results are descriptive secondaries, not additional unadjusted
    # confirmatory discoveries or a way to replace the frozen primary contrast.
    report['final_by_mode'] = {}
    for arm in ['parent'] + c['arms']:
        for opponent in c['evaluation_opponents']:
            for mode in ('cts', 'ots'):
                part = [r for r in records if (r['phase'], r['arm'], r['opponent'], r['mode']) == ('final', arm, opponent, mode)]
                report['final_by_mode'][f'{arm}:{opponent}:{mode}'] = crossed_interval(part, seed=rng, draws=draws)
    report['confirmatory_claim'] = 'Only typed-teacher-mixed paired heuristic gain is primary;all other contrasts/mode checks secondary'
    report['competitive_strength_claim'] = False
    return report
