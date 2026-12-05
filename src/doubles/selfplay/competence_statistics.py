"""One absolute competence endpoint and declared paired attribution secondaries."""
from .diverse_statistics import crossed_interval
from .restricted_capability import require


def family_outcomes(records):
    """Descriptive ownership counts; no additional tests or independent samples."""
    from collections import Counter
    groups = {}
    for r in records:
        for ownership, side in (('own', r['learner_side']), ('opposing', 1-r['learner_side'])):
            key = (r['seed'], r['arm'], r['phase'], r['opponent'], ownership, r['families'][side])
            groups.setdefault(key, Counter())[r['reward']] += 1
    return {'scope': 'Descriptive own/opposing-family outcomes;no additional inferential claims',
            'rows': [dict(zip(('seed', 'arm', 'phase', 'opponent', 'ownership', 'family'), key),
                         games=sum(v.values()), wins=v[1], draws=v[0], losses=v[-1],
                         score=(v[1]+.5*v[0])/sum(v.values())) for key, v in sorted(groups.items())]}


def statistics(records, m, schedule):
    c = m['design']; table = {}; expected = set()
    for r in records:
        key = (r['seed'], r['arm'], r['phase'], r['opponent'], r['context_id'])
        require(key not in table, 'Duplicate competence endpoint'); table[key] = r
    for seed in c['training_seeds']:
        for split in ('train', 'development', 'final'):
            ids = m['pool']['selected'][split]
            for arm in c['evaluation_policies']:
                for opponent in c['evaluation_opponents']:
                    for row in schedule[str(seed)][split]:
                        key = (seed, arm, split, opponent, row['context_id']); expected.add(key)
                        require(key in table, 'Missing competence endpoint'); r = table[key]
                        require(all(r[k] == row[k] for k in ('teams', 'mode', 'learner_side'))
                                and r['families'] == [m['pool']['teams'][ids[t]]['family_id'] for t in row['teams']]
                                and r['selected_opponent'] == (f'prior-{row["ensemble_member"] % 3}' if opponent == 'ensemble' else opponent)
                                and r['law'] == 'stochastic-v1' and type(r['reward']) is int and r['reward'] in (-1, 0, 1),
                                'Competence family/role/opponent/action-law drift')
    require(expected == table.keys(), 'Foreign competence endpoint')
    report = {}; kwargs = {'seed': c['bootstrap_seed'], 'draws': c['bootstrap_draws']}
    for split in ('train', 'development', 'final'):
        for arm in c['evaluation_policies']:
            for opponent in c['evaluation_opponents']:
                part = [r for r in records if (r['phase'], r['arm'], r['opponent']) == (split, arm, opponent)]
                ci = crossed_interval(part, **kwargs)
                ci['results'] = {name: sum(r['reward'] == v for r in part)
                                 for name, v in (('wins', 1), ('draws', 0), ('losses', -1))}
                report[f'{split}:{arm}:{opponent}'] = ci
    for arm, other in (('candidate', 'parent'), ('candidate', 'warm-only'), ('candidate', 'continuation'),
                       ('warm-only', 'parent'), ('continuation', 'parent')):
        for opponent in c['evaluation_opponents']:
            pairs = []
            for seed in c['training_seeds']:
                for row in schedule[str(seed)]['final']:
                    a = table[(seed, arm, 'final', opponent, row['context_id'])]
                    b = table[(seed, other, 'final', opponent, row['context_id'])]
                    pairs.append(dict(a, value=(a['reward']-b['reward'])/2))
            report[f'paired:{arm}-vs-{other}:{opponent}'] = crossed_interval(pairs, contrast=True, **kwargs)
    primary = dict(report['final:candidate:heuristic']); primary['threshold'] = .5
    primary['verdict'] = 'competence-demonstrated' if primary['lower95'] > .5 else (
        'below-competence-threshold' if primary['upper95'] < .5 else 'inconclusive')
    report['primary'] = primary
    neural = report['paired:candidate-vs-parent:ensemble']
    report['secondary_neural_nonregression'] = {'passed': neural['lower95'] > -.05, 'margin': .05, 'paired_increment': neural}
    report['final_by_mode'] = {f'{arm}:{opponent}:{mode}': crossed_interval(
        [r for r in records if (r['phase'], r['arm'], r['opponent'], r['mode']) == ('final', arm, opponent, mode)], **kwargs)
        for arm in c['evaluation_policies'] for opponent in c['evaluation_opponents'] for mode in ('cts', 'ots')}
    report['confirmatory_claim'] = c['multiplicity']
    report['competitive_strength_claim'] = False
    return report
