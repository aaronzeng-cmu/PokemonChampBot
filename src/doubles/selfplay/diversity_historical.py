"""Bind expanded diagnostics to the unchanged historical application selector.

The original source consumers are observed; native comparison independently
checks their words, state and raw journals. This adds no native context oracle,
conditional IID theorem, certificate or training authority.
"""
from .campaign_statistics import sample
from .mechanics_statistics import validate_observations
from .provenance import digest
BOUNDARIES = {'move', 'switch', 'drag', 'replace', 'upkeep', 'turn', 'win', 'tie'}


def historical_game(game, row):
    if (game['id'] != row['id'] or game['complete'] is not True
            or row.get('historical_audit') is not True or row.get('audit_rng') is not True
            or row.get('perturb', 'none') != 'none' or game['boundaries'][-1]['state']['phase'] != 4):
        raise ValueError('Complete unperturbed historical collection required')
    initial = game['initial']
    if initial['historical'] != [] or initial['words'] != []:
        raise ValueError('Unexpected post-entry observations at entry')
    genders = game['preview']['constructor_genders']
    if len(genders) != 2 or any(len(side) != 6 for side in genders):
        raise ValueError('Full original constructor roster required')
    frames = []
    for frame in game['boundaries']:
        events = frame['historical']
        log = frame['proof']['protocol']['logging']['lines']
        for i, e in enumerate(events):
            app = e['application']; scope = app['scope']
            end = next((x['log_position'] for x in events[i+1:] if x['channel'] == 7), len(log))
            start = e['log_position']
            if type(start) is not int or type(end) is not int or not 0 <= start <= end <= len(log):
                raise ValueError('Historical log bounds changed')
            stop = next(((j, line.split('|')[1]) for j, line in enumerate(log[start:end], start)
                         if len(line.split('|')) > 1 and line.split('|')[1] in BOUNDARIES), (end, None))
            expected = {'schema': 'action-delimited-application-v1', 'start': start,
                        'end': stop[0], 'raw_end': end, 'stop': stop[1]}
            if (scope['schema'] != 'action-delimited-application-v1'
                    or scope != expected
                    or not 0 <= scope['start'] <= scope['end'] <= scope['raw_end'] <= len(log)
                    or scope['start'] != e['log_position']
                    or [('|t:|<wall-clock>' if x.startswith('|t:|') else x) for x in app['lines']] != log[scope['start']:scope['end']]
                    or [('|t:|<wall-clock>' if x.startswith('|t:|') else x) for x in app['raw_lines']] != log[scope['start']:scope['raw_end']]):
                raise ValueError('Historical application detached from compared raw log')
        frames.append({'mechanics': events, 'gen5': {'post_entry_words': frame['words']},
                       'chance': {'state': {'semantic': frame['proof']['semantic']}}})
    adapted = {'id': digest({'seed': row['construction_seed'], 'row': row}), 'complete': True,
               'preview': {'constructor_genders': genders},
               'initial': {'chance': {'state': {'startup': initial['proof']['protocol']['startup']}}},
               'boundaries': frames}
    validate_observations(adapted)
    return adapted


def collect(game, row):
    return sample(historical_game(game, row))
