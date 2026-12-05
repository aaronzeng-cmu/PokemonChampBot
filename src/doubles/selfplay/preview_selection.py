"""Legal, actor-only team-preview alternatives and a training-only selector."""
from collections import Counter

import numpy as np

from .diverse_coordinates import canonical
from .diverse_opponents import JointHeuristic
from .restricted_capability import require


ROLES = ('parent', 'lead', 'roster', 'coverage')
FEATURES = ('coverage', 'lead_move_coverage', 'party_move_coverage', 'lead_worst_matchup',
            'lead_type_safety', 'party_type_safety', 'slowest_lead_speed',
            'lead_control_moves', 'lead_alternative', 'roster_alternative', 'coverage_alternative')
CONTROL_MOVES = frozenset(('fakeout', 'tailwind', 'trickroom', 'icywind', 'electroweb',
                           'followme', 'ragepowder', 'spore', 'taunt'))
RIDGE_PENALTY = 16.
SWITCH_THRESHOLD = .025


def preview_alternatives(orders, parent, scores):
    """Choose a single promotion, a single reserve replacement and the global heuristic."""
    require(len(orders) == len(scores) and len(set(orders)) == len(orders)
            and 0 <= parent < len(orders), 'Invalid ordered preview menu')
    base = orders[parent]
    lead, roster = [], []
    for i, order in enumerate(orders):
        changed = [j for j,(a,b) in enumerate(zip(base, order, strict=True)) if a != b]
        if len(changed) == 2 and changed[0] < 2 <= changed[1] and set(order) == set(base):
            lead.append(i)
        if len(changed) == 1 and changed[0] >= 2 and set(order) != set(base):
            roster.append(i)
    def best(indices):
        return max(indices, key=lambda i: (scores[i], -i), default=None)
    return {'parent': parent, 'lead': best(lead), 'roster': best(roster), 'coverage': best(range(len(orders)))}


class PreviewCoverage:
    """Type and current own-move features, with no access to the other preview choice."""

    def __init__(self, dex):
        self.heuristic = JointHeuristic(dex)
        self.moves = {int(move['numeric_id']): move for move in dex['moves']}

    def candidates(self, actor, parent_candidate):
        require(actor.phase == 'preview', 'Preview selector requires a preview actor')
        chart = canonical(actor)
        own = chart.actor.observation
        members = [int(row[0]) for row in own['own']]
        opponents = [int(row[0]) for row in own['preview']]
        orders = [tuple(row) for row in chart.actor.preview_orders.tolist()]
        types = self.heuristic.species
        effect = self.heuristic.effectiveness
        attack = np.array([[max(effect(t, f) for t in types[m]['types']) for f in opponents] for m in members])
        defense = np.array([[max(effect(t, m) for t in types[f]['types']) for f in opponents] for m in members])
        coverage = [sum(values) for values in attack.tolist()]
        scores = [sum((4-k)*coverage[i] for k,i in enumerate(order)) for order in orders]
        positions = preview_alternatives(orders, chart.to_canonical[parent_candidate], scores)
        strength, control = [], []
        for i, member in enumerate(members):
            moves = [self.moves[int(row[0])] for row in own['own_moves'][i] if row[0]]
            damaging = [m for m in moves if m['category'] != 'Status' and m['base_power'] > 0]
            strength.append([max((m['base_power']/100. * (1. if m['accuracy'] is True else m['accuracy']/100.)
                                  * (1.5 if m['type'] in types[member]['types'] else 1.)
                                  * effect(m['type'], opponent) for m in damaging), default=0.)
                             for opponent in opponents])
            control.append(any(m['id'] in CONTROL_MOVES for m in moves))
        strength = np.array(strength)
        candidates = {}
        aliases = {}
        for role, index in positions.items():
            if index is None:
                aliases[role] = None
                continue
            candidate = chart.to_original[index]
            alias = next((name for name, data in candidates.items() if data['candidate'] == candidate), None)
            if alias is not None:
                aliases[role] = alias
                continue
            four = list(orders[index]); leads = four[:2]
            features = (scores[index]/60., strength[leads].max(axis=0).mean(),
                        strength[four].max(axis=0).mean(), strength[leads].max(axis=0).min(),
                        np.mean(1/(1+defense[leads].min(axis=0))), np.mean(1/(1+defense[four].min(axis=0))),
                        min(own['stats'][k,5] for k in leads)/200., sum(control[k] for k in leads)/2.)
            candidates[role] = {'candidate': candidate, 'order': actor.preview_orders[candidate].tolist(),
                                'features': [float(x) for x in features] + [int(role == name) for name in ROLES[1:]]}
            aliases[role] = role
        return candidates, aliases


def difference(context, role):
    return np.subtract(context['candidates'][role]['features'], context['candidates']['parent']['features'])


def fit_selector(training):
    """Regress paired terminal score deltas, weighting each training context equally."""
    data, targets, weights = [], [], []
    for context in training:
        require(context['partition'] == 'train', 'Preview fitting is restricted to training contexts')
        values = context['scores']
        require(set(values) == set(context['candidates']), 'Incomplete training outcomes')
        for role in context['candidates']:
            if role != 'parent':
                data.append(difference(context, role))
                targets.append(float(np.mean(np.subtract(values[role], values['parent']))))
                weights.append(1/(len(values)-1))
    require(data, 'No legal training preview comparisons')
    x = np.stack(data)
    weight = np.array(weights)
    scale = np.maximum(np.sqrt(np.average(np.square(x), axis=0, weights=weight)), .10)
    scaled = x/scale
    normal = scaled.T @ (weight[:, None]*scaled) + RIDGE_PENALTY*np.eye(len(FEATURES))
    coefficient = np.linalg.solve(normal, scaled.T @ (weight*np.array(targets))) / scale
    require(np.isfinite(coefficient).all(), 'Nonfinite preview selector')
    return {'schema': 'preview-paired-ridge-v1', 'features': list(FEATURES), 'coefficient': coefficient.tolist(),
            'threshold': SWITCH_THRESHOLD, 'ridge_penalty': RIDGE_PENALTY, 'training_contexts': len(training),
            'training_comparisons': len(data)}


def select_preview(candidates, selector):
    """Score only the legal alternatives supplied by this actor's preview."""
    values = {role: 0. if role == 'parent' else float(difference({'candidates': candidates}, role)
                                                     @ selector['coefficient']) for role in candidates}
    best = max(values, key=lambda k: (values[k], -ROLES.index(k)))
    return (best if values[best] >= selector['threshold'] else 'parent'), values


def order_receipt(actor, order, permutation):
    return {'preview_positions': order, 'source_roster_positions': [permutation[i] for i in order],
            'species': [int(actor.observation['own'][i,0]) for i in order],
            'ordered_leads': order[:2], 'ordered_reserves': order[2:]}


def opportunity(context):
    """Describe two-stream hindsight and cross-stream performance independently of selection."""
    scores = context['scores']
    parent = scores['parent']
    best = lambda stream: max(scores, key=lambda k: (scores[k][stream], -ROLES.index(k)))
    paired = {role: np.subtract(values, parent).tolist() for role, values in scores.items()}
    return {'best_of_menu_gain': max(float(np.mean(ds)) for ds in paired.values()),
            'cross_stream_gain': sum(paired[best(i)][1-i] for i in (0,1))/2.,
            'stream_directions': {role: dict(Counter((d > 0)-(d < 0) for d in ds))
                                  for role, ds in paired.items() if role != 'parent'}}
