"""The proposed 22-cell complement, with first-opportunity selection receipts.

This computes a separate diagnostic family. It never promotes a source contract,
repairs an old statistical family, or counts a diagnostic game toward admission.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from scipy.stats import binomtest

from .closed_driver import strict_json
from .effects_statistics import (application, cells, combined_branch, game_sample,
                                 interval, nominal_trials, width_limit)
from .mechanics_statistics import game_samples
from .provenance import file_hash
from .rare_protect_gate import specification as gate_specification

ROOT = Path(__file__).resolve().parents[3]
DESIGN = ROOT / 'config/selfplay/campaign_statistics.json'


def specification():
    d = strict_json(DESIGN)
    gate = gate_specification()
    if (d['schema'] != 'ordinary-campaign-design-v1'
            or d['family'] != gate['ordinary_family']
            or d['admission_minimum'] != gate['admission_minimum']
            or d['review_status'] != 'pending_independent_review'
            or any(d[k] is not False for k in ('admission', 'admission_campaign_allowed',
                                               'complete_supported_domain_contract'))):
        raise ValueError('Pending ordinary-family specification drift')
    for key in ('gate', 'source_candidate', 'application_design'):
        row = d[key]
        if file_hash(ROOT / row['path']) != row['sha256']:
            raise ValueError('Changed bound ordinary-family input: ' + key)
    return d


def parameters():
    f = specification()['family']
    return {**f, 'confidence': f['simultaneous_confidence']}


def family():
    d = specification()
    old = strict_json(ROOT / d['application_design']['path'])
    kept = set(d['family']['cells'])
    result = [(name, p) for name, p in cells(old) if name in kept]
    if [name for name, _ in result] != d['family']['cells'] or len(result) != 22:
        raise ValueError('Exactly the prospective 22 cells are required')
    return result


@lru_cache(maxsize=1)
def nominal_requirements():
    """Planning values, never substitutes for realized confidence intervals."""
    d = parameters()
    return {name: nominal_trials(p, d, 22) for name, p in family()}


def sample(game):
    """Select once per cell/game, including failures; retain pre-return locators.

    The existing actual-application checks run on *every* event, including rare
    Protect, blocked applications and later opportunities that are not sampled.
    Receipts identify the first eligible return; no search for a successful proc.
    """
    if game['complete'] is not True:
        raise ValueError('Incomplete/prefix game cannot enter the ordinary family')
    d = specification()
    applied = strict_json(ROOT / d['application_design']['path'])
    baseline = game_sample(game, applied)
    # Also enforce ordinal, randomChance return and actual ordering consumers.
    opportunity = game_samples(game, strict_json(ROOT / 'config/selfplay/mechanics_statistics.json'))
    allowed = set(d['family']['cells'])
    selected, receipts, groups = {}, {}, {}

    def choose(label, value, receipt):
        if label in allowed and label not in selected:
            selected[label] = value
            receipts[label] = receipt

    for boundary, frame in enumerate(game['boundaries']):
        for e in frame['mechanics']:
            a = application(e, applied)
            if a['scope'] == 'checked-application' and a['eligible']:
                choose(a['label'], a['success'], {'kind': 'application', 'boundary': boundary,
                       'ordinal': e['ordinal'], 'role': e['role']})
            if e['move']:
                groups.setdefault(e['move']['group'], []).append(e)
    for index, draw in enumerate(game['initial']['chance']['state']['startup']['draws']):
        if draw['to'] - draw['from'] == 2:
            choose('startup-' + draw['role'], int(draw['result'] == draw['from']),
                   {'kind': 'startup', 'index': index, 'role': draw['role']})
    for group, events in groups.items():
        branch = combined_branch(events)
        if branch is None:
            continue
        first = next(e for e in events if e['role'] == 'paralysis'
                     and e['move']['id'] == 'protect'
                     and e['application']['before']['source']['stall'] == 3
                     and e['application']['before']['will_act'])
        for label in ('par-block', 'protect-success', 'protect-failure'):
            choose('combined-' + label, int(branch == label),
                   {'kind': 'combined', 'group': group, 'ordinal': first['ordinal']})
        break
    expected = {k: v for k, v in baseline['selected'].items() if k in allowed}
    if selected != expected:
        raise ValueError('First-opportunity receipt disagrees with application selector')
    return {**{k: baseline[k] for k in ('id', 'complete', 'boundaries', 'unique_words', 'coverage')},
            'selected': selected, 'receipts': receipts,
            'all_application_checks': len(baseline['application_checks']),
            'excluded_rare_selected': sorted(set(baseline['selected']) - allowed),
            'opportunity_checks': opportunity['events']}


def evaluate(samples):
    d = parameters()
    expected = family()
    ids = [s['id'] for s in samples]
    if any(type(x) is not str or not x for x in ids) or len(set(ids)) != len(ids):
        raise ValueError('Unique game identities required')
    allowed = {name for name, _ in expected}
    for s in samples:
        if s['complete'] is not True:
            raise ValueError('Complete games required')
        if set(s['selected']) - allowed or set(s['receipts']) != set(s['selected']):
            raise ValueError('Unexpected cell or absent selection receipt')
        if any(type(v) is not int or v not in (0, 1) for v in s['selected'].values()):
            raise ValueError('Binary actual outcomes required')
        if any(type(s[k]) is not int or s[k] < 0 for k in ('boundaries', 'unique_words')):
            raise ValueError('Invalid sample counters')
    tests = []
    nominal = nominal_requirements()
    for name, p in expected:
        values = [s['selected'][name] for s in samples if name in s['selected']]
        n, k = len(values), sum(values)
        ci = list(interval(k, n, 22, d))
        limit = width_limit(p, d)
        pvalue = float(binomtest(k, n, float(p)).pvalue) if n else None
        tests.append({'id': name, 'eligible_games': n, 'successes': k,
                      'exact_probability': [p.numerator, p.denominator], 'interval': ci,
                      'width_limit': limit, 'nominal_required_games': nominal[name],
                      'pvalue': pvalue, 'coverage_pass': n >= d['minimum_eligible_games'],
                      'precision_pass': ci[1] - ci[0] <= limit,
                      'distribution_rejected': pvalue is not None and pvalue < d['familywise_alpha'] / 22})
    missing = [t['id'] for t in tests if not t['coverage_pass']]
    imprecise = [t['id'] for t in tests if not t['precision_pass']]
    rejected = [t['id'] for t in tests if t['distribution_rejected']]
    return {'schema': 'ordinary-family-statistics-v1', 'tests': tests, 'test_count': 22,
            'games': len(samples), 'complete_games': len(samples),
            'boundaries': sum(s['boundaries'] for s in samples),
            'unique_words': sum(s['unique_words'] for s in samples),
            'coverage_missing': missing, 'precision_missing': imprecise,
            'distribution_rejections': rejected,
            'ordinary_family_pass': not missing and not imprecise and not rejected,
            'bonferroni_threshold': d['familywise_alpha'] / 22,
            'null': d['null'], 'prior_families_pooled': False,
            'post_review_sample_credit': 0, 'selected_witness_frequency_credit': 0,
            'complete_supported_domain_contract': False, 'native_training_teams_admitted': 0,
            'admission_games': 0, 'admission_boundaries': 0, 'strength': 'unmeasured'}
