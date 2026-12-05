"""First-opportunity lineage, full shard reconciliation and pending-gate rejects."""
import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest
from scipy.stats import binomtest

from src.doubles.selfplay import campaign_preparation as prep
from src.doubles.selfplay import campaign_statistics as stats
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.effects_statistics import application
from src.doubles.selfplay.provenance import file_hash, write_json
from scripts.check_selfplay_campaign_statistics import ShardLedger, validate_run

ROOT = Path(__file__).resolve().parents[2]


def schedule():
    s = strict_json(ROOT / 'tmp/selfplay-p3ac-start-01/schedule.json')
    return {**s, 'design_sha256': file_hash(stats.DESIGN), 'games': s['games'][:4]}


@pytest.fixture(scope='module')
def actual():
    with (ROOT / 'tmp/selfplay-p3ac-main-01/reference.jsonl').open(encoding='utf-8') as f:
        return json.loads(f.readline())


def synthetic(i=0, value=0):
    return {'id': f'g-{i}', 'complete': True, 'boundaries': 1, 'unique_words': 1,
            'selected': {'thaw': value}, 'receipts': {'thaw': {'kind': 'application', 'ordinal': 0}}}


def test_exact_complement_and_old_family_unchanged():
    names = [name for name, _ in stats.family()]
    assert len(names) == 22 and 'secondary-spa-10' in names
    assert all('protect-' + str(n) not in names for n in (81, 243, 729))
    assert all('protect-' + str(n) in names for n in (3, 9, 27))
    old = strict_json(ROOT / 'tmp/selfplay-p3x-statistics-01/run-manifest.json')
    assert not old['applied_family_pass'] and old['test_count'] == 25


def test_actual_first_opportunities_have_original_word_locators(actual):
    result = stats.sample(actual)
    design = strict_json(ROOT / 'config/selfplay/coverage_statistics.json')
    events = [e for frame in actual['boundaries'] for e in frame['mechanics']]
    for label, receipt in result['receipts'].items():
        if receipt['kind'] != 'application':
            continue
        eligible = [(e, application(e, design)) for e in events]
        e, a = next((e, a) for e, a in eligible if a.get('label') == label and a['eligible'])
        assert receipt['ordinal'] == e['ordinal'] and result['selected'][label] == a['success']
    assert result['all_application_checks'] == len(events)
    assert result['opportunity_checks'] == result['unique_words'] == len(events)


def test_failed_first_return_counts_in_denominator():
    t = next(t for t in stats.evaluate([synthetic()])['tests'] if t['id'] == 'thaw')
    assert t['eligible_games'] == 1 and t['successes'] == 0
    assert not t['coverage_pass'] and not t['precision_pass']


def test_intervals_use_22_simultaneous_tests_and_exact_probabilities():
    rows = [synthetic(i, int(i < 20)) for i in range(80)]
    result = stats.evaluate(rows)
    t = next(t for t in result['tests'] if t['id'] == 'thaw')
    ci = binomtest(20, 80).proportion_ci(confidence_level=1-.05/22, method='exact')
    assert t['exact_probability'] == [1, 4]
    assert t['interval'] == pytest.approx(list(ci))
    assert result['bonferroni_threshold'] == .01/22
    assert not result['ordinary_family_pass'] and result['post_review_sample_credit'] == 0


@pytest.mark.parametrize('change', ['duplicate', 'prefix', 'bool-outcome', 'float-outcome',
                                  'rare-cell', 'missing-receipt', 'negative-count'])
def test_invalid_samples_cannot_create_statistics(change):
    rows = [synthetic()]
    if change == 'duplicate': rows.append(copy.deepcopy(rows[0]))
    elif change == 'prefix': rows[0]['complete'] = False
    elif change == 'bool-outcome': rows[0]['selected']['thaw'] = False
    elif change == 'float-outcome': rows[0]['selected']['thaw'] = 0.0
    elif change == 'rare-cell': rows[0]['selected']['protect-729'] = 0
    elif change == 'missing-receipt': rows[0]['receipts'] = {}
    else: rows[0]['boundaries'] = -1
    with pytest.raises(ValueError): stats.evaluate(rows)


@pytest.mark.parametrize('change', ['prefix', 'ordinal', 'missing-word', 'constructor-gender'])
def test_actual_trace_tampering_rejects_before_statistics(actual, change):
    game = copy.deepcopy(actual)
    if change == 'prefix': game['complete'] = False
    elif change == 'ordinal': game['boundaries'][0]['mechanics'][0]['ordinal'] = 999
    elif change == 'missing-word': game['boundaries'][-1]['gen5']['post_entry_words'].pop()
    else:
        draw = next(d for d in game['initial']['chance']['state']['startup']['draws'] if d['role']=='gender')
        game['preview']['constructor_genders'][draw['uid']//6][draw['uid']%6] = 'bad'
    with pytest.raises(ValueError): stats.sample(game)


def test_nominal_values_do_not_replace_observed_precision():
    assert len(stats.nominal_requirements()) == 22
    assert all(n >= 64 for n in stats.nominal_requirements().values())
    result = stats.evaluate([])
    assert len(result['coverage_missing']) == len(result['precision_missing']) == 22
    assert not result['distribution_rejections'] and not result['ordinary_family_pass']


@pytest.mark.parametrize('policy', ['burn', 'freeze', 'contact', 'terrain', 'moonblast'])
def test_both_validators_accept_same_public_policy(policy):
    s = schedule(); s['games'][0]['mechanics_policy'] = policy
    assert prep.validate_schedule(s) == s
    script = "const d=require('./scripts/selfplay_campaign_driver');d.validate(JSON.parse(process.argv[1]),JSON.parse(process.argv[2]),process.argv[3]);"
    r = subprocess.run(['node', '-e', script, json.dumps(s), json.dumps(prep.specification()), file_hash(stats.DESIGN)], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize('change', ['repeat-seed', 'extra', 'policy', 'seed', 'pool', 'admission'])
def test_python_and_direct_node_reject_before_engine(change, tmp_path):
    s = schedule()
    if change == 'repeat-seed': s['games'][1]['construction_seed'] = s['games'][0]['construction_seed']
    elif change == 'extra': s['games'][0]['patches'] = []
    elif change == 'policy': s['games'][0]['mechanics_policy'] = 'witness-search'
    elif change == 'seed': s['games'][0]['seed'] = True
    elif change == 'pool': s['games'][0]['teams'] = [0, 2]
    else: s['admission'] = True
    with pytest.raises(ValueError): prep.validate_schedule(s)
    p = tmp_path/'bad.json'; write_json(p, s)
    out = ROOT/'tmp'/('p3ad-node-reject-'+tmp_path.name)
    r = subprocess.run(['node','scripts/selfplay_campaign_oracle.js','missing-engine','missing-cohort','missing-dex',str(p),str(out),'missing-cert','missing-build'], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode and 'Closed driver' in r.stderr and not out.exists()


def test_ledger_permits_reversed_arrival_and_requires_every_exact_shard():
    s = schedule(); shards = [{'ids':[r['id'] for r in s['games'][:2]]}, {'ids':[r['id'] for r in s['games'][2:]]}]
    ledger = ShardLedger(s, shards)
    ledger.add(s['games'][2:])
    with pytest.raises(ValueError, match='Missing'): ledger.finish()
    ledger.add(s['games'][:2]); ledger.finish()
    with pytest.raises(ValueError): ledger.add(s['games'][:2])


@pytest.mark.parametrize('change', ['seed', 'policy', 'roster', 'partial', 'order'])
def test_ledger_rejects_substitution_and_partial_shards(change):
    s = schedule(); ledger = ShardLedger(s, [{'ids':[r['id'] for r in s['games']]}])
    rows = copy.deepcopy(s['games'])
    if change == 'seed': rows[0]['seed'] ^= 1
    elif change == 'policy': rows[0]['mechanics_policy'] = 'moonblast'
    elif change == 'roster': rows[0]['permutations'][0].reverse()
    elif change == 'partial': rows.pop()
    else: rows.reverse()
    with pytest.raises(ValueError): ledger.add(rows)


@pytest.mark.parametrize('key', ['errors', 'complete_diagnostic_games', 'full_actor_sides',
                                'raw_snapshot_states', 'gen5_restored_boundaries',
                                'flinch_restored_boundaries', 'legal_prefixes', 'admission_games'])
def test_incomplete_comparison_rejects_even_if_other_checks_pass(key):
    m = strict_json(ROOT/'tmp/selfplay-p3ac-main-01/run-manifest.json')
    rows = strict_json(Path(m['artifacts']['schedule.json']['path']))['games']
    m[key] = m.get(key, 0) + 1
    with pytest.raises(ValueError, match='full actor'): validate_run(m, rows, m['build'])


@pytest.mark.parametrize('forged', [False, True])
def test_pending_preparation_has_no_admission_path(monkeypatch, forged):
    monkeypatch.setattr(prep, 'read_preparation', lambda p: ({'admission_campaign_allowed': forged}, {}))
    with pytest.raises(ValueError, match='never authorizes'): prep.require_admission_ready(Path('pending'))


def test_invalid_python_input_rejects_before_native_or_output(tmp_path):
    s = schedule(); s['games'][0]['patches'] = []
    p = tmp_path/'bad.json'; write_json(p, s); out = tmp_path/'absent'
    r = subprocess.run([sys.executable,'scripts/check_selfplay_campaign.py','--build','missing-build','--schedule',str(p),'--out',str(out)], cwd=ROOT, capture_output=True, text=True, timeout=30)
    assert r.returncode and 'Unsupported row keys' in r.stderr and not out.exists()
