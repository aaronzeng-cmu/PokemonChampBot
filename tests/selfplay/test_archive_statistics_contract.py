"""Statistical replay binds its executing code, including without a baseline."""
import copy
import json
from pathlib import Path

import pytest

from scripts import check_selfplay_archive_statistics as checker
from src.doubles.selfplay import archive_statistics_contract as contract
from src.doubles.selfplay.provenance import file_hash

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / 'tmp/selfplay-p3af-archive-04/run-manifest.json'


def original_runs():
    m = json.loads(ARCHIVE.read_text(encoding='utf-8'))
    return [json.loads((ARCHIVE.parent / r['run_metadata']).read_text(encoding='utf-8'))
            for r in m['entries']]


@pytest.mark.parametrize('name', contract.DEPENDENCIES)
def test_each_changed_statistical_dependency_rejects(name, monkeypatch):
    actual = contract.file_hash
    monkeypatch.setattr(contract, 'file_hash',
                        lambda path: '0' * 64 if path == ROOT / name else actual(path))
    with pytest.raises(ValueError, match='Pinned statistical implementation changed'):
        contract.pinned_dependencies(original_runs())


def test_current_sampler_must_match_the_archived_sampler():
    originals = original_runs()
    originals[0]['artifacts']['source/src/doubles/selfplay/campaign_statistics.py']['sha256'] = '0' * 64
    with pytest.raises(ValueError, match='differs from replay contract'):
        contract.pinned_dependencies(originals)


def test_absent_primary_sampler_is_not_silently_supplemented():
    originals = original_runs()
    del originals[0]['artifacts']['source/src/doubles/selfplay/campaign_statistics.py']
    with pytest.raises(ValueError, match='sampler binding missing'):
        contract.pinned_dependencies(originals)


def test_legacy_transitive_bindings_are_explicitly_supplemented():
    result = contract.pinned_dependencies(original_runs())
    assert set(result['dependencies']) == set(contract.DEPENDENCIES)
    assert 'src/doubles/selfplay/effects_statistics.py' in result['historical_bindings_supplemented']
    assert 'src/doubles/selfplay/campaign_statistics.py' not in result['historical_bindings_supplemented']


def test_changed_calculation_runtime_rejects(monkeypatch):
    monkeypatch.setattr(contract, 'runtime', lambda: {'python': 'other'})
    with pytest.raises(ValueError, match='contract/runtime drift'):
        contract.pinned_dependencies(original_runs())


def test_source_drift_rejects_before_sampling_without_optional_baseline(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, 'fresh_output', lambda p: p)
    actual = contract.file_hash
    target = ROOT / 'src/doubles/selfplay/effects_statistics.py'
    monkeypatch.setattr(contract, 'file_hash', lambda p: '0' * 64 if p == target else actual(p))
    monkeypatch.setattr(checker, 'sample', lambda g: pytest.fail('Drift must reject before sampling'))
    with pytest.raises(ValueError, match='Pinned statistical implementation changed'):
        checker.check(ARCHIVE, tmp_path / 'result')
    assert not (tmp_path / 'result').exists()


def test_drift_during_sampling_rejects_before_sealing(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, 'fresh_output', lambda p: p)
    actual_hash, actual_sample = contract.file_hash, checker.sample
    changed = False
    target = ROOT / 'src/doubles/selfplay/mechanics_statistics.py'

    def observed_hash(path):
        return '0' * 64 if changed and path == target else actual_hash(path)

    def sample(game):
        nonlocal changed
        result = actual_sample(game)
        changed = True
        return result

    monkeypatch.setattr(contract, 'file_hash', observed_hash)
    monkeypatch.setattr(checker, 'sample', sample)
    with pytest.raises(ValueError, match='Pinned statistical implementation changed'):
        checker.check(ARCHIVE, tmp_path / 'result')
    assert not (tmp_path / 'result').exists()


def test_successful_replay_seals_all_executed_statistical_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(checker, 'fresh_output', lambda p: p)
    result = checker.check(ARCHIVE, tmp_path / 'result',
                           ROOT / 'tmp/selfplay-p3ae-statistics-01/run-manifest.json')
    m = json.loads(result.read_text(encoding='utf-8'))
    assert m['exact_sample_and_verdict_parity']
    for name in contract.SOURCES:
        record = m['artifacts']['source/' + name]
        assert record['sha256'] == file_hash(ROOT / name)
        assert Path(record['path']).read_bytes() == (ROOT / name).read_bytes()
    assert m['statistical_consumer']['runtime'] == contract.runtime()
    assert m['admission_games'] == 0
