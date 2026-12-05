"""Bounded trajectory lifetimes and unchanged strict evaluation receipts."""
import copy
import gc
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest

from src.doubles.selfplay import experiment_storage as storage
from src.doubles.selfplay import learning_experiment as runner
from src.doubles.selfplay import experiment_design as design
from src.doubles.selfplay.batched_pilot import write_games
from src.doubles.selfplay.provenance import write_json, file_hash
from src.doubles.selfplay.three_team_pilot_audit import load_group
from src.doubles.selfplay.restricted_capability import ROOT


def game():
    return {'complete': True, 'terminated': True, 'truncated': False, 'boundaries': 1,
            'actor_decisions': 0, 'trajectories': [[], []], 'rewards': [1, -1]}


@pytest.mark.parametrize('size', [1, 6, 64])
def test_flat_storage_exactly_matches_accepted_writer(tmp_path, size):
    rows = [{'id': i} for i in range(145)]
    games = [game() for _ in rows]
    original = write_games(tmp_path/'original', rows, games, 'version')
    writer = storage.GameWriter(tmp_path/'bounded', rows, 'version')
    for i in range(0, len(rows), size): writer.append(rows[i:i+size], games[i:i+size])
    assert writer.finish() == original
    assert file_hash(tmp_path/'original/games.json') == file_hash(tmp_path/'bounded/games.json')
    for row in original:
        assert file_hash(tmp_path/'original'/row['file']) == file_hash(tmp_path/'bounded'/row['file'])
    index = storage.checked_index(tmp_path/'bounded', rows)
    loaded = []
    for i in range(0, len(rows), size): loaded += storage.read_batch(tmp_path/'bounded', rows[i:i+size], index[i:i+size])
    assert loaded == load_group(tmp_path/'bounded', rows)[1] == games


@pytest.mark.parametrize('value', [0, -1, 65, True, 3.5, '64', None])
def test_invalid_evaluation_chunk_rejected(value):
    c = runner.archive.strict_json(ROOT/design.CONFIG)
    c['evaluation_chunk_games'] = value
    with pytest.raises(ValueError): design.validate(c)
    with pytest.raises(ValueError): storage.chunk_size(c)


@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'reorder', 'foreign', 'extra', 'directory',
                                    'filename', 'size', 'hash', 'semantic', 'rewards', 'decisions', 'partial'])
def test_bounded_reader_keeps_all_integrity_checks(tmp_path, mutation):
    rows = [{'id': i} for i in range(2)]
    folder = tmp_path/'games'; write_games(folder, rows, [game(), game()], 'version')
    index = runner.archive.strict_json(folder/'games.json')
    if mutation == 'missing': index.pop()
    if mutation == 'duplicate': index[1] = index[0]
    if mutation == 'reorder': index.reverse()
    if mutation == 'foreign': index[1]['id'] = 88
    if mutation == 'extra': (folder/'extra').write_text('unexpected')
    if mutation == 'directory': (folder/'extra-dir').mkdir()
    if mutation == 'filename': index[0]['file'] = '../game-0.json.gz'
    if mutation == 'size': index[0]['storage']['bytes'] += 1
    if mutation == 'hash': index[0]['storage']['sha256'] = '0'*64
    if mutation == 'semantic': index[0]['semantic_sha256'] = '0'*64
    if mutation == 'rewards': index[0]['rewards'] = [-1, 1]
    if mutation == 'decisions': index[0]['actor_decisions'] = 9
    if mutation == 'partial': index[0]['complete'] = False
    write_json(folder/'games.json', index)
    with pytest.raises(ValueError):
        checked = storage.checked_index(folder, rows)
        storage.read_batch(folder, rows, checked)


def test_writer_preserves_failed_prefix_and_rejects_replacement(tmp_path):
    rows = [{'id': i} for i in range(3)]
    writer = storage.GameWriter(tmp_path/'games', rows, 'v')
    writer.append(rows[:1], [game()])
    with pytest.raises(ValueError): writer.finish()
    with pytest.raises(ValueError): writer.append(rows[:1], [game()])
    bad = game(); bad['truncated'] = True
    with pytest.raises(ValueError): writer.append(rows[1:2], [bad])
    assert runner.archive.strict_json(tmp_path/'games/games.json') == writer.records
    assert len(writer.records) == 1
    with pytest.raises(FileExistsError): storage.GameWriter(tmp_path/'games', rows, 'v')


@pytest.mark.parametrize('size', [1, 6, 64])
def test_collection_and_audit_release_each_chunk_before_next(tmp_path, monkeypatch, size):
    # Weak references exercise actual production scopes, including baseline
    # changes and a final short chunk. Growing the schedule cannot retain games.
    class TrackedGame(dict): pass
    alive = []; collected = []; audited = []
    def assert_released():
        gc.collect()
        assert not any(ref() is not None for ref in alive)
        alive.clear()
    class Collector:
        def __init__(self, pool, ids, models, rows, **kwargs):
            assert_released(); assert len(rows) <= size
            self.rows = rows
            self.policy = SimpleNamespace(version=lambda baseline: baseline+'-version')
        def finish(self, *args, **kwargs):
            values = [TrackedGame(game()) for _ in self.rows]
            alive.extend(weakref.ref(g) for g in values); collected.append(len(values))
            # Also retain them on the collector, as the real collector does.
            self.completed = values
            return values
    monkeypatch.setattr(runner, 'PopulationCollector', Collector)
    monkeypatch.setattr(runner, 'parameter_hash', lambda model: 'version')
    rows = design.schedule(77, 'diagnostic', 145)
    c = {'baselines': ['initial', 'uniform'], 'evaluation_chunk_games': size,
         'maximum_inference_batch': 12, 'maximum_boundaries': 512}
    folder = tmp_path/'evaluation'
    result = runner.evaluate(folder, None, [], {'learner': None}, rows, 77, 'latest', 'holdout', 4096, c, float('inf'))
    assert_released()
    assert len(result) == 290 and sum(collected) == 290
    real_read = runner.read_batch
    def tracked_read(folder, part, records):
        assert_released()
        values = [TrackedGame(g) for g in real_read(folder, part, records)]
        alive.extend(weakref.ref(g) for g in values); audited.append(len(values))
        return values
    monkeypatch.setattr(runner, 'read_batch', tracked_read)
    monkeypatch.setattr(runner, 'audit_behavior', lambda *args: None)
    monkeypatch.setattr('src.doubles.selfplay.experiment_population.Population', lambda *args: None)
    m = {'design': c, 'learner': {}}
    assert runner.audit_evaluation(folder, {}, rows, m, 77, 'latest', 'holdout', 4096) == result
    assert_released()
    assert max(collected) <= size and max(audited) <= size and sum(audited) == 290


def test_bounded_audit_detects_changed_outcomes(tmp_path, monkeypatch):
    rows = design.schedule(77, 'diagnostic', 1)
    f = tmp_path/'evaluation'; f.mkdir()
    for b in ('initial', 'uniform'): write_games(f/b, rows, [game()], 'v')
    write_json(f/'outcomes.json', [])
    monkeypatch.setattr(runner, 'audit_behavior', lambda *args: None)
    monkeypatch.setattr('src.doubles.selfplay.experiment_population.Population', lambda *args: None)
    with pytest.raises(ValueError, match='outcome/stratum'):
        runner.audit_evaluation(f, {}, rows, {'design': {'baselines': ['initial', 'uniform'],
            'maximum_inference_batch': 12}, 'learner': {}}, 77, 'latest', 'holdout', 4096)
