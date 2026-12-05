import copy
import gzip
import json
from pathlib import Path
import pytest

from src.doubles.selfplay import rollout_storage as store

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize('phase', ['preview', 'move'])
@pytest.mark.parametrize('side', [0, 1])
def test_full_actor_context_roundtrip_and_deterministic_storage(phase, side):
    actor = json.loads((ROOT / f'tmp/selfplay-p3aq-start-01/actor-{phase}-{side}.json').read_text())
    value = {'trajectories': [[{'actor': actor, 'next_actor': copy.deepcopy(actor), 'value': -.1}]], 'complete': True}
    data = store.dumps(value)
    assert store.loads(data) == value
    assert store.dumps(value) == data
    assert len(data) < len(json.dumps(value).encode())


@pytest.mark.parametrize('bad', [[-1], [256], [True], [1.5], {'private': 'state'}])
def test_storage_rejects_nonbyte_actor_context(bad):
    with pytest.raises(ValueError):
        store.dumps({'observation': {'context': bad}})


def test_read_rejects_corruption_unknown_schema_and_nonfinite(tmp_path):
    path = tmp_path / 'game.gz'
    receipt = store.write(path, {'test': 1})
    assert store.read(path, receipt['sha256']) == {'test': 1}
    path.write_bytes(path.read_bytes() + b'bad')
    with pytest.raises(ValueError, match='hash'):
        store.read(path, receipt['sha256'])
    with pytest.raises(ValueError, match='schema'):
        store.loads(gzip.compress(b'{"schema":"other","payload":{}}'))
    with pytest.raises(ValueError):
        store.dumps({'value': float('nan')})
