"""Milestone 2b fast path: every replacement equals the original it replaces."""
import json
import math
from pathlib import Path
import random

import pytest

from src.doubles.selfplay import experiment_storage, fast_path as F, provenance, rollout_storage

ROOT = Path(__file__).resolve().parents[2]
STORED = [ROOT/'tmp/selfplay-m2b-profile-base-01/round-000/games', ROOT/'tmp/selfplay-m2b-profile-wide-01/round-001/games']


def stress(rng, depth=0):
    """Nested JSON values with floats at every magnitude, control characters and non-ASCII text."""
    floats = [0.0, -0.0, 1.0, 0.1, 1e-4, 9.9e-5, 1e-5, 5e-7, 1e15, 1e16, 1.2345678901234568e17, 123.456, -2.5e-12,
              rng.random(), rng.uniform(-1e-3, 1e-3), rng.uniform(-1e20, 1e20), float(rng.randrange(-10**6, 10**6))]
    strings = ['', 'a', 'Porygon2', 'é', ' ', 'tab\there', 'nl\n', 'q"', 'b\\s', '\x01\x1f', '日本', 'x\x7f']
    if depth > 3:
        return rng.choice(floats + strings + [None, True, False, rng.randrange(-2**62, 2**62)])
    k = rng.randrange(4)
    if k == 0:
        return {rng.choice(strings)+str(i): stress(rng, depth+1) for i in range(rng.randrange(5))}
    if k == 1:
        return [stress(rng, depth+1) for _ in range(rng.randrange(5))]
    return rng.choice(floats + strings + [None, True, False, rng.randrange(-2**62, 2**62)])


def test_guard_flags_every_float_spelled_differently():
    import orjson
    rng = random.Random(2026112672)
    values = [10.0**k for k in range(-320, 309)] + [-(10.0**k) for k in range(-30, 30)]
    values += [rng.choice((-1, 1))*10**rng.uniform(-320, 308) for _ in range(200000)]
    values += [rng.choice((-1, 1))*rng.random()*10**rng.randrange(-12, 3) for _ in range(100000)]
    for v in values:
        if not math.isfinite(v):
            continue
        fast, slow = orjson.dumps([v]), json.dumps([v], separators=(',', ':')).encode()
        assert fast == slow or F._risky(fast), (v, fast, slow)


def test_canonical_bytes_matches_on_stress_values():
    rng = random.Random(2026112671)
    for _ in range(3000):
        v = stress(rng)
        assert F.finite_canonical_bytes(v) == provenance.canonical_bytes(v)


def test_canonical_bytes_falls_back_for_what_orjson_cannot_spell():
    for v in ({1: 'int key'}, 2**70, {'f': 1e-5}, {'f': 3e20}, {'s': '\x00'}):
        assert F.finite_canonical_bytes(v) == provenance.canonical_bytes(v)
    # Out of scope by contract: the fast digest is installed only where rollout_storage.write (allow_nan=False over the
    # whole game) or a hash-checked read of such a file has already excluded NaN. Writing that game must fail first.
    with pytest.raises(ValueError):
        rollout_storage.dumps({'trajectories':[[{'old_value':math.nan}]]})


def test_transform_matches_and_rejects_the_same_contexts():
    rng = random.Random(7)
    game = {'trajectories':[[{'actor':{'observation':{'context':[rng.randrange(256) for _ in range(500)],'other':[1, 2]}}}]], 'x':[{'y':1}]}
    assert F.fast_transform(game) == rollout_storage._transform(game)
    packed = rollout_storage._transform(game)
    assert F.fast_transform(packed, True) == rollout_storage._transform(packed, True)
    for bad in ([1, 256], [True, 2], [1.0], (1, 2), [-1], 'ab'):
        doc = {'observation':{'context':bad}}
        with pytest.raises(ValueError) as a:
            rollout_storage._transform(doc)
        with pytest.raises(ValueError) as b:
            F.fast_transform(doc)
        assert str(a.value) == str(b.value)


@pytest.mark.skipif(not all(p.exists() for p in STORED), reason='stored profile games not present')
def test_stored_games_round_trip_identically():
    for folder in STORED:
        records = json.loads((folder/'games.json').read_text())
        for r in records[:16]:
            data = (folder/r['file']).read_bytes()
            game = rollout_storage.loads(data)
            assert F.fast_loads(data) == game
            assert F.fast_transform(game) == rollout_storage._transform(game)
            assert rollout_storage.dumps(game) == data
            sem = experiment_storage.semantic_game(game)
            assert F.fast_digest(sem) == provenance.digest(sem) == r['semantic_sha256']


def test_enable_disable_restores_originals():
    before = (rollout_storage._transform, rollout_storage.loads, experiment_storage.digest)
    F.enable()
    try:
        assert rollout_storage._transform is F.fast_transform and experiment_storage.digest is F.fast_digest
    finally:
        F.disable()
    assert (rollout_storage._transform, rollout_storage.loads, experiment_storage.digest) == before


def test_encoding_cache_enable_disable_restores_originals():
    from src.doubles.selfplay import tactical_learning, tactical_model
    names = [(tactical_model, 'canonical'), (tactical_model, 'encode'), (tactical_learning, 'from_json'),
             (tactical_learning, 'canonical'), (tactical_learning, 'encode'), (tactical_learning, 'pack_and_audit')]
    before = [getattr(m, n) for m, n in names]
    F.enable_encoding_cache()
    try:
        assert tactical_learning.pack_and_audit is F.pack_and_audit and tactical_model.canonical is F.collect_canonical
    finally:
        F.disable_encoding_cache()
    assert [getattr(m, n) for m, n in names] == before


def test_encoding_cache_misses_unless_stored_actor_matches():
    """A pack-side lookup hits only through the digest of the stored dict it decoded."""
    F._CACHE['charts']['k'] = 'chart'
    try:
        class A:
            pass
        a = A()
        assert F._key_of(a) is None
        F._remember(a, 'k'); assert F._key_of(a) == 'k'
        b = A(); F._CACHE['actor_keys'][id(a)] = (b, 'k'); assert F._key_of(a) is None
    finally:
        for k in ('charts', 'encoded', 'actor_keys', 'pack_keys'):
            F._CACHE[k].clear()
