"""Opt-in training fast path (roadmap milestone 2b). Same outputs, less Python overhead.

``enable()`` swaps in faster implementations at run time. Sealed contracts bind the exact bytes of the original
modules (``rollout_storage``, ``experiment_storage``, ``provenance``, ``pikapro_env``), so those files are not edited.
Each replacement keeps the original contract:

- ``rollout_storage._transform``: the same output and the same validation of actor contexts. The original checks
  every context element in a Python generator (about 20M checks per 64-game round). This version checks types and
  the byte range at C level.
- ``rollout_storage.loads`` and the Pikapro view bridge's response parsing use ``orjson.loads``, which yields the same
  Python values as ``json.loads`` (correctly rounded floats, exact ints, insertion-ordered keys). Anything orjson
  rejects falls back to ``json``.
- ``experiment_storage.digest`` (the canonical semantic hash of each stored game) uses ``orjson`` with sorted keys
  when that output provably equals ``provenance.canonical_bytes``. Python and orjson write some floats differently
  (exponent forms such as ``1e-05`` against ``1e-5``, and small decimals), so any output with a float token that
  could differ falls back to the original encoder. Non-string keys, huge ints and lone surrogates also make orjson
  raise and fall back. orjson writes NaN as null where the original raises. That cannot arise here, because
  ``experiment_storage`` hashes a game only after ``rollout_storage.write`` (``allow_nan=False`` over the whole game)
  or a hash-checked read of such a file. The fast digest is installed only in ``experiment_storage``.

Stored bytes, receipts, semantic hashes and every check are unchanged; ``tests/selfplay/test_fast_path.py``
compares each replacement with the original on stored games. Pool width and inference batch are separate run
settings (``design['pool_width']``, ``design['maximum_inference_batch']``), not part of this module.
"""
from __future__ import annotations

import base64
import hashlib
import json
import re

import orjson

from . import experiment_storage, pikapro_env, provenance, rollout_storage
from .restricted_capability import require

_ORIGINAL = {}
# Python's json and orjson spell floats identically (shortest round trip, 'e+16'/'e-10' exponents) except below 1e-4.
# There orjson writes a decimal ('0.0000999', '0.00001') or a one-digit negative exponent ('5e-7') where Python writes
# '9.99e-05'. Any such token, or any \u escape (control-character spelling), sends the value to the original encoder.
# The checks start with literals so they scan tens of megabytes quickly. A match inside a string only costs speed.
_SMALL_EXPONENT = re.compile(rb'e-[0-9](?![0-9])')


def _risky(data):
    return b'0.0000' in data or b'\\u' in data or _SMALL_EXPONENT.search(data) is not None


def _check_bytes(context):
    if type(context) is not list or not set(map(type, context)) <= {int}:
        return None
    try:
        return bytes(context)
    except ValueError:
        return None


def fast_transform(value, restore=False):
    """``rollout_storage._transform`` with C-level context validation; identical results and errors."""
    marker = rollout_storage.MARKER
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if key == 'observation' and isinstance(child, dict) and 'context' in child:
                observation = dict(child); context = observation['context']
                if restore:
                    require(type(context) is dict and set(context) == {marker}, 'Invalid packed actor context')
                    observation['context'] = list(base64.b64decode(context[marker], validate=True))
                else:
                    packed = _check_bytes(context)
                    require(packed is not None, 'Actor context must contain exact bytes')
                    observation['context'] = {marker: base64.b64encode(packed).decode('ascii')}
                result[key] = observation
            else:
                result[key] = fast_transform(child, restore)
        return result
    if isinstance(value, list):
        return [fast_transform(v, restore) for v in value]
    return value


def _json_loads(raw):
    try:
        return orjson.loads(raw)
    except (orjson.JSONDecodeError, TypeError, ValueError):
        return json.loads(raw)


def fast_loads(data):
    import gzip
    import io
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        raw = stream.read(rollout_storage.MAX_BYTES + 1)
    require(len(raw) <= rollout_storage.MAX_BYTES, 'Rollout exceeds storage limit')
    envelope = _json_loads(raw)
    require(type(envelope) is dict and set(envelope) == {'schema', 'payload'} and envelope['schema'] == rollout_storage.SCHEMA,
            'Unknown rollout storage schema')
    return rollout_storage._transform(envelope['payload'], True)


def finite_canonical_bytes(value):
    """Exactly ``provenance.canonical_bytes(value)`` for values without NaN or infinity (orjson writes those as null
    where the original raises); orjson when its output cannot differ, else the original."""
    try:
        data = orjson.dumps(value, option=orjson.OPT_SORT_KEYS)
    except (TypeError, orjson.JSONEncodeError):
        return _ORIGINAL.get('canonical_bytes', provenance.canonical_bytes)(value)
    if _risky(data):
        return _ORIGINAL.get('canonical_bytes', provenance.canonical_bytes)(value)
    return data


def fast_digest(value):
    """``provenance.digest`` for finite values; installed only where values are already proven finite."""
    return hashlib.sha256(finite_canonical_bytes(value)).hexdigest()


def bridge_call(self, op):
    """``ViewBridge.call`` with orjson response parsing; the same protocol, timeout and errors."""
    import queue
    with self._lock:
        self.process.stdin.write(json.dumps({'operations':[op]}, separators=(',', ':'))+'\n'); self.process.stdin.flush()
        try:
            line = self._lines.get(timeout=self.timeout)
        except queue.Empty:
            self.close(); raise TimeoutError('Pikapro view bridge timeout') from None
        require(line is not None, 'Pikapro view bridge ended: '+''.join(self._stderr[-8:]))
        result = _json_loads(line); require('error' not in result, str(result.get('error')))
        r = result['results'][0]
        if not r['ok']:
            raise ValueError(r['error'])
        return r['result']


def enable():
    """Install the fast path for this process. Idempotent; ``disable()`` restores the originals."""
    if _ORIGINAL:
        return
    _ORIGINAL.update(transform=rollout_storage._transform, loads=rollout_storage.loads, digest=experiment_storage.digest,
                     canonical_bytes=provenance.canonical_bytes, call=pikapro_env.ViewBridge.call)
    rollout_storage._transform = fast_transform; rollout_storage.loads = fast_loads
    experiment_storage.digest = fast_digest; pikapro_env.ViewBridge.call = bridge_call


def disable():
    if not _ORIGINAL:
        return
    rollout_storage._transform = _ORIGINAL['transform']; rollout_storage.loads = _ORIGINAL['loads']
    experiment_storage.digest = _ORIGINAL['digest']; pikapro_env.ViewBridge.call = _ORIGINAL['call']
    _ORIGINAL.clear()


# --- Encoding reuse between collection and re-verification (opt-in, separately enabled) ---------------------------
#
# Collection canonicalizes and encodes every neural actor (``tactical_model.TypedBank``). Re-verification
# (``tactical_learning.pack_and_audit``) then rebuilds each stored actor with ``from_json`` and canonicalizes and
# encodes it again. Both are pure functions of the actor's content. The cache keys collection results by the
# canonical digest of ``actor.as_json()``, which is exactly what the session stores as ``t['actor']``. Re-verification
# looks results up by the digest of the stored dict it decodes. A hit therefore requires the stored actor to equal the
# encoded one byte for byte in canonical form, and a miss recomputes. The audit still runs on every stored decision:
# behavior log-probabilities and values are re-evaluated, GAE is re-expanded and scripted decisions are replayed.
# Caches are cleared after each ``pack_and_audit`` call.

_CACHE = {'charts':{}, 'encoded':{}, 'actor_keys':{}, 'pack_keys':{}, 'hits':0, 'misses':0}
# Collection without a following re-verification (evaluation) would otherwise grow the cache without bound.
_CACHE_LIMIT = 20000


def _remember(actor, key):
    _CACHE['actor_keys'][id(actor)] = (actor, key)


def _key_of(actor):
    hit = _CACHE['actor_keys'].get(id(actor))
    return hit[1] if hit is not None and hit[0] is actor else None


def collect_canonical(actor):
    if len(_CACHE['charts']) >= _CACHE_LIMIT:
        for k in ('charts', 'encoded', 'actor_keys'):
            _CACHE[k].clear()
    chart = _ORIGINAL_CACHE['collect_canonical'](actor)
    key = fast_digest(actor.as_json()); _CACHE['charts'][key] = chart; _remember(chart.actor, key)
    return chart


def collect_encode(actor, config):
    out = _ORIGINAL_CACHE['collect_encode'](actor, config); key = _key_of(actor)
    if key is not None:
        _CACHE['encoded'][(key, id(config))] = (config, out)
    return out


def pack_from_json(data):
    actor = _ORIGINAL_CACHE['pack_from_json'](data); _CACHE['pack_keys'][id(actor)] = (actor, fast_digest(data))
    return actor


def pack_canonical(actor):
    entry = _CACHE['pack_keys'].get(id(actor)); key = entry[1] if entry is not None and entry[0] is actor else None
    chart = _CACHE['charts'].get(key) if key is not None else None
    if chart is None:
        _CACHE['misses'] += 1; chart = _ORIGINAL_CACHE['pack_canonical'](actor)
        if key is not None:
            _remember(chart.actor, key)
    else:
        _CACHE['hits'] += 1
    return chart


def pack_encode(actor, config):
    key = _key_of(actor); hit = _CACHE['encoded'].get((key, id(config))) if key is not None else None
    if hit is not None and hit[0] is config:
        return hit[1]
    return _ORIGINAL_CACHE['pack_encode'](actor, config)


def pack_and_audit(*args, **kwargs):
    try:
        return _ORIGINAL_CACHE['pack_and_audit'](*args, **kwargs)
    finally:
        for k in ('charts', 'encoded', 'actor_keys', 'pack_keys'):
            _CACHE[k].clear()


_ORIGINAL_CACHE = {}


def enable_encoding_cache():
    from . import tactical_learning, tactical_model
    if _ORIGINAL_CACHE:
        return
    _ORIGINAL_CACHE.update(collect_canonical=tactical_model.canonical, collect_encode=tactical_model.encode,
                           pack_from_json=tactical_learning.from_json, pack_canonical=tactical_learning.canonical,
                           pack_encode=tactical_learning.encode, pack_and_audit=tactical_learning.pack_and_audit)
    tactical_model.canonical = collect_canonical; tactical_model.encode = collect_encode
    tactical_learning.from_json = pack_from_json; tactical_learning.canonical = pack_canonical
    tactical_learning.encode = pack_encode; tactical_learning.pack_and_audit = pack_and_audit


def disable_encoding_cache():
    from . import tactical_learning, tactical_model
    if not _ORIGINAL_CACHE:
        return
    tactical_model.canonical = _ORIGINAL_CACHE['collect_canonical']; tactical_model.encode = _ORIGINAL_CACHE['collect_encode']
    tactical_learning.from_json = _ORIGINAL_CACHE['pack_from_json']; tactical_learning.canonical = _ORIGINAL_CACHE['pack_canonical']
    tactical_learning.encode = _ORIGINAL_CACHE['pack_encode']; tactical_learning.pack_and_audit = _ORIGINAL_CACHE['pack_and_audit']
    _ORIGINAL_CACHE.clear()
