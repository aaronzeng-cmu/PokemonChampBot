"""Lossless actor-context storage; no pickle and no observation truncation."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
from pathlib import Path

from .restricted_capability import require

SCHEMA = 'actor-context-gzip-v1'
MARKER = '$context_u8_base64_v1'
MAX_BYTES = 256 * 1024 * 1024


def _transform(value, restore=False):
    if isinstance(value, dict):
        result = {}
        for key, child in value.items():
            if key == 'observation' and isinstance(child, dict) and 'context' in child:
                observation = dict(child)
                context = observation['context']
                if restore:
                    require(type(context) is dict and set(context) == {MARKER}, 'Invalid packed actor context')
                    observation['context'] = list(base64.b64decode(context[MARKER], validate=True))
                else:
                    require(type(context) is list and all(type(x) is int and 0 <= x <= 255 for x in context),
                            'Actor context must contain exact bytes')
                    observation['context'] = {MARKER: base64.b64encode(bytes(context)).decode('ascii')}
                # Other observation arrays are already JSON arrays. Do not visit every integer.
                result[key] = observation
            else:
                result[key] = _transform(child, restore)
        return result
    if isinstance(value, list):
        return [_transform(v, restore) for v in value]
    return value


def dumps(value):
    raw = json.dumps({'schema': SCHEMA, 'payload': _transform(value)},
                     separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
    require(len(raw) <= MAX_BYTES, 'Rollout exceeds storage limit')
    return gzip.compress(raw, compresslevel=1, mtime=0)


def loads(data):
    import io
    with gzip.GzipFile(fileobj=io.BytesIO(data)) as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(len(raw) <= MAX_BYTES, 'Rollout exceeds storage limit')
    envelope = json.loads(raw)
    require(type(envelope) is dict and set(envelope) == {'schema', 'payload'} and envelope['schema'] == SCHEMA,
            'Unknown rollout storage schema')
    return _transform(envelope['payload'], True)


def write(path, value):
    data = dumps(value)
    with Path(path).open('xb') as stream:
        stream.write(data)
    return {'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data), 'schema': SCHEMA}


def read(path, sha256):
    data = Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == sha256, 'Rollout file hash changed')
    return loads(data)
