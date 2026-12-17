"""Shared helpers for the deployed self-play runtime.

Deployed paths (exhibition, OTS search, Switch advisor, v3 trainer and its eval/bundle tools)
import only this module, ``provenance`` and the policy/session modules. Keep it free of
research-contract imports so those paths stay small.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random

import numpy as np
import torch

from .provenance import file_hash

ROOT = Path(__file__).resolve().parents[3]


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict_json(path):
    """Load JSON, rejecting duplicate keys and non-finite numbers."""
    def pairs(xs):
        result = {}
        for key, value in xs:
            if key in result:
                raise ValueError('Duplicate JSON key: ' + key)
            result[key] = value
        return result

    def invalid(value):
        raise ValueError('Nonfinite JSON value: ' + value)

    return json.loads(Path(path).read_text(encoding='utf-8'), object_pairs_hook=pairs, parse_constant=invalid)


def showdown_manifest(reg_slug: str | None = None) -> Path:
    """Latest pinned Showdown engine manifest for a regulation (``data/<reg>/showdown_*_manifest.json``)."""
    from config.regulation import REGULATION

    reg_dir = ROOT / 'data' / (reg_slug or REGULATION.slug)
    manifests = sorted(reg_dir.glob('showdown_*_manifest.json')) if reg_dir.is_dir() else []
    require(bool(manifests), f'No Showdown engine manifest under {reg_dir}')
    return manifests[-1]


def showdown_engine_root(reg_slug: str | None = None) -> Path:
    """Resolve the pinned Showdown engine checkout named by the regulation's manifest."""
    er = Path(strict_json(showdown_manifest(reg_slug))['engine_root'])
    root = er if er.is_absolute() else (ROOT / er).resolve()
    require((root / 'dist/sim').is_dir(),
            f'Pinned Showdown engine not built at {root}; run scripts/setup_showdown_engine.py')
    return root


def binding(path):
    return {'path': str(Path(path).resolve()), 'sha256': file_hash(path)}


def fresh_output(path):
    """Resolve an output directory that must not exist yet (never overwrite earlier evidence)."""
    path = Path(path).resolve()
    if path.exists():
        raise ValueError(f'Output path already exists: {path}')
    return path


def parameter_hash(model):
    return parameter_hash_from_state(model.state_dict())


def parameter_hash_from_state(weights):
    h = hashlib.sha256()
    for name, tensor in sorted(weights.items()):
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def seed_runtime(seed, threads=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def gae(rewards, values, terminated, gamma=1., lam=.95):
    require(len(rewards) == len(values) == len(terminated) > 0 and terminated[-1]
            and not any(terminated[:-1]), 'Complete single-player episode required')
    advantages = np.zeros(len(values), dtype=np.float64)
    carry = 0.
    for i in range(len(values) - 1, -1, -1):
        nxt = 0. if terminated[i] else values[i + 1]
        delta = rewards[i] + gamma * nxt - values[i]
        carry = delta + gamma * lam * (not terminated[i]) * carry
        advantages[i] = carry
    return advantages, advantages + np.array(values)


def rng_state():
    np_state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [np_state[0], np_state[1].tolist(), *np_state[2:]],
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python'])
    n = state['numpy']
    np.random.set_state((n[0], np.array(n[1], dtype=np.uint32), *n[2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda']:
        torch.cuda.set_rng_state_all(state['cuda'])
