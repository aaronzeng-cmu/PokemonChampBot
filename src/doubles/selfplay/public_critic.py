"""Pooled public-feature critic (roadmap milestone 4, weak value estimates).

Every input comes from the acting player's own view: own exact members, the public foe record,
the public Dex, and field and side conditions. Own and foe members are pooled separately into
active and reserve groups (count, mean and max of a per-member vector), so the critic sees what
is on the field, what is behind it and the public matchup facts the inherited head may ignore.
"""
from __future__ import annotations

import base64
import json

import numpy as np
import torch
from torch import nn

from .restricted_capability import require

STATUS = ('', 'brn', 'par', 'psn', 'tox', 'slp', 'frz')
BOOSTS = ('atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion')
WEATHER = ('sunnyday', 'raindance', 'sandstorm', 'snow', 'hail', 'desolateland', 'primordialsea', 'deltastream')
TERRAIN = ('electricterrain', 'grassyterrain', 'psychicterrain', 'mistyterrain')
FIELD = ('trickroom', 'gravity', 'wonderroom', 'magicroom')
SIDE = ('tailwind', 'reflect', 'lightscreen', 'auroraveil', 'safeguard', 'mist', 'stealthrock', 'spikes',
        'toxicspikes', 'stickyweb', 'wideguard', 'quickguard')
PHASES = ('preview', 'replacement', 'opening', 'middle', 'endgame')
MARKER = '$context_u8_base64_v1'


def context(actor):
    raw = actor['observation']['context']
    data = base64.b64decode(raw[MARKER]) if isinstance(raw, dict) else bytes(raw)
    return json.loads(data)


class DexIndex:
    def __init__(self, dex):
        self.types = {t['id']: i for i, t in enumerate(sorted(dex['types'], key=lambda t: t['numeric_id']))}
        self.species = {r['numeric_id']: r for r in dex['species']}
        self.by_name = {r['id']: r for r in dex['species']}

    def member(self, species, hp, alive, status, boosts):
        row = self.species.get(int(species)) if isinstance(species, (int, np.integer)) else self.by_name.get(species or '')
        types = np.zeros(len(self.types), np.float32)
        stats = np.zeros(6, np.float32); mega = 0.
        if row is not None:
            for t in row['types']:
                types[self.types[t.lower()]] = 1.
            stats = np.array([row['base_stats'][k] for k in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')], np.float32)/200
            mega = float(row.get('is_mega', False))
        st = np.zeros(len(STATUS), np.float32); st[STATUS.index(status) if status in STATUS else 0] = 1.
        bo = np.array([boosts.get(k, 0) for k in BOOSTS], np.float32)/6
        return np.concatenate([types, stats, [hp, alive, mega], st, bo, [float(row is not None)]])


def _group(members, width):
    if not members:
        return np.zeros(1+2*width, np.float32)
    m = np.stack(members)
    return np.concatenate([[len(members)/4], m.mean(0), m.max(0)]).astype(np.float32)


def vector(actor, side, dex, phase):
    """Pooled public features for one decision (fixed length)."""
    o = actor['observation']; pub = context(actor)['public']; creatures = pub['creatures']
    width = len(dex.types)+6+3+len(STATUS)+len(BOOSTS)+1
    own_active, own_reserve, foe_active, foe_reserve = [], [], [], []
    preview = actor['phase'] == 'preview'
    for i, r in enumerate(o['own']):
        if not preview and r[8] != 1:
            continue
        record = creatures.get(f'ally:r{i}', {})
        alive = float(r[6] > 0); hp = r[6]/r[7] if r[7] else 0.
        status = next((k for k, v in {'': 0, 'brn': 1, 'par': 2, 'psn': 3, 'tox': 4, 'slp': 5, 'frz': 6}.items() if v == r[10]), '')
        vec = dex.member(r[0], hp, alive, status, record.get('boosts', {}))
        if not alive:
            continue
        (own_active if r[9] >= 0 else own_reserve).append(vec)
    seen = 0
    for r in o['foe']:
        seen += 1
        if r[5] == 1:
            continue
        record = next((v for v in creatures.values() if v['side'] == 'foe' and v['id'] == f'seen{r[0]}'), {})
        hp = r[2]/100 if r[2] >= 0 else 1.
        status = record.get('status') or ''
        vec = dex.member(int(r[1]) if r[1] >= 0 else None, hp, 1., status, record.get('boosts', {}))
        (foe_active if r[6] >= 0 else foe_reserve).append(vec)
    if preview:
        foe_reserve = [dex.member(int(p[0]), 1., 1., '', {}) for p in o['preview']]
    fainted_own = sum(1 for r in o['own'] if r[8] == 1 and r[6] == 0)
    fainted_foe = sum(1 for r in o['foe'] if r[5] == 1)
    unseen = 0 if preview else max(0, 4-seen)
    field = pub['field']
    weather = np.zeros(len(WEATHER)+1, np.float32); terrain = np.zeros(len(TERRAIN)+1, np.float32)
    w = (field.get('weather') or {}).get('id') if isinstance(field.get('weather'), dict) else field.get('weather')
    t = (field.get('terrain') or {}).get('id') if isinstance(field.get('terrain'), dict) else field.get('terrain')
    weather[WEATHER.index(w) if w in WEATHER else (len(WEATHER) if w else 0)] = 1. if w else 0.
    terrain[TERRAIN.index(t) if t in TERRAIN else (len(TERRAIN) if t else 0)] = 1. if t else 0.
    cond = np.array([float(k in (field.get('conditions') or {})) for k in FIELD], np.float32)
    sides = np.array([float(k in pub['side_conditions'][s]) for s in ('ally', 'foe') for k in SIDE], np.float32)
    ph = np.zeros(len(PHASES), np.float32); ph[PHASES.index(phase)] = 1.
    turn, ots = float(o['field'][0]), float(o['field'][1])
    scalars = np.array([min(turn, 20)/10, ots, float(side), fainted_own/4, fainted_foe/4, unseen/4,
                        len(own_active)/2, len(foe_active)/2], np.float32)
    out = np.concatenate([_group(own_active, width), _group(own_reserve, width), _group(foe_active, width),
                          _group(foe_reserve, width), weather, terrain, cond, sides, ph, scalars])
    require(np.isfinite(out).all(), 'Nonfinite public critic features')
    return out


class PooledCritic(nn.Module):
    def __init__(self, inputs, hidden=256, dropout=.1):
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(inputs), requires_grad=False)
        self.scale = nn.Parameter(torch.ones(inputs), requires_grad=False)
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return torch.sigmoid(self.net((x-self.mean)/self.scale).squeeze(-1))


def fit(x, y, xv, yv, *, seed, epochs=60, lr=1e-3, weight_decay=1e-4, batch=512, patience=8, device='cpu'):
    """Brier-loss fit with early stopping on held-out families; returns the best model and its curve."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = PooledCritic(x.shape[1]).to(device)
    model.mean.data = torch.tensor(x.mean(0), device=device); model.scale.data = torch.tensor(x.std(0)+1e-3, device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    X, Y = torch.tensor(x, device=device), torch.tensor(y, dtype=torch.float32, device=device)
    XV, YV = torch.tensor(xv, device=device), torch.tensor(yv, dtype=torch.float32, device=device)
    best, state, curve, wait = float('inf'), None, [], 0
    for epoch in range(epochs):
        model.train()
        for idx in np.array_split(rng.permutation(len(x)), max(1, len(x)//batch)):
            i = torch.tensor(idx, device=device)
            loss = (model(X[i])-Y[i]).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            v = float((model(XV)-YV).square().mean())
        curve.append(v)
        if v < best-1e-5:
            best, wait = v, 0; state = {k: t.detach().clone() for k, t in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(state); model.eval()
    return model, {'validation_brier': curve, 'best_epoch': int(np.argmin(curve)), 'best': best}


def predict(model, x, device='cpu'):
    with torch.no_grad():
        return model(torch.tensor(x, device=device)).cpu().numpy()
