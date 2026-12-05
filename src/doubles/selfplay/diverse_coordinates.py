"""Equivalent actor coordinate chart with per-view bounded string memoization.

Only player-visible DTO fields participate. Roster indices, active slots and
request-relative targets change together. The battle and its legal actions are
never edited. Canonicalization supports unique-species six-member rosters, as
required by the currently admitted domain. Preview has no active-slot gauge.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
import re

import numpy as np

from .actions import SemanticAction
from .general_observation import GeneralActorView
from .provenance import canonical_bytes
from .restricted_capability import require
from .training_adapter import immutable_actor

IDENTITY = tuple(range(6))
SLOTS = (0, 1)
_REFERENCE = re.compile(r'(?<![A-Za-z0-9_])(ally|foe)([01])?:(r[0-5]|seen\d+)(?![A-Za-z0-9_])')


def inverse(permutation):
    return tuple(np.argsort(permutation).tolist())


def _permutation(value, size):
    require(type(value) in (tuple, list) and len(value) == size
            and all(type(v) is int for v in value) and sorted(value) == list(range(size)), 'Invalid actor permutation')
    return tuple(value)


def _reorder(rows, old_to_new):
    require(len(rows) == len(old_to_new), 'Actor row count changed')
    return [rows[i] for i in inverse(old_to_new)]


def relabel(actor, *, roster=IDENTITY, ally=SLOTS, foe=SLOTS, opponent_preview=IDENTITY):
    """Bijection on a GeneralActorView; candidate row indices remain unchanged."""
    require(type(actor) is GeneralActorView and actor.schema == 'general-doubles-v2', 'Actor contract changed')
    roster, opponent_preview = _permutation(roster, 6), _permutation(opponent_preview, 6)
    ally, foe = _permutation(ally, 2), _permutation(foe, 2)
    require(actor.phase != 'preview' or ally == foe == SLOTS, 'Preview has no observable active-slot coordinates')
    observation = {key: value.copy() for key, value in actor.observation.items()}
    require(set(observation) == {'own', 'stats', 'allocations', 'own_moves', 'foe', 'foe_moves',
        'preview', 'sheet', 'sheet_moves', 'field', 'context'}, 'Actor observation schema changed')
    require(observation['own'].shape == (6, 11), 'Six own roster members required')
    for key in ('own', 'stats', 'allocations', 'own_moves'):
        observation[key] = np.array(_reorder(observation[key], roster), dtype=np.int32)
    active = observation['own'][:, 9]
    observation['own'][:, 9] = [ally[int(v)] if v >= 0 else v for v in active]
    if len(observation['foe']):
        observation['foe'][:, 6] = [foe[int(v)] if v >= 0 else v for v in observation['foe'][:, 6]]
    for key in ('preview', 'sheet', 'sheet_moves'):
        if len(observation[key]):
            observation[key] = np.array(_reorder(observation[key], opponent_preview), dtype=np.int32)

    @lru_cache(maxsize=4096)
    def reference(text):
        if len(text) == 2 and text[0] == 'r' and text[1] in '012345':
            return f'r{roster[int(text[1:])]}'
        def replace(match):
            side, slot, identity = match.groups()
            if side == 'ally' and identity.startswith('r'):
                identity = f'r{roster[int(identity[1:])]}'
            if slot is not None:
                slot = str((ally if side == 'ally' else foe)[int(slot)])
            return side + (slot or '') + ':' + identity
        if 'ally' not in text and 'foe' not in text:
            return text
        return _REFERENCE.sub(replace, text)

    def transform(value):
        if isinstance(value, dict):
            return {reference(key): transform(child) for key, child in value.items()}
        if isinstance(value, list):
            return [transform(child) for child in value]
        return reference(value) if isinstance(value, str) else value

    context = json.loads(actor.observation['context'].tobytes())
    require(set(context) == {'public', 'own_menu', 'terminal', 'own_status_ranges'}, 'Actor context schema changed')
    context = transform(context)
    context['own_status_ranges'] = _reorder(context['own_status_ranges'], roster)
    if context['own_menu'] is not None:
        context['own_menu'] = _reorder(context['own_menu'], ally)
    public = context['public']
    for side, slots, order in (('ally', ally, roster), ('foe', foe, opponent_preview)):
        public['active'][side] = _reorder(public['active'][side], slots)
        public['preview'][side] = _reorder(public['preview'][side], order)
        # Preview announcements encode presentation order. Their positions in the
        # full journal stay fixed, preserving all later event-index references.
        positions = [i for i, event in enumerate(public['events']) if event['type'] == 'poke'
                     and event['fields'][0] == side]
        require(len(positions) in (0, 6), 'Incomplete preview announcements')
        if positions:
            events = _reorder([public['events'][i] for i in positions], order)
            for i, event in zip(positions, events, strict=True): public['events'][i] = event
    observation['context'] = np.frombuffer(canonical_bytes(context), dtype=np.uint8)
    pairs = actor.pairs.copy()
    for i, pair in enumerate(actor.pairs):
        for slot, code in enumerate(pair):
            action = SemanticAction.decode(int(code), slot).remap_roster(roster).remap_slots(ally=ally, foe=foe)
            pairs[i, action.actor_slot] = action.encode()
    orders = actor.preview_orders.copy()
    if len(orders): orders = np.array([[roster[int(v)] for v in row] for row in orders], dtype=np.int32)
    return immutable_actor(GeneralActorView(observation, actor.phase, actor.revision, pairs, orders, actor.schema))


@dataclass(frozen=True)
class ActorChart:
    actor: GeneralActorView
    to_original: tuple[int, ...]
    to_canonical: tuple[int, ...]
    roster: tuple[int, ...]
    ally: tuple[int, ...]
    foe: tuple[int, ...]
    opponent_preview: tuple[int, ...]


def canonical(actor):
    require(len(set(actor.observation['own'][:, 0].tolist())) == 6, 'Canonical policy requires unique own species')
    require(len(actor.observation['preview']) == 6
            and len(set(actor.observation['preview'][:, 0].tolist())) == 6, 'Canonical policy requires unique preview species')
    roster = inverse(tuple(np.argsort(actor.observation['own'][:, 0]).tolist()))
    opponent_preview = inverse(tuple(np.argsort(actor.observation['preview'][:, 0]).tolist()))
    public = json.loads(actor.observation['context'].tobytes())['public']
    if actor.phase == 'preview':
        ally = foe = SLOTS
    else:
        def slot_order(side):
            anchors = {}
            for event in public['events']:
                for field in event['fields']:
                    for match in _REFERENCE.finditer(field):
                        label, slot, identity = match.groups()
                        if label == side and slot is not None and int(slot) not in anchors:
                            anchors[int(slot)] = identity
            def key(i):
                identity = public['active'][side][i]
                inactive = identity is None
                if inactive:
                    identity = anchors.get(i)
                    if identity is None: return 2, i
                ordinal = int(identity.split(':')[-1][1:]) if side == 'ally' else int(identity.split('seen')[-1])
                return int(inactive), roster[ordinal] if side == 'ally' else ordinal
            return inverse(tuple(sorted(SLOTS, key=key)))
        ally, foe = slot_order('ally'), slot_order('foe')
    result = relabel(actor, roster=roster, ally=ally, foe=foe, opponent_preview=opponent_preview)
    candidates = result.preview_orders if actor.phase == 'preview' else result.pairs
    order = tuple(sorted(range(len(candidates)), key=lambda i: tuple(candidates[i])))
    pairs, preview = result.pairs.copy(), result.preview_orders.copy()
    if order:
        if actor.phase == 'preview': preview = preview[list(order)]
        else: pairs = pairs[list(order)]
    result = immutable_actor(GeneralActorView(result.observation, result.phase, result.revision, pairs, preview, result.schema))
    return ActorChart(result, order, inverse(order), roster, ally, foe, opponent_preview)
