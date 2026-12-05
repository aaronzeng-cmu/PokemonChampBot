"""Actor-visible Protect analysis and legal, partner-preserving alternatives."""
from dataclasses import dataclass
import json

import numpy as np

from .actions import SemanticAction
from .provenance import digest
from .tactical_teacher import TacticalTeacher

LOW_HP = 1 / 3
PROTECT_TRANSFER = 0.20
GUARD_MOVES = {'Protect', 'Detect', 'Spiky Shield', "King's Shield", 'Baneful Bunker',
               'Obstruct', 'Silk Trap', 'Burning Bulwark', 'Max Guard'}


@dataclass(frozen=True)
class ProtectChoices:
    """Indices on the original actor's legal support."""

    available_slots: tuple[int, ...]
    low_hp_slots: tuple[int, ...]
    alternatives: dict[int, tuple[int, int]]


def actor_context(actor):
    return json.loads(actor.observation['context'].tobytes())


def protect_choices(actor, moves):
    if actor.phase != 'move':
        return ProtectChoices((), (), {})
    context = actor_context(actor)
    public = context['public']
    menu = context['own_menu']
    pairs = actor.pairs.tolist()
    indices = {tuple(pair): i for i, pair in enumerate(pairs)}
    decoded = [{code: SemanticAction.decode(code, slot) for code in {p[slot] for p in pairs}}
               for slot in range(2)]
    by_slot = [
        {code: menu[slot]['moves'][action.move_slot - 1]['id'] if action.kind == 'move' else ''
         for code, action in codes.items()}
        for slot, codes in enumerate(decoded)
    ]
    available = tuple(slot for slot, names in enumerate(by_slot) if 'protect' in names.values())
    allies = public['active']['ally']
    low = tuple(slot for slot in available if allies[slot] is not None
                and 0 < public['creatures'][allies[slot]]['hp']['fraction'] <= LOW_HP)
    if not low or not all(allies) or not any(public['active']['foe']):
        return ProtectChoices(available, low, {})

    def recent_guard(slot):
        key = allies[slot]
        own_aliases = {key, f'ally0:{key.split(":")[1]}', f'ally1:{key.split(":")[1]}'}
        for event in reversed(public['events']):
            if event['turn'] < public['turn'] - 1:
                break
            if event['type'] == 'move' and event['fields'][0] in own_aliases:
                return event['fields'][1] in GUARD_MOVES
        return False

    fresh = tuple(slot for slot in low if not recent_guard(slot))
    guards = {
        slot: {decoded[slot][code].mechanic: code for code, name in by_slot[slot].items()
               if name == 'protect'}
        for slot in fresh
    }
    alternatives = {}
    for i, pair in enumerate(pairs):
        matches = []
        for slot in fresh:
            own, partner = by_slot[slot][pair[slot]], by_slot[1-slot][pair[1-slot]]
            if any(moves.get(name, {}).get('category') not in ('Physical', 'Special') for name in (own, partner)):
                continue
            if any(decoded[j][code].target < 0 for j, code in enumerate(pair)):
                continue
            protect = guards[slot].get(decoded[slot][pair[slot]].mechanic)
            if protect is None:
                continue
            changed = list(pair)
            changed[slot] = protect
            match = indices.get(tuple(changed))
            if match is not None:
                matches.append((slot, match))
        if len(matches) == 1:
            alternatives[i] = matches[0]
    return ProtectChoices(available, low, alternatives)


class DefensiveTeacher(TacticalTeacher):
    """Transfer some attack mass to a matched fresh Protect plus partner attack."""

    def __init__(self, dex):
        super().__init__(dex)
        self.version = 'public-low-hp-protect-v1:' + digest(dex)

    def targets(self, actor):
        original = super().targets(actor)
        alternatives = protect_choices(actor, self.moves).alternatives
        if not alternatives:
            return original
        target = original.copy()
        for move, (_, guard) in alternatives.items():
            transfer = original[move] * PROTECT_TRANSFER
            target[move] -= transfer
            target[guard] += transfer
        return target
