"""Versioned actor-only coaching, distinct from the frozen P3BO opponent.

Scores are approximate tactical preferences, never privileged damage estimates
or proof that disagreement is an error. Soft labels retain ties on the complete
legal joint/ordered-preview distribution. Public current types override Dex
types; unrevealed opposing stats/abilities are never requested.
"""
from __future__ import annotations
from functools import lru_cache
import json
import math
import numpy as np
from .actions import SemanticAction
from .diverse_coordinates import canonical
from .provenance import digest
from .restricted_capability import require
from .restricted_collector import PolicyDecision

TEACHER_VERSION = 'public-tactical-soft-teacher-v2'
VARIANT_VERSION = 'public-tactical-conservative-opponent-v2'


class TacticalTeacher:
    def __init__(self, dex, *, conservative=False):
        self.dex = dex
        self.species = {r['numeric_id']: r for r in dex['species']}
        self.species_by_name = {r['id']: r for r in dex['species']}
        self.items = {r['numeric_id']: r for r in dex['items']}
        self.moves = {r['id']: r for r in dex['moves']}
        self.abilities = {r['numeric_id']: r['id'] for r in dex['abilities']}
        self.types = {r['id']: r['damage_taken'] for r in dex['types']}
        self.conservative = conservative
        self.version = (VARIANT_VERSION if conservative else TEACHER_VERSION) + ':' + digest(dex)

    def move_type(self, move, ability):
        """Pinned Champions ModifyType facts,not a general damage simulator."""
        name = move['id']; kind = move['type']
        excluded = {'judgment', 'multiattack', 'naturalgift', 'revelationdance', 'technoblast',
            'terrainpulse', 'weatherball'}
        if name == 'struggle': return kind, 1.
        if ability == 'liquidvoice' and move.get('flags', {}).get('sound'):
            return 'Water', 1.
        conversions = {'aerilate': 'Flying', 'pixilate': 'Fairy', 'refrigerate': 'Ice',
            'galvanize': 'Electric', 'dragonize': 'Dragon'}
        if kind == 'Normal' and name not in excluded and ability in conversions:
            return conversions[ability], 4915/4096
        if ability == 'normalize' and name not in excluded | {'hiddenpower'}:
            return 'Normal', 4915/4096
        return kind, 1.

    def attack_profile(self, own, disclosed_types, mechanic):
        """Only own known item/species/ability and explicit chosen Mega action."""
        species = self.species.get(int(own[0]), {})
        ability = self.abilities.get(int(own[2]), ''); types = tuple(disclosed_types)
        if mechanic in ('mega', 'megax', 'megay'):
            forms = self.items.get(int(own[1]), {}).get('mega_forms', {})
            name = forms.get(species.get('id')) or forms.get(species.get('base_species'))
            future = self.species_by_name.get(name)
            if future:
                types = tuple(future['types']); ability = future['abilities'][0]
        return types, ability

    @lru_cache(maxsize=4096)
    def effectiveness(self, move_type, types, ability='', attacker_ability='', move_id=''):
        if move_id == 'struggle': return 1.
        breaker = attacker_ability in ('moldbreaker', 'teravolt', 'turboblaze')
        if breaker: ability = ''
        immunities = {'Ground': ('levitate', 'eartheater', 'eelevate'),
            'Water': ('waterabsorb', 'stormdrain', 'dryskin'),
            'Electric': ('voltabsorb', 'lightningrod', 'motordrive'), 'Fire': ('flashfire',),
            'Grass': ('sapsipper',)}
        if ability in immunities.get(move_type, ()) and not (move_id == 'thousandarrows' and ability in ('levitate', 'eelevate')): return 0.
        flags = self.moves.get(move_id, {}).get('flags', {})
        if ability == 'soundproof' and flags.get('sound') or ability == 'bulletproof' and flags.get('bullet'): return 0.
        value = 1.
        for t in types:
            mult = {0: 1., 1: 2., 2: .5, 3: 0.}[self.types[t.lower()].get(move_type, 0)]
            if t == 'Ghost' and move_type in ('Normal', 'Fighting') and attacker_ability in ('scrappy', 'mindseye'): mult = 1.
            if t == 'Flying' and move_id == 'thousandarrows': mult = 1.
            if t == 'Water' and move_id == 'freezedry': mult = 2.
            value *= mult
        if ability == 'wonderguard' and value <= 1.: return 0.
        return value

    def scores(self, actor):
        o = actor.observation
        context = json.loads(o['context'].tobytes())
        require(set(context) == {'public', 'own_menu', 'terminal', 'own_status_ranges'}, 'Actor-only teacher context')
        p = context['public']; own = o['own']; stats = o['stats']
        require(own.shape == (6, 11) and actor.phase not in ('wait', 'terminal'), 'Live six-member actor required')
        public = p['creatures']

        def current_types(key, species):
            disclosed = public.get(key, {}).get('types')
            return tuple(disclosed if disclosed is not None else self.species.get(species, {}).get('types', []))

        def ability(key):
            v = public.get(key, {}).get('ability', {})
            return ''.join(x for x in (v.get('value') or '').lower() if x.isalnum()) if v.get('known') else ''

        if actor.phase == 'preview':
            enemies = [self.species[int(v[0])]['types'] for v in o['preview']]
            by_number = {r['numeric_id']: r for r in self.dex['moves']}
            coverage = []
            for i, r in enumerate(own):
                ability_id = self.abilities.get(int(r[2]), '')
                attacks = [by_number[int(x[0])] for x in o['own_moves'][i]
                    if int(x[0]) in by_number and by_number[int(x[0])]['category'] != 'Status']
                coverage.append(sum(max((self.effectiveness(self.move_type(move, ability_id)[0],
                    tuple(types), '', ability_id, move['id']) for move in attacks), default=1.) for types in enemies))
            return np.array([sum((4-i)*coverage[int(v)] for i, v in enumerate(order))
                for order in actor.preview_orders], dtype=np.float64)
        active = {int(r[9]): i for i, r in enumerate(own) if r[9] >= 0}
        foes = {int(r[6]): r for r in o['foe'] if r[6] >= 0}
        # Active-key lookup uses public aliases; never joins a hidden roster.
        foe_keys = {slot: key for slot, key in enumerate(p['active']['foe']) if key is not None}
        ally_keys = {slot: key for slot, key in enumerate(p['active']['ally']) if key is not None}

        @lru_cache(maxsize=256)
        def score(action):
            if action.kind == 'pass':
                return 0., None
            if action.kind == 'switch':
                i = int(action.roster_id[1:]); health = own[i][6] / max(1, own[i][7])
                types = current_types('ally:' + action.roster_id, int(own[i][0]))
                danger = sum(self.effectiveness(t, types) for r in foes.values()
                    for t in self.species.get(int(r[1]), {}).get('types', []))
                return 7*health - (4 if self.conservative else 2)*danger - (0 if actor.phase == 'replacement' else 12), None
            slot = action.actor_slot; menu = context['own_menu']
            require(menu and menu[slot] and slot in active, 'Teacher move must have own disclosed menu/active slot')
            moves = menu[slot].get('moves', [])
            require(1 <= action.move_slot <= len(moves), 'Teacher action outside current menu')
            name = moves[action.move_slot-1]['id']
            if name == 'recharge':
                return 0., None
            move = self.moves[name]; i = active[slot]
            hp = own[i][6] / max(1, own[i][7])
            if move['category'] == 'Status':
                if name in ('protect', 'detect', 'spikyshield', 'kingsshield', 'banefulbunker'):
                    return (10 if self.conservative and hp < .3 else 0), None
                support = {'tailwind': 14, 'trickroom': 3, 'spore': 20, 'willowisp': 10,
                    'thunderwave': 10, 'helpinghand': 12, 'partingshot': 8, 'followme': 5}
                return support.get(name, 0), None
            if action.target < 0:
                # Ally damage may have niche uses, so this preference is not an
                # oracle error label; it is explicit in teacher provenance.
                return -250., None
            targets = [action.target-1] if action.target > 0 else list(foes)
            types = current_types(ally_keys.get(slot), int(own[i][0]))
            types, own_ability = self.attack_profile(own[i], types, action.mechanic)
            move_type, conversion = self.move_type(move, own_ability)
            stab = (2. if own_ability == 'adaptability' else 1.5) if move_type in types else 1.
            if name == 'struggle': stab = 1.
            attack = float(stats[i][1 if move['category'] == 'Physical' else 3])
            accuracy = 1. if move['accuracy'] is True else move['accuracy']/100
            power = move['base_power'] or 50  # Explicit approximation for variable-power moves.
            value = 0.
            for target in targets:
                if target not in foes:
                    continue
                f = foes[target]; species = int(f[1]); key = foe_keys.get(target)
                mult = self.effectiveness(move_type, current_types(key, species), ability(key), own_ability, name)
                defense = self.species.get(species, {}).get('base_stats', {}).get(
                    'def' if move['category'] == 'Physical' else 'spd', 100)
                damage = power * attack / max(1, defense) * stab * mult * accuracy * conversion
                # Fraction is public; actual opposing HP/defensive spreads are not.
                if self.conservative and f[2] >= 0:
                    damage *= 1 + .25*(1-f[2]/100)
                value += damage
            if len(targets) > 1:
                value *= .75
            if action.target == 0 and move['target'] in ('allAdjacent', 'all'):
                other = 1-slot
                if other in active:
                    j = active[other]; key = ally_keys.get(other)
                    value -= power * conversion * self.effectiveness(move_type, current_types(key, int(own[j][0])),
                        self.abilities.get(int(own[j][2]), ''), own_ability, name) * (.9 if self.conservative else .6)
            if self.conservative:
                value += 5 * move['priority']
            if action.mechanic == 'mega':
                value += 2
            return value, action.target if action.target > 0 else None

        result = []
        for pair in actor.pairs:
            parts = [score(SemanticAction.decode(int(code), slot)) for slot, code in enumerate(pair)]
            value = sum(x[0] for x in parts)
            # A different, independently specified conservative tactic variant
            # penalizes concentration; the teacher retains neutral targeting ties.
            if self.conservative and parts[0][1] is not None and parts[0][1] == parts[1][1]:
                value *= .9
            result.append(value)
        return np.asarray(result, dtype=np.float64)

    def targets(self, actor):
        scores = self.scores(actor)
        require(len(scores) > 0 and np.isfinite(scores).all(), 'Finite complete legal teacher scores required')
        scale = 4. if actor.phase == 'preview' else 20.
        weights = np.exp(np.clip((scores-scores.max())/scale, -60, 0))
        return weights / weights.sum()

    def decision(self, actor):
        chart = canonical(actor)
        candidate = int(np.argmax(self.scores(chart.actor)))
        return PolicyDecision(chart.to_original[candidate], 0., 0., self.version)


def label(actor, teacher):
    """Coordinate mapping and normalized labels, with no PPO behavior fields."""
    q = teacher.targets(actor); chart = canonical(actor)
    canonical_q = q[list(chart.to_original)]
    require(abs(float(q.sum())-1) < 1e-12 and np.all(q >= 0), 'Teacher target normalization')
    # This check catches illegal row/slot/preview remapping and unstable ties.
    require(np.allclose(canonical_q, teacher.targets(chart.actor), atol=1e-12, rtol=1e-10),
        'Teacher preferences are not coordinate equivariant')
    state = chart.actor.as_json().copy(); state.pop('revision')
    return {'schema': 'actor-tactical-label-v1', 'teacher': teacher.version,
        'actor': actor.as_json(), 'actor_sha256': digest(actor.as_json()),
        'canonical_sha256': digest(chart.actor.as_json()),
        'state_sha256': digest(state),
        'to_original': list(chart.to_original), 'to_canonical': list(chart.to_canonical),
        'target_original': q.tolist(), 'target_canonical': canonical_q.tolist(),
        'confidence': 'Approximate actor-visible preference;not an optimal-action or damage-oracle label',
        'objective': 'separate-supervised-cross-entropy', 'ppo_credit': 0}
