"""One-target legal redirects scored with a small actor-visible damage proxy."""
from dataclasses import replace
from itertools import product

from .actions import SemanticAction
from .defensive_tactics import actor_context
from .tactical_teacher import TacticalTeacher


KO_BONUS = .50
THRESHOLDS = ({'focus': .08, 'split': .08}, {'focus': .16, 'split': .08},
              {'focus': .08, 'split': .16}, {'focus': .16, 'split': .16})


def exact_redirects(pairs, parent, actions):
    """Each alternative keeps the other ally's exact code and toggles one foe slot."""
    if any(a.kind != 'move' or a.target not in (1, 2) for a in actions):
        return []
    original = pairs[parent].tolist()
    lookup = {tuple(pair): index for index, pair in enumerate(pairs.tolist())}
    candidates = []
    for slot, action in enumerate(actions):
        changed = original.copy()
        changed[slot] = replace(action, target=3-action.target).encode()
        index = lookup.get(tuple(changed))
        if index is not None:
            candidates.append((slot, index))
    return candidates


def boost(stage):
    stage = max(-6, min(6, stage))
    return (2+max(0, stage))/(2+max(0, -stage))


def expected_hits(damage, accuracy):
    """Weighted HP fractions for misses and three points on a nominal hit roll."""
    return ((0., 1-accuracy), (damage*.85, accuracy*.25),
            (damage*.925, accuracy*.50), (damage, accuracy*.25))


def utility(hp, attacks):
    probabilities, removed = [], []
    for i, remaining in enumerate(hp, 1):
        incoming = [values for target, values in attacks if i == target]
        kill, damage = 0., 0.
        if incoming:
            for rolls in product(*incoming):
                hit = sum(r[0] for r in rolls)
                weight = rolls[0][1] if len(rolls) == 1 else rolls[0][1]*rolls[1][1]
                kill += weight*(hit >= remaining)
                damage += weight*min(remaining, hit)
        probabilities.append(float(kill)); removed.append(float(damage))
    return {'ko': probabilities, 'hp_removed': removed, 'utility': sum(removed)+KO_BONUS*sum(probabilities)}


class JointTargeting:
    def __init__(self, dex):
        self.teacher = TacticalTeacher(dex)

    def hit_proxy(self, action, move, own, stats, ally, foe):
        teacher = self.teacher
        own_species = teacher.species[int(own[0])]
        types, ability = teacher.attack_profile(own, ally.get('types') or own_species['types'], action.mechanic)
        move_type, conversion = teacher.move_type(move, ability)
        stab = (2. if ability == 'adaptability' else 1.5) if move_type in types else 1.
        foe_ability = foe['ability']
        disclosed = ''.join(c for c in (foe_ability['value'] or '').lower() if c.isalnum()) if foe_ability['known'] else ''
        name = ''.join(c for c in foe['species'].lower() if c.isalnum())
        species = teacher.species_by_name.get(name, {})
        types = foe.get('types') or species.get('types', [])
        multiplier = teacher.effectiveness(move_type, tuple(types), disclosed, ability, move['id'])
        physical = move['category'] == 'Physical'
        attack = stats[1 if physical else 3]*boost(ally['boosts'].get('atk' if physical else 'spa', 0))
        if physical and ally['status'] == 'brn' and ability != 'guts':
            attack *= .5
        bases = species.get('base_stats', {})
        level = foe['level'] or 50
        defense_key = 'def' if physical else 'spd'
        defense = ((2*bases.get(defense_key, 95)+31)*level/100+5)*boost(foe['boosts'].get(defense_key, 0))
        health = (2*bases.get('hp', 95)+31)*level/100 + level + 10
        damage = (((2*int(own[5])/5+2)*move['base_power']*attack/defense)/50+2)*conversion*stab*multiplier/health
        accuracy = 1. if move['accuracy'] is True else move['accuracy']/100.
        return expected_hits(damage, accuracy)

    def analyze(self, actor, parent):
        if actor.phase != 'move' or len(actor.pairs) < 2:
            return None
        pair = actor.pairs[parent].tolist()
        actions = [SemanticAction.decode(code, s) for s,code in enumerate(pair)]
        if any(a.kind != 'move' or a.target not in (1,2) for a in actions):
            return None
        context = actor_context(actor)
        public = context['public']
        if not all(public['active']['ally']) or not all(public['active']['foe']):
            return None
        names = [context['own_menu'][s]['moves'][a.move_slot-1]['id'] for s,a in enumerate(actions)]
        moves = [self.teacher.moves.get(n, {}) for n in names]
        if any(m.get('category') not in ('Physical','Special') or m.get('base_power',0) <= 0 for m in moves):
            return None
        options = exact_redirects(actor.pairs, parent, actions)
        if not options:
            return None
        allies = [public['creatures'][k] for k in public['active']['ally']]
        foes = [public['creatures'][k] for k in public['active']['foe']]
        upper = [f['hp']['fraction_interval'] or [f['hp']['fraction']]*2 for f in foes]
        if any(values[1] is None or values[1] <= 0 for values in upper):
            return None
        current_hp = [a[1] for a in upper]
        own = actor.observation['own']
        stats = actor.observation['stats']
        active = {int(p[9]): i for i,p in enumerate(own) if p[9] >= 0}
        hits = [[self.hit_proxy(actions[s], moves[s], own[active[s]], stats[active[s]], allies[s], foe)
                 for foe in foes] for s in range(2)]

        def evaluate(orders):
            return utility(current_hp, [(t, hits[s][t-1]) for s,t in enumerate(orders)])

        base_targets = [a.target for a in actions]
        before = evaluate(base_targets)
        scored = []
        for slot, index in options:
            targets = base_targets.copy(); targets[slot] = 3-targets[slot]
            scored.append((slot, index, targets, evaluate(targets)))
        slot, index, targets, after = max(scored, key=lambda row: (row[3]['utility'], -int(own[active[row[0]],0]), -row[1]))
        parent_style = 'focus' if base_targets[0] == base_targets[1] else 'split'
        style = 'split' if parent_style == 'focus' else 'focus'
        return {'parent': parent, 'alternative': index, 'changed_slot': slot, 'parent_style': parent_style,
                'style': style, 'parent_targets': base_targets, 'targets': targets, 'move_ids': names,
                'mechanics': [a.mechanic for a in actions], 'codes': [pair, actor.pairs[index].tolist()],
                'gain': after['utility']-before['utility'], 'proxy_parent': before, 'proxy_alternative': after,
                'legal_alternatives': len(options), 'foes': [f['species'] for f in foes], 'foe_hp_upper': current_hp,
                'turn': public['turn']}


def should_redirect(analysis, rule):
    return analysis is not None and rule is not None and float(analysis['gain']) >= rule[analysis['style']]
