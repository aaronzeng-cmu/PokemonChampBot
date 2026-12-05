"""Independent actor-only opponent built on the live battle helper's damage engine (roadmap milestone 4/7).

It shares no code with the project's original heuristic or tactical teachers, and it has never been used in
training. From its own actor view it builds a battle-helper spec, which covers its own exact sets, the public
foe record (species, HP percent, revealed moves, known ability and item, boosts), the foe preview and the field.
It asks the helper's damage engine for every own active move against every foe active, then plays the legal joint
action with the most expected damage. Each target's removed fraction is capped at its remaining HP, KOs earn a
bonus, and switching is discouraged. Damage to its own ally is not modeled. Preview is a
deterministic pseudo-random order. A forced replacement brings the member with the best damage against the foes
on the field.
"""
from __future__ import annotations

import base64
import json

from .provenance import digest
from .restricted_collector import PolicyDecision

VERSION = 'helper-max-damage-v1'
VISIBLE_GENDER_VERSION = 'helper-max-damage-v2'
BLOCKS = {7:'none', 27:'mega', 47:'zmove', 67:'dynamax', 87:'tera', 107:'megax', 127:'megay'}
KO_BONUS, SWITCH_PENALTY, MEGA_BONUS = .5, .05, .02


def _context(actor):
    raw = actor.observation['context']
    data = base64.b64decode(raw['$context_u8_base64_v1']) if isinstance(raw, dict) else bytes(raw.tolist() if hasattr(raw, 'tolist') else raw)
    return json.loads(data)


def decode(code):
    code = int(code)
    if code == 0:
        return ('pass',)
    if code < 7:
        return ('switch', code-1)
    block = 7 + 20*((code-7)//20); offset = (code-7) % 20
    return ('move', offset//5+1, offset % 5-2, BLOCKS[block])


class HelperMaxDamage:
    version = VERSION

    def __init__(self, dex, *, visible_gender=False):
        from src.battle_helper.dex import get_dex
        from src.battle_helper.engine.client import ChampionsEngine
        from src.battle_helper.damage import DamageService, ShowdownDamageCalculator
        self.names = {k:{r['numeric_id']:r['id'] for r in dex[k]} for k in ('species','items','abilities','natures','moves')}
        self.visible_gender = visible_gender
        self.version = VISIBLE_GENDER_VERSION if visible_gender else VERSION
        self.hdex = get_dex(); self.engine = ChampionsEngine()
        self.service = DamageService(ShowdownDamageCalculator(self.engine, self.hdex), self.hdex)
        self.calls = 0; self.failures = 0

    def close(self):
        self.engine.close()

    # ---------------------------------------------------------------- spec from the actor's own view

    def spec(self, actor):
        o = actor.observation; pub = _context(actor)['public']; creatures = pub['creatures']; n = self.names
        team, us, bench = [], {}, {}
        for i, r in enumerate(o['own'].tolist()):
            alloc = o['allocations'][i].tolist(); moves = [n['moves'].get(int(m[0]), '') for m in o['own_moves'][i].tolist() if int(m[0])]
            team.append({'species':n['species'][int(r[0])],'nature':n['natures'].get(int(r[3]), ''),'item':n['items'].get(int(r[1]), ''),
                         'ability':n['abilities'].get(int(r[2]), ''),'moves':moves,'level':int(r[5]),
                         'stat_points':dict(zip(('hp','atk','def','spa','spd','spe'), alloc[:6]))})
            rec = creatures.get(f'ally:r{i}', {})
            slot = int(r[9])
            species = team[-1]['species']
            if slot >= 0:
                us['AB'[slot]] = {'species':species, 'hp':int(r[6]), 'max_hp':int(r[7]), 'boosts':rec.get('boosts', {})}
            if self.visible_gender:
                # An unshown gender uses the neutral Rivalry multiplier.
                gender = rec.get('gender') or ('N', 'M', 'F', 'N')[int(r[4])]
                if slot >= 0:
                    us['AB'[slot]]['gender'] = gender
                else:
                    bench[species] = {'gender': gender}
        them, preview = {}, [n['species'][int(p[0])] for p in o['preview'].tolist()]
        for key, slot in zip(pub['active']['foe'], 'AB'):
            rec = creatures.get(key) if key else None
            if not rec or not rec.get('species') or (rec.get('hp') or {}).get('fainted'):
                continue
            hp = rec.get('hp') or {}
            entry = {'species':rec['species'],'hp_percent':round(100*(hp.get('fraction') if hp.get('fraction') is not None else 1.)),
                     'revealed_moves':list(rec.get('moves', [])),'boosts':rec.get('boosts', {})}
            if self.visible_gender:
                entry['gender'] = rec.get('gender') or 'N'
            for k in ('ability','item'):
                if (rec.get(k) or {}).get('known') and rec[k].get('value'):
                    entry[k] = rec[k]['value']
            them[slot] = entry
        field = {}
        for k in ('weather','terrain'):
            v = pub['field'].get(k)
            if isinstance(v, dict) and v.get('id'):
                field[k] = {'id':v['id']}
        result = {'our_team':team,'us':us,'them':them,'them_preview':preview,'field':field}
        if self.visible_gender:
            result['us_bench'] = bench
        return result

    # ---------------------------------------------------------------- damage table

    def table(self, actor, attackers):
        from src.battle_helper.spec import snapshot_from_spec
        from src.battle_helper.damage import DamageQuery
        snap = snapshot_from_spec(self.spec(actor), self.hdex)
        foes = {'AB'.index(slot):e for (side, slot), e in snap.snapshot.actives.items() if side == 'them'}
        queries = []
        for i, moves in attackers.items():
            for move in moves:
                for f in foes.values():
                    queries.append(DamageQuery(f'us:{i}', f, move))
        self.calls += 1
        try:
            batch = self.service.evaluate(snap.snapshot, queries, own_sets=snap.own_sets)
        except Exception:
            self.failures += 1; return {}, foes
        out = {}
        for r in batch.results:
            sel = r.selected
            if r.status_move or sel is None or sel.distribution is None or not sel.target_hp:
                continue
            hp = max(1, sel.target_hp.high); rolls = sel.distribution.rolls
            frac = min(1., sum(min(x, hp) for x in rolls)/len(rolls)/hp); ko = sum(x >= hp for x in rolls)/len(rolls)
            out[(int(r.attacker_id.split(':')[1]), r.move_id, r.target_id)] = (frac, ko, bool(r.is_spread))
        return out, foes

    # ---------------------------------------------------------------- decisions

    def decision(self, actor):
        if actor.phase == 'preview':
            k = int(digest(['helper-preview', actor.as_json()['observation']['preview']]), 16) % len(actor.preview_orders)
            return PolicyDecision(k, 0., 0., self.version)
        own = actor.observation['own'].tolist(); moves = actor.observation['own_moves'].tolist()
        movenames = {i:[self.names['moves'].get(int(m[0]), '') for m in moves[i]] for i in range(len(own))}
        active = {int(r[9]):i for i, r in enumerate(own) if int(r[9]) >= 0}
        pairs = actor.pairs.tolist()
        if actor.phase != 'move':
            bench = {c[1] for p in pairs for c in map(decode, p) if c[0] == 'switch'}
            table, _ = self.table(actor, {i:[m for m in movenames[i] if m] for i in bench})
            def best(i):
                return max([v[0]+KO_BONUS*v[1] for (a, _, _), v in table.items() if a == i] or [0.])
            scores = [sum(best(c[1]) for c in map(decode, p) if c[0] == 'switch') for p in pairs]
        else:
            table, foes = self.table(actor, {i:[m for m in movenames[i] if m] for i in active.values()})
            foe_at = foes
            def slot_terms(slot, code):
                a = decode(code)
                if a[0] == 'pass':
                    return [], 0.
                if a[0] == 'switch':
                    return [], -SWITCH_PENALTY
                i = active.get(slot); move = movenames.get(i, [''])[a[1]-1] if i is not None and a[1]-1 < len(movenames.get(i, [])) else ''
                bonus = MEGA_BONUS if a[3] in ('mega','megax','megay') else 0.
                from src.battle_helper.dex import to_id
                mid = to_id(move); hits = []
                for (att, m, f), v in table.items():
                    if att != i or m != mid:
                        continue
                    if v[2] or (a[2] > 0 and foe_at.get(a[2]-1) == f):
                        hits.append((f, v))
                return hits, bonus
            scores = []
            for p in pairs:
                per, extra = {}, 0.
                for slot, code in enumerate(p):
                    hits, bonus = slot_terms(slot, code); extra += bonus
                    for f, (frac, ko, _) in hits:
                        cur = per.setdefault(f, [0., 0.]); cur[0] += frac; cur[1] = max(cur[1], ko)
                scores.append(sum(min(1., v[0])+KO_BONUS*v[1] for v in per.values())+extra)
        best = max(range(len(pairs)), key=lambda k: (round(scores[k], 9), -k))
        return PolicyDecision(best, 0., 0., self.version)
