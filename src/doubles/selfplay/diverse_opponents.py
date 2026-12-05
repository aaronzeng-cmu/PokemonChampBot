"""Frozen actor-only joint heuristic and extensible, versioned reference population.

The heuristic is a new project baseline, not the poke-env MaxDamagePlayer.
No simulator object, hidden set or opponent's request crosses this interface.
"""
from __future__ import annotations
import json
import math
import torch
from .actions import SemanticAction
from .coordinate_policy import CoordinateBank
from .batched_rollout import BatchedPolicy
from .diverse_coordinates import canonical as fast_canonical
from .experiment_population import Population, PopulationCollector, RoleSession
from .provenance import digest
from .restricted_capability import require
from .restricted_collector import PolicyDecision


class JointHeuristic:
    def __init__(self, dex):
        self.species = {r['numeric_id']:r for r in dex['species']}
        self.moves = {r['id']:r for r in dex['moves']}
        self.abilities = {r['numeric_id']:r['id'] for r in dex['abilities']}
        self.types = {r['id']:r['damage_taken'] for r in dex['types']}
        self.version = 'actor-joint-heuristic-v1:' + digest(dex)

    def effectiveness(self, move_type, species, ability=''):
        if (move_type == 'Ground' and ability == 'levitate') or (move_type == 'Water' and ability in ('waterabsorb','stormdrain','dryskin')) or (move_type == 'Electric' and ability in ('voltabsorb','lightningrod','motordrive')) or (move_type == 'Fire' and ability == 'flashfire'):
            return 0.
        result = 1.
        for t in self.species.get(species, {}).get('types', []):
            result *= {0:1., 1:2., 2:.5, 3:0.}[self.types[t.lower()].get(move_type, 0)]
        return result

    def decision(self, actor):
        o = actor.observation
        context = json.loads(o['context'].tobytes()); public = context['public']
        own = o['own']; foes = {int(r[6]):r for r in o['foe'] if r[6] >= 0}
        preview = [int(r[0]) for r in o['preview']]
        def coverage(index):
            species = self.species[int(own[index][0])]
            return sum(max((self.effectiveness(t, f) for t in species['types']),default=1.) for f in preview)
        if actor.phase == 'preview':
            scores = [sum((4-k)*coverage(int(v)) for k,v in enumerate(order)) for order in actor.preview_orders]
        else:
            active = {int(r[9]):i for i,r in enumerate(own) if r[9] >= 0}
            def score(action):
                if action.kind == 'pass': return 0., None
                if action.kind == 'switch':
                    i = int(action.roster_id[1:]); health = own[i][6]/max(1,own[i][7])
                    resistance = sum(self.effectiveness(t, int(own[i][0]))
                        for f in foes.values() for t in self.species.get(int(f[1]),{}).get('types', []))
                    # Forced replacements use the same rule. Voluntary switches
                    # incur a real tempo cost; prefer them to immune attacks.
                    return 4*health-resistance-8, None
                menu = context['own_menu']; slot = action.actor_slot
                if not menu or not menu[slot]: return -1000., None
                moves = menu[slot].get('moves', [])
                if not 1 <= action.move_slot <= len(moves): return -1000., None
                move_id=moves[action.move_slot-1]['id']
                if move_id=='recharge':return 0., None
                move = self.moves[move_id]
                i = active.get(slot)
                if i is None: return -1000., None
                if move['category'] == 'Status':
                    # Protect is useful at low public HP but repeating it is
                    # discounted. This is a heuristic, not a damage oracle.
                    if move['id'] in ('protect','detect','spikyshield','kingsshield','banefulbunker'):
                        hp = own[i][6]/max(1,own[i][7])
                        recent = any(e['type'] == 'move' and move['id'] in ''.join(e['fields']).lower().replace(' ','')
                            for e in public['events'][-10:])
                        return (15 if hp < .25 and not recent else -4), None
                    return {'tailwind':12, 'trickroom':4, 'spore':18, 'willowisp':9, 'thunderwave':9,
                        'helpinghand':8, 'partingshot':7}.get(move['id'], 0), None
                if action.target < 0: return -500., None
                targets = [foes[action.target-1]] if action.target > 0 and action.target-1 in foes else list(foes.values())
                if not targets: return 0., None
                stat = 'atk' if move['category'] == 'Physical' else 'spa'
                stat_index = 1 if stat == 'atk' else 3
                power = move['base_power'] or (60 if move['category'] != 'Status' else 0)
                accuracy = 1. if move['accuracy'] is True else move['accuracy']/100
                stab = 1.5 if move['type'] in self.species[int(own[i][0])]['types'] else 1.
                value = 0.
                for f in targets:
                    ability = self.abilities.get(int(f[8]), '')
                    mult = self.effectiveness(move['type'], int(f[1]), ability)
                    defend = self.species.get(int(f[1]),{}).get('base_stats',{}).get('def' if stat=='atk' else 'spd',80)
                    value += power*accuracy*stab*mult*int(o['stats'][i][stat_index])/max(1,defend)
                    if f[2] >= 0 and f[2] < 30: value *= 1.08
                if len(targets) > 1: value *= .75
                if move['id'] in ('earthquake','surf','discharge','lavaplume'): value *= .6
                if action.mechanic == 'mega': value += 5
                value += 3*move['priority']
                return value, action.target
            scores=[]
            for pair in actor.pairs:
                parts=[score(SemanticAction.decode(int(code),s)) for s,code in enumerate(pair)]
                value=sum(p[0] for p in parts)
                # Mild reward for coordinated targeting; legal joint candidates
                # already enforce duplicate-switch and ally target constraints.
                if parts[0][1] and parts[0][1] == parts[1][1]: value += 3
                scores.append(value)
        require(scores, 'Heuristic requires an actionable view')
        candidate = max(range(len(scores)), key=lambda i:(scores[i],-i))
        return PolicyDecision(candidate, 0., 0., self.version)


class FastCoordinateBank(CoordinateBank):
    def select_many(self,requests):
        import time
        begin=time.perf_counter();charts={key:fast_canonical(actor) for key,actor in requests}
        self.metrics['coordinate_seconds']+=time.perf_counter()-begin
        require(len(charts)==len(requests),'Duplicate fast actor key')
        result=BatchedPolicy.select_many(self,[(key,chart.actor) for key,chart in charts.items()])
        return {key:PolicyDecision(charts[key].to_original[x.candidate],x.log_probability,x.value,x.version)
            for key,x in result.items()}


class DiversePopulation(Population):
    def __init__(self, models, rows, maximum_batch, heuristic, *, optimized=True):
        require('learner' in models and rows, 'Learner and exact reference schedule required')
        self.models, self.rows, self.heuristic = models, rows, heuristic
        # Instantiate only selected opponents. Checkpoint identity is separately
        # bound; unused copies need no bank or rollout-end parameter hashing.
        roles = {'learner'} | {r['opponent'] for r in rows}
        require(roles <= set(models) | {'uniform','heuristic'}, 'Unknown frozen opponent')
        bank=FastCoordinateBank if optimized else CoordinateBank
        self.banks = {k:bank(v,rows,maximum_batch) for k,v in models.items() if k in roles}
        self.device = next(models['learner'].parameters()).device
        self.uniform = {(r['id'],s):torch.Generator(device=self.device).manual_seed(seed)
            for r in rows for s,seed in enumerate(r['policy_seeds'])}
        self.specs = {r['id']:r for r in rows}
        require(len(self.specs) == len(rows), 'Duplicate diverse game identity')

    def version(self, name):
        if name == 'heuristic': return self.heuristic.version
        return super().version(name)

    def guard(self):
        from .smoke_model import parameter_hash
        require(all(parameter_hash(self.models[k]) == b.version for k,b in self.banks.items()), 'Policy drift during diverse rollout')

    def select_many(self, requests):
        part=[(k,a) for k,a in requests if self.role(k) != 'heuristic']
        result=super().select_many(part)
        result.update({k:self.heuristic.decision(a) for k,a in requests if self.role(k) == 'heuristic'})
        return result


class DiverseCollector(PopulationCollector):
    def __init__(self, pool, team_ids, models, rows, *, heuristic, maximum_batch=12,
                 maximum_boundaries=512, training=False):
        require(rows and len({r['id'] for r in rows}) == len(rows), 'Unique nonempty diverse schedule required')
        self.pool,self.team_ids,self.rows = pool,list(team_ids),rows
        self.maximum_batch,self.maximum_boundaries,self.training = maximum_batch,maximum_boundaries,training
        self.policy = DiversePopulation(models,rows,maximum_batch,heuristic,optimized=pool.optimized)
        self.cursor,self.ticks,self.sessions,self.completed = 0,0,{},{}
        self._fill()

    @classmethod
    def recover(cls, pool, models, state, heuristic):
        require(state['schema'] == 'population-collector-v1' and pool.width == state['width'], 'Diverse collector recovery shape')
        obj=cls.__new__(cls)
        for key in ('team_ids','rows','maximum_batch','maximum_boundaries','training','cursor','ticks'):
            setattr(obj,key,state[key])
        obj.pool=pool
        require(type(obj.cursor) is int and 0 <= obj.cursor <= len(obj.rows)
            and len({r['id'] for r in obj.rows}) == len(obj.rows), 'Diverse recovery cursor')
        obj.policy=DiversePopulation(models,obj.rows,obj.maximum_batch,heuristic,optimized=pool.optimized);obj.policy.restore(state['policy'])
        obj.completed={r['id']:r['game'] for r in state['completed']};obj.sessions={}
        require(len(obj.completed)==len(state['completed']), 'Duplicate recovered completion')
        for row in state['sessions']:
            i,s=row['index'],row['state']
            require(type(i) is int and 0 <= i < pool.width and i not in obj.sessions
                and s['version']==obj.policy.versions(s['spec']) and s['training']==obj.training
                and s['maximum_boundaries']==obj.maximum_boundaries
                and s['team_ids']==[obj.team_ids[t] for t in s['spec']['teams']], 'Recovered diverse role drift')
            obj.sessions[i]=RoleSession.recover(pool,i,s)
            require(obj.sessions[i].game is None,'Recovered live game already ended')
        active=[s.spec['id'] for s in obj.sessions.values()];expected={r['id']:r for r in obj.rows[:obj.cursor]}
        require(len(active)==len(set(active)) and not set(active)&set(obj.completed)
            and set(active)|set(obj.completed)==set(expected)
            and all(s.spec==expected[s.spec['id']] for s in obj.sessions.values())
            and len(obj.sessions)==min(pool.width,len(obj.rows)-len(obj.completed))
            and all(g['complete'] and not g['truncated'] for g in obj.completed.values()), 'Lost/foreign diverse recovery game')
        return obj
