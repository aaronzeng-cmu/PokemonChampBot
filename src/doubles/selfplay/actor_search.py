"""Bounded one-decision simultaneous-action search over actor-visible sampled worlds.

Worlds are built from a trusted snapshot by ``scripts/selfplay_world_bridge.js``.
Only open-team-sheet battles qualify: the searcher already sees every opposing
species, item, ability, move and nature, so each world resamples only what it
cannot see. That is the opposing stat points (from a training-team prior), the
unrevealed opposing back line (from unrevealed sheet members) and the RNG.
Opposing HP follows the searcher's observed fractions.

For each world, the opponent's replies come from the frozen heuristic and the
conservative alternative, applied to the opponent's *world* view. Each legal
candidate is stepped against each reply. The resolved position is scored by the
parent critic, or by the exact result when the battle ends.
"""
from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path
import queue
import random
import shutil
import subprocess
import threading

import numpy as np

from .batched_rollout import actor_hash
from .corpus import verify_engine_manifest
from .defensive_evidence import fixed_actors
from .protect_command_labels import command_signature, opponent_commands
from .restricted_capability import ROOT, require

BRIDGE = ROOT/'scripts/selfplay_world_bridge.js'
REPLY_WEIGHTS = (.60, .40)
STATS = ('hp','atk','def','spa','spd','spe')


class WorldPool:
    """JSONL transport to the world bridge, sharing the reference engine build."""

    def __init__(self, engine_root: Path, engine_manifest: Path, *, timeout: float = 120):
        verify_engine_manifest(engine_manifest, engine_root)
        node = shutil.which('node')
        require(node is not None, 'Node runtime unavailable')
        self.process = subprocess.Popen([node, str(BRIDGE), str(Path(engine_root).resolve())], stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1)
        self.timeout, self._lines, self._stderr, self._lock = timeout, queue.Queue(), [], threading.Lock()

        def out():
            for line in self.process.stdout:
                self._lines.put(line)
            self._lines.put(None)

        def err():
            for line in self.process.stderr:
                self._stderr.append(line); del self._stderr[:-32]

        threading.Thread(target=out, daemon=True).start()
        threading.Thread(target=err, daemon=True).start()
        self.counter = 0

    def batch(self, operations):
        require(0 < len(operations) <= 256, 'World batch needs 1..256 operations')
        with self._lock:
            self.process.stdin.write(json.dumps({'operations':operations},separators=(',',':'))+'\n')
            self.process.stdin.flush()
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty:
                self.close(); raise TimeoutError('World batch exceeded timeout') from None
            require(line is not None, 'World bridge ended: '+''.join(self._stderr[-8:]))
            result = json.loads(line)
            require('error' not in result, 'World bridge error: '+str(result.get('error')))
            return result['results']

    def new_id(self):
        self.counter += 1
        return f'w{self.counter}'

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class PointPrior:
    """Stat-point allocations seen in training teams, by species, nature boost and overall."""

    @staticmethod
    def _norm(species: str) -> str:
        return ''.join(ch for ch in str(species).lower() if ch.isalnum())

    def __init__(self, sets):
        self.by_species, self.by_species_norm, self.by_boost, self.all = (
            defaultdict(list), defaultdict(list), defaultdict(list), [],
        )
        for s in sets:
            points = {k:int(s['points'][k]) for k in STATS}
            require(sum(points.values())<=66 and max(points.values())<=32,'Unexpected Champions stat points')
            self.all.append(points)
            self.by_species[s['species']].append(points)
            self.by_species_norm[self._norm(s['species'])].append(points)
            self.by_boost[boost(s['nature'])].append(points)
        require(self.all,'Empty stat-point prior')

    def sample(self, species, nature, rng):
        for pool in (
            self.by_species.get(species),
            self.by_species_norm.get(self._norm(species)),
            self.by_boost.get(boost(nature)),
            self.all,
        ):
            if pool:
                return dict(rng.choice(pool))


NATURES = {'adamant':'atk','bold':'def','brave':'atk','calm':'spd','careful':'spd','gentle':'spd','hasty':'spe',
           'impish':'def','jolly':'spe','lax':'def','lonely':'atk','mild':'spa','modest':'spa','naive':'spe',
           'naughty':'atk','quiet':'spa','rash':'spa','relaxed':'def','sassy':'spd','timid':'spe'}


def boost(nature):
    return NATURES.get(str(nature).lower().replace(' ',''))


class Species:
    """Map a displayed or sheet species to its base species. Species clause makes it unique per team."""

    def __init__(self, dex):
        self.base = {r['id']:r['base_species'] for r in dex['species']}

    def __call__(self, name):
        key = ''.join(ch for ch in str(name).lower() if ch.isalnum())
        return self.base.get(key, key)


def foe_evidence(snapshot, searcher, species):
    """Revealed opposing roster ids and HP fractions, read from the searcher's own knowledge."""
    foe = 1-searcher; rosters = snapshot['rosters'][foe]
    by_species = {species(r['set']['species']):r['id'] for r in rosters}
    require(len(by_species)==len(rosters),'Open team sheet repeats a species')
    revealed, fractions = [], {}
    for c in snapshot['knowledge'][searcher]['creatures'].values():
        if c.get('side')!='foe':
            continue
        rid = by_species.get(species(c['species']))
        require(rid is not None,f'Revealed foe {c["species"]!r} is not on the open team sheet {sorted(by_species)}')
        revealed.append(rid)
        hp = c['hp']; fractions[rid] = 0. if hp.get('fainted') else float(hp['fraction'])
    return sorted(set(revealed)), fractions


def sample_world(snapshot, searcher, prior, rng, species):
    foe = 1-searcher; rosters = snapshot['rosters'][foe]
    brought = len(snapshot['battle']['sides'][foe]['pokemon'])
    revealed, fractions = foe_evidence(snapshot, searcher, species)
    hidden = [r['id'] for r in rosters if r['id'] not in revealed]
    back = revealed+rng.sample(hidden, brought-len(revealed))
    points = {r['id']:prior.sample(r['set']['species'], r['set']['nature'], rng) for r in rosters}
    return {'searcher':searcher,'revealed':revealed,'back':back,'points':points,'fractions':fractions,
            'prng':','.join(str(rng.randrange(65536)) for _ in range(4))}


def identity_world(snapshot, searcher):
    """The world equal to the trusted state; used only to self-check the world path."""
    foe = 1-searcher; side = snapshot['battle']['sides'][foe]['pokemon']
    names = [p['set']['name'] for p in side]
    return {'searcher':searcher,'revealed':names,'back':names,
            'points':{r['id']:r['set']['evs'] for r in snapshot['rosters'][foe]},
            'fractions':{p['set']['name']:(p['hp']/p['maxhp'] if p['maxhp'] else 0.) for p in side},
            'prng':snapshot['battle']['prng']}


def wire(actor, candidate):
    return {'decision_id':str(actor.revision),'codes':actor.pairs[candidate].tolist()}


def replies(actor, heuristic, conservative):
    """The frozen heuristic's command and the most plausible distinct alternative, weighted .6/.4."""
    first = heuristic.decision(actor).candidate
    proposed = [first]+[c['candidate'] for c in opponent_commands(actor, heuristic, conservative)]
    distinct = {}
    for i in proposed:
        distinct.setdefault(command_signature(actor.pairs[i].tolist()), i)
    keep = list(distinct.values())[:len(REPLY_WEIGHTS)]
    weights = REPLY_WEIGHTS[:len(keep)]
    return [(i, w/sum(weights)) for i,w in zip(keep, weights, strict=True)]


def _ok(result, what):
    require(result['ok'], f'{what}: {result.get("error")}')
    return result['result']


def search(worlds, snapshot, searcher, actor, menu, model, prior, rng, heuristic, conservative, projector, species, *,
           n_worlds, resolve_cap=3):
    """Score each menu candidate against plausible replies in ``n_worlds`` actor-visible worlds.

    Returns per-candidate expected scores in [0, 1] and a receipt of every world, reply and
    resolved cell. Cells whose world rejects a command or cannot resolve are dropped and
    their weight renormalized.
    """
    key = worlds.new_id(); foe = 1-searcher
    _ok(worlds.batch([{'op':'base','key':key,'snapshot':snapshot}])[0],'World base')
    try:
        drawn = [sample_world(snapshot, searcher, prior, rng, species) for _ in range(n_worlds)]
        probes = [worlds.new_id() for _ in drawn]
        opened = worlds.batch([{'op':'open','id':i,'base':key,'world':w} for i,w in zip(probes,drawn,strict=True)]
                              +[{'op':'close','id':i} for i in probes])
        panels, views_ok = [], []
        target = actor_hash(actor)
        for r in opened[:n_worlds]:
            if not r['ok']:
                panels.append(None); continue
            views = r['result']['views']; mine, theirs = projector(views[searcher]), projector(views[foe])
            require(actor_hash(mine)==target,'World changed the searcher view')
            panels.append((theirs, replies(theirs, heuristic, conservative)))
        cells, ops = [], []
        for w,panel in enumerate(panels):
            if panel is None:
                continue
            theirs, reply_set = panel
            for reply,weight in reply_set:
                for c,item in enumerate(menu):
                    wid = worlds.new_id(); choices = [None,None]
                    choices[searcher] = wire(actor, item['candidate']); choices[foe] = wire(theirs, reply)
                    cells.append({'world':w,'reply':reply,'weight':weight,'choice':c,'id':wid})
                    ops += [{'op':'open','id':wid,'base':key,'world':drawn[w]},{'op':'step','id':wid,'choices':choices}]
        stepped = []
        for start in range(0,len(ops),256):
            stepped += worlds.batch(ops[start:start+256])
        pending = []
        for cell,(o,s) in zip(cells,zip(stepped[::2],stepped[1::2]),strict=True):
            if not (o['ok'] and s['ok'] and s['result'].get('accepted')):
                cell['status'] = 'rejected'; continue
            pending.append((cell,s['result']))
        evaluate = []
        for _ in range(resolve_cap+1):
            follow, nxt = [], []
            for cell,result in pending:
                views = result['views']; mine = projector(views[searcher])
                if mine.phase=='terminal':
                    cell['status'] = 'terminal'; cell['score'] = (result['rewards'][searcher]+1)/2.
                elif mine.phase in ('move','replacement','pivot'):
                    cell['status'] = 'critic'; evaluate.append((cell,mine))
                else:
                    theirs = projector(views[foe])
                    if not len(theirs.pairs) and not len(getattr(theirs,'preview_orders',())):
                        cell['status'] = 'stalled'; continue
                    choices = [None,None]; choices[foe] = wire(theirs, heuristic.decision(theirs).candidate)
                    follow.append(cell); nxt.append({'op':'step','id':cell['id'],'choices':choices})
            if not nxt:
                break
            done = worlds.batch(nxt); pending = []
            for cell,r in zip(follow,done,strict=True):
                if r['ok'] and r['result'].get('accepted'):
                    pending.append((cell,r['result']))
                else:
                    cell['status'] = 'rejected'
        for cell,_ in pending:
            cell.setdefault('status','unresolved')
        if evaluate:
            for (cell,_),(_,value) in zip(evaluate, fixed_actors(model,[a for _,a in evaluate]), strict=True):
                cell['score'] = (value+1)/2.
        closes = [{'op':'close','id':c['id']} for c in cells]
        for start in range(0,len(closes),256):
            worlds.batch(closes[start:start+256])
    finally:
        worlds.batch([{'op':'drop_base','key':key}])
    totals = [[0.,0.] for _ in menu]
    for cell in cells:
        if 'score' in cell:
            totals[cell['choice']][0] += cell['weight']*cell['score']; totals[cell['choice']][1] += cell['weight']
    values = [None if w==0 else s/w for s,w in totals]
    return values, {'worlds':[{k:w[k] for k in ('back','points','prng')} for w in drawn],
                    'cells':[{k:c[k] for k in ('world','reply','weight','choice','status') } | ({'score':c['score']} if 'score' in c else {})
                             for c in cells]}


def decide(values, margin):
    """Override only when a fully scored candidate beats the scored parent by ``margin``."""
    if values[0] is None:
        return 0
    best = max((i for i,v in enumerate(values) if v is not None), key=lambda i:(values[i],-i))
    return best if best and values[best]-values[0]>=margin else 0
