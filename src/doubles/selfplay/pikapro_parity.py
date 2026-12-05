"""Milestone 1 parity: Pikapro adapter views versus the pinned reference, in lockstep.

Both engines receive identical teams, seeds and joint commands. At each boundary the
harness compares each player's complete raw view (observation and decision request) as
JSON. On the first difference it records whether the engines themselves have diverged
(the protocol stream differs) or only the adapter view differs.
"""
from __future__ import annotations

import json
import random

from .pikapro_env import PikaproGame

SKIP = ('|t:|', '|gametype|', '|showteam|')


def _resolved(log, side):
    out, i, owner = [], 0, f'p{side+1}'
    while i < len(log):
        if log[i].startswith('|split|'):
            out.append(log[i+1] if log[i][7:]==owner else log[i+2]); i += 3
        else:
            out.append(log[i]); i += 1
    return _clean(out)


def _clean(lines):
    return [x.replace('Pok�mon','Pokemon').replace('Pokémon','Pokemon') for x in lines if x and not x.startswith(SKIP)]


def _diff(x, y, path='', out=None):
    out = [] if out is None else out
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x)|set(y)):
            _diff(x.get(k), y.get(k), f'{path}/{k}', out)
    elif isinstance(x, list) and isinstance(y, list) and len(x)==len(y):
        for i,(u,v) in enumerate(zip(x, y)):
            _diff(u, v, f'{path}[{i}]', out)
    elif x!=y:
        out.append({'path':path,'reference':json.dumps(x)[:200],'pikapro':json.dumps(y)[:200]})
    return out


def normalize_view(view):
    """Remove fields that differ only by wall clock."""
    v = json.loads(json.dumps(view))
    return v


def random_chooser(rng):
    def choose(views):
        out = [None,None]
        for s,v in enumerate(views):
            r = v['request']
            if not r['requires_action']:
                continue
            if r['phase']=='preview':
                out[s] = {'decision_id':r['decision_id'],'order':rng.choice(r['preview_orders'])}
            else:
                out[s] = {'decision_id':r['decision_id'],'codes':rng.choice(r['legal_pairs'])}
        return out
    return choose


def lockstep(ref, bridge, gid, teams, seed, mode, chooser, *, cap=400, on_views=None):
    """Play one game on both engines; returns a coverage and first-difference report."""
    views = ref.call(ref.reset_operation(gid, teams, seed, information_mode=mode))['views']
    snap = ref.snapshot_trusted(gid)
    packed = [json.loads(l.split(' ',2)[2])['team'] for l in snap['battle']['inputLog'] if l.startswith('>player')]
    game = PikaproGame(bridge, gid, packed, seed, mode)
    report = {'seed':seed,'mode':mode,'boundaries':0,'matched_views':0,'phases':{},'rejections':0,
              'menus_checked':0,'menu_differences':[],
              'first_difference':None,'engine_divergence':None,'outcome':None}
    try:
        require_rosters = snap['rosters']==game.rosters
        report['rosters_equal'] = require_rosters
        for _ in range(cap):
            theirs = game.views()
            for s in (0,1):
                if report['first_difference'] is None and theirs[s]!=views[s]:
                    snap = ref.snapshot_trusted(gid)
                    a, b = _resolved(snap['battle']['log'], s), _clean(game.battle.log(f'p{s+1}'))
                    engine = a!=b
                    report['first_difference'] = {'boundary':report['boundaries'],'side':s,'engine_diverged':engine,
                                                  'fields':_diff(views[s], theirs[s])[:12]}
                    if engine:
                        i = next((k for k,(x,y) in enumerate(zip(a,b)) if x!=y), min(len(a),len(b)))
                        report['first_difference']['protocol'] = {'index':i,'context':a[max(0,i-12):i],
                                                                  'reference':a[i:i+3],'pikapro':b[i:i+3]}
            if report['first_difference'] is not None:
                break
            report['matched_views'] += 2
            ours, engine = game.menus()
            for s in (0,1):
                if ours[s]['phase'] in ('terminal','wait'):
                    continue
                report['menus_checked'] += 1
                a, b = set(ours[s]['choices']), set(engine[s])
                if a!=b and len(report['menu_differences'])<20:
                    report['menu_differences'].append({'boundary':report['boundaries'],'side':s,'phase':ours[s]['phase'],
                        'only_ours':sorted(a-b)[:8],'only_pikapro':sorted(b-a)[:8],'sizes':[len(a),len(b)]})
            if on_views is not None:
                on_views(views, theirs)
            phases = [v['request']['phase'] for v in views]
            for p in phases:
                report['phases'][p] = report['phases'].get(p,0)+1
            if 'terminal' in phases:
                break
            choices = chooser(views)
            result = ref.step(gid, choices)
            accepted, rejected, rewards = game.step(choices)
            if accepted!=result['accepted'] or (not accepted and rejected!=result['rejection']['side']):
                report['first_difference'] = {'boundary':report['boundaries'],'acceptance':[result['accepted'],accepted],
                                              'reference_rejection':result.get('rejection'),'pikapro_rejected_side':rejected}
                break
            if not accepted:
                report['rejections'] += 1
            elif result['rewards']!=list(rewards):
                report['first_difference'] = {'boundary':report['boundaries'],'rewards':[result['rewards'],list(rewards)]}
                break
            views = result['views']; report['boundaries'] += 1
        report['outcome'] = {'reference_terminal':any(v['request']['phase']=='terminal' for v in views),
                             'pikapro_over':game.battle.over,'pikapro_winner':game.battle.winner}
    finally:
        ref.call({'op':'close','id':gid}); bridge.call({'op':'close','id':gid})
    return report
