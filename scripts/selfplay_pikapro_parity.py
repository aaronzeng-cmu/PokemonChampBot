"""Milestone 1: run the frozen P3BS player on Pikapro and measure parity with the pinned reference.

Writes one receipt with four parts:
  lockstep   random-policy games on both engines; full raw-view, menu and reward parity
  privacy    a variant opponent (different hidden stat points, or a different unrevealed back
             line) must leave the other player's view unchanged while that player's protocol
             stream is unchanged
  parent     P3BS parent versus the original heuristic on both engines, for every ancestry and
             sheet mode; parent legal log-probabilities compared at every learner decision
  divergence the first engine-level protocol divergences, with their replay coordinates
"""
import argparse
import json
from pathlib import Path
import random
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.doubles.selfplay import archival_contract as archive  # noqa: E402
from src.doubles.selfplay.batched_rollout import actor_hash  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.defensive_evidence import fixed_actors  # noqa: E402
from src.doubles.selfplay.diverse_opponents import JointHeuristic  # noqa: E402
from src.doubles.selfplay.diverse_projector import Projector  # noqa: E402
from src.doubles.selfplay.pikapro_env import PikaproGame, ViewBridge  # noqa: E402
from src.doubles.selfplay.pikapro_parity import lockstep, random_chooser  # noqa: E402
from src.doubles.selfplay.preview_study import assets, with_ancestry  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.reference_env import ReferencePool  # noqa: E402

SOURCES = ['scripts/pikapro_view_bridge.js','scripts/selfplay_pikapro_parity.py','src/doubles/selfplay/pikapro_env.py',
           'src/doubles/selfplay/pikapro_parity.py','scripts/selfplay_knowledge.js','scripts/selfplay_actions.js',
           'scripts/selfplay_reference_env.js']


def packed_teams(ref, gid, teams, seed, mode):
    ref.call(ref.reset_operation(gid, teams, seed, information_mode=mode))
    snap = ref.snapshot_trusted(gid); ref.call({'op':'close','id':gid})
    return [json.loads(l.split(' ',2)[2])['team'] for l in snap['battle']['inputLog'] if l.startswith('>player')]


def accepts(battle, side, choice):
    fork = battle.fork()
    try:
        fork.submit(side, choice); return True
    except ValueError:
        return False


def lockstep_part(ref, bridge, corpora, train, games, rng):
    out = []
    for g in range(games):
        a,b = rng.sample(range(len(train)), 2); seed = [rng.randrange(65536) for _ in range(4)]
        mode = ('cts','ots')[g%2]; teams = [corpora['train'].runtime_team(train[a]), corpora['train'].runtime_team(train[b])]
        holder = {}
        def chooser_factory(r=random.Random(g)):
            return random_chooser(r)
        report = lockstep(ref, bridge, f'l{g}', teams, seed, mode, chooser_factory(),
                          on_views=None)
        report['teams'] = [a,b]
        out.append(report)
        print(f'lockstep {g} {mode} boundaries={report["boundaries"]} matched={report["matched_views"]} '
              f'diff={None if report["first_difference"] is None else report["first_difference"].get("engine_diverged","acceptance")} '
              f'menus={report["menus_checked"]}/{len(report["menu_differences"])}', flush=True)
    return out


def extras_accepted(ref, bridge, corpora, train, games, rng):
    """Submit every choice in our menu but not Pikapro's on a fork; count acceptance."""
    counts = {'checked':0,'accepted':0,'rejected':[]}
    for g in range(games):
        a,b = rng.sample(range(len(train)), 2); seed = [rng.randrange(65536) for _ in range(4)]
        mode = ('cts','ots')[g%2]; teams = [corpora['train'].runtime_team(train[a]), corpora['train'].runtime_team(train[b])]
        packed = packed_teams(ref, f'e{g}', teams, seed, mode)
        game = PikaproGame(bridge, f'e{g}', packed, seed, mode); choose = random_chooser(random.Random(1000+g))
        for _ in range(200):
            views = game.views()
            if any(v['request']['phase']=='terminal' for v in views):
                break
            ours, engine = game.menus()
            for s in (0,1):
                for c in sorted(set(ours[s]['choices'])-set(engine[s])):
                    counts['checked'] += 1
                    if accepts(game.battle, s, c):
                        counts['accepted'] += 1
                    elif len(counts['rejected'])<10:
                        counts['rejected'].append({'game':g,'side':s,'choice':c})
            accepted, _, _ = game.step(choose(views))
        bridge.call({'op':'close','id':f'e{g}'})
    return counts


def vary_points(packed_team, member=0):
    """Move hidden stat points between two stats of one member, keeping the set legal."""
    members = packed_team.split(']'); fields = members[member].split('|')
    evs = [int(x) if x else 0 for x in fields[6].split(',')]
    donor = max(range(6), key=lambda i: evs[i]); taker = next(i for i in range(6) if i!=donor and evs[i]<=30)
    shift = min(2, evs[donor]); evs[donor] -= shift; evs[taker] += shift
    fields[6] = ','.join(str(x) if x else '' for x in evs); members[member] = '|'.join(fields)
    return ']'.join(members)


def privacy_part(ref, bridge, corpora, train, games, rng):
    """The watched player's view must not change while their protocol stream is unchanged."""
    out = []
    for g in range(games):
        a,b = rng.sample(range(len(train)), 2); seed = [rng.randrange(65536) for _ in range(4)]
        mode = ('cts','ots')[g%2]; watched = g%2; other = 1-watched
        packed = packed_teams(ref, f'p{g}', [corpora['train'].runtime_team(train[a]), corpora['train'].runtime_team(train[b])], seed, mode)
        for kind in ('points','reserve'):
            variant = list(packed)
            if kind=='points':
                variant[other] = vary_points(packed[other], member=g%4)
            base, alt = PikaproGame(bridge, f'p{g}{kind}a', packed, seed, mode), PikaproGame(bridge, f'p{g}{kind}b', variant, seed, mode)
            choose = random_chooser(random.Random(2000+g)); checked = violations = 0; first = None
            for _ in range(200):
                va, vb = base.views(), alt.views()
                same_stream = base.battle.log(f'p{watched+1}')==alt.battle.log(f'p{watched+1}')
                if same_stream:
                    checked += 1
                    if va[watched]!=vb[watched]:
                        violations += 1; first = first or {'boundary':checked}
                if any(v['request']['phase']=='terminal' for v in va+vb) or not same_stream:
                    break
                choices = choose(va)
                alt_choices = list(choices)
                # The varied opponent sees its own (different) team: reuse its command when legal there.
                ro = vb[other]['request']
                if ro['requires_action'] and ro['phase']!='preview':
                    keep = choices[other] is not None and any(list(x)==choices[other]['codes'] for x in ro['legal_pairs'])
                    alt_choices[other] = {'decision_id':ro['decision_id'],
                                          'codes':choices[other]['codes'] if keep else random.Random(g).choice(ro['legal_pairs'])}
                elif ro['requires_action']:
                    alt_choices[other] = {'decision_id':ro['decision_id'],'order':choices[other]['order']}
                if kind=='reserve' and va[other]['request']['phase']=='preview':
                    order = va[other]['request']['preview_orders']; lead = choices[other]['order'][:2]
                    options = [o for o in order if o[:2]==lead and set(o)!=set(choices[other]['order'])]
                    if options:
                        alt_choices[other] = {'decision_id':choices[other]['decision_id'],'order':options[0]}
                if not (base.step(choices)[0] and alt.step(alt_choices)[0]):
                    break
            out.append({'game':g,'mode':mode,'watched':watched,'variant':kind,'checked_boundaries':checked,'violations':violations,
                        'first_violation':first})
            print(f'privacy {g} {mode} {kind} watched=p{watched+1} checked={checked} violations={violations}', flush=True)
            for gid in (f'p{g}{kind}a', f'p{g}{kind}b'):
                bridge.call({'op':'close','id':gid})
    return out


def held_part(ref, bridge, dex):
    """Replay the archived Imprison correction on Pikapro: same rejection, corrected request, single commit."""
    from src.doubles.selfplay.defensive_parity import fixture_pin, load_fixture
    fixture, _, corpus = load_fixture(fixture_pin()); spec = fixture['spec']; projector = Projector(dex)
    runtime = [corpus.runtime_team(t) for t in fixture['team_ids']]
    teams = [[runtime[s][i] for i in spec['permutations'][s]] for s in (0,1)]
    views = ref.call(ref.reset_operation('held', teams, spec['seed'], information_mode=spec['mode']))['views']
    snap = ref.snapshot_trusted('held')
    packed = [json.loads(l.split(' ',2)[2])['team'] for l in snap['battle']['inputLog'] if l.startswith('>player')]
    game = PikaproGame(bridge, 'held', packed, spec['seed'], spec['mode'])
    record = {'fixture':fixture_pin(),'steps':[],'views_equal':True}
    def wire(view, candidate):
        r = view['request']
        if r['phase']=='preview':
            return {'decision_id':r['decision_id'],'order':r['preview_orders'][candidate]}
        return {'decision_id':r['decision_id'],'codes':projector(view).pairs[candidate].tolist()}
    try:
        plan = [h['decisions'] for h in fixture['history']]
        held = None
        for k,decisions in enumerate(plan+[None]):
            theirs = game.views(); record['views_equal'] &= theirs==views
            if theirs!=views and 'first_difference' not in record:
                from src.doubles.selfplay.pikapro_parity import _diff
                record['first_difference'] = {'boundary':k,'fields':[_diff(views[s], theirs[s])[:6] for s in (0,1)]}
            if decisions is None:
                # Commit: the rejected side replaces with its first legal choice; the other side's choice stays held.
                side = fixture['history'][-1]['correction_side']
                choices = [None,None]; choices[side] = wire(views[side], 0); choices[1-side] = held
            else:
                choices = [None if d is None else wire(views[s], d['candidate']) for s,d in enumerate(decisions)]
            result = ref.step('held', choices); ok, rejected, _ = game.step(choices)
            record['steps'].append({'boundary':k,'reference_accepted':result['accepted'],'pikapro_accepted':ok,
                                    'reference_rejected':(result.get('rejection') or {}).get('side'),'pikapro_rejected':rejected})
            if not result['accepted']:
                held = choices[1-result['rejection']['side']]
            views = result['views']
        theirs = game.views(); record['views_equal'] &= theirs==views
    finally:
        ref.call({'op':'close','id':'held'}); bridge.call({'op':'close','id':'held'})
    print('held', json.dumps(record['steps']), 'views_equal', record['views_equal'],
          json.dumps(record.get('first_difference'))[:1500], flush=True)
    return record


def parent_part(ref, bridge, corpora, train, parent, accepted, dex, rng):
    projector, heuristic = Projector(dex), JointHeuristic(dex)
    out = []
    for seed_key in parent['design']['training_seeds']:
        for mode in ('cts','ots'):
            a,b = rng.sample(range(len(train)), 2); seed = [rng.randrange(65536) for _ in range(4)]
            teams = [corpora['train'].runtime_team(train[a]), corpora['train'].runtime_team(train[b])]
            def run(model, seed_key=seed_key, mode=mode, seed=seed, teams=teams):
                gid = f'h{seed_key}{mode}'; generator = torch.Generator(device=next(model.parameters()).device).manual_seed(int(seed_key))
                views = ref.call(ref.reset_operation(gid, teams, seed, information_mode=mode))['views']
                snap = ref.snapshot_trusted(gid)
                packed = [json.loads(l.split(' ',2)[2])['team'] for l in snap['battle']['inputLog'] if l.startswith('>player')]
                game = PikaproGame(bridge, gid, packed, seed, mode)
                record = {'ancestry':seed_key,'mode':mode,'learner_decisions':0,'max_logp_difference':0.,'view_mismatch':None,
                          'engine_divergence':None,'reference_reward':None,'pikapro_reward':None,'boundaries':0}
                started = time.perf_counter()
                for _ in range(400):
                    theirs = game.views()
                    if theirs!=views:
                        record['view_mismatch'] = record['view_mismatch'] or record['boundaries']
                        break
                    phases = [v['request']['phase'] for v in views]
                    if 'terminal' in phases:
                        break
                    choices = [None,None]
                    for s,v in enumerate(views):
                        if not v['request']['requires_action']:
                            continue
                        actor, mirror = projector(v), projector(theirs[s])
                        assert actor_hash(actor)==actor_hash(mirror)
                        if s==0:
                            (logs,_),(logs2,_) = fixed_actors(model,[actor]+[mirror])
                            record['max_logp_difference'] = max(record['max_logp_difference'], float(abs(logs-logs2).max()))
                            pick = int(torch.multinomial(torch.tensor(logs).exp(), 1, generator=torch.Generator().manual_seed(
                                int(seed_key)+record['boundaries'])))
                            record['learner_decisions'] += 1
                        else:
                            pick = heuristic.decision(actor).candidate
                        r = v['request']
                        choices[s] = ({'decision_id':r['decision_id'],'order':r['preview_orders'][pick]} if r['phase']=='preview'
                                      else {'decision_id':r['decision_id'],'codes':actor.pairs[pick].tolist()})
                    result = ref.step(gid, choices); ok, _, rewards = game.step(choices)
                    if not ok or not result['accepted']:
                        record['acceptance'] = [result['accepted'], ok]; break
                    if result['rewards']!=[0,0]:
                        record['reference_reward'] = result['rewards']
                    if rewards!=(0,0):
                        record['pikapro_reward'] = list(rewards)
                    views = result['views']; record['boundaries'] += 1
                record['seconds'] = time.perf_counter()-started
                record['pikapro_complete'] = game.battle.over
                ref.call({'op':'close','id':gid}); bridge.call({'op':'close','id':gid})
                return record
            r = with_ancestry(parent, accepted, int(seed_key), run)
            out.append(r)
            print(f'parent {seed_key} {mode} decisions={r["learner_decisions"]} max_dlogp={r["max_logp_difference"]:.2e} '
                  f'rewards ref={r["reference_reward"]} pk={r["pikapro_reward"]} mismatch={r["view_mismatch"]}', flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--lockstep', type=int, default=60)
    p.add_argument('--extras', type=int, default=8)
    p.add_argument('--privacy', type=int, default=8)
    a = p.parse_args()
    out = fresh_output(a.out); out.mkdir(parents=True)
    started = time.perf_counter()
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    build = archive.strict_json(archive.checked(proposal['build'])); dex = archive.strict_json(archive.checked(proposal['dex']))
    train = proposal['pool']['selected']['train']
    ref = ReferencePool(Path(build['engine_root']), Path(build['engine']['manifest_path']))
    receipt = {'schema':'m1-pikapro-parity-v1','sources':{n:file_hash(ROOT/n) for n in SOURCES},
               'wheel_sha256':'74ae6918a8935e245bc44a4d15b3796fc5629e8524cf0e13ade038477930363c',
               'engine_manifest':binding(Path(build['engine']['manifest_path'])),'scope':'training teams only'}
    try:
        with ViewBridge(build['engine_root']) as bridge:
            receipt['lockstep'] = lockstep_part(ref, bridge, corpora, train, a.lockstep, random.Random(20261125))
            receipt['extra_choices'] = extras_accepted(ref, bridge, corpora, train, a.extras, random.Random(20261126))
            receipt['privacy'] = privacy_part(ref, bridge, corpora, train, a.privacy, random.Random(20261127))
            receipt['held'] = held_part(ref, bridge, dex)
            receipt['parent'] = parent_part(ref, bridge, corpora, train, parent, accepted, dex, random.Random(20261128))
    finally:
        ref.close()
    receipt['seconds'] = time.perf_counter()-started
    write_json(out/'receipt.json', receipt)
    print(out/'receipt.json')


if __name__=='__main__':
    main()
