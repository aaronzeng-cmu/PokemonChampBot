"""Paired archive forks and actual-play instrumentation for P3BZ."""
from dataclasses import asdict, replace
import time

import numpy as np

from . import archival_contract as archive, rollout_storage
from .batched_rollout import actor_hash
from .defensive_evidence import fixed_actors, original_history, turn_effect
from .defensive_pilot import InferenceTimer, store_games
from .defensive_tactics import actor_context
from .diverse_coordinates import canonical
from .diverse_opponents import JointHeuristic
from .experiment_storage import checked_index, read_batch
from .joint_targeting import JointTargeting, should_redirect
from .preview_study import derive_seed, order_receipt
from .protect_branches import BranchCollector
from .protect_command_labels import WEIGHTS, archived_game, command_signature, opponent_commands
from .provenance import digest, write_json
from .restricted_capability import require
from .smoke_model import from_json
from .smoke_ppo import Sample, evaluate_samples
from .tactical_corrections import CorrectionSession, audit_corrections
from .tactical_features import encode
from .tactical_learning import TacticalCollector
from .tactical_teacher import TacticalTeacher
from .three_team_pilot_audit import validate_stream


ARMS = ('parent', 'redirect')
STREAMS = 2


def command_panel(actor, archived, heuristic, conservative):
    proposed = [archived] + [c['candidate'] for c in opponent_commands(actor, heuristic, conservative)]
    distinct = {}
    for i in proposed:
        codes = actor.pairs[i].tolist()
        distinct.setdefault(command_signature(codes), (i, codes))
    keep = list(distinct.values())[:len(WEIGHTS)]
    weights = WEIGHTS[:len(keep)]
    return [{'candidate': i, 'codes': codes, 'weight': w/sum(weights)} for (i,codes),w in zip(keep,weights,strict=True)]


def scan_panel(release_path, proposal, dex):
    """One earliest eligible and simultaneous decision per ordinary-parent training episode."""
    release = archive.envelope(release_path)
    rule = JointTargeting(dex)
    heuristic, conservative = JointHeuristic(dex), TacticalTeacher(dex, conservative=True)
    cases, totals = [], []
    for k, pin in release['artifacts'].items():
        if not (k.startswith('train/') and k.endswith('/games-schedule.json')):
            continue
        seed = int(k.split('/')[1]); prefix = k.rsplit('/',1)[0]
        rows = archive.strict_json(archive.checked(pin))
        for j, r in enumerate(rows):
            if r['stream'] != 0 or r['preview_role'] != 'parent':
                continue
            side = r['learner_side']
            family_ids = proposal['pool']['selected']['train']
            owned = [proposal['pool']['teams'][family_ids[t]] for t in r['teams']]
            require(all(m['split'] == 'train' for m in owned), 'Archive branch escaped training families')
            name = f'{prefix}/games-{(j//32)*32:04}/games/game-{r["id"]}.json.gz'
            member = release['artifacts'][name]
            g = rollout_storage.read(archive.checked(member), member['sha256'])
            other = {t['boundary']: t for t in g['trajectories'][1-side]}
            blocked = {i+k for i,event in enumerate(g.get('reference_corrections', {}).get('history', []))
                       if 'correction_side' in event for k in (0,1)}
            eligible = []
            for t in g['trajectories'][side]:
                if t['phase'] != 'move' or t['boundary'] in blocked or other.get(t['boundary'], {}).get('phase') != 'move':
                    continue
                actor = from_json(t['actor'])
                option = rule.analyze(actor, t['candidate'])
                if option is not None:
                    eligible.append((t, option))
            totals.append({'context_id': r['context_id'], 'ancestry': seed,
                           'move_requests': sum(t['phase'] == 'move' for t in g['trajectories'][side]),
                           'eligible_requests': len(eligible), 'learner_side': side})
            if not eligible:
                continue
            t, option = eligible[0]; target = other[t['boundary']]
            commands = command_panel(from_json(target['actor']), target['candidate'], heuristic, conservative)
            cases.append({'case_id': r['context_id'], 'seed': seed, 'game': member, 'boundary': t['boundary'],
                'actor_sha256': digest(t['actor']), 'opposing_actor_sha256': digest(target['actor']),
                'row': r, 'learner_side': side, 'families': [m['family_id'] for m in owned],
                'pair': option, 'commands': commands, 'archived_opponent': target['candidate']})
    return cases, totals


def seed_for(domain, case, stream, side):
    return derive_seed('p3bz-'+domain, case, stream, side)


def branch_rows(cases):
    rows = []
    for c in cases:
        for stream in range(STREAMS):
            common = [seed_for('branch-battle', c['case_id'], stream, s) for s in (0,1)]
            for i in range(len(c['commands'])):
                for a in ARMS:
                    rows.append(c['row'] | {'id': len(rows), 'branch_case': c['case_id'], 'stream': stream,
                                'opponent': 'heuristic', 'command': i, 'arm': a, 'policy_seeds': common})
    return rows


class TargetBranches(BranchCollector):
    def _begin(self, index, row, case):
        old = archived_game(case['game']['path'], case['game']['sha256'])
        history = original_history(old)
        s, boundary = row['learner_side'], case['boundary']
        session = CorrectionSession(self.pool, index, row, [self.team_ids[i] for i in row['teams']],
                                    self.policy.versions(row), self.maximum_boundaries, training=False)
        for choices in history[:boundary]:
            session.advance(choices)
        actor, other = session.views[s].actor, session.views[1-s].actor
        require(session.held == [None,None] and all(x is not None for x in history[boundary])
                and digest(actor.as_json()) == case['actor_sha256']
                and digest(other.as_json()) == case['opposing_actor_sha256'], 'Target branch prefix changed')
        pair = case['pair']; proposed = case['commands'][row['command']]
        require([actor.pairs[pair[k]].tolist() for k in ('parent','alternative')] == pair['codes']
                and other.pairs[proposed['candidate']].tolist() == proposed['codes']
                and history[boundary][s].candidate == pair['parent'], 'Target branch menu changed')
        action = pair['parent'] if row['arm'] == 'parent' else pair['alternative']
        decisions = history[boundary].copy()
        decisions[s] = replace(decisions[s], candidate=action, log_probability=0., value=0.)
        decisions[1-s] = replace(decisions[1-s], candidate=proposed['candidate'], log_probability=0., value=0.)
        public = actor_context(actor)['public']
        initial = session.advance(decisions)
        board = None if 'correction_side' in initial else turn_effect(session.views[s].actor,
                                    public['active']['ally'], public['active']['foe'])
        return session, {'event': initial, 'board_after': board, 'prefix_boundaries': boundary}


def branch_receipts(rows, games, indexed, cases, events):
    lookup = {c['case_id']: c for c in cases}
    receipts = []
    for r,g,p in zip(rows,games,indexed,strict=True):
        trace = original_history(g)
        case = lookup[r['branch_case']]; s = r['learner_side']
        versions = [stream[0]['policy_version'] for stream in g['trajectories']]
        for i, version in enumerate(versions):
            validate_stream(g, i, version)
        root = case['boundary']; ev = events[r['id']]
        require(ev['event']['decisions'] == [asdict(d) if d is not None else None for d in trace[root]]
                and ev['prefix_boundaries'] == root, 'Saved branch root disagrees with game')
        require(trace[root][s].candidate == case['pair']['parent' if r['arm']=='parent' else 'alternative']
                and trace[root][1-s].candidate == case['commands'][r['command']]['candidate'], 'Saved branch choice changed')
        receipts.append({k:r[k] for k in ('branch_case','stream','command','arm')} | {
            'reward': g['rewards'][s], 'semantic_sha256': p['semantic_sha256'], 'boundaries': g['boundaries'], **ev})
    return receipts


def branch_block(path, pool, model, rows, cases, dex, deadline):
    path.mkdir()
    start = time.perf_counter()
    batch = TargetBranches(pool, {'learner': model}, rows, cases, dex)
    batch.policy = InferenceTimer(batch.policy)
    games = batch.finish(deadline, failure_path=path/'failure')
    collect = time.perf_counter()-start
    _, serial = store_games(path, batch, games)
    begin = time.perf_counter()
    indexed = checked_index(path/'games', rows)
    games = read_batch(path/'games', rows, indexed)
    decisions = branch_receipts(rows, games, indexed, cases, batch.branch_events)
    corrections = audit_corrections(pool.m, 'train', rows, games)
    write_json(path/'branches.json', decisions)
    write_json(path/'measurement.json', {'collection': collect, 'inference_within_collection': batch.policy.seconds,
              'serialization': serial, 'audit': time.perf_counter()-begin, 'corrections': corrections})
    return decisions


def branch_model_preferences(cases, model):
    actors = []
    for c in cases:
        g = archived_game(c['game']['path'], c['game']['sha256'])
        t = next(t for t in g['trajectories'][c['learner_side']] if t['boundary'] == c['boundary'])
        actors.append(from_json(t['actor']))
    results = []
    for case, (p, _) in zip(cases, fixed_actors(model, actors), strict=True):
        pair = case['pair']; s,a = (float(p[pair[k]]) for k in ('parent','alternative'))
        results.append({'case_id': case['case_id'], 'archived_log_probability': s, 'redirect_log_probability': a,
                        'higher_probability_style': pair['parent_style'] if s>a else pair['style'] if a>s else 'tied'})
    return results


def live_rows(contexts, opponent):
    rows = []
    for c in contexts:
        for arm in ARMS:
            rows.append(c | {'id': len(rows), 'opponent': opponent, 'arm': arm})
    return rows


class TargetPopulation:
    """Observe one actual parent draw. Modify its target only after ordinary sampling."""

    def __init__(self, base, dex, rule):
        self.base = base
        self.tactical = JointTargeting(dex)
        self.rule = rule
        self.evidence = {}
        self.inference_seconds = 0.

    def __getattr__(self, name):
        return getattr(self.base, name)

    def select_many(self, requests):
        start = time.perf_counter()
        sampled = self.base.select_many(requests)
        self.inference_seconds += time.perf_counter()-start
        for key, actor in requests:
            if actor.phase != 'move' or self.base.role(key) != 'learner':
                continue
            decision = sampled[key]
            begin = time.perf_counter_ns()
            choice = self.tactical.analyze(actor, decision.candidate)
            apply = self.specs[key[0]]['arm'] == 'redirect' and should_redirect(choice, self.rule)
            if apply:
                sampled[key] = replace(decision, candidate=choice['alternative'], log_probability=0.)
            elapsed = time.perf_counter_ns()-begin
            fingerprint = actor_hash(actor)
            record_key = (key[0], fingerprint)
            require(record_key not in self.evidence, 'Held or duplicate move reached the target selector')
            self.evidence[record_key] = {'id': key[0], 'actor_sha256': fingerprint,
                'sampled': asdict(decision), 'analysis': choice, 'applied': apply, 'overhead_ns': elapsed}
        return sampled


def audit_live_games(rows, games, traces, dex, rule, model=None, microbatch=None):
    """Check actual retargets and frozen behavior on the sampled pre-override choice."""
    evidence = {(t['id'],t['actor_sha256']): t for t in traces}
    require(len(evidence)==len(traces), 'Duplicate target decision evidence')
    predictor = JointTargeting(dex)
    opponents = {'heuristic': JointHeuristic(dex), 'variant': TacticalTeacher(dex, conservative=True)}
    results, samples = [], []
    for r,g in zip(rows,games,strict=True):
        s = r['learner_side']; version = g['trajectories'][s][0]['policy_version']
        learner = validate_stream(g, s, version)
        opposing = validate_stream(g, 1-s, opponents[r['opponent']].version)
        receipt = {'context_id': r['context_id'], 'arm': r['arm'], 'reward': g['rewards'][s],
                   'move_requests': 0, 'eligible': 0, 'would_redirect': 0, 'redirects': 0, 'committed_redirects': 0,
                   'first_redirect': None, 'style_switches': {}, 'parent_styles': {}, 'ordered_preview': [], 'root_decisions': []}
        for side,stream in enumerate(g['trajectories']):
            first = stream[0]
            actor = from_json(first['actor'])
            require(first['phase'] == 'preview' and first['boundary'] == 0, 'Missing common team preview')
            receipt['ordered_preview'].append(order_receipt(actor, actor.preview_orders[first['candidate']].tolist(), r['permutations'][side]))
        for t in learner:
            actor = from_json(t['actor'])
            candidate, lp, value = t['candidate'], t['old_log_probability'], t['old_value']
            if t['phase'] == 'move':
                trace = evidence.pop((r['id'],actor_hash(actor)))
                d = trace['sampled']; proposed = predictor.analyze(actor, d['candidate'])
                eligible = proposed is not None
                would = should_redirect(proposed, rule)
                applied = r['arm'] == 'redirect' and would
                require(proposed == trace['analysis'] and applied == trace['applied'] and d['version'] == version
                        and candidate == (proposed['alternative'] if applied else d['candidate'])
                        and lp == (0. if applied else d['log_probability']) and value == d['value'],
                        'Actual target choice disagrees with the frozen rule')
                receipt['move_requests'] += 1; receipt['eligible'] += int(eligible); receipt['would_redirect'] += int(would)
                receipt['redirects'] += int(applied); receipt['committed_redirects'] += int(applied and not t.get('request_correction'))
                if eligible:
                    k = proposed['parent_style']
                    receipt['parent_styles'][k] = receipt['parent_styles'].get(k,0)+1
                if applied:
                    k = proposed['style']
                    receipt['style_switches'][k] = receipt['style_switches'].get(k,0)+1
                    if receipt['first_redirect'] is None:
                        receipt['first_redirect'] = {'boundary': t['boundary'], 'actor_sha256': actor_hash(actor),
                            'parent': d['candidate'], 'redirect': candidate, 'turn': proposed['turn'],
                            'style': k, 'request_correction': bool(t.get('request_correction'))}
                candidate, lp = d['candidate'], d['log_probability']
            if model is not None:
                chart = canonical(actor)
                samples.append(Sample(encode(chart.actor,model.config), chart.to_canonical[candidate], lp, value,
                                      0.,0.,t['phase'],s,version))
        for t in opposing:
            d = opponents[r['opponent']].decision(from_json(t['actor']))
            require((d.candidate,d.log_probability,d.value)==(t['candidate'],t['old_log_probability'],t['old_value']),
                    'Frozen opposing behavior drift')
        receipt['root_decisions'] = [[None if d is None else d.candidate for d in row] for row in original_history(g)]
        results.append(receipt)
    require(not evidence, 'Unmatched target decision evidence')
    error = None
    if samples:
        lp, v, _ = evaluate_samples(model,samples,microbatch)
        error = max(float(np.max(np.abs(lp-[s.log_probability for s in samples]))),
                    float(np.max(np.abs(v-[s.old_value for s in samples]))))
        require(error <= 5e-4, 'Targeting changed the frozen parent sampling law')
    return results, error


def verify_pairs(rows, games, outcomes, indexes):
    pairs = []
    for i in range(0,len(rows),2):
        a,b = rows[i:i+2]; x,y = outcomes[i:i+2]
        require(a['arm']=='parent' and b['arm']=='redirect'
                and all(a[k]==b[k] for k in ('context_id','seed','permutations','teams','policy_seeds','mode','opponent','learner_side'))
                and x['ordered_preview']==y['ordered_preview'], 'Matched whole-game identity or preview changed')
        moments = [(j,c,d) for j,(c,d) in enumerate(zip(x['root_decisions'],y['root_decisions'])) if c!=d]
        first = y['first_redirect']; s = a['learner_side']
        if first is None:
            require(not moments and indexes[i]['semantic_sha256']==indexes[i+1]['semantic_sha256'],
                    'Games without an intervention diverged')
        else:
            require(moments and moments[0][0]==first['boundary'], 'First divergence escaped the real targeting change')
            root,c,d = moments[0]
            base = next(t for t in games[i]['trajectories'][s] if t['boundary']==root)
            require((c[s],d[s],c[1-s])==(first['parent'],first['redirect'],d[1-s])
                    and actor_hash(from_json(base['actor']))==first['actor_sha256'] and base['phase']=='move',
                    'First divergence changed an actor, opponent command or sampled legal parent')
        pairs.append({'context_id': a['context_id'], 'mode': a['mode'], 'learner_side': s, 'teams': a['teams'],
                      'score_delta': (y['reward']-x['reward'])/2., 'parent_reward': x['reward'], 'redirect_reward': y['reward'],
                      'first_divergence': first, 'parent': {k:v for k,v in x.items() if k!='root_decisions'},
                      'redirect': {k:v for k,v in y.items() if k!='root_decisions'}})
    return pairs


def live_block(path, pool, model, rows, dex, rule, deadline):
    path.mkdir()
    start = time.perf_counter()
    batch = TacticalCollector(pool, pool.ids, {'learner':model}, rows, dex=dex)
    batch.policy = TargetPopulation(batch.policy, dex, rule)
    games = batch.finish(deadline, failure_path=path/'failure')
    collect = time.perf_counter()-start
    _, serial = store_games(path,batch,games)
    begin = time.perf_counter()
    index = checked_index(path/'games', rows)
    games = read_batch(path/'games',rows,index)
    traces = list(batch.policy.evidence.values())
    result,error = audit_live_games(rows,games,traces,dex,rule,model,pool.m['learner']['microbatch'])
    paired = verify_pairs(rows,games,result,index)
    corrections = audit_corrections(pool.m,pool.purpose,rows,games)
    write_json(path/'decisions.json',traces)
    write_json(path/'pairs.json',paired)
    write_json(path/'measurement.json', {'collection':collect, 'inference_within_collection':batch.policy.inference_seconds,
               'serialization':serial, 'audit':time.perf_counter()-begin, 'behavior_error':error, 'corrections':corrections})
    return paired,traces
