"""Frozen samples, paired archive forks and live joint-action value scoring."""
from dataclasses import asdict, replace
from pathlib import Path
import time

import numpy as np
import torch

from . import archival_contract as archive
from .actor_coordinates import canonical as raw_canonical
from .batched_rollout import actor_hash
from .campaign_preparation import binding
from .defensive_evidence import fixed_actors, original_history
from .defensive_pilot import InferenceTimer, collect, store_games
from .diverse_coordinates import canonical
from .diverse_opponents import JointHeuristic
from .experiment_storage import checked_index, read_batch
from .joint_target_rollouts import command_panel
from .joint_value import CandidateFeatures, choose, rank
from .preview_study import derive_seed, order_receipt
from .protect_branches import BranchCollector
from .protect_command_labels import archived_game
from .provenance import digest, write_json
from .restricted_capability import require
from .restricted_collector import PolicyDecision
from .smoke_model import collate, from_json
from .smoke_ppo import Sample, evaluate_samples
from .tactical_corrections import CorrectionSession, audit_corrections
from .tactical_features import encode
from .tactical_learning import TacticalCollector, pack_and_audit
from .tactical_model import TypedBank
from .tactical_teacher import TacticalTeacher
from .three_team_pilot_audit import validate_stream


ARMS = ('parent','value')
CHUNK = 32
# v1 compared the credited trajectory boundary with the first differing attempt.
PAIR_COMPARISON = 'p3ca-first-attempt-credit-v2'


def credit_spans(game,side):
    """Map each trajectory credit of ``side`` to the boundary where that choice was first submitted.

    An opposing request correction holds the submitted choice without credit. The same
    choice is resubmitted until a boundary commits or rejects it, and only that boundary
    credits it.
    """
    credited = [t['boundary'] for t in game['trajectories'][side]]
    require(credited==sorted(set(credited)),'Duplicate or unordered trajectory credit')
    trace = game.get('reference_corrections')
    if trace is None:
        return {b:b for b in credited}
    history = trace['history']; spans = {}; previous = -1
    for b in credited:
        step = history[b]; decision = step['decisions'][side]
        require(decision is not None and step.get('correction_side')!=1-side,
                'Trajectory credit at a boundary that held or skipped the choice')
        a = b
        while a>0 and history[a-1].get('correction_side')==1-side and history[a-1]['decisions'][side] is not None:
            require(history[a-1]['decisions'][side]==decision and history[a-1]['before'][side]==step['before'][side],
                    'Held choice or actor changed during an opposing correction')
            a -= 1
        require(a>previous,'Held choice was credited more than once')
        spans[b] = a; previous = b
    return spans


def attempt_credit(game,side,attempt):
    """Return the single trajectory credit for the choice first submitted at ``attempt``."""
    spans = credit_spans(game,side)
    found = [t for t in game['trajectories'][side] if spans[t['boundary']]==attempt]
    require(len(found)==1,'Override attempt was not credited exactly once')
    return found[0]


def raw_games(folder,rows):
    indexed = checked_index(folder/'games',rows)
    return read_batch(folder/'games',rows,indexed), indexed


def roots_from_games(folder, rows, games, indexes, pool_document, seed, dex):
    proposals, actors, other_actors, skipped = [],[],[],[]
    ids = pool_document['selected']['train']
    for r,g,p in zip(rows,games,indexes,strict=True):
        s = r['learner_side']
        other = {t['boundary']:t for t in g['trajectories'][1-s]}
        blocked = {j+k for j,h in enumerate(g.get('reference_corrections',{}).get('history',[]))
                   if 'correction_side' in h for k in (0,1)}
        expected = [t for t in g['trajectories'][s] if t['phase']=='move' and t['boundary'] not in blocked
                    and other.get(t['boundary'],{}).get('phase')=='move']
        if not expected:
            skipped.append(r['context_id']); continue
        i = min(r['root_ordinal'],len(expected)-1)
        t = expected[i]; o = other[t['boundary']]
        actors.append(from_json(t['actor'])); other_actors.append((from_json(o['actor']),o['candidate']))
        path = folder/'games'/p['file']
        proposals.append({'case_id':r['context_id'],'partition':'train','seed':seed,'fold':r['fold'],'row':r,
            'root_ordinal':i,'requested_ordinal':r['root_ordinal'],'boundary':t['boundary'],'learner_side':s,
            'families':[pool_document['teams'][ids[k]]['family_id'] for k in r['teams']],
            'game':binding(path),'parent':t['candidate'],'actor_sha256':digest(t['actor']),
            'opposing_actor_sha256':digest(o['actor'])})
    heuristic,variant = JointHeuristic(dex),TacticalTeacher(dex,conservative=True)
    for p,(a,i) in zip(proposals,other_actors,strict=True):
        commands = command_panel(a,i,heuristic,variant)[:2]
        p['commands'] = [c | {'weight':w} for c,w in zip(commands,[1.] if len(commands)==1 else [.60,.40],strict=True)]
    return proposals,actors,skipped


def label_roots(proposals,actors,model,dex):
    public = CandidateFeatures(dex,model.config)
    return [p | {'menu':public.menu(a,p['parent'],logs),'root_policy_logp':logs.tolist()}
            for p,a,(logs,_) in zip(proposals,actors,fixed_actors(model,actors),strict=True)]


def source_block(folder,pool,model,rows,seed,dex,deadline):
    folder.mkdir(); started = time.perf_counter()
    batch,games,timing = collect(folder,pool,{'learner':model},rows,dex,deadline)
    _,serial = store_games(folder,batch,games)
    games,indexed = raw_games(folder,rows)
    _,error = pack_and_audit({'learner':model},batch.policy,games,rows,pool.m['learner'],for_ppo=False)
    corrections = audit_corrections(pool.m,'train',rows,games)
    p,a,skipped = roots_from_games(folder,rows,games,indexed,pool.m['pool'],seed,dex)
    result = label_roots(p,a,model,dex)
    write_json(folder/'roots.json',result)
    write_json(folder/'measurement.json',{'seconds':time.perf_counter()-started,'collection':timing['collection'],
        'serialization':serial,'sample_error':error,'skipped_contexts':skipped,'corrections':corrections})
    return result,indexed


def branch_rows(cases):
    rows = []
    for c in cases:
        for stream in (0,1):
            rng = [derive_seed('p3ca-branch',c['case_id'],stream,s) for s in (0,1)]
            for command in range(len(c['commands'])):
                for i in range(len(c['menu']['candidates'])):
                    rows.append(c['row'] | {'id':len(rows),'branch_case':c['case_id'],'stream':stream,
                        'command':command,'choice':i,'opponent':'heuristic','policy_seeds':rng})
    return rows


class ValueBranches(BranchCollector):
    def _begin(self,index,row,case):
        archive_game = archived_game(case['game']['path'],case['game']['sha256'])
        history = original_history(archive_game); root = case['boundary']; s = row['learner_side']
        session = CorrectionSession(self.pool,index,row,[self.team_ids[i] for i in row['teams']],
                                    self.policy.versions(row),self.maximum_boundaries,training=False)
        for decisions in history[:root]:
            session.advance(decisions)
        our,opp = session.views[s].actor,session.views[1-s].actor
        alternative = case['menu']['candidates'][row['choice']]; command = case['commands'][row['command']]
        require(session.held==[None,None] and all(d is not None for d in history[root])
                and digest(our.as_json())==case['actor_sha256'] and digest(opp.as_json())==case['opposing_actor_sha256']
                and alternative['codes']==our.pairs[alternative['candidate']].tolist()
                and command['codes']==opp.pairs[command['candidate']].tolist(), 'Joint value archive fork changed')
        choices = history[root].copy()
        for side,c in ((s,alternative),(1-s,command)):
            choices[side] = replace(choices[side],candidate=c['candidate'],log_probability=0.,value=0.)
        return session, {'event':session.advance(choices),'prefix_boundaries':root}


def branch_records(rows,games,indexes,cases,events):
    by_case = {p['case_id']:p for p in cases}; out = []
    for r,g,p in zip(rows,games,indexes,strict=True):
        c = by_case[r['branch_case']]; s = r['learner_side']; root = c['boundary']
        expected = {s:c['menu']['candidates'][r['choice']]['candidate'],1-s:c['commands'][r['command']]['candidate']}
        stream = validate_stream(g,s,g['trajectories'][s][0]['policy_version'])
        validate_stream(g,1-s,g['trajectories'][1-s][0]['policy_version'])
        event = events[r['id']]
        at = original_history(g)[root]
        require(event['prefix_boundaries']==root and all(at[i].candidate==expected[i] for i in (0,1))
                and event['event']['decisions']==[asdict(d) for d in at], 'Stored joint value fork changed command')
        # When an opposing correction holds the learner's forced root decision,
        # the commit may be at a later boundary. Its value is a placeholder.
        floor = root
        if event['event'].get('correction_side')==1-s:
            trace = g['reference_corrections']['history']
            first_commit = next(j for j in range(root+1,len(trace)) if trace[j].get('correction_side')!=1-s)
            floor = first_commit
        leaf = next((t for t in stream if t['boundary']>floor),None)
        out.append({k:r[k] for k in ('branch_case','stream','command','choice')} | event |
                   {'reward':g['rewards'][s],'leaf_score':((g['rewards'][s] if leaf is None else leaf['old_value'])+1)/2.,
                    'leaf_terminal':leaf is None,'semantic_sha256':p['semantic_sha256']})
    return out


def fork_block(folder,pool,model,rows,cases,dex,deadline):
    folder.mkdir(); started = time.perf_counter()
    batch = ValueBranches(pool,{'learner':model},rows,cases,dex)
    batch.policy = InferenceTimer(batch.policy)
    games = batch.finish(deadline,failure_path=folder/'failure')
    _,serial = store_games(folder,batch,games)
    games,indexes = raw_games(folder,rows)
    evidence = branch_records(rows,games,indexes,cases,batch.branch_events)
    corrections = audit_corrections(pool.m,'train',rows,games)
    write_json(folder/'branches.json',evidence)
    write_json(folder/'measurement.json',{'seconds':time.perf_counter()-started,'inference_seconds':batch.policy.seconds,
               'serialization':serial,'corrections':corrections})
    return evidence


class RankedBank(TypedBank):
    """Expose the usual stochastic draw's full legal distribution from its same forward pass."""

    def select_many(self,requests):
        require(not self.deterministic and len({k for k,_ in requests})==len(requests),'Expected ordinary stochastic legal sampling')
        chart_for = canonical if self.optimized else raw_canonical
        charts = {key:chart_for(actor) for key,actor in requests}
        ordered = [(k,encode(c.actor,self.model.config)) for k,c in charts.items()]
        ordered.sort(key=lambda x:(x[1].phase==0,len(x[1].context).bit_length(),x[0]))
        self.distributions = {}
        result = {}
        for start in range(0,len(ordered),self.maximum_batch):
            part = ordered[start:start+self.maximum_batch]
            batch = collate([r for _,r in part],self.device)
            with torch.no_grad():
                lp, values, _ = self.model(batch)
                for i,(key,row) in enumerate(part):
                    source = lp[i,:len(row.candidates)]; chart = charts[key]
                    pick = int(torch.multinomial(source.exp(),1,generator=self.generators[key]))
                    result[key] = PolicyDecision(chart.to_original[pick],float(source[pick]),float(values[i]),self.version)
                    if chart.actor.phase=='move':
                        self.distributions[key] = source.cpu().numpy()[list(chart.to_canonical)].tolist()
        return result


def live_rows(contexts,opponent):
    return [r | {'id':2*i+j,'arm':arm,'opponent':opponent}
            for i,r in enumerate(contexts) for j,arm in enumerate(ARMS)]


class ValuePopulation:
    def __init__(self,base,dex,head):
        self.base = base; model = base.models['learner']; bank = base.banks['learner']
        self.bank = RankedBank(model,base.rows,bank.maximum_batch,optimized=bank.optimized)
        base.banks['learner'] = self.bank
        self.model = CandidateFeatures(dex,model.config)
        self.head = head
        self.records = {}
        self.inference = 0.

    def __getattr__(self,name):
        return getattr(self.base,name)

    def select_many(self, requests):
        begin = time.perf_counter()
        result = self.base.select_many(requests)
        self.inference += time.perf_counter()-begin
        for key,actor in requests:
            if actor.phase!='move' or self.base.role(key)!='learner':
                continue
            decision = result[key]; arm = self.specs[key[0]]['arm']
            started = time.perf_counter_ns()
            logp = self.bank.distributions[key]
            menu = self.model.menu(actor,decision.candidate,logp)
            estimated = rank(menu['candidates'],self.head)
            selected = choose(estimated)
            change = arm=='value' and selected!=0
            if change:
                result[key] = replace(decision,candidate=menu['candidates'][selected]['candidate'],log_probability=0.)
            elapsed = time.perf_counter_ns()-started
            actor_id = actor_hash(actor); k = (key[0],actor_id)
            require(k not in self.records,'Held choice reached the value model twice')
            self.records[k] = {'id':key[0],'actor_hash':actor_id,'arm':arm,'sampled':asdict(decision),
                               'logp':logp,'menu':menu,'estimates':estimated,'chosen':selected,'changed':change,'rule_ns':elapsed}
        return result


def game_records(rows,games,traces,dex,config,head,model=None,microbatch=None):
    trace = {(t['id'],t['actor_hash']):t for t in traces}
    require(len(trace)==len(traces),'Duplicate joint value decision trace')
    feature = CandidateFeatures(dex,config)
    rivals = {'heuristic':JointHeuristic(dex),'variant':TacticalTeacher(dex,conservative=True)}
    records, samples = [], []
    for r,g in zip(rows,games,strict=True):
        s = r['learner_side']; v = g['trajectories'][s][0]['policy_version']
        learner = validate_stream(g,s,v); rival = rivals[r['opponent']]
        other = validate_stream(g,1-s,rival.version)
        for t in other:
            d = rival.decision(from_json(t['actor']))
            require((d.candidate,d.log_probability,d.value)==(t['candidate'],t['old_log_probability'],t['old_value']),'Frozen rival changed')
        first_change = None; parties = []; spans = credit_spans(g,s)
        for side,stream in enumerate(g['trajectories']):
            first = stream[0]; actor = from_json(first['actor'])
            require(first['phase']=='preview' and first['boundary']==0,'Missing common preview')
            parties.append(order_receipt(actor,actor.preview_orders[first['candidate']].tolist(),r['permutations'][side]))
        for t in learner:
            actor = from_json(t['actor']); candidate = t['candidate']; lp = t['old_log_probability']
            if t['phase']=='move':
                data = trace.pop((r['id'],actor_hash(actor))); d = data['sampled']
                menu = feature.menu(actor,d['candidate'],data['logp'])
                scores = rank(menu['candidates'],head); index = choose(scores)
                changed = r['arm']=='value' and index!=0
                require(menu==data['menu'] and scores==data['estimates'] and index==data['chosen']
                        and changed==data['changed'] and data['arm']==r['arm'] and d['version']==v
                        and d['log_probability']==data['logp'][d['candidate']]
                        and t['old_value']==d['value'] and lp==(0. if changed else d['log_probability'])
                        and candidate==(menu['candidates'][index]['candidate'] if changed else d['candidate']),
                        'Joint value override did not reproduce')
                if changed and first_change is None:
                    first_change = {'comparison':PAIR_COMPARISON,'attempt_boundary':spans[t['boundary']],
                                    'credited_boundary':t['boundary'],'actor_hash':data['actor_hash'],'sample':d['candidate'],
                                    'selected':candidate,'request_correction':bool(t.get('request_correction'))}
                candidate,lp = d['candidate'],d['log_probability']
            if model is not None:
                chart = canonical(actor)
                samples.append(Sample(encode(chart.actor,model.config),chart.to_canonical[candidate],lp,t['old_value'],
                                      0.,0.,t['phase'],s,v))
        history = [[None if d is None else d.candidate for d in ds] for ds in original_history(g)]
        records.append({'reward':g['rewards'][s],'first_change':first_change,'ordered_preview':parties,'decisions':history})
    require(not trace,'Unmatched joint value decision trace')
    error = None
    if samples:
        lp,v,_ = evaluate_samples(model,samples,microbatch)
        error = max(float(np.max(np.abs(lp-[s.log_probability for s in samples]))),
                    float(np.max(np.abs(v-[s.old_value for s in samples]))))
        require(error<=5e-4,'Joint value changed the parent draw probability/value')
    return records,error


def pair_records(rows,games,records,indexes,seed,ids,pool_document):
    paired = []
    for i in range(0,len(rows),2):
        a,b = rows[i:i+2]; x,y = records[i:i+2]; s = a['learner_side']
        require((a['arm'],b['arm'])==ARMS and all(a[k]==b[k] for k in ('context_id','seed','mode','learner_side',
                'teams','permutations','policy_seeds','opponent')) and x['ordered_preview']==y['ordered_preview'],
                'Whole-game joint value comparison changed setup or preview')
        first = y['first_change']
        diff = next(((j,u,v) for j,(u,v) in enumerate(zip(x['decisions'],y['decisions'])) if u!=v),None)
        if first is None:
            require(diff is None and indexes[i]['semantic_sha256']==indexes[i+1]['semantic_sha256'],
                    'A whole game without an override diverged')
        else:
            require(first.get('comparison')==PAIR_COMPARISON and diff is not None and first['attempt_boundary']==diff[0],
                    'First divergence did not come from the value model')
            j,u,v = diff
            require(u[s]==first['sample'] and v[s]==first['selected'] and u[s]!=v[s] and u[1-s]==v[1-s],
                    'Value override changed a different actor, phase or opposing command')
            for game,choice in ((games[i],u[s]),(games[i+1],v[s])):
                # Each arm credits the same attempted actor once, possibly after opposing corrections.
                t = attempt_credit(game,s,j); trace = game.get('reference_corrections')
                require(t['phase']=='move' and t['candidate']==choice and actor_hash(from_json(t['actor']))==first['actor_hash']
                        and (trace is None or trace['history'][j]['before'][s]==first['actor_hash']),
                        'Value override changed a different actor, phase or opposing command')
            require(t['boundary']==first['credited_boundary'],'Value override credit boundary changed')
        paired.append({'context_id':a['context_id'],'seed':seed,'learner_side':s,'mode':a['mode'],
                       'families':[pool_document['teams'][ids[k]]['family_id'] for k in a['teams']],
                       'first_change':first,'parent_reward':x['reward'],'value_reward':y['reward'],
                       'score_delta':(y['reward']-x['reward'])/2.,'ordered_preview':x['ordered_preview']})
    return paired


def live_block(folder,pool,model,rows,seed,dex,head,deadline):
    folder.mkdir(); started = time.perf_counter()
    batch = TacticalCollector(pool,pool.ids,{'learner':model},rows,dex=dex)
    batch.policy = ValuePopulation(batch.policy,dex,head)
    games = batch.finish(deadline,failure_path=folder/'failure')
    _,serial = store_games(folder,batch,games)
    games,index = raw_games(folder,rows); trace = list(batch.policy.records.values())
    results,error = game_records(rows,games,trace,dex,model.config,head,model,pool.m['learner']['microbatch'])
    pairs = pair_records(rows,games,results,index,seed,pool.ids,pool.m['pool'])
    corrections = audit_corrections(pool.m,pool.purpose,rows,games)
    write_json(folder/'pairs.json',pairs); write_json(folder/'traces.json',trace)
    write_json(folder/'measurement.json',{'seconds':time.perf_counter()-started,'inference_seconds':batch.policy.inference,
              'serialization':serial,'sample_error':error,'corrections':corrections})
    return pairs,trace,index
