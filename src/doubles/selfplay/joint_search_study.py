"""P3CD: one scheduled actor-visible search decision per battle against the frozen P3BS parent.

Open-team-sheet contexts only. At the learner's scheduled first, second or third
move request, the value arm compares the P3CA candidate menu (the sampled parent
action first) against the opponent's plausible replies in sampled worlds, which
are built only from what the learner can see (``actor_search``). The parent arm plays
its own draw. Every other learner action is the parent draw in both arms. Each
search stores its trusted snapshot so the passive audit can repeat it exactly.
"""
from collections import Counter
from dataclasses import asdict, replace
import gzip
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

from config.regulation import REGULATION

from . import archival_contract as archive
from .actor_search import PointPrior, REPLY_WEIGHTS, Species, WorldPool, decide, search
from .batched_pilot import gpu_memory
from .batched_rollout import actor_hash
from .campaign_preparation import binding, fresh_output, seal
from .defensive_evidence import original_history
from .defensive_parity import correction_prefix, fixture_pin, load_fixture
from .defensive_pilot import collect, store_games
from .defensive_pilot_host import verify_capture
from .defensive_pilot_plan import reviewed_host
from .diverse_coordinates import canonical
from .diverse_design import contexts, runtime_fingerprint
from .diverse_opponents import JointHeuristic
from .diverse_projector import Projector
from .joint_target_study import read_block
from .joint_value import CandidateFeatures
from .joint_value_rollouts import CHUNK, PAIR_COMPARISON, ValuePopulation, credit_spans, live_rows, pair_records, raw_games
from .joint_value_scheduled import scheduled_pairs, scheduled_report
from .joint_value_window import battle_costs, signature
from .preview_study import MIN_AVAILABLE, assets, checkpoint_bindings, order_receipt, with_ancestry
from .protect_branches import pinned
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import from_json
from .smoke_ppo import Sample, evaluate_samples
from .tactical_corrections import audit_corrections
from .tactical_features import codec, encode
from .tactical_learning import TacticalCollector
from .tactical_protocol import TacticalPool
from .tactical_teacher import TacticalTeacher
from .three_team_pilot_audit import validate_stream


LAW = 'p3cd-scheduled-actor-visible-search-v1'
ORDINALS = 3
N_WORLDS = 4
MARGIN = 0.
CLI = ROOT/'scripts/selfplay_joint_search_study.py'
TEST = 'tests/selfplay/test_joint_search_study.py'
CAL_WALL = 900
AUDIT_WALL = 1500
TOTAL_WALL = 7200
DESIGN = {'law':LAW,'information_mode':'ots','scheduled_ordinals':ORDINALS,'worlds':N_WORLDS,'margin':MARGIN,
          'reply_weights':list(REPLY_WEIGHTS),'resolve_cap':3,'pair_comparison':PAIR_COMPARISON,
          'prior':'training-team stat points by species, nature boost, then all; both context families left out',
          'calibration_whole_per_ancestry':4,'cold_contexts_per_ancestry':3,
          'primary_contexts_per_ancestry':288,'secondary_contexts_per_ancestry':64,
          'primary':{'score':.05,'lower95':0.,'ancestry_floor':-.05,'changed_contexts':32,'battle_p95_ms':1500.},
          'secondary':{'score':.02,'lower95':-.05,'ancestry_floor':-.05,'changed_contexts':12,'battle_p95_ms':1500.}}


class Searcher:
    """Shared search dependencies for one pool; the prior leaves out the context's training families."""

    def __init__(self, pool, dex, corpora, worlds):
        self.pool, self.worlds = pool, worlds
        self.projector, self.species = Projector(dex), Species(dex)
        self.heuristic, self.conservative = JointHeuristic(dex), TacticalTeacher(dex, conservative=True)
        doc = pool.m['pool']; train = doc['selected']['train']
        self.train = [(doc['teams'][t]['family_id'], corpora['train'].runtime_team(t)) for t in train]

    def prior(self, families):
        excluded = set(families)
        return PointPrior([s for family,team in self.train if family not in excluded for s in team])

    def run(self, snapshot, side, actor, menu, model, families, key):
        return search(self.worlds, snapshot, side, actor, menu, model, self.prior(families), random.Random(key),
                      self.heuristic, self.conservative, self.projector, self.species, n_worlds=N_WORLDS)


def search_key(row, ordinal):
    return f'p3cd|{row["context_id"]}|{ordinal}'


def snapshot_digest(snapshot):
    """Digest of a trusted snapshot with Showdown's wall-clock ``|t:|`` log stamps masked."""
    battle = snapshot['battle']
    log = ['|t:|' if line.startswith('|t:|') else line for line in battle['log']]
    return digest(snapshot | {'battle':battle | {'log':log}})


class SearchPopulation(ValuePopulation):
    def __init__(self, base, dex, collector, searcher, families):
        super().__init__(base, dex, None)
        self.collector, self.searcher, self.families = collector, searcher, families
        self.ordinals = Counter(); self.snapshots = {}

    def select_many(self, requests):
        begin = time.perf_counter()
        result = self.base.select_many(requests)
        self.inference += time.perf_counter()-begin
        for key, actor in requests:
            if actor.phase!='move' or self.base.role(key)!='learner':
                continue
            game = key[0]; ordinal = self.ordinals[game]; self.ordinals[game] += 1
            spec = self.specs[game]
            if spec['arm']!='value' or ordinal!=spec['override_ordinal']:
                continue
            decision = result[key]
            started = time.perf_counter_ns()
            logp = self.bank.distributions[key]
            menu = self.model.menu(actor, decision.candidate, logp)['candidates']
            index = next(i for i,s in self.collector.sessions.items() if s.spec['id']==game)
            adapter = self.searcher.pool.adapter
            snapshot = adapter.pool.snapshot_trusted(adapter.ids[index])
            values, receipt = self.searcher.run(snapshot, key[1], actor, menu, self.base.models['learner'],
                                                self.families[game], search_key(spec, ordinal))
            chosen = decide(values, MARGIN); change = chosen!=0
            if change:
                result[key] = replace(decision, candidate=menu[chosen]['candidate'], log_probability=0.)
            elapsed = time.perf_counter_ns()-started
            k = (game, actor_hash(actor))
            require(k not in self.records, 'Held choice reached the search twice')
            self.records[k] = {'id':game,'actor_hash':k[1],'arm':spec['arm'],'ordinal':ordinal,'sampled':asdict(decision),
                               'logp':logp,'menu':menu,'values':values,'chosen':chosen,'changed':change,'receipt':receipt,
                               'snapshot_sha256':snapshot_digest(snapshot),'rule_ns':elapsed}
            self.snapshots[f'{game}|{k[1]}'] = snapshot
        return result


def search_records(rows, games, traces, dex, config, model=None, microbatch=None):
    """Replay the scheduled search law from stored games and traces; search values are rechecked in the audit."""
    trace = {(t['id'],t['actor_hash']):t for t in traces}
    require(len(trace)==len(traces), 'Duplicate search trace')
    feature = CandidateFeatures(dex, config)
    rivals = {'heuristic':JointHeuristic(dex),'variant':TacticalTeacher(dex, conservative=True)}
    records, samples = [], []
    for r,g in zip(rows, games, strict=True):
        s = r['learner_side']; v = g['trajectories'][s][0]['policy_version']
        learner = validate_stream(g, s, v); rival = rivals[r['opponent']]
        for t in validate_stream(g, 1-s, rival.version):
            d = rival.decision(from_json(t['actor']))
            require((d.candidate,d.log_probability,d.value)==(t['candidate'],t['old_log_probability'],t['old_value']),'Frozen rival changed')
        first_change = None; parties = []; spans = credit_spans(g, s); ordinal = 0
        for side,stream in enumerate(g['trajectories']):
            first = stream[0]; actor = from_json(first['actor'])
            require(first['phase']=='preview' and first['boundary']==0, 'Missing common preview')
            parties.append(order_receipt(actor, actor.preview_orders[first['candidate']].tolist(), r['permutations'][side]))
        for t in learner:
            actor = from_json(t['actor']); candidate = t['candidate']; lp = t['old_log_probability']
            if t['phase']=='move':
                key = (r['id'], actor_hash(actor))
                if r['arm']=='value' and ordinal==r['override_ordinal']:
                    data = trace.pop(key); d = data['sampled']
                    menu = feature.menu(actor, d['candidate'], data['logp'])['candidates']
                    index = decide(data['values'], MARGIN); changed = index!=0
                    require(menu==data['menu'] and index==data['chosen'] and changed==data['changed'] and data['ordinal']==ordinal
                            and data['arm']=='value' and d['version']==v and d['log_probability']==data['logp'][d['candidate']]
                            and t['old_value']==d['value'] and lp==(0. if changed else d['log_probability'])
                            and candidate==(menu[index]['candidate'] if changed else d['candidate']), 'Search override did not reproduce')
                    if changed:
                        first_change = {'comparison':PAIR_COMPARISON,'attempt_boundary':spans[t['boundary']],
                                        'credited_boundary':t['boundary'],'actor_hash':data['actor_hash'],'sample':d['candidate'],
                                        'selected':candidate,'request_correction':bool(t.get('request_correction')),'ordinal':ordinal}
                    candidate,lp = d['candidate'],d['log_probability']
                else:
                    require(key not in trace, 'Search ran outside its scheduled value-arm request')
                ordinal += 1
            if model is not None:
                chart = canonical(actor)
                samples.append(Sample(encode(chart.actor, model.config), chart.to_canonical[candidate], lp, t['old_value'],
                                      0., 0., t['phase'], s, v))
        history = [[None if d is None else d.candidate for d in ds] for ds in original_history(g)]
        records.append({'reward':g['rewards'][s],'first_change':first_change,'ordered_preview':parties,'decisions':history,
                        'reached':ordinal>r['override_ordinal']})
    require(not trace, 'Unmatched search trace')
    error = None
    if samples:
        lp,v,_ = evaluate_samples(model, samples, microbatch)
        error = max(float(np.max(np.abs(lp-[s.log_probability for s in samples]))),
                    float(np.max(np.abs(v-[s.old_value for s in samples]))))
        require(error<=5e-4, 'Search changed the parent draw probability/value')
    return records, error


def context_families(rows, pool_doc, purpose):
    ids = pool_doc['selected'][purpose]
    return {r['id']:[pool_doc['teams'][ids[k]]['family_id'] for k in r['teams']] for r in rows}


def search_block(folder, pool, model, rows, seed, dex, searcher, deadline):
    folder.mkdir(); started = time.perf_counter()
    batch = TacticalCollector(pool, pool.ids, {'learner':model}, rows, dex=dex)
    batch.policy = SearchPopulation(batch.policy, dex, batch, searcher, context_families(rows, pool.m['pool'], pool.purpose))
    games = batch.finish(deadline, failure_path=folder/'failure')
    _,serial = store_games(folder, batch, games)
    games,index = raw_games(folder, rows); trace = list(batch.policy.records.values())
    results,error = search_records(rows, games, trace, dex, model.config, model, pool.m['learner']['microbatch'])
    pairs = scheduled_pairs(rows, games, results, index, seed, pool.ids, pool.m['pool'])
    corrections = audit_corrections(pool.m, pool.purpose, rows, games)
    write_json(folder/'pairs.json', pairs); write_json(folder/'traces.json', trace)
    with gzip.open(folder/'snapshots.json.gz', 'wt', encoding='utf-8', compresslevel=6) as f:
        json.dump(batch.policy.snapshots, f, separators=(',',':'))
    write_json(folder/'measurement.json', {'seconds':time.perf_counter()-started,'inference_seconds':batch.policy.inference,
               'serialization':serial,'sample_error':error,'corrections':corrections})
    return pairs, trace, index


def search_panel(folder, work, pin, corpora, model, rows, seed, dex, worlds, opponent, purpose, deadline, *, sampling=False):
    folder.mkdir(parents=True); begin = time.perf_counter()
    scheduled = live_rows(rows, opponent)
    write_json(folder/'schedule.json', scheduled)
    pairs,traces,refs,costs = [],[],[],[]
    with TacticalPool(work, pin, corpora, purpose=purpose) as pool:
        searcher = Searcher(pool, dex, corpora, worlds)
        for i in range(0, len(scheduled), CHUNK):
            part = scheduled[i:i+CHUNK]
            p,t,index = search_block(folder/f'games-{i:04}', pool, model, part, seed, dex, searcher, deadline)
            pairs.extend(p); traces.extend(t); refs.extend(index); costs.extend(battle_costs(part, t))
        if sampling:
            baseline = scheduled[:4:2]
            control = folder/'ordinary-sampler'; control.mkdir()
            batch,games,_ = collect(control, pool, {'learner':model}, baseline, dex, deadline)
            index,_ = store_games(control, batch, games)
            require([r['semantic_sha256'] for r in index]==[r['semantic_sha256'] for r in refs[:4:2]],
                    'Normal search entry point changed ordinary sampling')
            write_json(control/'corrections.json', audit_corrections(work, purpose, baseline, games))
    write_json(folder/'paired.json', pairs); write_json(folder/'battle-costs.json', costs)
    app = signature(refs, traces)
    write_json(folder/'application.json', app)
    seconds = time.perf_counter()-begin
    print(f'{folder.parent.name}/{folder.name} games={len(scheduled)} seconds={seconds:.2f}', flush=True)
    return pairs, traces, costs, seconds, app


def search_report(pairs, traces, costs, gates):
    """P3CC's report over open-sheet pairs. Search traces keep the menu as a list, and only OTS strata exist."""
    from .protect_branches import family_interval
    interval = family_interval([p | {'value':p['score_delta']} for p in pairs], seed=2026111954)
    changed = [p for p in pairs if p['first_change'] is not None]
    gains = list(interval['per_seed'].values())
    ordered = sorted(costs); p95 = ordered[min(len(ordered)-1, math.ceil(.95*len(ordered))-1)] if ordered else None
    screens = {'score':interval['mean']>=gates['score'],'lower95':interval['lower95']>gates['lower95'],
               'ancestry_floor':min(gains)>=gates['ancestry_floor'],'positive_ancestries':sum(g>0 for g in gains)>=2,
               'changed_contexts':len(changed)>=gates['changed_contexts'],
               'battle_p95_ms':p95 is not None and p95<=gates['battle_p95_ms']}
    sign = lambda p: int(p['score_delta']>0)-int(p['score_delta']<0)
    by_ordinal = {str(k):{'pairs':len(g),'reached':sum(p['reached'] for p in g),'changed':sum(p['first_change'] is not None for p in g),
                          'gain':None if not g else sum(p['score_delta'] for p in g)/len(g)}
                  for k in range(ORDINALS) for g in [[p for p in pairs if p['override_ordinal']==k]]}
    sides = {f'ots-side{s}':{'pairs':len(g),'gain':None if not g else sum(g)/len(g)}
             for s in (0,1) for g in [[p['score_delta'] for p in pairs if p['learner_side']==s]]}
    kinds = Counter(k for t in traces if t['changed'] for k in t['menu'][t['chosen']]['kinds'])
    report = {'contexts':len(pairs),'score_parent':sum((p['parent_reward']+1)/2 for p in pairs)/len(pairs),
              'score_value':sum((p['value_reward']+1)/2 for p in pairs)/len(pairs),'score_interval':interval,
              'directions':dict(Counter(sign(p) for p in pairs)),'unchanged_contexts':len(pairs)-len(changed),
              'changed_contexts':len(changed),'changed_gain':None if not changed else sum(p['score_delta'] for p in changed)/len(changed),
              'held_first_changes':sum(p['first_change']['credited_boundary']>p['first_change']['attempt_boundary'] for p in changed),
              'by_ancestry':{str(s):{'pairs':len(g),'changed':sum(p['first_change'] is not None for p in g),
                                     'directions':dict(Counter(sign(p) for p in g))}
                             for s in sorted({p['seed'] for p in pairs}) for g in [[p for p in pairs if p['seed']==s]]},
              'mode_side':sides,'by_scheduled_ordinal':by_ordinal,'battle_rule_ms':{'p95':p95,'max':ordered[-1] if ordered else None,
              'battles':len(ordered)},'override_kinds':dict(kinds),'screens':screens,'pass':all(screens.values())}
    statuses = Counter(c['status'] for t in traces for c in t['receipt']['cells'])
    seconds = sorted(t['rule_ns']/1e9 for t in traces)
    return report | {'cell_statuses':dict(statuses),'searches':len(traces),
                     'search_seconds':{'p50':seconds[len(seconds)//2] if seconds else None,
                                       'p95':seconds[min(len(seconds)-1, math.ceil(.95*len(seconds))-1)] if seconds else None}}


def schedule(proposal, seeds):
    pool = proposal['pool']; train,dev = [pool['selected'][k] for k in ('train','development')]
    require(len(train)==32 and len(dev)==8 and len(seeds)==3, 'Search study scope changed')
    out = {k:{} for k in ('cal-heuristic','cal-variant','cold','primary','secondary')}
    def ots(seed, phase, ids, n, start):
        # Modes alternate per full family cycle; interleave sides so every prefix stays balanced.
        count = 4*len(ids)*math.ceil(n/(2*len(ids)))+4*len(ids)
        rows = [r for r in contexts(seed, 'p3cd-'+phase, ids, count, start=start) if r['mode']=='ots']
        sides = [[r for r in rows if r['learner_side']==s] for s in (0,1)]
        mixed = [r for pair in zip(*sides) for r in pair][:n]
        require(len(mixed)==n, 'Too few open-team-sheet contexts')
        return mixed
    for a,seed in enumerate(seeds):
        key = str(seed)
        for phase in ('cal-heuristic','cal-variant','cold'):
            n = DESIGN['cold_contexts_per_ancestry'] if phase=='cold' else DESIGN['calibration_whole_per_ancestry']
            out[phase][key] = ots(seed, phase, train, n, 2*a*len(train))
        for phase in ('primary','secondary'):
            out[phase][key] = ots(seed, phase, dev, DESIGN[phase+'_contexts_per_ancestry'], 4*a*len(dev))
    every = [r for group in out.values() for rows in group.values() for r in rows]
    require(len(every)==len({r['context_id'] for r in every})==len({tuple(r['seed']) for r in every}),
            'Search study context or constructor reuse')
    for table in out.values():
        for rows in table.values():
            for i,r in enumerate(rows):
                r['id'] = i; r['override_ordinal'] = i%ORDINALS
    return out


def forecast(timing):
    c,s = timing['counts'], timing['seconds']
    live = max(.72, *[s[k]/c[k] for k in ('cal-heuristic','cal-variant')])
    games = 2*3*sum(DESIGN[k] for k in ('primary_contexts_per_ancestry','secondary_contexts_per_ancestry','cold_contexts_per_ancestry'))
    play = math.ceil(1.60*games*live+180)
    return {'calibration_seconds':CAL_WALL,'play_seconds':play,'passive_audit_seconds':AUDIT_WALL,
            'total_seconds':CAL_WALL+play+AUDIT_WALL,'live_seconds_per_game':live}


def limits(stage, estimate):
    wall = CAL_WALL if stage=='calibration' else estimate['play_seconds']
    return {'wall_seconds':wall,'cpu_seconds':3*wall,'rss_bytes':MIN_AVAILABLE,
            'output_bytes':(512 if stage=='calibration' else 2048)*2**20}


def owned_args(path, sha):
    return [sys.executable,'-u',str(CLI),'_worker','--plan',str(path),'--sha256',sha]


def capture_receipt(root, plan):
    folder = root/'capture'; path = root/'basis/run-manifest.json'
    return verify_capture(folder, archive.strict_json(folder/'command.json'), [root], owned_args(path, file_hash(path)), plan['caps'])


def prior(path):
    m = archive.manifest(path); p = archive.manifest(archive.checked(m['plan']))
    require(m['schema']=='p3cd-search-calibration-result-v1' and p['design']==DESIGN and m['final_family_games']==0,
            'Wrong search predecessor')
    source_guard(p)
    return m, p, capture_receipt(Path(p['out']), p)


def engine_pool(proposal):
    build = archive.strict_json(archive.checked(proposal['build']))
    return WorldPool(Path(build['engine_root']), Path(build['engine']['manifest_path']))


def prepare(out, stage, calibration=None):
    from .validation_sources import import_closure
    parent,_,proposal,_ = assets(); ck = checkpoint_bindings(parent)
    cal,estimate = None,None
    if stage=='play':
        m,p,receipt = prior(calibration)
        require(p['checkpoints']==ck, 'Calibration used different parents')
        timing = archive.strict_json(archive.checked(m['artifacts']['calibration-timing.json']))
        estimate = forecast(timing)
        cal = {'release':binding(calibration),'capture':receipt,'timing':timing}
    out = fresh_output(out); basis = out/'basis'; basis.mkdir(parents=True)
    write_json(basis/'schedule.json', schedule(proposal, parent['design']['training_seeds']))
    host,reviewed = reviewed_host()
    names = import_closure(ROOT, {CLI.relative_to(ROOT).as_posix(), TEST})
    bridge = {n:file_hash(ROOT/n) for n in ('scripts/selfplay_world_bridge.js','scripts/selfplay_reference_env.js',
                                            'scripts/selfplay_knowledge.js','scripts/selfplay_actions.js')}
    sources = parent['sources'] | reviewed | {n:file_hash(ROOT/n) for n in names} | bridge
    return seal(basis, {'schema':'p3cd-search-plan-v1','out':str(out),'stage':stage,'format_id':REGULATION.doubles_format,
        'runtime':runtime_fingerprint(parent['design']),'checkpoints':ck,'design':DESIGN,'held_fixture':fixture_pin(),
        'sources':sources,'source_digest':digest(sources),'host_package':host,'minimum_available_bytes':MIN_AVAILABLE,
        'caps':limits(stage, estimate),'forecast':estimate,'calibration':cal,'maximum_logical_seconds':TOTAL_WALL,
        'launchable':estimate is None or estimate['total_seconds']<TOTAL_WALL,'final_family_games':0})


def load_plan(path, sha):
    p = archive.manifest(pinned(path, sha)); out = Path(p['out'])
    require(path==out/'basis/run-manifest.json' and out.is_relative_to(ROOT/'tmp') and p['schema']=='p3cd-search-plan-v1'
            and p['format_id']==REGULATION.doubles_format and p['stage'] in ('calibration','play') and p['design']==DESIGN
            and p['host_package']==reviewed_host()[0] and p['held_fixture']==fixture_pin()
            and p['caps']==limits(p['stage'], p['forecast']), 'Search basis drift')
    source_guard(p)
    return p, out


def execute(path, plan, root):
    started = time.perf_counter(); deadline = started+plan['caps']['wall_seconds']-40
    parent,accepted,proposal,corpora = assets(open_corpora=True)
    require(checkpoint_bindings(parent)==plan['checkpoints'] and runtime_fingerprint(parent['design'])==plan['runtime'],
            'Search ancestry/runtime changed')
    stage = plan['stage']; seeds = parent['design']['training_seeds']
    rows = schedule(proposal, seeds)
    require(rows==archive.strict_json(archive.checked(plan['artifacts']['schedule.json'])), 'Search study schedule drift')
    work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    dex = archive.strict_json(archive.checked(work['dex'])); pin = binding(path)
    out = root/'results'; out.mkdir()
    counts,clock = Counter(),Counter(); decision = stage
    with engine_pool(proposal) as worlds:
        def panel(phase, key, opponent, purpose, **kw):
            return with_ancestry(parent, accepted, int(key), lambda m:search_panel(out/phase/key, work, pin, corpora, m,
                                 rows[phase][key], int(key), dex, worlds, opponent, purpose, deadline, **kw))
        if stage=='calibration':
            f,b,c = load_fixture(plan['held_fixture'])
            raw,x = correction_prefix(f,b,c,optimized=False); cached,y = correction_prefix(f,b,c,optimized=True)
            require(raw==cached==f and x==y, 'Search held-choice fixture changed')
            write_json(out/'held-correction.json', x | {'partial_runs':2})
            for phase,opponent in [('cal-heuristic','heuristic'),('cal-variant','variant'),('cold','heuristic')]:
                for key in rows[phase]:
                    p,_,_,seconds,_ = panel(phase, key, opponent, 'train', sampling=phase=='cal-heuristic')
                    counts[phase] += 2*len(p); clock[phase] += seconds
            counts['ordinary_sampler_controls'] = 6
            write_json(out/'calibration-timing.json', {'counts':dict(counts),'seconds':dict(clock)})
        else:
            m,_,_ = prior(archive.checked(plan['calibration']['release']))
            for key in rows['cold']:
                p,_,_,seconds,app = panel('cold', key, 'heuristic', 'train')
                require(app==archive.strict_json(archive.checked(m['artifacts'][f'cold/{key}/application.json'])),
                        'Cold restore changed the search rule')
                counts['cold'] += 2*len(p); clock['cold'] += seconds
            live = {}
            for phase,opponent in [('primary','heuristic'),('secondary','variant')]:
                if phase=='secondary' and not live['primary']['pass']:
                    break
                pairs,traces,costs = [],[],[]
                for key in rows[phase]:
                    p,t,cost,seconds,_ = panel(phase, key, opponent, 'development')
                    pairs.extend(p); traces.extend(t); costs.extend(cost); counts[phase] += 2*len(p); clock[phase] += seconds
                require(len(pairs)==3*DESIGN[phase+'_contexts_per_ancestry'], 'Search study dropped a context')
                live[phase] = search_report(pairs, traces, costs, DESIGN[phase])
            decision = 'advance' if live.get('secondary',{}).get('pass',False) else 'stop'
            write_json(out/'summary.json', {'comparisons':live,'decision':decision})
    source_guard(plan)
    return seal(out, {'schema':f'p3cd-search-{stage}-result-v1','plan':pin,'decision':decision,'counts':dict(counts),
                      'phase_seconds':dict(clock),'elapsed_seconds':time.perf_counter()-started,
                      'final_family_games':0,'ppo_steps':0,'gpu':gpu_memory('cuda')})


def close(a, b, tolerance=1e-6):
    return len(a)==len(b) and all((x is None and y is None) or (x is not None and y is not None and abs(x-y)<=tolerance)
                                  for x,y in zip(a, b))


def same_receipt(a, b):
    """Equal worlds and cells; critic scores may differ only by floating rounding."""
    strip = lambda r: [{k:v for k,v in c.items() if k!='score'} for c in r['cells']]
    return (a['worlds']==b['worlds'] and strip(a)==strip(b)
            and close([c.get('score') for c in a['cells']], [c.get('score') for c in b['cells']]))


def rebuild(folder, rows, opponent, purpose, seed, pool_doc, dex, config, version, model, searcher, *, sampling=False):
    """Rebuild one panel and repeat every stored search from its saved trusted snapshot."""
    sched = live_rows(rows, opponent)
    require(sched==archive.strict_json(folder/'schedule.json'), 'Search actual schedule drift')
    pairs,traces,indices,costs = [],[],[],[]
    for i in range(0, len(sched), CHUNK):
        p = folder/f'games-{i:04}'; part = sched[i:i+CHUNK]
        games,index,clock = read_block(p, part, version)
        trace = archive.strict_json(p/'traces.json')
        receipts,_ = search_records(part, games, trace, dex, config)
        results = scheduled_pairs(part, games, receipts, index, seed, pool_doc['selected'][purpose], pool_doc)
        require(results==archive.strict_json(p/'pairs.json') and 0<=clock['sample_error']<=5e-4,
                'Search actual choices or score changed')
        with gzip.open(p/'snapshots.json.gz', 'rt', encoding='utf-8') as f:
            snapshots = json.load(f)
        families = context_families(part, pool_doc, purpose); by_id = {r['id']:r for r in part}
        for t in trace:
            snap = snapshots[f'{t["id"]}|{t["actor_hash"]}']
            require(snapshot_digest(snap)==t['snapshot_sha256'], 'Stored search snapshot changed')
            row = by_id[t['id']]; actor = from_json(next(x['actor'] for x in games[part.index(row)]['trajectories'][row['learner_side']]
                                                          if x['phase']=='move' and actor_hash(from_json(x['actor']))==t['actor_hash']))
            values,receipt = searcher.run(snap, row['learner_side'], actor, t['menu'], model, families[t['id']], search_key(row, t['ordinal']))
            require(same_receipt(receipt, t['receipt']) and close(values, t['values']), 'Repeated search changed its values')
        pairs.extend(results); traces.extend(trace); indices.extend(index); costs.extend(battle_costs(part, trace))
    if sampling:
        _,control = raw_games(folder/'ordinary-sampler', sched[:4:2])
        require([r['semantic_sha256'] for r in control]==[r['semantic_sha256'] for r in indices[:4:2]], 'Ordinary sampler parity drift')
    app = signature(indices, traces)
    require(pairs==archive.strict_json(folder/'paired.json') and app==archive.strict_json(folder/'application.json')
            and costs==archive.strict_json(folder/'battle-costs.json'), 'Search applications did not reconcile')
    return pairs, traces, costs, app


def audit(play_root, out):
    started = time.perf_counter()
    play = archive.manifest(play_root/'results/run-manifest.json'); pp = archive.manifest(archive.checked(play['plan']))
    require(play['schema']=='p3cd-search-play-result-v1' and pp['design']==DESIGN, 'Wrong search play release')
    source_guard(pp)
    play_process = capture_receipt(play_root, pp)
    cal,cp,cal_process = prior(archive.checked(pp['calibration']['release']))
    require(pp['checkpoints']==cp['checkpoints'] and pp['calibration']['capture']==cal_process
            and pp['forecast']==forecast(pp['calibration']['timing']) and pp['forecast']['total_seconds']<TOTAL_WALL
            and play['ppo_steps']==cal['ppo_steps']==0, 'Search lineage or compute forecast changed')
    parent,accepted,proposal,corpora = assets(open_corpora=True)
    require(checkpoint_bindings(parent)==pp['checkpoints'], 'Search audit ancestors changed')
    rows = schedule(proposal, parent['design']['training_seeds'])
    require(all(archive.strict_json(archive.checked(p['artifacts']['schedule.json']))==rows for p in (cp,pp)), 'Search audit schedule changed')
    pool_doc = proposal['pool']; dex = archive.strict_json(archive.checked(proposal['dex']))
    config = parent['learner']['model'] | {'public_dex_codec':codec(dex)}
    versions = {k:archive.envelope(archive.checked(p))['versions']['learner'] for k,p in pp['checkpoints'].items()}
    work = proposal | {'sources':pp['sources'],'source_digest':pp['source_digest']}
    cal_root = Path(cp['out'])/'results'; counts = Counter(); live = {}
    held = archive.strict_json(cal_root/'held-correction.json')
    require(held['partial_runs']==2 and held['held_choice']==held['committed_event']['decisions'][1-held['rejected_side']],
            'Held-choice evidence changed')
    with engine_pool(proposal) as worlds:
        def check(base, phase, k, r, opp, purpose, **kw):
            def run(model):
                with TacticalPool(work, binding(play_root/'basis/run-manifest.json'), corpora, purpose=purpose) as pool:
                    return rebuild(base/phase/k, r, opp, purpose, int(k), pool_doc, dex, config, versions[k], model,
                                   Searcher(pool, dex, corpora, worlds), **kw)
            return with_ancestry(parent, accepted, int(k), run)
        for phase,opp in [('cal-heuristic','heuristic'),('cal-variant','variant')]:
            for k,r in rows[phase].items():
                p,*_ = check(cal_root, phase, k, r, opp, 'train', sampling=phase=='cal-heuristic'); counts[phase] += 2*len(p)
        for k,r in rows['cold'].items():
            apps = []
            for name,base in [('calibration',cal_root),('play',play_root/'results')]:
                p,_,_,app = check(base, 'cold', k, r, 'heuristic', 'train'); apps.append(app); counts[name+'_cold'] += 2*len(p)
            require(apps[0]==apps[1], 'Cold recovered search policies drifted')
        for phase,opp in [('primary','heuristic'),('secondary','variant')]:
            if phase=='secondary' and not live['primary']['pass']:
                break
            pairs,traces,costs = [],[],[]
            for k,r in rows[phase].items():
                p,t,c,_ = check(play_root/'results', phase, k, r, opp, 'development')
                pairs.extend(p); traces.extend(t); costs.extend(c)
            counts[phase] = 2*len(pairs)
            live[phase] = search_report(pairs, traces, costs, DESIGN[phase])
    decision = 'advance' if live.get('secondary',{}).get('pass',False) else 'stop'
    report = {'comparisons':{k:{x:y for x,y in v.items() if x not in ('search_seconds',)} for k,v in live.items()},'decision':decision}
    stored = archive.strict_json(play_root/'results/summary.json')
    stored = {'comparisons':{k:{x:y for x,y in v.items() if x not in ('search_seconds',)} for k,v in stored['comparisons'].items()},
              'decision':stored['decision']}
    require(json.loads(json.dumps(report, allow_nan=False))==stored and decision==play['decision']
            and all(counts[k]==play['counts'].get(k,0) for k in ('primary','secondary')), 'Search effect or final scope drift')
    out = fresh_output(out); out.mkdir()
    write_json(out/'measurements.json', {'processes':{'calibration':cal_process,'play':play_process},'games':dict(counts),
                                         'passive_wall_seconds':time.perf_counter()-started,'repeated_searches':True})
    return seal(out, {'schema':'p3cd-search-passive-audit-v1','calibration':pp['calibration']['release'],
                      'play':binding(play_root/'results/run-manifest.json'),'decision':decision,'new_games':0,
                      'new_optimizer_steps':0,'final_family_games':0})


REPAIRABLE = ('src/doubles/selfplay/joint_search_study.py','tests/selfplay/test_joint_search_study.py','scripts/selfplay_joint_search_study.py')


def close_play(play_root, out, archived):
    """Passive closure of a play run that stored every scheduled panel but failed while summarizing.

    Bound sources must be unchanged except the report code repaired after the failure, whose
    plan hashes must match the archive of the failed run's sources. Every stored panel is
    rebuilt and every search repeated from its saved snapshot. No games are played.
    """
    started = time.perf_counter()
    plan_path = play_root/'basis/run-manifest.json'; pp = archive.manifest(plan_path)
    require(pp['schema']=='p3cd-search-plan-v1' and pp['stage']=='play' and pp['design']==DESIGN
            and not (play_root/'results/run-manifest.json').exists(), 'Not an unsealed search play run')
    sums = {line.split(' *./')[1].strip():line.split(' *./')[0] for line in (archived/'SHA256SUMS').read_text().splitlines()}
    changed = sorted(n for n,s in pp['sources'].items() if file_hash(ROOT/n)!=s)
    require(set(changed)<=set(REPAIRABLE) and all(sums.get(n)==pp['sources'][n] for n in changed)
            and all(file_hash(archived/n)==sums[n] for n in sums), 'Unexpected source drift since the failed run')
    command = archive.strict_json(play_root/'capture/command.json')
    stderr = (play_root/'capture/stderr.txt').read_text(encoding='utf-8')
    require(command['exit_code']==1 and not command['timeout'] and command['resource_violation'] is None
            and command['post_cleanup_job_empty_confirmed'] and command['power_released'] and not command['forced_cleanup']
            and not command['surviving_descendants_before_cleanup'] and not command['unknown_processes']
            and 'in search_report' in stderr, 'Failed run is not a clean summary-stage failure')
    cal = archive.manifest(archive.checked(pp['calibration']['release'])); cp = archive.manifest(archive.checked(cal['plan']))
    require(cal['schema']=='p3cd-search-calibration-result-v1' and cp['design']==DESIGN and cp['checkpoints']==pp['checkpoints']
            and capture_receipt(Path(cp['out']), cp)==pp['calibration']['capture'] and pp['forecast']==forecast(pp['calibration']['timing'])
            and pp['forecast']['total_seconds']<TOTAL_WALL and cal['ppo_steps']==0, 'Search calibration lineage changed')
    parent,accepted,proposal,corpora = assets(open_corpora=True)
    require(checkpoint_bindings(parent)==pp['checkpoints'], 'Search closure ancestors changed')
    rows = schedule(proposal, parent['design']['training_seeds'])
    require(archive.strict_json(archive.checked(pp['artifacts']['schedule.json']))==rows, 'Search closure schedule changed')
    current = dict(pp['sources']) | {n:file_hash(ROOT/n) for n in changed}
    work = proposal | {'sources':current,'source_digest':digest(current)}
    pool_doc = proposal['pool']; dex = archive.strict_json(archive.checked(proposal['dex']))
    config = parent['learner']['model'] | {'public_dex_codec':codec(dex)}
    versions = {k:archive.envelope(archive.checked(p))['versions']['learner'] for k,p in pp['checkpoints'].items()}
    cal_root, counts = Path(cp['out'])/'results', Counter()
    with engine_pool(proposal) as worlds:
        def check(base, phase, k, r, opp, purpose):
            def run(model):
                with TacticalPool(work, binding(plan_path), corpora, purpose=purpose) as pool:
                    return rebuild(base/phase/k, r, opp, purpose, int(k), pool_doc, dex, config, versions[k], model,
                                   Searcher(pool, dex, corpora, worlds))
            return with_ancestry(parent, accepted, int(k), run)
        for k,r in rows['cold'].items():
            apps = [check(base, 'cold', k, r, 'heuristic', 'train')[3] for base in (cal_root, play_root/'results')]
            require(apps[0]==apps[1], 'Cold recovered search policies drifted'); counts['cold'] += 2*len(r)
        pairs,traces,costs = [],[],[]
        for k,r in rows['primary'].items():
            p,t,c,_ = check(play_root/'results', 'primary', k, r, 'heuristic', 'development')
            pairs.extend(p); traces.extend(t); costs.extend(c)
        counts['primary'] = 2*len(pairs)
    require(len(pairs)==3*DESIGN['primary_contexts_per_ancestry'], 'Search closure is missing a primary context')
    primary = search_report(pairs, traces, costs, DESIGN['primary'])
    decision = 'stop' if not primary['pass'] else 'secondary-not-run'
    out = fresh_output(out); out.mkdir()
    write_json(out/'summary.json', {'comparisons':{'primary':primary},'decision':decision})
    write_json(out/'measurements.json', {'games':dict(counts),'passive_wall_seconds':time.perf_counter()-started,
                                         'repeated_searches':len(traces),'repaired_sources':changed})
    return seal(out, {'schema':'p3cd-search-play-closure-v1','plan':binding(plan_path),'calibration':pp['calibration']['release'],
                      'failed_command':binding(play_root/'capture/command.json'),'archived_sources':binding(archived/'SHA256SUMS'),
                      'decision':decision,'new_games':0,'new_optimizer_steps':0,'final_family_games':0})
