"""P3CB: at most one sealed P3CA override per battle, inside the trained request window.

P3CA labels measure one deviation at the learner's first, second or third move
request, with the ordinary parent continuing. P3CA's live rule overrode every
move request. P3CB keeps the frozen P3CA scorer, margin, menu and parent, and
applies the head only until its first override within the first ``WINDOW``
learner move requests. Every later learner action is the parent's own draw.
"""
from collections import Counter
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from config.regulation import REGULATION

from . import archival_contract as archive
from .batched_pilot import gpu_memory
from .batched_rollout import actor_hash
from .campaign_preparation import binding, fresh_output, seal
from .defensive_evidence import original_history
from .defensive_parity import correction_prefix, fixture_pin, load_fixture
from .defensive_pilot import collect, store_games
from .defensive_pilot_host import verify_capture
from .defensive_pilot_plan import reviewed_host
from .diverse_design import contexts, runtime_fingerprint
from .diverse_opponents import JointHeuristic
from .joint_target_study import read_block
from .joint_value import CandidateFeatures, FEATURE_SCHEMA, MARGIN, choose, rank
from .joint_value_rollouts import (ARMS, CHUNK, PAIR_COMPARISON, ValuePopulation, credit_spans, live_rows,
                                   pair_records, raw_games)
from .joint_value_statistics import play_report
from .preview_study import MIN_AVAILABLE, assets, checkpoint_bindings, order_receipt, with_ancestry
from .protect_branches import pinned
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import from_json
from .smoke_ppo import Sample, evaluate_samples
from .diverse_coordinates import canonical
from .tactical_corrections import audit_corrections
from .tactical_features import codec, encode
from .tactical_learning import TacticalCollector
from .tactical_protocol import TacticalPool
from .tactical_teacher import TacticalTeacher
from .three_team_pilot_audit import validate_stream


LAW = 'p3cb-single-window-override-v1'
WINDOW = 3
CLI = ROOT/'scripts/selfplay_joint_value_window.py'
TEST = 'tests/selfplay/test_joint_value_window.py'
# The audited P3CA study binds the frozen fit-02 scorer this study reuses unchanged.
SCORER_AUDIT = {'path':str(ROOT/'tmp/selfplay-p3ca-audit-01/run-manifest.json'),
                'sha256':'db4c4cf93e9c3ca7e91918ea6e0ed59dccffee8e27d1d4b5c027bc39269dd843'}
CAL_WALL = 600
AUDIT_WALL = 400
TOTAL_WALL = 7200
DESIGN = {'law':LAW,'window':WINDOW,'scorer_audit':SCORER_AUDIT,'feature_contract':FEATURE_SCHEMA,'margin':MARGIN,
          'pair_comparison':PAIR_COMPARISON,'calibration_whole_per_ancestry':4,'cold_contexts_per_ancestry':2,
          'primary_contexts_per_ancestry':192,'secondary_contexts_per_ancestry':64,
          # The rule runs at most WINDOW times per battle, so latency is screened per battle.
          'primary':{'score':.05,'lower95':0.,'ancestry_floor':-.05,'changed_contexts':32,'battle_p95_ms':50.},
          'secondary':{'score':.02,'lower95':-.05,'ancestry_floor':-.05,'changed_contexts':12,'battle_p95_ms':50.}}


def window_step(arm,ordinal,used,selected):
    """Return (consult the head, override) for one learner move request."""
    consult = ordinal<WINDOW and not used
    return consult, consult and arm=='value' and selected!=0


class WindowPopulation(ValuePopulation):
    def __init__(self,base,dex,head):
        super().__init__(base,dex,head)
        self.ordinals = Counter(); self.used = set()

    def select_many(self,requests):
        begin = time.perf_counter()
        result = self.base.select_many(requests)
        self.inference += time.perf_counter()-begin
        for key,actor in requests:
            if actor.phase!='move' or self.base.role(key)!='learner':
                continue
            game = key[0]; ordinal = self.ordinals[game]; self.ordinals[game] += 1
            if not window_step('parent',ordinal,game in self.used,0)[0]:
                continue
            decision = result[key]; arm = self.specs[game]['arm']
            started = time.perf_counter_ns()
            logp = self.bank.distributions[key]
            menu = self.model.menu(actor,decision.candidate,logp)
            estimated = rank(menu['candidates'],self.head)
            selected = choose(estimated)
            _,change = window_step(arm,ordinal,False,selected)
            if change:
                result[key] = replace(decision,candidate=menu['candidates'][selected]['candidate'],log_probability=0.)
                self.used.add(game)
            elapsed = time.perf_counter_ns()-started
            actor_id = actor_hash(actor); k = (game,actor_id)
            require(k not in self.records,'Held choice reached the value model twice')
            self.records[k] = {'id':game,'actor_hash':actor_id,'arm':arm,'ordinal':ordinal,'sampled':asdict(decision),
                               'logp':logp,'menu':menu,'estimates':estimated,'chosen':selected,'changed':change,'rule_ns':elapsed}
        return result


def window_records(rows,games,traces,dex,config,head,model=None,microbatch=None):
    """Replay the single-window law from stored games and decision traces."""
    trace = {(t['id'],t['actor_hash']):t for t in traces}
    require(len(trace)==len(traces),'Duplicate joint value decision trace')
    feature = CandidateFeatures(dex,config)
    rivals = {'heuristic':JointHeuristic(dex),'variant':TacticalTeacher(dex,conservative=True)}
    records, samples = [], []
    for r,g in zip(rows,games,strict=True):
        s = r['learner_side']; v = g['trajectories'][s][0]['policy_version']
        learner = validate_stream(g,s,v); rival = rivals[r['opponent']]
        for t in validate_stream(g,1-s,rival.version):
            d = rival.decision(from_json(t['actor']))
            require((d.candidate,d.log_probability,d.value)==(t['candidate'],t['old_log_probability'],t['old_value']),'Frozen rival changed')
        first_change = None; parties = []; spans = credit_spans(g,s); ordinal = 0
        for side,stream in enumerate(g['trajectories']):
            first = stream[0]; actor = from_json(first['actor'])
            require(first['phase']=='preview' and first['boundary']==0,'Missing common preview')
            parties.append(order_receipt(actor,actor.preview_orders[first['candidate']].tolist(),r['permutations'][side]))
        for t in learner:
            actor = from_json(t['actor']); candidate = t['candidate']; lp = t['old_log_probability']
            if t['phase']=='move':
                key = (r['id'],actor_hash(actor)); consult,_ = window_step(r['arm'],ordinal,first_change is not None,0)
                if consult:
                    data = trace.pop(key); d = data['sampled']
                    menu = feature.menu(actor,d['candidate'],data['logp'])
                    scores = rank(menu['candidates'],head); index = choose(scores)
                    _,changed = window_step(r['arm'],ordinal,False,index)
                    require(menu==data['menu'] and scores==data['estimates'] and index==data['chosen'] and data['ordinal']==ordinal
                            and changed==data['changed'] and data['arm']==r['arm'] and d['version']==v
                            and d['log_probability']==data['logp'][d['candidate']]
                            and t['old_value']==d['value'] and lp==(0. if changed else d['log_probability'])
                            and candidate==(menu['candidates'][index]['candidate'] if changed else d['candidate']),
                            'Window override did not reproduce')
                    if changed:
                        first_change = {'comparison':PAIR_COMPARISON,'attempt_boundary':spans[t['boundary']],
                                        'credited_boundary':t['boundary'],'actor_hash':data['actor_hash'],'sample':d['candidate'],
                                        'selected':candidate,'request_correction':bool(t.get('request_correction')),'ordinal':ordinal}
                    candidate,lp = d['candidate'],d['log_probability']
                else:
                    require(key not in trace,'Value rule ran outside its single-override window')
                ordinal += 1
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
        require(error<=5e-4,'Window rule changed the parent draw probability/value')
    return records,error


def battle_costs(rows,traces):
    """Total value-arm rule milliseconds per scheduled value battle, zero when it never ran."""
    total = Counter()
    for t in traces:
        if t['arm']=='value':
            total[t['id']] += t['rule_ns']/1e6
    return [total[r['id']] for r in rows if r['arm']=='value']


def window_report(pairs,traces,costs,gates):
    report = play_report(pairs,traces,{k:v for k,v in gates.items() if k!='battle_p95_ms'} | {'p95_ms':math.inf})
    ordered = sorted(costs)
    p95 = None if not ordered else ordered[min(len(ordered)-1,math.ceil(.95*len(ordered))-1)]
    screens = {k:v for k,v in report['screens'].items() if k!='p95_ms'} | {'battle_p95_ms':p95 is not None and p95<=gates['battle_p95_ms']}
    first = Counter(p['first_change']['ordinal'] for p in pairs if p['first_change'] is not None)
    return report | {'battle_rule_ms':{'p95':p95,'max':None if not ordered else ordered[-1],'battles':len(ordered)},
                     'first_change_ordinals':{str(k):first[k] for k in sorted(first)},'screens':screens,'pass':all(screens.values())}


def window_block(folder,pool,model,rows,seed,dex,head,deadline):
    folder.mkdir(); started = time.perf_counter()
    batch = TacticalCollector(pool,pool.ids,{'learner':model},rows,dex=dex)
    batch.policy = WindowPopulation(batch.policy,dex,head)
    games = batch.finish(deadline,failure_path=folder/'failure')
    _,serial = store_games(folder,batch,games)
    games,index = raw_games(folder,rows); trace = list(batch.policy.records.values())
    results,error = window_records(rows,games,trace,dex,model.config,head,model,pool.m['learner']['microbatch'])
    pairs = pair_records(rows,games,results,index,seed,pool.ids,pool.m['pool'])
    corrections = audit_corrections(pool.m,pool.purpose,rows,games)
    write_json(folder/'pairs.json',pairs); write_json(folder/'traces.json',trace)
    write_json(folder/'measurement.json',{'seconds':time.perf_counter()-started,'inference_seconds':batch.policy.inference,
              'serialization':serial,'sample_error':error,'corrections':corrections})
    return pairs,trace,index


def signature(index,traces):
    return {'semantic':[r['semantic_sha256'] for r in index],
            'decisions':digest([{k:v for k,v in t.items() if k!='rule_ns'} for t in traces])}


def window_panel(folder,work,pin,corpora,model,rows,seed,dex,head,opponent,purpose,deadline,*,sampling=False):
    folder.mkdir(parents=True); begin = time.perf_counter()
    scheduled = live_rows(rows,opponent)
    write_json(folder/'schedule.json',scheduled)
    pairs,traces,refs,costs = [],[],[],[]
    with TacticalPool(work,pin,corpora,purpose=purpose) as pool:
        for i in range(0,len(scheduled),CHUNK):
            part = scheduled[i:i+CHUNK]
            p,t,index = window_block(folder/f'games-{i:04}',pool,model,part,seed,dex,head,deadline)
            pairs.extend(p); traces.extend(t); refs.extend(index); costs.extend(battle_costs(part,t))
        if sampling:
            baseline = scheduled[:4:2]
            control = folder/'ordinary-sampler'; control.mkdir()
            batch,games,_ = collect(control,pool,{'learner':model},baseline,dex,deadline)
            index,_ = store_games(control,batch,games)
            require([r['semantic_sha256'] for r in index]==[r['semantic_sha256'] for r in refs[:4:2]],
                    'Normal window entry point changed ordinary sampling')
            write_json(control/'corrections.json',audit_corrections(work,purpose,baseline,games))
    write_json(folder/'paired.json',pairs); write_json(folder/'battle-costs.json',costs)
    app = signature(refs,traces)
    write_json(folder/'application.json',app)
    seconds = time.perf_counter()-begin
    print(f'{folder.parent.name}/{folder.name} games={len(scheduled)} seconds={seconds:.2f}',flush=True)
    return pairs,traces,costs,seconds,app


def frozen_scorer():
    """Load the P3CA fit-02 scorer through its audited lineage, without P3CA's source guard."""
    audited = archive.manifest(archive.checked(SCORER_AUDIT))
    require(audited['schema']=='p3ca-joint-value-passive-audit-v1' and audited['decision']=='stop'
            and audited['final_family_games']==0,'Unexpected P3CA scorer lineage')
    fitted = archive.manifest(archive.checked(audited['fit']))
    model = archive.manifest(archive.checked(fitted['rule']))
    require(fitted['schema']=='p3ca-joint-value-fit-result-v1' and model['schema']=='p3ca-frozen-joint-value-v1'
            and model['development_inputs']==0 and model['scope']==FEATURE_SCHEMA,'Wrong frozen P3CA scorer')
    head = archive.strict_json(archive.checked(model['artifacts']['scorer.json']))
    require(head['schema']==FEATURE_SCHEMA and head['margin']==MARGIN and not head['simple'],'P3CA scorer contract changed')
    return head, {'audit':SCORER_AUDIT,'fit':audited['fit'],'rule':fitted['rule']}


def schedule(proposal,seeds):
    pool = proposal['pool']; train,dev = [pool['selected'][k] for k in ('train','development')]
    require(len(train)==32 and len(dev)==8 and len(seeds)==3,'Window study scope changed')
    out = {k:{} for k in ('cal-heuristic','cal-variant','cold','primary','secondary')}
    for a,seed in enumerate(seeds):
        key = str(seed)
        for phase in ('cal-heuristic','cal-variant','cold'):
            n = DESIGN['cold_contexts_per_ancestry'] if phase=='cold' else DESIGN['calibration_whole_per_ancestry']
            out[phase][key] = [contexts(seed,'p3cb-'+phase,train,1,start=j*len(train)+a)[0] for j in range(n)]
        for phase in ('primary','secondary'):
            out[phase][key] = contexts(seed,'p3cb-'+phase,dev,DESIGN[phase+'_contexts_per_ancestry'],start=4*a*len(dev))
    every = [r for group in out.values() for rows in group.values() for r in rows]
    require(len(every)==len({r['context_id'] for r in every})==len({tuple(r['seed']) for r in every}),
            'Window study context or constructor reuse')
    for table in out.values():
        for rows in table.values():
            for i,r in enumerate(rows):
                r['id'] = i
    return out


def forecast(timing):
    c,s = timing['counts'],timing['seconds']
    live = max(.72,*[s[k]/c[k] for k in ('cal-heuristic','cal-variant')])
    games = 2*3*sum(DESIGN[k] for k in ('primary_contexts_per_ancestry','secondary_contexts_per_ancestry','cold_contexts_per_ancestry'))
    play = math.ceil(1.60*games*live+180)
    return {'calibration_seconds':CAL_WALL,'play_seconds':play,'passive_audit_seconds':AUDIT_WALL,
            'total_seconds':CAL_WALL+play+AUDIT_WALL,'live_seconds_per_game':live}


def limits(stage,estimate):
    wall = CAL_WALL if stage=='calibration' else estimate['play_seconds']
    return {'wall_seconds':wall,'cpu_seconds':2*wall,'rss_bytes':MIN_AVAILABLE,
            'output_bytes':(256 if stage=='calibration' else 1024)*2**20}


def owned_args(path,sha):
    return [sys.executable,'-u',str(CLI),'_worker','--plan',str(path),'--sha256',sha]


def capture_receipt(root,plan):
    folder = root/'capture'; path = root/'basis/run-manifest.json'
    return verify_capture(folder,archive.strict_json(folder/'command.json'),[root],owned_args(path,file_hash(path)),plan['caps'])


def prior(path):
    m = archive.manifest(path); p = archive.manifest(archive.checked(m['plan']))
    require(m['schema']=='p3cb-window-calibration-result-v1' and p['design']==DESIGN and m['final_family_games']==0,
            'Wrong window predecessor')
    source_guard(p)
    return m,p,capture_receipt(Path(p['out']),p)


def prepare(out,stage,calibration=None):
    from .validation_sources import import_closure
    parent,_,proposal,_ = assets(); ck = checkpoint_bindings(parent)
    _,lineage = frozen_scorer()
    cal,estimate = None,None
    if stage=='play':
        m,p,receipt = prior(calibration)
        require(p['checkpoints']==ck,'Calibration used different parents')
        timing = archive.strict_json(archive.checked(m['artifacts']['calibration-timing.json']))
        estimate = forecast(timing)
        cal = {'release':binding(calibration),'capture':receipt,'timing':timing}
    out = fresh_output(out); basis = out/'basis'; basis.mkdir(parents=True)
    write_json(basis/'schedule.json',schedule(proposal,parent['design']['training_seeds']))
    host,reviewed = reviewed_host()
    names = import_closure(ROOT,{CLI.relative_to(ROOT).as_posix(),TEST})
    sources = parent['sources'] | reviewed | {n:file_hash(ROOT/n) for n in names}
    return seal(basis,{'schema':'p3cb-window-plan-v1','out':str(out),'stage':stage,'format_id':REGULATION.doubles_format,
        'runtime':runtime_fingerprint(parent['design']),'checkpoints':ck,'design':DESIGN,'scorer':lineage,
        'held_fixture':fixture_pin(),'sources':sources,'source_digest':digest(sources),'host_package':host,
        'minimum_available_bytes':MIN_AVAILABLE,'caps':limits(stage,estimate),'forecast':estimate,'calibration':cal,
        'maximum_logical_seconds':TOTAL_WALL,'launchable':estimate is None or estimate['total_seconds']<TOTAL_WALL,
        'final_family_games':0})


def load_plan(path,sha):
    p = archive.manifest(pinned(path,sha)); out = Path(p['out'])
    require(path==out/'basis/run-manifest.json' and out.is_relative_to(ROOT/'tmp') and p['schema']=='p3cb-window-plan-v1'
            and p['format_id']==REGULATION.doubles_format and p['stage'] in ('calibration','play') and p['design']==DESIGN
            and p['host_package']==reviewed_host()[0] and p['held_fixture']==fixture_pin()
            and p['caps']==limits(p['stage'],p['forecast']),'Window basis drift')
    source_guard(p)
    return p,out


def execute(path,plan,root):
    started = time.perf_counter(); deadline = started+plan['caps']['wall_seconds']-40
    parent,accepted,proposal,corpora = assets(open_corpora=True)
    require(checkpoint_bindings(parent)==plan['checkpoints'] and runtime_fingerprint(parent['design'])==plan['runtime'],
            'Window ancestry/runtime changed')
    stage = plan['stage']; seeds = parent['design']['training_seeds']
    rows = schedule(proposal,seeds)
    require(rows==archive.strict_json(archive.checked(plan['artifacts']['schedule.json'])),'Window schedule drift')
    work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    dex = archive.strict_json(archive.checked(work['dex'])); pin = binding(path)
    head,lineage = frozen_scorer(); require(lineage==plan['scorer'],'Different frozen scorer')
    out = root/'results'; out.mkdir()
    counts,clock = Counter(),Counter(); decision = stage
    def panel(phase,key,opponent,purpose,**kw):
        return with_ancestry(parent,accepted,int(key),lambda m:window_panel(out/phase/key,work,pin,corpora,m,rows[phase][key],
                             int(key),dex,head,opponent,purpose,deadline,**kw))
    if stage=='calibration':
        f,b,c = load_fixture(plan['held_fixture'])
        raw,x = correction_prefix(f,b,c,optimized=False); cached,y = correction_prefix(f,b,c,optimized=True)
        require(raw==cached==f and x==y,'Window held-choice fixture changed')
        write_json(out/'held-correction.json',x | {'partial_runs':2})
        for phase,opponent in [('cal-heuristic','heuristic'),('cal-variant','variant'),('cold','heuristic')]:
            for key in rows[phase]:
                p,_,_,seconds,_ = panel(phase,key,opponent,'train',sampling=phase=='cal-heuristic')
                counts[phase] += 2*len(p); clock[phase] += seconds
        counts['ordinary_sampler_controls'] = 6
        write_json(out/'calibration-timing.json',{'counts':dict(counts),'seconds':dict(clock)})
    else:
        m,_,_ = prior(archive.checked(plan['calibration']['release']))
        for key in rows['cold']:
            p,_,_,seconds,app = panel('cold',key,'heuristic','train')
            require(app==archive.strict_json(archive.checked(m['artifacts'][f'cold/{key}/application.json'])),
                    'Cold restore changed the window rule')
            counts['cold'] += 2*len(p); clock['cold'] += seconds
        live = {}
        for phase,opponent in [('primary','heuristic'),('secondary','variant')]:
            if phase=='secondary' and not live['primary']['pass']:
                break
            pairs,traces,costs = [],[],[]
            for key in rows[phase]:
                p,t,cost,seconds,_ = panel(phase,key,opponent,'development')
                pairs.extend(p); traces.extend(t); costs.extend(cost); counts[phase] += 2*len(p); clock[phase] += seconds
            require(len(pairs)==3*DESIGN[phase+'_contexts_per_ancestry'],'Window study dropped a context')
            live[phase] = window_report(pairs,traces,costs,DESIGN[phase])
        decision = 'advance' if live.get('secondary',{}).get('pass',False) else 'stop'
        write_json(out/'summary.json',{'comparisons':live,'decision':decision,'scorer':lineage})
    source_guard(plan)
    return seal(out,{'schema':f'p3cb-window-{stage}-result-v1','plan':pin,'decision':decision,'counts':dict(counts),
                     'phase_seconds':dict(clock),'elapsed_seconds':time.perf_counter()-started,
                     'final_family_games':0,'ppo_steps':0,'gpu':gpu_memory('cuda')})


def rebuild(folder,rows,opponent,purpose,seed,pool,dex,config,version,head,*,sampling=False):
    sched = live_rows(rows,opponent)
    require(sched==archive.strict_json(folder/'schedule.json'),'Window actual schedule drift')
    pairs,traces,indices,costs = [],[],[],[]
    for i in range(0,len(sched),CHUNK):
        p = folder/f'games-{i:04}'; part = sched[i:i+CHUNK]
        games,index,clock = read_block(p,part,version)
        trace = archive.strict_json(p/'traces.json')
        receipts,_ = window_records(part,games,trace,dex,config,head)
        results = pair_records(part,games,receipts,index,seed,pool['selected'][purpose],pool)
        require(results==archive.strict_json(p/'pairs.json') and 0<=clock['sample_error']<=5e-4,
                'Window actual choices or score changed')
        pairs.extend(results); traces.extend(trace); indices.extend(index); costs.extend(battle_costs(part,trace))
    if sampling:
        _,control = raw_games(folder/'ordinary-sampler',sched[:4:2])
        require([r['semantic_sha256'] for r in control]==[r['semantic_sha256'] for r in indices[:4:2]],'Ordinary sampler parity drift')
    app = signature(indices,traces)
    require(pairs==archive.strict_json(folder/'paired.json') and app==archive.strict_json(folder/'application.json')
            and costs==archive.strict_json(folder/'battle-costs.json'),'Window applications did not reconcile')
    return pairs,traces,costs,app


def audit(play_root,out):
    started = time.perf_counter()
    play = archive.manifest(play_root/'results/run-manifest.json'); pp = archive.manifest(archive.checked(play['plan']))
    require(play['schema']=='p3cb-window-play-result-v1' and pp['design']==DESIGN,'Wrong window play release')
    source_guard(pp)
    play_process = capture_receipt(play_root,pp)
    cal,cp,cal_process = prior(archive.checked(pp['calibration']['release']))
    require(pp['checkpoints']==cp['checkpoints'] and pp['calibration']['capture']==cal_process
            and pp['forecast']==forecast(pp['calibration']['timing']) and pp['forecast']['total_seconds']<TOTAL_WALL
            and play['ppo_steps']==cal['ppo_steps']==0,'Window lineage or compute forecast changed')
    parent,_,proposal,_ = assets()
    require(checkpoint_bindings(parent)==pp['checkpoints'],'Window audit ancestors changed')
    rows = schedule(proposal,parent['design']['training_seeds'])
    require(all(archive.strict_json(archive.checked(p['artifacts']['schedule.json']))==rows for p in (cp,pp)),'Window audit schedule changed')
    head,lineage = frozen_scorer(); require(lineage==pp['scorer']==cp['scorer'],'Window audit scorer changed')
    pool = proposal['pool']; dex = archive.strict_json(archive.checked(proposal['dex']))
    config = parent['learner']['model'] | {'public_dex_codec':codec(dex)}
    versions = {k:archive.envelope(archive.checked(p))['versions']['learner'] for k,p in pp['checkpoints'].items()}
    counts = Counter(); cal_root = Path(cp['out'])/'results'
    held = archive.strict_json(cal_root/'held-correction.json')
    require(held['partial_runs']==2 and held['held_choice']==held['committed_event']['decisions'][1-held['rejected_side']],
            'Held-choice evidence changed')
    for phase,opp in [('cal-heuristic','heuristic'),('cal-variant','variant')]:
        for k,r in rows[phase].items():
            p,*_ = rebuild(cal_root/phase/k,r,opp,'train',int(k),pool,dex,config,versions[k],head,sampling=phase=='cal-heuristic')
            counts[phase] += 2*len(p)
    for k,r in rows['cold'].items():
        apps = []
        for name,base in [('calibration',cal_root),('play',play_root/'results')]:
            p,_,_,app = rebuild(base/'cold'/k,r,'heuristic','train',int(k),pool,dex,config,versions[k],head)
            apps.append(app); counts[name+'_cold'] += 2*len(p)
        require(apps[0]==apps[1],'Cold recovered window policies drifted')
    live = {}
    for phase,opp in [('primary','heuristic'),('secondary','variant')]:
        if phase=='secondary' and not live['primary']['pass']:
            break
        pairs,traces,costs = [],[],[]
        for k,r in rows[phase].items():
            p,t,c,_ = rebuild(play_root/'results'/phase/k,r,opp,'development',int(k),pool,dex,config,versions[k],head)
            pairs.extend(p); traces.extend(t); costs.extend(c)
        counts[phase] = 2*len(pairs)
        live[phase] = window_report(pairs,traces,costs,DESIGN[phase])
    decision = 'advance' if live.get('secondary',{}).get('pass',False) else 'stop'
    report = {'comparisons':live,'decision':decision,'scorer':lineage}
    require(json.loads(json.dumps(report,allow_nan=False))==archive.strict_json(play_root/'results/summary.json')
            and decision==play['decision'] and all(counts[k]==play['counts'].get(k,0) for k in ('primary','secondary')),
            'Window effect or final scope drift')
    out = fresh_output(out); out.mkdir()
    write_json(out/'measurements.json',{'processes':{'calibration':cal_process,'play':play_process},'games':dict(counts),
                                        'passive_wall_seconds':time.perf_counter()-started})
    return seal(out,{'schema':'p3cb-window-passive-audit-v1','calibration':pp['calibration']['release'],
                     'play':binding(play_root/'results/run-manifest.json'),'decision':decision,'new_games':0,
                     'new_optimizer_steps':0,'final_family_games':0})
