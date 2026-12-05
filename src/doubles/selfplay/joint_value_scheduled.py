"""P3CC: one scheduled override per battle, matching the training-label law.

Each P3CA training label is the whole-battle score after one deviation at a
scheduled learner move request (first, second or third), with the ordinary
parent continuing. P3CC applies exactly that law live: every context carries a
scheduled ordinal, the head is consulted only at that learner move request, and
the parent's own draw is used everywhere else. The head is P3CA's preregistered
ten-input ridge control (penalty 24), refit on the 144 sealed training roots and
applied at margin 0, as chosen by the zero-game family-held-out analysis.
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
from .diverse_coordinates import canonical
from .diverse_design import contexts, runtime_fingerprint
from .diverse_opponents import JointHeuristic
from .joint_target_study import read_block
from .joint_value import CandidateFeatures, FEATURE_SCHEMA, choose, fit, rank
from .joint_value_rollouts import CHUNK, PAIR_COMPARISON, ValuePopulation, credit_spans, live_rows, pair_records, raw_games
from .joint_value_window import battle_costs, frozen_scorer, signature, window_report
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


LAW = 'p3cc-scheduled-single-override-v1'
ORDINALS = 3
MARGIN = 0.
CLI = ROOT/'scripts/selfplay_joint_value_scheduled.py'
TEST = 'tests/selfplay/test_joint_value_scheduled.py'
CAL_WALL = 600
AUDIT_WALL = 400
TOTAL_WALL = 7200
DESIGN = {'law':LAW,'scheduled_ordinals':ORDINALS,'head':{'features':'cheap-10','penalty':24.,'refit_roots':144},
          'margin':MARGIN,'feature_contract':FEATURE_SCHEMA,'pair_comparison':PAIR_COMPARISON,
          'calibration_whole_per_ancestry':4,'cold_contexts_per_ancestry':3,
          'primary_contexts_per_ancestry':288,'secondary_contexts_per_ancestry':64,
          'primary':{'score':.05,'lower95':0.,'ancestry_floor':-.05,'changed_contexts':32,'battle_p95_ms':50.},
          'secondary':{'score':.02,'lower95':-.05,'ancestry_floor':-.05,'changed_contexts':12,'battle_p95_ms':50.}}


def scheduled_step(arm,ordinal,scheduled,selected):
    """Return (consult the head, override) for one learner move request."""
    consult = ordinal==scheduled
    return consult, consult and arm=='value' and selected!=0


def sealed_head():
    """Refit the ten-input ridge on the audited P3CA training labels."""
    _,lineage = frozen_scorer()
    fitted = archive.manifest(archive.checked(lineage['fit']))
    pin = fitted['artifacts']['rule/labeled.json']
    labeled = archive.strict_json(archive.checked(pin))
    require(len(labeled)==DESIGN['head']['refit_roots'] and all(c['partition']=='train' for c in labeled),
            'P3CC training labels changed')
    head = fit(labeled,simple=True)
    require(head['simple'] and head['penalty']==DESIGN['head']['penalty'] and len(head['coefficient'])==10,'P3CC head contract changed')
    return head, lineage | {'labels':pin,'head_sha256':digest(head)}


class ScheduledPopulation(ValuePopulation):
    def __init__(self,base,dex,head):
        super().__init__(base,dex,head)
        self.ordinals = Counter()

    def select_many(self,requests):
        begin = time.perf_counter()
        result = self.base.select_many(requests)
        self.inference += time.perf_counter()-begin
        for key,actor in requests:
            if actor.phase!='move' or self.base.role(key)!='learner':
                continue
            game = key[0]; ordinal = self.ordinals[game]; self.ordinals[game] += 1
            spec = self.specs[game]; arm = spec['arm']
            if not scheduled_step(arm,ordinal,spec['override_ordinal'],0)[0]:
                continue
            decision = result[key]
            started = time.perf_counter_ns()
            logp = self.bank.distributions[key]
            menu = self.model.menu(actor,decision.candidate,logp)
            estimated = rank(menu['candidates'],self.head)
            selected = choose(estimated,MARGIN)
            _,change = scheduled_step(arm,ordinal,spec['override_ordinal'],selected)
            if change:
                result[key] = replace(decision,candidate=menu['candidates'][selected]['candidate'],log_probability=0.)
            elapsed = time.perf_counter_ns()-started
            actor_id = actor_hash(actor); k = (game,actor_id)
            require(k not in self.records,'Held choice reached the value model twice')
            self.records[k] = {'id':game,'actor_hash':actor_id,'arm':arm,'ordinal':ordinal,'sampled':asdict(decision),
                               'logp':logp,'menu':menu,'estimates':estimated,'chosen':selected,'changed':change,'rule_ns':elapsed}
        return result


def scheduled_records(rows,games,traces,dex,config,head,model=None,microbatch=None):
    """Replay the scheduled single-override law from stored games and traces."""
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
                key = (r['id'],actor_hash(actor))
                if scheduled_step(r['arm'],ordinal,r['override_ordinal'],0)[0]:
                    data = trace.pop(key); d = data['sampled']
                    menu = feature.menu(actor,d['candidate'],data['logp'])
                    scores = rank(menu['candidates'],head); index = choose(scores,MARGIN)
                    _,changed = scheduled_step(r['arm'],ordinal,r['override_ordinal'],index)
                    require(menu==data['menu'] and scores==data['estimates'] and index==data['chosen'] and data['ordinal']==ordinal
                            and changed==data['changed'] and data['arm']==r['arm'] and d['version']==v
                            and d['log_probability']==data['logp'][d['candidate']]
                            and t['old_value']==d['value'] and lp==(0. if changed else d['log_probability'])
                            and candidate==(menu['candidates'][index]['candidate'] if changed else d['candidate']),
                            'Scheduled override did not reproduce')
                    if changed:
                        first_change = {'comparison':PAIR_COMPARISON,'attempt_boundary':spans[t['boundary']],
                                        'credited_boundary':t['boundary'],'actor_hash':data['actor_hash'],'sample':d['candidate'],
                                        'selected':candidate,'request_correction':bool(t.get('request_correction')),'ordinal':ordinal}
                    candidate,lp = d['candidate'],d['log_probability']
                else:
                    require(key not in trace,'Value rule ran outside its scheduled request')
                ordinal += 1
            if model is not None:
                chart = canonical(actor)
                samples.append(Sample(encode(chart.actor,model.config),chart.to_canonical[candidate],lp,t['old_value'],
                                      0.,0.,t['phase'],s,v))
        history = [[None if d is None else d.candidate for d in ds] for ds in original_history(g)]
        records.append({'reward':g['rewards'][s],'first_change':first_change,'ordered_preview':parties,'decisions':history,
                        'reached':ordinal>r['override_ordinal']})
    require(not trace,'Unmatched joint value decision trace')
    error = None
    if samples:
        lp,v,_ = evaluate_samples(model,samples,microbatch)
        error = max(float(np.max(np.abs(lp-[s.log_probability for s in samples]))),
                    float(np.max(np.abs(v-[s.old_value for s in samples]))))
        require(error<=5e-4,'Scheduled rule changed the parent draw probability/value')
    return records,error


def scheduled_pairs(rows,games,records,index,seed,ids,pool):
    pairs = pair_records(rows,games,records,index,seed,ids,pool)
    for p,a,x in zip(pairs,rows[::2],records[::2],strict=True):
        p.update(override_ordinal=a['override_ordinal'],reached=x['reached'])
    return pairs


def scheduled_block(folder,pool,model,rows,seed,dex,head,deadline):
    folder.mkdir(); started = time.perf_counter()
    batch = TacticalCollector(pool,pool.ids,{'learner':model},rows,dex=dex)
    batch.policy = ScheduledPopulation(batch.policy,dex,head)
    games = batch.finish(deadline,failure_path=folder/'failure')
    _,serial = store_games(folder,batch,games)
    games,index = raw_games(folder,rows); trace = list(batch.policy.records.values())
    results,error = scheduled_records(rows,games,trace,dex,model.config,head,model,pool.m['learner']['microbatch'])
    pairs = scheduled_pairs(rows,games,results,index,seed,pool.ids,pool.m['pool'])
    corrections = audit_corrections(pool.m,pool.purpose,rows,games)
    write_json(folder/'pairs.json',pairs); write_json(folder/'traces.json',trace)
    write_json(folder/'measurement.json',{'seconds':time.perf_counter()-started,'inference_seconds':batch.policy.inference,
              'serialization':serial,'sample_error':error,'corrections':corrections})
    return pairs,trace,index


def scheduled_panel(folder,work,pin,corpora,model,rows,seed,dex,head,opponent,purpose,deadline,*,sampling=False):
    folder.mkdir(parents=True); begin = time.perf_counter()
    scheduled = live_rows(rows,opponent)
    write_json(folder/'schedule.json',scheduled)
    pairs,traces,refs,costs = [],[],[],[]
    with TacticalPool(work,pin,corpora,purpose=purpose) as pool:
        for i in range(0,len(scheduled),CHUNK):
            part = scheduled[i:i+CHUNK]
            p,t,index = scheduled_block(folder/f'games-{i:04}',pool,model,part,seed,dex,head,deadline)
            pairs.extend(p); traces.extend(t); refs.extend(index); costs.extend(battle_costs(part,t))
        if sampling:
            baseline = scheduled[:4:2]
            control = folder/'ordinary-sampler'; control.mkdir()
            batch,games,_ = collect(control,pool,{'learner':model},baseline,dex,deadline)
            index,_ = store_games(control,batch,games)
            require([r['semantic_sha256'] for r in index]==[r['semantic_sha256'] for r in refs[:4:2]],
                    'Normal scheduled entry point changed ordinary sampling')
            write_json(control/'corrections.json',audit_corrections(work,purpose,baseline,games))
    write_json(folder/'paired.json',pairs); write_json(folder/'battle-costs.json',costs)
    app = signature(refs,traces)
    write_json(folder/'application.json',app)
    seconds = time.perf_counter()-begin
    print(f'{folder.parent.name}/{folder.name} games={len(scheduled)} seconds={seconds:.2f}',flush=True)
    return pairs,traces,costs,seconds,app


def scheduled_report(pairs,traces,costs,gates):
    report = window_report(pairs,traces,costs,gates)
    by = {}
    for k in range(ORDINALS):
        group = [p for p in pairs if p['override_ordinal']==k]
        by[str(k)] = {'pairs':len(group),'reached':sum(p['reached'] for p in group),
                      'changed':sum(p['first_change'] is not None for p in group),
                      'gain':None if not group else sum(p['score_delta'] for p in group)/len(group)}
    return report | {'by_scheduled_ordinal':by}


def schedule(proposal,seeds):
    pool = proposal['pool']; train,dev = [pool['selected'][k] for k in ('train','development')]
    require(len(train)==32 and len(dev)==8 and len(seeds)==3,'Scheduled study scope changed')
    out = {k:{} for k in ('cal-heuristic','cal-variant','cold','primary','secondary')}
    for a,seed in enumerate(seeds):
        key = str(seed)
        for phase in ('cal-heuristic','cal-variant','cold'):
            n = DESIGN['cold_contexts_per_ancestry'] if phase=='cold' else DESIGN['calibration_whole_per_ancestry']
            out[phase][key] = [contexts(seed,'p3cc-'+phase,train,1,start=j*len(train)+a)[0] for j in range(n)]
        for phase in ('primary','secondary'):
            out[phase][key] = contexts(seed,'p3cc-'+phase,dev,DESIGN[phase+'_contexts_per_ancestry'],start=4*a*len(dev))
    every = [r for group in out.values() for rows in group.values() for r in rows]
    require(len(every)==len({r['context_id'] for r in every})==len({tuple(r['seed']) for r in every}),
            'Scheduled study context or constructor reuse')
    for table in out.values():
        for rows in table.values():
            for i,r in enumerate(rows):
                r['id'] = i; r['override_ordinal'] = i%ORDINALS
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
    require(m['schema']=='p3cc-scheduled-calibration-result-v1' and p['design']==DESIGN and m['final_family_games']==0,
            'Wrong scheduled predecessor')
    source_guard(p)
    return m,p,capture_receipt(Path(p['out']),p)


def prepare(out,stage,calibration=None):
    from .validation_sources import import_closure
    parent,_,proposal,_ = assets(); ck = checkpoint_bindings(parent)
    _,lineage = sealed_head()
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
    return seal(basis,{'schema':'p3cc-scheduled-plan-v1','out':str(out),'stage':stage,'format_id':REGULATION.doubles_format,
        'runtime':runtime_fingerprint(parent['design']),'checkpoints':ck,'design':DESIGN,'scorer':lineage,
        'held_fixture':fixture_pin(),'sources':sources,'source_digest':digest(sources),'host_package':host,
        'minimum_available_bytes':MIN_AVAILABLE,'caps':limits(stage,estimate),'forecast':estimate,'calibration':cal,
        'maximum_logical_seconds':TOTAL_WALL,'launchable':estimate is None or estimate['total_seconds']<TOTAL_WALL,
        'final_family_games':0})


def load_plan(path,sha):
    p = archive.manifest(pinned(path,sha)); out = Path(p['out'])
    require(path==out/'basis/run-manifest.json' and out.is_relative_to(ROOT/'tmp') and p['schema']=='p3cc-scheduled-plan-v1'
            and p['format_id']==REGULATION.doubles_format and p['stage'] in ('calibration','play') and p['design']==DESIGN
            and p['host_package']==reviewed_host()[0] and p['held_fixture']==fixture_pin()
            and p['caps']==limits(p['stage'],p['forecast']),'Scheduled basis drift')
    source_guard(p)
    return p,out


def execute(path,plan,root):
    started = time.perf_counter(); deadline = started+plan['caps']['wall_seconds']-40
    parent,accepted,proposal,corpora = assets(open_corpora=True)
    require(checkpoint_bindings(parent)==plan['checkpoints'] and runtime_fingerprint(parent['design'])==plan['runtime'],
            'Scheduled ancestry/runtime changed')
    stage = plan['stage']; seeds = parent['design']['training_seeds']
    rows = schedule(proposal,seeds)
    require(rows==archive.strict_json(archive.checked(plan['artifacts']['schedule.json'])),'Scheduled study schedule drift')
    work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    dex = archive.strict_json(archive.checked(work['dex'])); pin = binding(path)
    head,lineage = sealed_head(); require(lineage==plan['scorer'],'Different P3CC head')
    out = root/'results'; out.mkdir()
    write_json(out/'head.json',head)
    counts,clock = Counter(),Counter(); decision = stage
    def panel(phase,key,opponent,purpose,**kw):
        return with_ancestry(parent,accepted,int(key),lambda m:scheduled_panel(out/phase/key,work,pin,corpora,m,rows[phase][key],
                             int(key),dex,head,opponent,purpose,deadline,**kw))
    if stage=='calibration':
        f,b,c = load_fixture(plan['held_fixture'])
        raw,x = correction_prefix(f,b,c,optimized=False); cached,y = correction_prefix(f,b,c,optimized=True)
        require(raw==cached==f and x==y,'Scheduled held-choice fixture changed')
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
                    'Cold restore changed the scheduled rule')
            counts['cold'] += 2*len(p); clock['cold'] += seconds
        live = {}
        for phase,opponent in [('primary','heuristic'),('secondary','variant')]:
            if phase=='secondary' and not live['primary']['pass']:
                break
            pairs,traces,costs = [],[],[]
            for key in rows[phase]:
                p,t,cost,seconds,_ = panel(phase,key,opponent,'development')
                pairs.extend(p); traces.extend(t); costs.extend(cost); counts[phase] += 2*len(p); clock[phase] += seconds
            require(len(pairs)==3*DESIGN[phase+'_contexts_per_ancestry'],'Scheduled study dropped a context')
            live[phase] = scheduled_report(pairs,traces,costs,DESIGN[phase])
        decision = 'advance' if live.get('secondary',{}).get('pass',False) else 'stop'
        write_json(out/'summary.json',{'comparisons':live,'decision':decision,'scorer':lineage})
    source_guard(plan)
    return seal(out,{'schema':f'p3cc-scheduled-{stage}-result-v1','plan':pin,'decision':decision,'counts':dict(counts),
                     'phase_seconds':dict(clock),'elapsed_seconds':time.perf_counter()-started,
                     'final_family_games':0,'ppo_steps':0,'gpu':gpu_memory('cuda')})


def rebuild(folder,rows,opponent,purpose,seed,pool,dex,config,version,head,*,sampling=False):
    sched = live_rows(rows,opponent)
    require(sched==archive.strict_json(folder/'schedule.json'),'Scheduled actual schedule drift')
    pairs,traces,indices,costs = [],[],[],[]
    for i in range(0,len(sched),CHUNK):
        p = folder/f'games-{i:04}'; part = sched[i:i+CHUNK]
        games,index,clock = read_block(p,part,version)
        trace = archive.strict_json(p/'traces.json')
        receipts,_ = scheduled_records(part,games,trace,dex,config,head)
        results = scheduled_pairs(part,games,receipts,index,seed,pool['selected'][purpose],pool)
        require(results==archive.strict_json(p/'pairs.json') and 0<=clock['sample_error']<=5e-4,
                'Scheduled actual choices or score changed')
        pairs.extend(results); traces.extend(trace); indices.extend(index); costs.extend(battle_costs(part,trace))
    if sampling:
        _,control = raw_games(folder/'ordinary-sampler',sched[:4:2])
        require([r['semantic_sha256'] for r in control]==[r['semantic_sha256'] for r in indices[:4:2]],'Ordinary sampler parity drift')
    app = signature(indices,traces)
    require(pairs==archive.strict_json(folder/'paired.json') and app==archive.strict_json(folder/'application.json')
            and costs==archive.strict_json(folder/'battle-costs.json'),'Scheduled applications did not reconcile')
    return pairs,traces,costs,app


def audit(play_root,out):
    started = time.perf_counter()
    play = archive.manifest(play_root/'results/run-manifest.json'); pp = archive.manifest(archive.checked(play['plan']))
    require(play['schema']=='p3cc-scheduled-play-result-v1' and pp['design']==DESIGN,'Wrong scheduled play release')
    source_guard(pp)
    play_process = capture_receipt(play_root,pp)
    cal,cp,cal_process = prior(archive.checked(pp['calibration']['release']))
    require(pp['checkpoints']==cp['checkpoints'] and pp['calibration']['capture']==cal_process
            and pp['forecast']==forecast(pp['calibration']['timing']) and pp['forecast']['total_seconds']<TOTAL_WALL
            and play['ppo_steps']==cal['ppo_steps']==0,'Scheduled lineage or compute forecast changed')
    parent,_,proposal,_ = assets()
    require(checkpoint_bindings(parent)==pp['checkpoints'],'Scheduled audit ancestors changed')
    rows = schedule(proposal,parent['design']['training_seeds'])
    require(all(archive.strict_json(archive.checked(p['artifacts']['schedule.json']))==rows for p in (cp,pp)),
            'Scheduled audit schedule changed')
    head,lineage = sealed_head(); require(lineage==pp['scorer']==cp['scorer'],'Scheduled audit head changed')
    cal_root = Path(cp['out'])/'results'
    require(all(archive.strict_json(base/'head.json')==head for base in (cal_root,play_root/'results')),'Stored P3CC head changed')
    pool = proposal['pool']; dex = archive.strict_json(archive.checked(proposal['dex']))
    config = parent['learner']['model'] | {'public_dex_codec':codec(dex)}
    versions = {k:archive.envelope(archive.checked(p))['versions']['learner'] for k,p in pp['checkpoints'].items()}
    counts = Counter()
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
        require(apps[0]==apps[1],'Cold recovered scheduled policies drifted')
    live = {}
    for phase,opp in [('primary','heuristic'),('secondary','variant')]:
        if phase=='secondary' and not live['primary']['pass']:
            break
        pairs,traces,costs = [],[],[]
        for k,r in rows[phase].items():
            p,t,c,_ = rebuild(play_root/'results'/phase/k,r,opp,'development',int(k),pool,dex,config,versions[k],head)
            pairs.extend(p); traces.extend(t); costs.extend(c)
        counts[phase] = 2*len(pairs)
        live[phase] = scheduled_report(pairs,traces,costs,DESIGN[phase])
    decision = 'advance' if live.get('secondary',{}).get('pass',False) else 'stop'
    report = {'comparisons':live,'decision':decision,'scorer':lineage}
    require(json.loads(json.dumps(report,allow_nan=False))==archive.strict_json(play_root/'results/summary.json')
            and decision==play['decision'] and all(counts[k]==play['counts'].get(k,0) for k in ('primary','secondary')),
            'Scheduled effect or final scope drift')
    out = fresh_output(out); out.mkdir()
    write_json(out/'measurements.json',{'processes':{'calibration':cal_process,'play':play_process},'games':dict(counts),
                                        'passive_wall_seconds':time.perf_counter()-started})
    return seal(out,{'schema':'p3cc-scheduled-passive-audit-v1','calibration':pp['calibration']['release'],
                     'play':binding(play_root/'results/run-manifest.json'),'decision':decision,'new_games':0,
                     'new_optimizer_steps':0,'final_family_games':0})
