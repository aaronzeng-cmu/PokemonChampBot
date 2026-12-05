"""Calibrated source capture, family-held-out fit, cold restore and paired play."""
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

from config.regulation import REGULATION

from . import archival_contract as archive
from .batched_pilot import gpu_memory
from .campaign_preparation import binding, fresh_output, seal
from .defensive_parity import correction_prefix, fixture_pin, load_fixture
from .defensive_pilot import collect, store_games
from .defensive_pilot_host import verify_capture
from .defensive_pilot_plan import reviewed_host
from .diverse_design import contexts, runtime_fingerprint
from .joint_target_study import read_block
from .joint_value import CandidateFeatures, FEATURE_SCHEMA, MARGIN, RIDGE, WIDTH, fit
from .joint_value_rollouts import (CHUNK, PAIR_COMPARISON, branch_records, branch_rows, fork_block, game_records,
                                   live_block, live_rows, pair_records, raw_games, roots_from_games, source_block)
from .joint_value_statistics import attach_returns, play_report, training_report
from .preview_study import GPU_CAP, MIN_AVAILABLE, assets, checkpoint_bindings, with_ancestry
from .protect_branches import pinned
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .tactical_corrections import audit_corrections
from .tactical_features import codec
from .tactical_protocol import TacticalPool
from .validation_sources import import_closure


CLI = ROOT/'scripts/selfplay_joint_value_study.py'
CAL_WALL = 660
AUDIT_WALL = 400
TOTAL_WALL = 7200
DESIGN = {'source_contexts_per_ancestry':48,'folds':4,'calibration_contexts_per_ancestry':4,
          'maximum_menu':WIDTH,'feature_contract':FEATURE_SCHEMA,'margin':MARGIN,'ridge':RIDGE,'pair_comparison':PAIR_COMPARISON,
          'root_commands':[.60,.40],'continuation_streams':2,'primary_contexts_per_ancestry':96,
          'secondary_contexts_per_ancestry':32,'cold_contexts_per_ancestry':2,'calibration_whole_per_ancestry':4,
          'primary':{'score':.05,'lower95':0.,'ancestry_floor':-.05,'changed_contexts':32,'p95_ms':15.},
          'secondary':{'score':.02,'lower95':-.05,'ancestry_floor':-.05,'changed_contexts':12,'p95_ms':15.}}


def owned_args(path,sha):
    return [sys.executable,'-u',str(CLI),'_worker','--plan',str(path),'--sha256',sha]


def capture_receipt(root,plan):
    folder = root/'capture'; path = root/'basis/run-manifest.json'
    return verify_capture(folder,archive.strict_json(folder/'command.json'),[root],owned_args(path,file_hash(path)),plan['caps'])


def context_schedule(proposal,seeds):
    pool = proposal['pool']; train,dev = [pool['selected'][k] for k in ('train','development')]
    require(len(train)==32 and len(dev)==8 and len(seeds)==3,'Joint value training/evaluation scope changed')
    family = lambda t: pool['teams'][t]['family_id']
    grouped = sorted(train,key=lambda t:digest(['p3ca-family-v1',family(t)]))
    split = [grouped[8*f:8*(f+1)] for f in range(4)]
    by_fold = {str(f):[family(t) for t in ids] for f,ids in enumerate(split)}
    out = {k:{} for k in ('calibration','source','cal-heuristic','cal-variant','cold','primary','secondary')}
    for a,seed in enumerate(seeds):
        key = str(seed)
        out['calibration'][key],out['source'][key] = [],[]
        for fold,ids in enumerate(split):
            for mode_side in range(4):
                for j in range(3):
                    owner = (3*a+3*mode_side+j+fold)%8
                    start = (4*a+mode_side)*len(ids)+owner
                    r = contexts(seed,f'p3ca-source-f{fold}',ids,1,start=start)[0]
                    r.update(teams=[train.index(ids[t]) for t in r['teams']],fold=fold,
                             root_ordinal=(j+mode_side+fold)%3,opponent='heuristic')
                    phase = 'calibration' if mode_side==(fold+a)%4 and j==0 else 'source'
                    out[phase][key].append(r)
        for phase in ('cal-heuristic','cal-variant','cold'):
            n = DESIGN['cold_contexts_per_ancestry'] if phase=='cold' else DESIGN['calibration_whole_per_ancestry']
            out[phase][key] = [contexts(seed,'p3ca-'+phase,train,1,start=j*len(train)+a)[0] for j in range(n)]
        for phase in ('primary','secondary'):
            out[phase][key] = contexts(seed,'p3ca-'+phase,dev,DESIGN[phase+'_contexts_per_ancestry'],start=4*a*len(dev))
    all_rows = [r for group in out.values() for rows in group.values() for r in rows]
    require(len(all_rows)==len({r['context_id'] for r in all_rows})==len({tuple(r['seed']) for r in all_rows}),
            'Joint value context or constructor reuse')
    for table in out.values():
        for rows in table.values():
            # Branch stages and calibration each contain contexts from several local enumerators.
            for i,r in enumerate(rows):
                r['id'] = i
    return {'rows':out,'fold_families':by_fold}


def forecast(timing):
    """Forecast both remaining v3 jobs, including the second opponent and cold replay."""
    c = timing['counts']; s = timing['seconds']
    sources = max(.70,s['source']/c['source'])
    branch = max(.42,s['branch']/c['branch'])
    live = max(.72,*[s[k]/c[k] for k in ('cal-heuristic','cal-variant')])
    # Rates include block serialization, actor/decision verification and corrections.
    fit_wall = math.ceil(1.60*(132*sources+2112*branch+12*live)+max(180,4*s['fitting']))
    play_wall = math.ceil(1.60*(576+192+12)*live+180)
    return {'calibration_seconds':CAL_WALL, 'fit_seconds':fit_wall,'play_seconds':play_wall,
            'passive_audit_seconds':AUDIT_WALL,'total_seconds':CAL_WALL+fit_wall+play_wall+AUDIT_WALL,
            'source_seconds_per_game':sources,'branch_seconds_per_game':branch,'live_seconds_per_game':live}


def limits(stage,estimate):
    wall = CAL_WALL if stage=='calibration' else estimate[stage+'_seconds']
    return {'wall_seconds':wall,'cpu_seconds':2*wall,'rss_bytes':MIN_AVAILABLE,
            'output_bytes':(256 if stage=='calibration' else 1024)*2**20}


def prior(path,stage):
    m = archive.manifest(path)
    p = archive.manifest(archive.checked(m['plan']))
    require(m['schema']==f'p3ca-joint-value-{stage}-result-v1' and p['design']==DESIGN
            and m['final_family_games']==0, 'Wrong joint value predecessor stage')
    source_guard(p)
    receipt = capture_receipt(Path(p['out']),p)
    return m,p,receipt


def prepare(out,stage,calibration=None,fitted=None):
    parent,_,proposal,_ = assets(); ck = checkpoint_bindings(parent)
    cal,trained,estimate = None,None,None
    if stage!='calibration':
        m,p,receipt = prior(calibration,'calibration')
        require(p['checkpoints']==ck,'Calibration used different parents')
        timing = archive.strict_json(archive.checked(m['artifacts']['calibration-timing.json']))
        estimate = forecast(timing)
        cal = {'release':binding(calibration),'capture':receipt,'timing':timing}
    if stage=='play':
        m,p,receipt = prior(fitted,'fit')
        require(p['checkpoints']==ck and p['calibration']==cal and p['forecast']==estimate, 'Fit/cold budget differs from calibration')
        trained = {'release':binding(fitted),'capture':receipt,'rule':m['rule']}
    out = fresh_output(out)
    basis = out/'basis'; basis.mkdir(parents=True)
    write_json(basis/'schedule.json',context_schedule(proposal,parent['design']['training_seeds']))
    host, reviewed_sources = reviewed_host()
    names = import_closure(ROOT,{CLI.relative_to(ROOT).as_posix(),'tests/selfplay/test_joint_value_study.py'})
    sources = parent['sources'] | reviewed_sources | {n:file_hash(ROOT/n) for n in names}
    return seal(basis,{'schema':'p3ca-joint-value-plan-v1','out':str(out),'stage':stage,'format_id':REGULATION.doubles_format,
        'runtime':runtime_fingerprint(parent['design']),'checkpoints':ck,'design':DESIGN,'held_fixture':fixture_pin(),
        'sources':sources,'source_digest':digest(sources),'host_package':host,'minimum_available_bytes':MIN_AVAILABLE,
        'caps':limits(stage,estimate),'forecast':estimate,'calibration':cal,'fit':trained,'maximum_logical_seconds':TOTAL_WALL,
        'launchable':estimate is None or estimate['total_seconds']<TOTAL_WALL,'final_family_games':0})


def load_plan(path,sha):
    p = archive.manifest(pinned(path,sha)); out = Path(p['out'])
    require(path==out/'basis/run-manifest.json' and out.is_relative_to(ROOT/'tmp')
            and p['schema']=='p3ca-joint-value-plan-v1' and p['format_id']==REGULATION.doubles_format
            and p['stage'] in ('calibration','fit','play') and p['design']==DESIGN
            and p['host_package']==reviewed_host()[0] and p['held_fixture']==fixture_pin()
            and p['caps']==limits(p['stage'],p['forecast']), 'Joint value basis drift')
    source_guard(p)
    return p,out


def verify_fork_parity(raw,cached):
    # Leaf scores are scaled by one half from the model's value range.
    require(len(raw)==len(cached) and all(
        {k:v for k,v in a.items() if k!='leaf_score'}=={k:v for k,v in b.items() if k!='leaf_score'}
        and abs(a['leaf_score']-b['leaf_score'])<=2.5e-4 for a,b in zip(raw,cached,strict=True)),
        'Raw/cached joint value branch mismatch')


def source_panel(folder,work,pin,corpora,model,rows,seed,dex,deadline,*,parity=False):
    folder.mkdir(parents=True)
    (folder/'source').mkdir()
    (folder/'branches').mkdir()
    roots,receipts = [],[]
    started = time.perf_counter()
    with TacticalPool(work,pin,corpora,purpose='train') as pool:
        for i in range(0,len(rows),CHUNK):
            found,_ = source_block(folder/'source'/f'games-{i:04}',pool,model,rows[i:i+CHUNK],seed,dex,deadline)
            roots.extend(found)
    source_seconds = time.perf_counter()-started; started = time.perf_counter()
    scheduled = branch_rows(roots)
    require(scheduled,'No simultaneous training roots in the scheduled ancestry')
    write_json(folder/'branch-schedule.json',scheduled)
    with TacticalPool(work,pin,corpora,purpose='train') as pool:
        for i in range(0,len(scheduled),CHUNK):
            part = scheduled[i:i+CHUNK]
            receipts.extend(fork_block(folder/'branches'/f'games-{i:04}',pool,model,part,roots,dex,deadline))
    if parity:
        with TacticalPool(work,pin,corpora,purpose='train',optimized=False) as pool:
            parity_receipts = fork_block(folder/'raw-parity',pool,model,scheduled[:2],roots,dex,deadline)
        verify_fork_parity(parity_receipts,receipts[:2])
    branch_seconds = time.perf_counter()-started
    write_json(folder/'roots.json',roots); write_json(folder/'branches.json',receipts)
    print(f'ancestry={seed} source={len(rows)} roots={len(roots)} branches={len(receipts)} seconds={source_seconds+branch_seconds:.2f}',flush=True)
    return roots,receipts,source_seconds,branch_seconds


def live_panel(folder,work,pin,corpora,model,rows,seed,dex,head,opponent,purpose,deadline,*,sampling=False):
    folder.mkdir(parents=True)
    begin = time.perf_counter()
    scheduled = live_rows(rows,opponent)
    write_json(folder/'schedule.json',scheduled)
    pairs,traces,refs = [],[],[]
    with TacticalPool(work,pin,corpora,purpose=purpose) as pool:
        for i in range(0,len(scheduled),CHUNK):
            p,t,index = live_block(folder/f'games-{i:04}',pool,model,scheduled[i:i+CHUNK],seed,dex,head,deadline)
            pairs.extend(p); traces.extend(t); refs.extend(index)
        if sampling:
            baseline = scheduled[:4:2]
            control = folder/'ordinary-sampler'; control.mkdir()
            batch,games,_ = collect(control,pool,{'learner':model},baseline,dex,deadline)
            index,_ = store_games(control,batch,games)
            require([r['semantic_sha256'] for r in index]==[r['semantic_sha256'] for r in refs[:4:2]],
                    'Normal joint value entry point changed ordinary sampling')
            write_json(control/'corrections.json',audit_corrections(work,purpose,baseline,games))
    write_json(folder/'paired.json',pairs)
    signature = {'semantic':[r['semantic_sha256'] for r in refs],
                 'decisions':digest([{k:v for k,v in t.items() if k!='rule_ns'} for t in traces])}
    write_json(folder/'application.json',signature)
    seconds = time.perf_counter()-begin
    print(f'{folder.parent.name} ancestry={seed} games={len(scheduled)} seconds={seconds:.2f}',flush=True)
    return pairs,traces,seconds,signature


def fit_head(folder,roots,receipts,training_pins,plan_pin):
    labeled = attach_returns(roots,receipts)
    report,rows = training_report(labeled)
    head = fit(labeled)
    folder.mkdir()
    write_json(folder/'scorer.json',head)
    write_json(folder/'held-family.json',report)
    write_json(folder/'held-family-rows.json',rows)
    write_json(folder/'labeled.json',labeled)
    return seal(folder,{'schema':'p3ca-frozen-joint-value-v1','plan':plan_pin,'training_pins':training_pins,
                        'development_inputs':0,'scope':FEATURE_SCHEMA})


def restored_head(path):
    manifest = archive.manifest(path)
    require(manifest['schema']=='p3ca-frozen-joint-value-v1' and manifest['development_inputs']==0
            and manifest['scope']==FEATURE_SCHEMA, 'Wrong saved joint value model')
    return archive.strict_json(archive.checked(manifest['artifacts']['scorer.json']))


def completed_training(release):
    roots,cells,pins = [],[],[]
    for k,p in sorted(release['artifacts'].items()):
        if k.startswith('train/') and k.count('/')==2 and k.endswith('/roots.json'):
            roots.extend(archive.strict_json(archive.checked(p))); pins.append(p)
        if k.startswith('train/') and k.count('/')==2 and k.endswith('/branches.json'):
            cells.extend(archive.strict_json(archive.checked(p))); pins.append(p)
    return roots,cells,pins


def load_dependencies(plan,stage):
    route = plan[stage]
    m,p,r = prior(archive.checked(route['release']),stage)
    require(r==route['capture'] and p['checkpoints']==plan['checkpoints'],'Joint value predecessor receipt drift')
    return m


def execute(path,plan,root):
    started = time.perf_counter(); deadline = started+plan['caps']['wall_seconds']-40
    parent,accepted,proposal,corpora = assets(open_corpora=True)
    require(checkpoint_bindings(parent)==plan['checkpoints'] and runtime_fingerprint(parent['design'])==plan['runtime'],
            'Joint value ancestry/runtime changed')
    stage = plan['stage']; seeds = parent['design']['training_seeds']
    wanted = context_schedule(proposal,seeds)
    require(wanted==archive.strict_json(archive.checked(plan['artifacts']['schedule.json'])), 'Joint value episode schedule drift')
    batch_rows = wanted['rows']; work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    dex = archive.strict_json(archive.checked(work['dex'])); pin = binding(path)
    out = root/'results'; out.mkdir()
    counts = Counter(); clock = Counter(); rule_pin = None; decision = stage
    if stage!='play':
        calibration = stage=='calibration'
        roots,cells,inputs = ([],[],[]) if calibration else completed_training(load_dependencies(plan,'calibration'))
        phase = 'calibration' if calibration else 'source'
        if calibration:
            f,b,c = load_fixture(plan['held_fixture'])
            raw,x = correction_prefix(f,b,c,optimized=False); cached,y = correction_prefix(f,b,c,optimized=True)
            require(raw==cached==f and x==y,'Joint value held-choice fixture changed')
            write_json(out/'held-correction.json',x | {'partial_runs':2})
        for key,rows in batch_rows[phase].items():
            folder = out/'train'/key
            r,s,root_s,branch_s = with_ancestry(parent,accepted,int(key),lambda m:
                source_panel(folder,work,pin,corpora,m,rows,int(key),dex,deadline,parity=calibration))
            roots.extend(r); cells.extend(s)
            inputs.extend(binding(folder/f) for f in ('branches.json','roots.json'))
            counts['source'] += len(rows); counts['branch'] += len(s); counts['roots'] += len(r)
            clock['source'] += root_s; clock['branch'] += branch_s
        require(len(roots)==len({r['case_id'] for r in roots})<=144 and len({r['seed'] for r in roots})==3,
                'Joint value source-game grouping changed')
        begin = time.perf_counter()
        head_path = fit_head(out/'rule',roots,cells,inputs,pin); head = restored_head(head_path)
        clock['fitting'] = time.perf_counter()-begin
        rule_pin = binding(head_path)
        if calibration:
            counts['raw_branch_comparisons'] = 6
            for phase,opponent in [('cal-heuristic','heuristic'),('cal-variant','variant')]:
                for key,rows in batch_rows[phase].items():
                    p,_,seconds,_ = with_ancestry(parent,accepted,int(key),lambda m:
                        live_panel(out/phase/key,work,pin,corpora,m,rows,int(key),dex,head,opponent,'train',deadline,
                                   sampling=phase=='cal-heuristic'))
                    counts[phase] += 2*len(p); clock[phase] += seconds
            counts['ordinary_sampler_controls'] = 6
            write_json(out/'calibration-timing.json',{'counts':dict(counts),'seconds':dict(clock),
                       'forecast_inputs':'Full source, fork, fit, two opponent modes, native actor audit and serialization'})
        else:
            for key,rows in batch_rows['cold'].items():
                p,_,seconds,_ = with_ancestry(parent,accepted,int(key),lambda m:
                    live_panel(out/'cold'/key,work,pin,corpora,m,rows,int(key),dex,head,'heuristic','train',deadline))
                counts['cold'] += 2*len(p); clock['cold'] += seconds
    else:
        frozen = load_dependencies(plan,'fit')
        require(frozen['rule']==plan['fit']['rule'],'Different action value fit')
        rule_pin = frozen['rule']; head = restored_head(archive.checked(rule_pin))
        for key,rows in batch_rows['cold'].items():
            pairs,_,seconds,app = with_ancestry(parent,accepted,int(key),lambda m:
                live_panel(out/'cold'/key,work,pin,corpora,m,rows,int(key),dex,head,'heuristic','train',deadline))
            expected = archive.strict_json(archive.checked(frozen['artifacts'][f'cold/{key}/application.json']))
            require(app==expected,'Cold restore changed the normal entry point behavior')
            counts['cold'] += 2*len(pairs); clock['cold'] += seconds
        live = {}
        for phase,opponent in [('primary','heuristic'),('secondary','variant')]:
            if phase=='secondary' and not live['primary']['pass']:
                break
            combined,traces = [],[]
            for key,rows in batch_rows[phase].items():
                pairs,t,seconds,_ = with_ancestry(parent,accepted,int(key),lambda m:
                    live_panel(out/phase/key,work,pin,corpora,m,rows,int(key),dex,head,opponent,'development',deadline))
                counts[phase] += 2*len(pairs); clock[phase] += seconds
                combined.extend(pairs); traces.extend(t)
            require(len(combined)==3*DESIGN[phase+'_contexts_per_ancestry'],'Joint value dropped an actual-play context')
            live[phase] = play_report(combined,traces,DESIGN[phase])
        decision = 'advance' if live.get('secondary',{}).get('pass',False) else 'stop'
        write_json(out/'summary.json',{'comparisons':live,'decision':decision,'frozen_scorer':rule_pin,'cold_recovered_games':counts['cold']})
    source_guard(plan)
    return seal(out,{'schema':f'p3ca-joint-value-{stage}-result-v1','plan':pin,'decision':decision,'rule':rule_pin,
                    'counts':dict(counts),'phase_seconds':dict(clock),'elapsed_seconds':time.perf_counter()-started,
                    'final_family_games':0,'ppo_steps':0,'gpu':gpu_memory('cuda')})


def rebuild_sources(folder,rows,seed,pool,dex,config,version):
    observed,measurements = [],[]
    features = CandidateFeatures(dex,config)
    for i in range(0,len(rows),CHUNK):
        p = folder/'source'/f'games-{i:04}'; part = rows[i:i+CHUNK]
        games,indexed,clock = read_block(p,part,version)
        roots,actors,skipped = roots_from_games(p,part,games,indexed,pool,seed,dex)
        saved = archive.strict_json(p/'roots.json')
        require(skipped==clock['skipped_contexts'] and all(0<=e<=5e-4 for e in clock['sample_error'].values()),
                'Source-root sampling receipts changed')
        for c,a,r in zip(roots,actors,saved,strict=True):
            logs = r['root_policy_logp']
            require(abs(sum(math.exp(x) for x in logs)-1.)<1e-4,'Rebuilt root log probabilities are not normalized')
            observed.append(c | {'root_policy_logp':logs,'menu':features.menu(a,c['parent'],logs)})
        require(observed[-len(saved):]==saved if saved else not roots,'Stored candidate menu drift')
        measurements.append(clock)
    require(observed==archive.strict_json(folder/'roots.json'),'Saved joint value roots changed')
    return observed,measurements


def rebuild_forks(folder,roots,version,parity):
    rows = branch_rows(roots)
    require(rows==archive.strict_json(folder/'branch-schedule.json'),'Joint value branch schedule changed')
    rebuilt,measurements = [],[]

    def block(p,part):
        games,index,timer = read_block(p,part,version)
        saved = archive.strict_json(p/'branches.json')
        events = {r['id']:{k:c[k] for k in ('event','prefix_boundaries')} for r,c in zip(part,saved,strict=True)}
        require(branch_records(part,games,index,roots,events)==saved,'Joint value stored branch outcome changed')
        measurements.append(timer)
        return saved

    for i in range(0,len(rows),CHUNK):
        rebuilt.extend(block(folder/'branches'/f'games-{i:04}',rows[i:i+CHUNK]))
    if parity:
        verify_fork_parity(block(folder/'raw-parity',rows[:2]),rebuilt[:2])
    require(rebuilt==archive.strict_json(folder/'branches.json'),'Saved branch root ledger changed')
    return rebuilt,measurements


def rebuild_applications(folder,rows,opponent,purpose,seed,pool,dex,config,version,head,*,sampling=False):
    sched = live_rows(rows,opponent)
    require(sched==archive.strict_json(folder/'schedule.json'),'Joint value actual schedule drift')
    pairs,traces,indices,measurements = [],[],[],[]
    for i in range(0,len(sched),CHUNK):
        p = folder/f'games-{i:04}'; part = sched[i:i+CHUNK]
        games,index,clock = read_block(p,part,version)
        trace = archive.strict_json(p/'traces.json')
        receipts,_ = game_records(part,games,trace,dex,config,head)
        results = pair_records(part,games,receipts,index,seed,pool['selected'][purpose],pool)
        require(results==archive.strict_json(p/'pairs.json') and 0<=clock['sample_error']<=5e-4,
                'Joint value actual choices or score changed')
        pairs.extend(results); traces.extend(trace); indices.extend(index); measurements.append(clock)
    app = {'semantic':[r['semantic_sha256'] for r in indices],
           'decisions':digest([{k:v for k,v in t.items() if k!='rule_ns'} for t in traces])}
    if sampling:
        _,control = raw_games(folder/'ordinary-sampler',sched[:4:2])
        require([r['semantic_sha256'] for r in control]==[r['semantic_sha256'] for r in indices[:4:2]],'Ordinary sampler parity drift')
    require(pairs==archive.strict_json(folder/'paired.json') and app==archive.strict_json(folder/'application.json'),
            'Joint value applications did not reconcile')
    return pairs,traces,app,measurements


def audit(play_root,out):
    started = time.perf_counter()
    play_path = play_root/'results/run-manifest.json'; play,pp,play_process = prior(play_path,'play')
    fit_path = archive.checked(pp['fit']['release']); trained,fp,fit_process = prior(fit_path,'fit')
    cal_path = archive.checked(pp['calibration']['release']); cal,cp,cal_process = prior(cal_path,'calibration')
    require(pp['checkpoints']==fp['checkpoints']==cp['checkpoints'] and pp['calibration']==fp['calibration']
            and pp['forecast']==fp['forecast']==forecast(pp['calibration']['timing']) and pp['forecast']['total_seconds']<TOTAL_WALL
            and pp['calibration']['capture']==cal_process and pp['fit']['capture']==fit_process
            and all(m['ppo_steps']==0 for m in (cal,trained,play)), 'Joint value lineage or compute forecast changed')
    parent,_,proposal,_ = assets()
    require(checkpoint_bindings(parent)==pp['checkpoints'],'Joint value audit ancestors changed')
    wanted = context_schedule(proposal,parent['design']['training_seeds'])
    require(all(archive.strict_json(archive.checked(p['artifacts']['schedule.json']))==wanted for p in (cp,fp,pp)),
            'Joint value audit schedule changed')
    pool = proposal['pool']; rows = wanted['rows']; dex = archive.strict_json(archive.checked(proposal['dex']))
    config = parent['learner']['model'] | {'public_dex_codec':codec(dex)}
    versions = {k:archive.envelope(archive.checked(p))['versions']['learner'] for k,p in pp['checkpoints'].items()}
    roots,records,inputs,timings = [],[],[],[]
    counts = Counter(); heads = {}
    for phase,m,plan in [('calibration',cal,cp),('fit',trained,fp)]:
        stage = Path(plan['out'])/'results'; is_cal = phase=='calibration'
        part = rows['calibration' if is_cal else 'source']
        for k,r in part.items():
            folder = stage/'train'/k
            found,t = rebuild_sources(folder,r,int(k),pool,dex,config,versions[k])
            cells,b = rebuild_forks(folder,found,versions[k],is_cal)
            roots.extend(found); records.extend(cells); timings.extend(t+b)
            inputs.extend(binding(folder/name) for name in ('branches.json','roots.json'))
            counts[phase+'_source'] += len(r); counts[phase+'_branch'] += len(cells)
        labeled = attach_returns(roots,records)
        train_report,out_of_fold = training_report(labeled)
        head_path = archive.checked(m['rule']); model = archive.manifest(head_path)
        require(model['training_pins']==inputs and model['plan']==m['plan'] and restored_head(head_path)==fit(labeled)
                and archive.strict_json(stage/'rule/labeled.json')==labeled
                and archive.strict_json(stage/'rule/held-family.json')==json.loads(json.dumps(train_report,allow_nan=False))
                and archive.strict_json(stage/'rule/held-family-rows.json')==out_of_fold,'Learned joint value scorer did not reproduce')
        require(counts[phase+'_source']==m['counts']['source'] and counts[phase+'_branch']==m['counts']['branch'],
                'Joint value training count mismatch')
        heads[phase] = restored_head(head_path)
    held = archive.strict_json(Path(cp['out'])/'results/held-correction.json')
    require(held['partial_runs']==2 and held['held_choice']==held['committed_event']['decisions'][1-held['rejected_side']],
            'Held-choice evidence changed')
    for phase,opp in [('cal-heuristic','heuristic'),('cal-variant','variant')]:
        for k,r in rows[phase].items():
            pairs,_,_,t = rebuild_applications(Path(cp['out'])/'results'/phase/k,r,opp,'train',int(k),pool,dex,config,
                                               versions[k],heads['calibration'],sampling=phase=='cal-heuristic')
            timings.extend(t); counts[phase] += 2*len(pairs)
    counts.update(raw_branch_comparisons=6,ordinary_sampler_controls=6)
    head = heads['fit']
    for k,r in rows['cold'].items():
        applications = []
        for name,plan in [('fit',fp),('play',pp)]:
            pairs,_,act,t = rebuild_applications(Path(plan['out'])/'results/cold'/k,r,'heuristic','train',int(k),pool,dex,
                                                  config,versions[k],head)
            applications.append(act); counts[name+'_cold'] += 2*len(pairs); timings.extend(t)
        require(applications[0]==applications[1],'Cold recovered joint value policies drifted')
    live = {}
    require(play['rule']==trained['rule']==pp['fit']['rule'],'Actual play loaded different value coefficients')
    for phase,opp in [('primary','heuristic'),('secondary','variant')]:
        if phase=='secondary' and not live['primary']['pass']:
            break
        games,decisions = [],[]
        for k,r in rows[phase].items():
            p,t,_,ms = rebuild_applications(play_root/'results'/phase/k,r,opp,'development',int(k),pool,dex,config,versions[k],head)
            games.extend(p); decisions.extend(t); timings.extend(ms)
        counts[phase] = len(games)*2
        live[phase] = play_report(games,decisions,DESIGN[phase])
    decision = 'advance' if live.get('secondary',{}).get('pass',False) else 'stop'
    report = {'comparisons':live,'decision':decision,'frozen_scorer':play['rule'],'cold_recovered_games':counts['play_cold']}
    require(json.loads(json.dumps(report,allow_nan=False))==archive.strict_json(play_root/'results/summary.json')
            and decision==play['decision'] and all(counts[k]==play['counts'].get(k,0) for k in ('primary','secondary')),
            'Joint value effect or final scope drift')
    out = fresh_output(out); out.mkdir()
    write_json(out/'measurements.json',{'processes':{'calibration':cal_process,'fit':fit_process,'play':play_process},
        'games':dict(counts),'passive_wall_seconds':time.perf_counter()-started,
        'correction_games':sum(t['corrections']['games'] for t in timings),
        'maximum_live_behavior_error':max(t['sample_error'] for t in timings if isinstance(t.get('sample_error'),float)),
        'head_recovered_and_replayed':True})
    return seal(out,{'schema':'p3ca-joint-value-passive-audit-v1','calibration':binding(cal_path),'fit':binding(fit_path),
        'play':binding(play_path),'decision':decision,'new_games':0,'new_optimizer_steps':0,'final_family_games':0})


def _relative(value,root):
    if isinstance(value,dict):
        return {k:_relative(v,root) for k,v in value.items()}
    if isinstance(value,list):
        return [_relative(v,root) for v in value]
    if isinstance(value,str) and value.startswith(root):
        return '<results>'+value[len(root):].replace(chr(92),'/')
    return value


def v1_first_change(change):
    """Express a sealed v1 receipt in the repaired schema. v1 accepted only unheld first overrides."""
    if change is None:
        return None
    return {k:v for k,v in change.items() if k!='boundary'} | {
        'comparison':PAIR_COMPARISON,'attempt_boundary':change['boundary'],'credited_boundary':change['boundary']}


def comparable(name,value):
    """Drop wall-clock fields and keep each artifact's reproducible content."""
    base = name.rsplit('/',1)[-1]
    if base=='measurement.json':
        return {k:value.get(k) for k in ('skipped_contexts','corrections','sample_error')}
    if base=='calibration-timing.json':
        return value['counts']
    if base=='traces.json':
        return [{k:v for k,v in t.items() if k!='rule_ns'} for t in value]
    if name=='rule/run-manifest.json':
        return {k:value[k] for k in ('schema','development_inputs','scope')} | {'artifacts':sorted(value['artifacts'])}
    return value


def reconcile(calibration,sealed,out):
    """Passively compare a repaired calibration with the sealed pre-repair run of the same schedule."""
    new,plan,receipt = prior(calibration,'calibration')
    old = archive.manifest(sealed); old_plan = archive.manifest(archive.checked(old['plan']))
    require(old['schema']==new['schema'] and old_plan['stage']=='calibration' and 'pair_comparison' not in old_plan['design']
            and old_plan['design']=={k:v for k,v in DESIGN.items() if k!='pair_comparison'}
            and all(old_plan[k]==plan[k] for k in ('checkpoints','runtime','held_fixture','format_id')),
            'Calibrations are not comparable')
    roots = [str(Path(p).resolve().parent) for p in (calibration,sealed)]
    names = sorted(new['artifacts'])
    require(names==sorted(old['artifacts']),'Calibration artifact sets differ')
    kinds,mismatched,changes = Counter(),[],Counter()
    for name in names:
        x,y = (archive.checked(m['artifacts'][name]) for m in (new,old))
        if name.endswith('.json.gz') or name.endswith('/games.json'):
            kinds['bytes'] += 1
            same = file_hash(x)==file_hash(y)
        else:
            u,v = (comparable(name,_relative(archive.strict_json(p),r)) for p,r in zip((x,y),roots))
            if name.rsplit('/',1)[-1] in ('pairs.json','paired.json'):
                v = [p | {'first_change':v1_first_change(p['first_change'])} for p in v]
                if name.endswith('/paired.json'):
                    changes['first_changes'] += sum(p['first_change'] is not None for p in u)
                    changes['held_first_changes'] += sum(p['first_change'] is not None and
                        p['first_change']['credited_boundary']>p['first_change']['attempt_boundary'] for p in u)
            kinds['json'] += 1
            same = u==v
        if not same:
            mismatched.append(name)
    require(not mismatched,'Repaired calibration differs from the sealed run: '+', '.join(mismatched[:10]))
    require(all(new[k]==old[k] for k in ('counts','decision','final_family_games','ppo_steps')),'Calibration scope changed')
    changed = sorted(n for n in set(plan['sources'])|set(old_plan['sources'])
                     if plan['sources'].get(n)!=old_plan['sources'].get(n))
    out = fresh_output(out); out.mkdir(parents=True)
    write_json(out/'comparison.json',{'artifacts':dict(kinds),'pairs':dict(changes),'changed_sources':changed})
    return seal(out,{'schema':'p3ca-held-choice-reconciliation-v1','calibration':binding(Path(calibration)),
        'sealed':binding(Path(sealed)),'capture':receipt,'pair_comparison':PAIR_COMPARISON,'compared_artifacts':len(names),
        'new_games':0,'new_optimizer_steps':0,'final_family_games':0})
