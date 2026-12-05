"""Audited P3BZ training-fork and actual-play study."""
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
from .defensive_pilot_host import verify_capture
from .defensive_pilot_plan import reviewed_host
from .diverse_design import contexts, runtime_fingerprint
from .experiment_storage import checked_index, read_batch
from .joint_target_rollouts import (audit_live_games, branch_block, branch_model_preferences, branch_receipts,
                                    branch_rows, live_block, live_rows, scan_panel, verify_pairs)
from .joint_target_statistics import play_results, training_results
from .joint_targeting import KO_BONUS, THRESHOLDS
from .preview_study import GPU_CAP, MIN_AVAILABLE, assets, checkpoint_bindings, with_ancestry
from .protect_branches import pinned
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .tactical_corrections import validate_corrections
from .tactical_protocol import TacticalPool
from .validation_sources import import_closure


CLI = ROOT/'scripts/selfplay_joint_target_study.py'
P3BY_AUDIT = ROOT/'tmp/selfplay-p3by-audit-01/run-manifest.json'
P3BY_AUDIT_SHA = 'c3ae85b2a6a59ac62047506fb22c5317ef16cf547c964d0314a1cae263c9eb77'
CALIBRATION_WALL = 720
AUDIT_ALLOWANCE = 240
LOGICAL_WALL = 7200
CHUNK = 32
DESIGN = {'train_forks_per_episode':1,'calibration_forks_per_ancestry':2,'calibration_contexts_per_opponent_ancestry':4,
          'primary_contexts_per_ancestry':96,'secondary_contexts_per_ancestry':32,'max_commands':3,'continuation_streams':2,
          'first_command':'Original archived heuristic action', 'additional_commands':'P3BX ranked actor-only support',
          'threshold_grid':list(THRESHOLDS),'ko_bonus':KO_BONUS,'minimum_training_fires':10,
          'primary_opponent':'heuristic','conditional_opponent':'variant','chunk':CHUNK,
          'gates':{'minimum_score_gain':.05,'lower95':0.,'ancestry_floor':-.05,'positive_ancestries':2,
                   'minimum_changed_contexts':32,'eligible_p95_ms':5.},
          'secondary_gates':{'minimum_score_gain':.02,'lower95':-.05,'ancestry_floor':-.05,'positive_ancestries':2,
                             'minimum_changed_contexts':12,'eligible_p95_ms':5.}}


def owned_args(path, sha):
    return [sys.executable,'-u',str(CLI),'_worker','--plan',str(path),'--sha256',sha]


def capture_receipt(root, plan):
    folder = root/'capture'; p = root/'basis/run-manifest.json'
    return verify_capture(folder, archive.strict_json(folder/'command.json'), [root], owned_args(p,file_hash(p)),plan['caps'])


def schedule(proposal, seeds):
    train, dev = [proposal['pool']['selected'][k] for k in ('train','development')]
    pools = {'calibration-heuristic':train,'calibration-variant':train,'primary':dev,'secondary':dev}
    schedule = {p:{} for p in pools}
    for a, seed in enumerate(seeds):
        for phase, ids in pools.items():
            if phase.startswith('calibration'):
                rows = [contexts(seed,'p3bz-'+phase,ids,1,start=i*len(ids)+a)[0] for i in range(4)]
            else:
                n = DESIGN[phase+'_contexts_per_ancestry']
                rows = contexts(seed,'p3bz-'+phase,ids,n,start=4*a*len(ids))
            schedule[phase][str(seed)] = rows
    rows = [r for p in schedule.values() for rs in p.values() for r in rs]
    require(len(rows)==len({r['context_id'] for r in rows})==len({tuple(r['seed']) for r in rows})
            and len(train)==32 and len(dev)==8 and len(seeds)==3, 'Non-disjoint targeting contexts')
    return schedule


def phase_cases(cases, seeds, calibration):
    take = DESIGN['calibration_forks_per_ancestry']
    groups = {str(s):[c for c in cases if c['seed']==s] for s in seeds}
    return {s:(cs[:take] if calibration else cs[take:]) for s,cs in groups.items()}


def budget(cases, seeds, cal=None):
    n = len(seeds)
    remaining = sum(len(branch_rows(cs)) for cs in phase_cases(cases,seeds,False).values())
    whole = 2*n*(DESIGN['primary_contexts_per_ancestry']+DESIGN['secondary_contexts_per_ancestry'])
    if cal is None:
        return {'wall_seconds':CALIBRATION_WALL,'cpu_seconds':2*CALIBRATION_WALL,'rss_bytes':MIN_AVAILABLE,'output_bytes':256*2**20}
    rate_branch = max(.40,cal['branch_seconds']/cal['training_branches'])
    rate_live = max(.70,*[p['wall_seconds']/p['games'] for p in cal['actual_calibration'].values()])
    seconds = math.ceil(1.7*(remaining*rate_branch+whole*rate_live)+AUDIT_ALLOWANCE)
    require(CALIBRATION_WALL+seconds+AUDIT_ALLOWANCE<LOGICAL_WALL,
            f'Calibrated P3BZ envelope needs approval: {CALIBRATION_WALL+seconds+AUDIT_ALLOWANCE}s')
    return {'wall_seconds':seconds,'cpu_seconds':2*seconds,'rss_bytes':MIN_AVAILABLE,'output_bytes':1024*2**20}


def training_basis(proposal, dex):
    audit = archive.manifest(pinned(P3BY_AUDIT,P3BY_AUDIT_SHA))
    require(audit['decision']=='stop' and audit['new_games']==0 and audit['final_family_games']==0, 'P3BY closeout drift')
    paths = [archive.checked(audit[k]) for k in ('calibration','study')]
    cases, availability = [], []
    for path in paths:
        found, totals = scan_panel(path,proposal,dex)
        cases.extend(found); availability.extend(totals)
    cases.sort(key=lambda c:(c['seed'],c['case_id']))
    availability.sort(key=lambda c:(c['ancestry'],c['context_id']))
    require(len(availability)==len({r['context_id'] for r in availability})==93
            and len({c['case_id'] for c in cases})==len(cases)
            and all(n>=20 for n in Counter(c['seed'] for c in cases).values()), 'Missing targeting training coverage')
    return cases, availability, [binding(p) for p in paths]


def prepare(out, stage, calibration=None):
    parent, _, proposal, _ = assets()
    seeds = parent['design']['training_seeds']; ck = checkpoint_bindings(parent)
    cal = None
    if stage=='calibration':
        dex = archive.strict_json(archive.checked(proposal['dex']))
        cases, availability, sources = training_basis(proposal,dex)
    else:
        release = archive.manifest(calibration)
        cal_basis = archive.manifest(archive.checked(release['plan']))
        require(release['schema']=='p3bz-target-calibration-result-v1' and cal_basis['design']==DESIGN
                and cal_basis['checkpoints']==ck and release['final_family_games']==0, 'Invalid targeting calibration')
        source_guard(cal_basis)
        cases = archive.strict_json(archive.checked(cal_basis['artifacts']['roots.json']))
        availability = archive.strict_json(archive.checked(cal_basis['artifacts']['availability.json']))
        sources = cal_basis['training_sources']
        cal = {'release':binding(calibration), 'process':capture_receipt(Path(cal_basis['out']),cal_basis),
               **{k:release[k] for k in ('branch_seconds','training_branches','actual_calibration')}}
    out = fresh_output(out)
    limits = budget(cases,seeds,cal)
    basis = out/'basis'; basis.mkdir(parents=True)
    write_json(basis/'roots.json',cases)
    write_json(basis/'availability.json',availability)
    write_json(basis/'schedule.json',schedule(proposal,seeds))
    host, host_sources = reviewed_host()
    names = import_closure(ROOT,{CLI.relative_to(ROOT).as_posix(),'tests/selfplay/test_joint_target_study.py'})
    source_map = parent['sources'] | host_sources | {name:file_hash(ROOT/name) for name in names}
    return seal(basis, {'schema':'p3bz-target-plan-v1','stage':stage,'out':str(out),'format_id':REGULATION.doubles_format,
        'design':DESIGN,'checkpoints':ck,'training_sources':sources,'calibration':cal,'host_package':host,
        'runtime':runtime_fingerprint(parent['design']),'held_fixture':fixture_pin(),'sources':source_map,
        'source_digest':digest(source_map),'caps':limits,'minimum_available_bytes':MIN_AVAILABLE,'gpu_cap':GPU_CAP,
        'logical_wall_seconds':LOGICAL_WALL,'audit_allowance_seconds':AUDIT_ALLOWANCE,
        'train_forks':len(cases),'scheduled_branch_games':len(branch_rows(cases)),
        'scheduled_primary_games':2*len(seeds)*DESIGN['primary_contexts_per_ancestry'],
        'conditional_secondary_games':2*len(seeds)*DESIGN['secondary_contexts_per_ancestry'],'final_family_games':0})


def load_plan(path,sha):
    p = archive.manifest(pinned(path,sha))
    root = Path(p['out'])
    require(path==root/'basis/run-manifest.json' and root.is_relative_to(ROOT/'tmp')
            and p['schema']=='p3bz-target-plan-v1' and p['format_id']==REGULATION.doubles_format
            and p['host_package']==reviewed_host()[0] and p['stage'] in ('calibration','study')
            and p['design']==DESIGN and p['held_fixture']==fixture_pin(), 'Targeting plan changed')
    cases = archive.strict_json(archive.checked(p['artifacts']['roots.json']))
    require(p['caps']==budget(cases, list(map(int,p['checkpoints'])), p['calibration']), 'Targeting budget changed')
    source_guard(p)
    return p,root


def branch_panel(folder, work, pin, corpora, model, cases, dex, deadline, *, parity=False):
    start = time.perf_counter()
    folder.mkdir(parents=True)
    rows = branch_rows(cases)
    write_json(folder/'schedule.json',rows)
    decisions, pref = [], branch_model_preferences(cases,model)
    with TacticalPool(work,pin,corpora,purpose='train') as pool:
        for i in range(0,len(rows),CHUNK):
            decisions.extend(branch_block(folder/f'games-{i:04}',pool,model,rows[i:i+CHUNK],cases,dex,deadline))
    if parity:
        with TacticalPool(work,pin,corpora,purpose='train',optimized=False) as pool:
            raw = branch_block(folder/'raw-parity',pool,model,rows[:2],cases,dex,deadline)
        require(raw==decisions[:2], 'Raw/cached targeting fork parity failed')
    write_json(folder/'branches.json',decisions); write_json(folder/'preferences.json',pref)
    seconds = time.perf_counter()-start
    print(f'branch ancestry={cases[0]["seed"]} roots={len(cases)} games={len(rows)} seconds={seconds:.2f}',flush=True)
    return decisions, pref, seconds


def live_panel(folder, work, pin, corpora, model, contexts, dex, rule, deadline, purpose, opponent, seed):
    start = time.perf_counter()
    folder.mkdir(parents=True)
    rows = live_rows(contexts,opponent)
    write_json(folder/'schedule.json',rows)
    pairs,traces = [],[]
    with TacticalPool(work,pin,corpora,purpose=purpose) as pool:
        for i in range(0,len(rows),CHUNK):
            local, events = live_block(folder/f'games-{i:04}',pool,model,rows[i:i+CHUNK],dex,rule,deadline)
            pairs.extend(local); traces.extend(events)
        pairs = [p | {'seed':seed,'families':[work['pool']['teams'][pool.ids[t]]['family_id'] for t in p['teams']]} for p in pairs]
    require(len(pairs)==len(contexts), 'Lost targeting paired context')
    write_json(folder/'paired.json',pairs)
    seconds = time.perf_counter()-start
    print(f'{folder.parent.name} ancestry={seed} games={len(rows)} seconds={seconds:.2f}',flush=True)
    return pairs, traces, seconds


def calibrated_rows(plan):
    cal = plan['calibration']
    release = archive.manifest(archive.checked(cal['release']))
    basis = archive.manifest(archive.checked(release['plan']))
    require(capture_receipt(Path(basis['out']),basis)==cal['process'], 'Target calibration receipts drifted')
    branch, preferences, pins = [],[],[]
    for key in plan['checkpoints']:
        for name, group in [('branches.json',branch),('preferences.json',preferences)]:
            pin = release['artifacts'][f'branches/{key}/{name}']
            pins.append(pin); group.extend(archive.strict_json(archive.checked(pin)))
    return branch,preferences,pins


def execute(path, plan, root):
    started = time.perf_counter(); deadline = started+plan['caps']['wall_seconds']-35
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    require(checkpoint_bindings(parent)==plan['checkpoints'] and runtime_fingerprint(parent['design'])==plan['runtime'],
            'Targeted ancestry/runtime drift')
    work = proposal | {'sources':plan['sources'],'source_digest':plan['source_digest']}
    dex = archive.strict_json(archive.checked(work['dex'])); pin = binding(path)
    cases = archive.strict_json(archive.checked(plan['artifacts']['roots.json']))
    availability = archive.strict_json(archive.checked(plan['artifacts']['availability.json']))
    seeds = parent['design']['training_seeds']
    wanted = archive.strict_json(archive.checked(plan['artifacts']['schedule.json']))
    require(wanted==schedule(proposal,seeds), 'Targeting schedule drift')
    cal = plan['stage']=='calibration'
    groups = phase_cases(cases,seeds,cal)
    out = root/'results'; out.mkdir()
    branch,preferences,pins = ([],[],[]) if cal else calibrated_rows(plan)
    calibration_timing = {o:{'games':0,'wall_seconds':0.} for o in ('heuristic','variant')}
    branch_seconds = 0.
    branch_count = 0
    if cal:
        fixture,build,corpus = load_fixture(plan['held_fixture'])
        a,x = correction_prefix(fixture,build,corpus,optimized=False)
        b,y = correction_prefix(fixture,build,corpus,optimized=True)
        require(a==b==fixture and x==y, 'Targeting held-choice calibration changed')
        write_json(out/'held-correction.json',x | {'partial_runs':2})
    for key, subset in groups.items():
        def run(model):
            result = branch_panel(out/'branches'/key,work,pin,corpora,model,subset,dex,deadline,parity=cal)
            if cal:
                for opponent,timer in calibration_timing.items():
                    role = 'calibration-'+opponent
                    pairs,_,seconds = live_panel(out/role/key,work,pin,corpora,model,wanted[role][key],dex,THRESHOLDS[0],
                                                 deadline,'train',opponent,int(key))
                    timer['games'] += 2*len(pairs); timer['wall_seconds'] += seconds
            return result
        local, pref, seconds = with_ancestry(parent,accepted,int(key),run)
        branch.extend(local); preferences.extend(pref); branch_seconds += seconds; branch_count += len(local)
        pins.extend(binding(out/'branches'/key/f) for f in ('branches.json','preferences.json'))
    actual_counts = {'primary':0,'secondary':0}
    decision = 'calibrated'
    if not cal:
        labeled, training = training_results(cases,branch,preferences,availability)
        rule = training['rule']
        write_json(out/'training-contrasts.json',labeled)
        write_json(out/'training-summary.json',training)
        frozen = out/'rule'; frozen.mkdir()
        write_json(frozen/'thresholds.json',rule)
        rule_pin = binding(seal(frozen,{'schema':'p3bz-frozen-target-rule-v1','training':pins,
                                       'case_count':len(labeled),'development_inputs':0,'plan':pin}))
        rule = archive.strict_json(archive.checked(archive.manifest(archive.checked(rule_pin))['artifacts']['thresholds.json']))
        comparisons = {}
        for phase, opponent in [('primary','heuristic'),('secondary','variant')]:
            if phase=='secondary' and not comparisons['primary']['pass']:
                break
            pairs, traces = [],[]
            for key, rows in wanted[phase].items():
                p,t,_ = with_ancestry(parent,accepted,int(key),lambda model:live_panel(out/phase/key,work,pin,corpora,
                    model,rows,dex,rule,deadline,'development',opponent,int(key)))
                pairs.extend(p); traces.extend(t)
            actual_counts[phase] = len(pairs)*2
            require(actual_counts[phase]==2*len(seeds)*DESIGN[phase+'_contexts_per_ancestry'], 'Missing credited targeting battles')
            comparisons[phase] = play_results(pairs,traces,DESIGN['gates' if phase=='primary' else 'secondary_gates'])
        decision = 'advance' if comparisons.get('secondary',{}).get('pass',False) else 'stop'
        write_json(out/'summary.json', {'comparisons':comparisons,'frozen_rule':rule_pin,'decision':decision})
    source_guard(plan)
    return seal(out, {'schema':f'p3bz-target-{plan["stage"]}-result-v1','plan':pin,'decision':decision,
        'branch_seconds':branch_seconds,'training_branches':branch_count,'actual_calibration':calibration_timing,
        'actual_games':actual_counts,'raw_parity_games':2*len(seeds) if cal else 0,'final_family_games':0,
        'optimizer_steps':0,'elapsed_seconds':time.perf_counter()-started,'gpu':gpu_memory('cuda')})


def read_block(folder, rows, version):
    index = checked_index(folder/'games',rows)
    games = read_batch(folder/'games',rows,index)
    require(all(g['trajectories'][r['learner_side']][0]['policy_version']==version
                and p['behavior_version']==version for r,g,p in zip(rows,games,index,strict=True)),
            'Targeting game uses wrong frozen policy')
    measurement = archive.strict_json(folder/'measurement.json')
    require(sum(bool(validate_corrections(g)) for g in games)==measurement['corrections']['games'],
            'Saved targeting corrections changed')
    return games,index,measurement


def audit_branches(folder, cases, version, parity):
    rows = branch_rows(cases)
    require(rows==archive.strict_json(folder/'schedule.json'), 'Saved targeting branch schedule changed')
    found, timings = [],[]
    for i in range(0,len(rows),CHUNK):
        part = rows[i:i+CHUNK]; path = folder/f'games-{i:04}'
        saved = archive.strict_json(path/'branches.json')
        games,index,measurement = read_block(path,part,version)
        event = {r['id']:{k:x[k] for k in ('event','prefix_boundaries','board_after')}
                 for r,x in zip(part,saved,strict=True)}
        rebuilt = branch_receipts(part,games,index,cases,event)
        require(rebuilt==saved, 'Targeting branch receipt did not reproduce')
        found.extend(rebuilt); timings.append(measurement)
    if parity:
        path = folder/'raw-parity'; saved = archive.strict_json(path/'branches.json')
        games,index,measurement = read_block(path,rows[:2],version)
        event = {r['id']:{k:x[k] for k in ('event','prefix_boundaries','board_after')}
                 for r,x in zip(rows[:2],saved,strict=True)}
        require(branch_receipts(rows[:2],games,index,cases,event)==saved==found[:2], 'Targeting raw parity changed')
        timings.append(measurement)
    require(found==archive.strict_json(folder/'branches.json'), 'Targeting branch ledger changed')
    pref = archive.strict_json(folder/'preferences.json')
    return found,pref,timings


def audit_live(folder, contexts, proposal, purpose, opponent, key, version, dex, rule):
    rows = live_rows(contexts,opponent)
    require(rows==archive.strict_json(folder/'schedule.json'), 'Saved targeting whole-game schedule changed')
    pairs, traces, timings = [],[],[]
    for i in range(0,len(rows),CHUNK):
        part = rows[i:i+CHUNK]; path = folder/f'games-{i:04}'
        games,index,measurement = read_block(path,part,version)
        trace = archive.strict_json(path/'decisions.json')
        results,_ = audit_live_games(part,games,trace,dex,rule)
        scored = verify_pairs(part,games,results,index)
        require(scored==archive.strict_json(path/'pairs.json') and 0<=measurement['behavior_error']<=5e-4,
                'Saved targeting score or behavior drift')
        pairs.extend(scored); traces.extend(trace); timings.append(measurement)
    p = proposal['pool']; ids = p['selected'][purpose]
    pairs = [r | {'seed':int(key),'families':[p['teams'][ids[t]]['family_id'] for t in r['teams']]} for r in pairs]
    require(pairs==archive.strict_json(folder/'paired.json'), 'Saved targeting pair ledger changed')
    return pairs,traces,timings


def audit(root, out):
    started = time.perf_counter()
    main_path = root/'results/run-manifest.json'
    main = archive.manifest(main_path)
    p = archive.manifest(archive.checked(main['plan']))
    cal_path = archive.checked(p['calibration']['release']); cal = archive.manifest(cal_path)
    q = archive.manifest(archive.checked(cal['plan'])); cal_root = Path(q['out'])
    source_guard(p); source_guard(q)
    require(main['schema']=='p3bz-target-study-result-v1' and cal['schema']=='p3bz-target-calibration-result-v1'
            and p['design']==q['design']==DESIGN and p['checkpoints']==q['checkpoints']
            and main['final_family_games']==cal['final_family_games']==main['optimizer_steps']==cal['optimizer_steps']==0,
            'Targeting audit scope changed')
    process = {'calibration':capture_receipt(cal_root,q),'study':capture_receipt(root,p)}
    require(process['calibration']==p['calibration']['process'], 'Calibration proof drifted')
    parent,_,proposal,_ = assets()
    require(checkpoint_bindings(parent)==p['checkpoints'], 'Targeting audit ancestry drift')
    dex = archive.strict_json(archive.checked(proposal['dex'])); seeds = parent['design']['training_seeds']
    cases, availability, archives = training_basis(proposal,dex)
    wanted = schedule(proposal,seeds)
    for plan in (p,q):
        for name,data in [('roots',cases),('availability',availability),('schedule',wanted)]:
            require(archive.strict_json(archive.checked(plan['artifacts'][name+'.json']))==data, 'Rebuilt targeting basis changed')
        require(plan['training_sources']==archives, 'Training source evidence changed')
    versions = {k:archive.envelope(archive.checked(ck))['versions']['learner'] for k,ck in p['checkpoints'].items()}
    receipts, preferences, pins, training_timings, actual_timings = [],[],[],[],[]
    counts = Counter()
    for directory,is_cal in [(cal_root,True),(root,False)]:
        for key, subset in phase_cases(cases,seeds,is_cal).items():
            folder = directory/'results/branches'/key
            found,pref,timings = audit_branches(folder,subset,versions[key],is_cal)
            receipts.extend(found); preferences.extend(pref); training_timings.extend(timings)
            pins.extend(binding(folder/f) for f in ('branches.json','preferences.json'))
            counts['branch_calibration' if is_cal else 'branch_study'] += len(found)
            if is_cal:
                for opponent in ('heuristic','variant'):
                    phase = 'calibration-'+opponent
                    played,_,timings = audit_live(directory/'results'/phase/key,wanted[phase][key],proposal,'train',
                                                   opponent,key,versions[key],dex,THRESHOLDS[0])
                    actual_timings.extend(timings); counts[phase] += 2*len(played)
    labels, train = training_results(cases,receipts,preferences,availability)
    model_dir = root/'results/rule'
    model_path = model_dir/'run-manifest.json'
    rule_man = archive.manifest(model_path)
    rule = archive.strict_json(archive.checked(rule_man['artifacts']['thresholds.json']))
    require(rule_man['training']==pins and rule_man['development_inputs']==0 and train['rule']==rule
            and archive.strict_json(root/'results/training-contrasts.json')==labels
            and archive.strict_json(root/'results/training-summary.json')==json.loads(json.dumps(train,allow_nan=False)),
            'Frozen targeting thresholds did not reproduce from training evidence')
    live = {}
    for phase,opponent in [('primary','heuristic'),('secondary','variant')]:
        if phase=='secondary' and not live['primary']['pass']:
            break
        pairs,traces = [],[]
        for key,rows in wanted[phase].items():
            ps,ts,timings = audit_live(root/'results'/phase/key,rows,proposal,'development',opponent,key,versions[key],dex,rule)
            pairs.extend(ps); traces.extend(ts); actual_timings.extend(timings)
        counts[phase] = 2*len(pairs)
        live[phase] = play_results(pairs,traces,DESIGN['gates' if phase=='primary' else 'secondary_gates'])
    decision = 'advance' if live.get('secondary',{}).get('pass',False) else 'stop'
    expected = {'comparisons':live,'frozen_rule':binding(model_path),'decision':decision}
    require(json.loads(json.dumps(expected,allow_nan=False))==archive.strict_json(root/'results/summary.json')
            and counts['branch_calibration']==cal['training_branches'] and counts['branch_study']==main['training_branches']
            and len(receipts)==p['scheduled_branch_games'] and main['decision']==decision
            and all(2*len(wanted['calibration-'+o])*DESIGN['calibration_contexts_per_opponent_ancestry']
                    ==counts['calibration-'+o]==cal['actual_calibration'][o]['games'] for o in ('heuristic','variant'))
            and all(counts[k]==main['actual_games'][k] for k in ('primary','secondary')), 'Targeting report or match count drift')
    held = archive.strict_json(cal_root/'results/held-correction.json')
    require(held['partial_runs']==2 and held['held_choice']==held['committed_event']['decisions'][1-held['rejected_side']],
            'Saved held choice changed')
    out = fresh_output(out); out.mkdir()
    timings = training_timings+actual_timings
    write_json(out/'measurements.json', {'processes':process,'games':dict(counts)|{'raw_parity':6},
        'correction_games':sum(t['corrections']['games'] for t in timings),
        'maximum_actual_behavior_error':max(t['behavior_error'] for t in actual_timings),
        'block_seconds':{k:sum(t[k] for t in timings) for k in ('collection','inference_within_collection','serialization','audit')},
        'passive_wall_seconds':time.perf_counter()-started})
    return seal(out, {'schema':'p3bz-target-passive-audit-v1','study':binding(main_path),'calibration':binding(cal_path),
        'decision':decision,'new_games':0,'new_optimizer_steps':0,'final_family_games':0})
