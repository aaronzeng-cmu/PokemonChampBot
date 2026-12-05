"""Whole-cohort validation, frozen development calibration and bounded learner pilot."""
from __future__ import annotations
import copy
import cProfile
import pstats
from pathlib import Path
import time
from collections import Counter
from uuid import uuid4

from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .campaign_preparation import binding, fresh_output, seal
from .diverse_design import load, load_corpora, contexts, opponent_rows, exposure
from .diverse_learning import initialize, collect, store, pack_and_audit, rollout, restore, evaluate
from .diverse_opponents import JointHeuristic, DiversePopulation
from .diverse_scope import DiversePool, diagnostic_counts
from .experiment_storage import checked_index, read_batch
from .provenance import write_json, digest
from .restricted_capability import require
from .restricted_collector import UniformPolicy, collect_game
from .session_checkpoint import source_guard
from .smoke_model import parameter_hash
from .three_team_pilot_audit import validate_stream, exact_manifest, normal_exit
from .batched_pilot import gpu_memory


def calibration_schedule(m,full):
    ids=m['pool']['selected']['development'];count=32 if full else 4
    base=contexts(2026102805,'calibration',ids,count)
    result=[]
    for member in range(6):
        result.append({'policy':f'prior-{member}','opponent':'heuristic','rows':opponent_rows(base,'heuristic')})
        if full:
            cross=contexts(2026102806,'crossplay',ids,24)
            for i,r in enumerate(cross):
                r['opponent']=f'prior-{i%6}'
                r['mode']=('cts','ots')[(i//6)%2];r['learner_side']=(i//12)%2
            result.append({'policy':f'prior-{member}','opponent':'ensemble','rows':cross})
    return result


def calibration(folder,m,proposal,corpora,deadline,*,full=False):
    folder.mkdir();models,_,_=initialize(m,m['design']['training_seeds'][0]);summaries=[]
    with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),purpose='development',
            width=m['design']['pool_width'],optimized=True) as pool:
        for case in calibration_schedule(m,full):
            models['learner']=models[case['policy']];rows=case['rows'];begin=time.perf_counter()
            games,batch,timing=collect(pool,m['pool']['selected']['development'],models,rows,m,deadline,
                failure=folder/(case['policy']+'-'+case['opponent']+'-failure'))
            pack_and_audit(models,batch.policy,games,rows,m['learner'])
            records=store(folder/(case['policy']+'-'+case['opponent']),rows,games,parameter_hash(models['learner']))
            summaries.append({'policy':case['policy'],'opponent':case['opponent'],'games':len(games),
                'wins':sum(g['rewards'][r['learner_side']]==1 for g,r in zip(games,rows)),
                'draws':sum(g['rewards'][r['learner_side']]==0 for g,r in zip(games,rows)),
                'losses':sum(g['rewards'][r['learner_side']]==-1 for g,r in zip(games,rows)),
                'seconds':time.perf_counter()-begin,'hashes':[r['semantic_sha256'] for r in records]})
            del games,batch
    write_json(folder/'calibration.json',summaries)
    return summaries


def audit_calibration(folder,m,proposal,*,full=False):
    models,_,_=initialize(m,m['design']['training_seeds'][0]);summaries=[]
    saved=archive.strict_json(folder/'calibration.json')
    for i,case in enumerate(calibration_schedule(m,full)):
        models['learner']=models[case['policy']];rows=case['rows'];path=folder/(case['policy']+'-'+case['opponent'])
        records=checked_index(path,rows);games=read_batch(path,rows,records)
        pop=DiversePopulation(models,rows,m['design']['maximum_inference_batch'],JointHeuristic(archive.strict_json(archive.checked(m['dex']))))
        pack_and_audit(models,pop,games,rows,m['learner'])
        expected={'policy':case['policy'],'opponent':case['opponent'],'games':len(games),
            'wins':sum(g['rewards'][r['learner_side']]==1 for g,r in zip(games,rows)),
            'draws':sum(g['rewards'][r['learner_side']]==0 for g,r in zip(games,rows)),
            'losses':sum(g['rewards'][r['learner_side']]==-1 for g,r in zip(games,rows)),
            'hashes':[r['semantic_sha256'] for r in records]}
        require(expected=={k:v for k,v in saved[i].items() if k!='seconds'},'Frozen calibration result changed')
        summaries.append(expected);del games,pop
    require(len(saved)==len(summaries),'Foreign calibration case')
    return sum(r['games'] for r in summaries)


def information_controls(folder,m,proposal,corpora):
    """Change opponent secrets in a trusted test harness, compare detached actors."""
    from .general_observation import project_actor
    from .batched_rollout import actor_hash
    from .diverse_projector import Projector
    folder.mkdir();receipts=[]
    with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),width=1) as pool:
        adapter=pool.adapter;projector=Projector(adapter.dex);ids=pool.ids
        for side in (0,1):
            for mode in ('cts','ots'):
                teams=[corpora['train'].runtime_team(ids[t]) for t in (0,1)]
                original=None;events=[]
                for mutation in ('original','points','nature'):
                    changed=copy.deepcopy(teams)
                    # Four explicit brings keep these reserve secrets outside
                    # entry-order side channels in the pre-action control.
                    for pokemon in changed[1-side][4:]:
                        if mutation=='points':
                            points=pokemon['points'];donor=max(points,key=lambda k:(points[k],k))
                            receiver=min(points,key=lambda k:(points[k],k))
                            require(donor!=receiver and points[donor]>0 and points[receiver]<32,
                                'Legal hidden point reallocation required')
                            points[donor]-=1;points[receiver]+=1
                        if mutation=='nature':pokemon['nature']='calm' if pokemon['nature']!='calm' else 'adamant'
                    env=uuid4().hex
                    result=adapter.pool.call(adapter.pool.reset_operation(env,changed,[111,222,333,444],information_mode=mode))
                    raw=result['views'][side];actor=project_actor(raw,adapter.dex);cached=projector(raw)
                    require(actor.as_json()==cached.as_json(),'Cached typed projection differs')
                    # Legal preview deliberately selects the same four, no
                    # opponent action has been observed before the next request.
                    from .reference_env import ReferencePool
                    order=['r0','r1','r2','r3']
                    choices=[{'decision_id':str(v['request']['decision_id']),'order':order} for v in result['views']]
                    advanced=adapter.pool.step(env,choices)
                    require(advanced['accepted'],'Information-control preview rejected')
                    move_actor=project_actor(advanced['views'][side],adapter.dex)
                    current=(actor.as_json(),move_actor.as_json())
                    if mutation=='original':original=current
                    elif mutation=='points' or mode=='cts':
                        require(current==original,'Hidden opponent values leaked before reveal')
                    else:
                        require(current[0]!=original[0] and len(actor.observation['sheet'])==6,'OTS nature disclosure missing')
                    if mode=='cts':require(len(actor.observation['sheet'])==0,'CTS exposes OTS sheet')
                    # Cached arrays cannot be made writeable or mutate producer.
                    for array in list(cached.observation.values())+[cached.pairs,cached.preview_orders]:
                        try:array.flags.writeable=True
                        except ValueError:pass
                        else:raise ValueError('Actor arrays are not detached immutable bytes')
                    receipts.append({'side':side,'mode':mode,'mutation':mutation,
                        'preview_sha256':actor_hash(actor),'move_sha256':actor_hash(move_actor),'passed':True})
                    write_json(folder/'information-controls.json',receipts)
                    adapter.pool.call({'op':'close','id':env})
    write_json(folder/'information-controls.json',receipts)
    return receipts


def uniform_split(folder,m,proposal,corpora,split,deadline):
    folder.mkdir();ids=m['pool']['selected'][split];rows=contexts(2026102810,split+'-adapter',ids,4*len(ids))
    receipts=[];phases=Counter();boundaries=0
    with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),purpose=split,width=1,optimized=True) as pool:
        for row in rows:
            require(time.perf_counter()<deadline,'Bounded split validation deadline')
            game=collect_game(pool,0,[ids[t] for t in row['teams']],row['seed'],
                [UniformPolicy(s) for s in row['policy_seeds']],information_mode=row['mode'],permutations=row['permutations'])
            require(game['complete'] and not game['truncated'],'Censored holdout-adapter diagnostic')
            for side in range(2):
                stream=validate_stream(game,side,'uniform-diagnostic-v1')
                phases.update(t['phase'] for t in stream)
            records=store(folder/str(row['id']),[row],[game],'uniform-diagnostic-v1');receipts+=records
            boundaries+=game['boundaries']
    write_json(folder/'schedule.json',rows)
    write_json(folder/'summary.json',{'games':len(rows),'boundaries':boundaries,'phases':dict(phases),
        'scope':'Uniform legality/information/reward diagnostics only; no holdout model score or checkpoint selection'})
    return len(rows),boundaries,phases


def execute(proposal,sha,out):
    from .diverse_campaign import contract,recover_child,check_recovery,learned_control
    m=load(proposal,sha)
    from .diverse_design import runtime_fingerprint
    require(runtime_fingerprint(m['design'])==m['runtime'],'Diverse diagnostic runtime changed')
    out=fresh_output(Path(out));out.mkdir();corpora=load_corpora(m)
    c=m['design'];begin=time.perf_counter();deadline=begin+1800;ids=m['pool']['selected']['train']
    write_json(out/'invocation.json',{'proposal':binding(Path(proposal)),'wall_seconds':1800,
        'reference_admission_issued':False,'long_run_launched':False})
    information_controls(out/'information',m,proposal,corpora)
    # All32 selected training teams occupy both modes and learner roles. Same
    # contexts through original/cached projector are paired control executions.
    rows=opponent_rows(contexts(2026102807,'cohort-adapter',ids,128),'predecessor')
    models,_,_=initialize(m,c['training_seeds'][0]);timings={};hashes={};counts={'adapter':0,'split_adapter':0,'validation_update_games':0,'replays':0,'evaluation':0,'calibration':0,'learned_controls':0}
    profiler=cProfile.Profile();phases=Counter();boundaries=0
    for label,optimized in (('original',False),('cached',True)):
        case_begin=time.perf_counter();folder=out/label;folder.mkdir();records=[];case_timings=[]
        with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),width=c['pool_width'],optimized=optimized) as pool:
            try:pool.reset_training(0,[ids[0],ids[1]],[1,2,3,4],information_mode='cts',permutations=[list(range(6))]*2)
            except ValueError:pass
            else:raise ValueError('Unadmitted reference training reset succeeded')
            for start in range(0,len(rows),32):
                selected=rows[start:start+32];t=time.perf_counter()
                profiler.enable();games,batch,metrics=collect(pool,ids,models,selected,m,deadline,
                    failure=folder/(str(start)+'-failure'));profiler.disable()
                coll=time.perf_counter()-t;t=time.perf_counter()
                part=store(folder/str(start),selected,games,parameter_hash(models['learner']));serial=time.perf_counter()-t;t=time.perf_counter()
                pack_and_audit(models,batch.policy,games,selected,m['learner']);audit=time.perf_counter()-t
                records+=part;case_timings.append({'collection':coll,'serialization':serial,'packing_audit':audit,
                    'policy_metrics':metrics['policy_metrics'],'pool_metrics':dict(pool.metrics)})
                phases.update(t['phase'] for g in games for stream in g['trajectories'] for t in stream)
                boundaries+=sum(g['boundaries'] for g in games);counts['adapter']+=len(games)
                del games,batch
        timings[label]={'collection':sum(x['collection'] for x in case_timings),
            'serialization':sum(x['serialization'] for x in case_timings),'packing_audit':sum(x['packing_audit'] for x in case_timings),
            'audited_case_seconds_including_pool_startup':time.perf_counter()-case_begin,'chunks':case_timings}
        write_json(folder/'benchmark-timing.json',timings[label])
        hashes[label]=[r['semantic_sha256'] for r in records]
    require(hashes['original']==hashes['cached'],'Full cohort projector semantic parity failed')
    profiler.dump_stats(str(out/'collection-profile.pstats'))
    with (out/'collection-profile.txt').open('w',encoding='utf-8') as stream:
        pstats.Stats(profiler,stream=stream).sort_stats('cumulative').print_stats(45)
    for split in ('development','final'):
        n,b,p=uniform_split(out/(split+'-adapter'),m,proposal,corpora,split,deadline)
        counts['split_adapter']+=n;boundaries+=b;phases.update(p)
    calibration(out/'calibration',m,proposal,corpora,deadline,full=True);counts['calibration']=336
    for seed in c['training_seeds']:
        folder=out/str(seed);folder.mkdir();models,opt,prior_steps=initialize(m,seed)
        ct=contract(m,proposal,seed,diagnostic=True);cursor={'games':0,'steps':prior_steps}
        checkpoint.save(folder/'initial',models,opt,None,ct,cursor)
        with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),width=c['pool_width'],optimized=True) as pool:
            for i in range(2):
                part=opponent_rows(contexts(seed,'integration-validation',ids,64,start=i*64),'current')
                r=rollout(folder/f'round-{i}',pool,ids,models,opt,part,m,ct,cursor,deadline,training=False,pause=i==1)
                cursor=r['cursor'];counts['validation_update_games']+=r['games'];boundaries+=r['boundaries']
                if i==1:
                    replay=recover_child(proposal,sha,None,None,out,folder/'round-1/live',diagnostic=True)
                    check_recovery(replay,r);counts['replays']+=64
        # Every development family in both modes and learner roles:192 per seed.
        with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),purpose='development',
                width=c['pool_width'],optimized=True) as pool:
            ev=contexts(seed,'integration-evaluation',m['pool']['selected']['development'],32)
            evaluate(folder/'evaluation',pool,m['pool']['selected']['development'],models,ev,m,seed,'integration-evaluation',deadline)
            counts['evaluation']+=192
        control=contexts(seed,'integration-learned-control',ids,128)
        learned_control(folder/'learned-control',m,proposal,corpora,models,control,deadline)
        counts['learned_controls']+=256
    require(phases['replacement']>0,'Forced replacement not exercised; add focused case')
    require(counts==diagnostic_counts(m),'Exact integrated diagnostic execution floors required')
    write_json(out/'timings.json',timings);write_json(out/'phases.json',dict(phases))
    source_guard(m)
    return seal(out,{'schema':'diverse-reference-integration-diagnostic-v1','proposal':binding(Path(proposal)),
        'source_digest':m['source_digest'],'pool_sha256':digest(m['pool']),'passed':True,'counts':counts,
        'timings':timings,'seconds':time.perf_counter()-begin,'phases':dict(phases),
        'information_controls':12,'all32_mode_role_cells':128,'training_credit':0,
        'reference_admission_issued':False,'long_run_launched':False,
        'diagnostic_optimizer_steps_upper_bound':12,'gpu_peak':gpu_memory(c['device']),
        'gpu_cap_scope':'4GiB aggregate PyTorch reserved; at most two2GiB-capped learner processes',
        'competitive_strength_claim':False})


def audit(proposal,sha,result,out):
    from .diverse_campaign import contract,audit_round,audit_evaluation,check_recovery,audit_learned_control
    m=load(proposal,sha);release=exact_manifest(result);root=Path(result).parent
    require(release['schema']=='diverse-reference-integration-diagnostic-v1' and release['proposal']==binding(Path(proposal))
        and release['passed'] is True and release['training_credit']==0,'Wrong integration diagnostic')
    counts=Counter();ids=m['pool']['selected']['train'];models,opt,_=initialize(m,m['design']['training_seeds'][0])
    rows=opponent_rows(contexts(2026102807,'cohort-adapter',ids,128),'predecessor');hashes={}
    for label in ('original','cached'):
        hashes[label]=[]
        for start in range(0,128,32):
            part=rows[start:start+32];folder=root/label/str(start);index=checked_index(folder,part)
            games=read_batch(folder,part,index);pack_and_audit(models,DiversePopulation(models,part,
                m['design']['maximum_inference_batch'],JointHeuristic(archive.strict_json(archive.checked(m['dex'])))),games,part,m['learner'])
            hashes[label]+=[r['semantic_sha256'] for r in index];counts['adapter']+=len(games);del games
    require(hashes['original']==hashes['cached'],'Archived projector parity failed')
    for split in ('development','final'):
        rows=archive.strict_json(root/(split+'-adapter/schedule.json'))
        require(rows==contexts(2026102810,split+'-adapter',m['pool']['selected'][split],4*len(m['pool']['selected'][split])),
            'Held-out diagnostic schedule drift')
        for r in rows:
            folder=root/(split+'-adapter')/str(r['id']);index=checked_index(folder,[r]);games=read_batch(folder,[r],index)
            for side in range(2):validate_stream(games[0],side,'uniform-diagnostic-v1')
            counts['split_adapter']+=1
    counts['calibration']=audit_calibration(root/'calibration',m,proposal,full=True);updates=[]
    for seed in m['design']['training_seeds']:
        folder=root/str(seed);models,opt,steps=initialize(m,seed);ct=contract(m,proposal,seed,diagnostic=True)
        for i in range(2):
            rows=opponent_rows(contexts(seed,'integration-validation',ids,64,start=i*64),'current')
            before=folder/('initial' if i==0 else 'round-0/after')/'run-manifest.json'
            verified,cursor=audit_round(folder/f'round-{i}',m,models,opt,ct,rows,before,steps)
            updates.append(verified);steps=cursor['steps'];counts['validation_update_games']+=64
            if i==1:
                normal_exit(archive.strict_json(folder/'round-1/recovery-command/command.json'),outer=True)
                check_recovery(exact_manifest(folder/'round-1/live/replay/run-manifest.json'),archive.strict_json(folder/'round-1/rollout.json'))
                counts['replays']+=64
        values=audit_evaluation(folder/'evaluation',m,models,contexts(seed,'integration-evaluation',m['pool']['selected']['development'],32),
            m['pool']['selected']['development'],seed,'integration-evaluation');counts['evaluation']+=len(values)
        counts['learned_controls']+=audit_learned_control(folder/'learned-control',m,models,contexts(seed,'integration-learned-control',ids,128))
    require(dict(counts)==release['counts']==diagnostic_counts(m),'Diagnostic execution reconciliation failed')
    out=fresh_output(Path(out));out.mkdir();write_json(out/'update-audits.json',updates)
    return seal(out,{'schema':'diverse-reference-integration-audit-v1','proposal':binding(Path(proposal)),
        'diagnostic':binding(Path(result)),'verified_counts':dict(counts),'verified_updates':len(updates),
        'passed':True,'training_credit':0,'reference_admission_issued':False,'competitive_strength_claim':False})
