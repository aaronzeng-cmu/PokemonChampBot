"""Bounded actor-only neural collection, profiling and cross-process recovery.

No battle PPO updates. Synthetic learnability tasks use separate from-scratch
models. Execution, packing, serialization, gradient calibration and audits have
separate timers; no audit time enters a collection speed ratio.
"""
from __future__ import annotations

import math
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from . import archival_contract as archive, session_checkpoint
from .actor_coordinates import canonical, relabel
from .batched_pilot import optimizer_for, write_games, semantic_game, gpu_memory
from .campaign_preparation import binding, fresh_output, seal
from .coordinate_policy import CoordinateModel, collector, prepare, resume_checkpoint
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .smoke_model import seed_runtime, parameter_hash, from_json, collate
from .smoke_ppo import evaluate_samples, rng_state, state_hash, save_checkpoint
from .three_team_adapter import ThreeTeamTrainingPool
from .three_team_learner import load_plan, contract


def complete(games):
    require(games and all(g['complete'] and g['terminated'] and not g['truncated'] for g in games),
        'Bounded diagnostic cutoff; preserve all evidence, never replace or count a draw')


def matching_trajectories(native, reference):
    # Transport gzip bytes retain dictionary insertion order. Native DTO copies
    # can sort keys after entry while the reference retains projection order.
    # Canonical JSON hashes preserve EVERY value, including policy floats and
    # episode metadata; only object-key presentation is normalized.
    hashes=[digest(g) for g in native]
    require(hashes == [digest(g) for g in reference], 'Native/reference full neural trajectory mismatch')
    return hashes


def checked_samples(games, model, version, learner):
    complete(games);begin=time.perf_counter()
    for game in games:
        require(type(game['boundaries']) is int and game['boundaries'] > 0
            and len(game['trajectories']) == 2
            and all(type(r) is int and r in (-1,0,1) for r in game['rewards'])
            and sum(len(s) for s in game['trajectories']) == game['actor_decisions'], 'Malformed complete trajectory counts')
        for side,stream in enumerate(game['trajectories']):
            require(stream and all(type(t['candidate']) is int and type(t['side']) is int and type(t['boundary']) is int
                and 0 <= t['boundary'] < game['boundaries']
                and math.isfinite(t['old_log_probability']) and t['old_log_probability'] <= 0
                and math.isfinite(t['old_value']) and -1 <= t['old_value'] <= 1
                and t['phase'] == t['actor']['phase'] and t['phase'] not in ('wait','terminal') for t in stream)
                and all(a['boundary'] < b['boundary'] for a,b in zip(stream,stream[1:]))
                and stream[-1]['next_actor']['phase'] == 'terminal', 'Invalid decision/reward clock or terminal actor')
    samples=[s for g in games for s in prepare(g,model.config,version,learner['gamma'],learner['gae_lambda'])]
    packing=time.perf_counter()-begin;begin=time.perf_counter()
    logs,values,_=evaluate_samples(model,samples,learner['microbatch'])
    errors={'log_probability':float(np.max(np.abs(logs-[s.log_probability for s in samples]))),
        'value':float(np.max(np.abs(values-[s.old_value for s in samples])))}
    require(max(errors.values()) <= learner['no_update_log_ratio_tolerance'], 'Unchanged learner probability mismatch')
    # Independently expand the discounted TD residual sum instead of calling GAE.
    maximum=0.;offset=0
    for game in games:
        for stream in game['trajectories']:
            deltas=[t['reward']+(0 if t['terminated'] else learner['gamma']*stream[i+1]['old_value'])-t['old_value']
                for i,t in enumerate(stream)]
            for i,t in enumerate(stream):
                expected=sum((learner['gamma']*learner['gae_lambda'])**(j-i)*deltas[j] for j in range(i,len(stream)))
                maximum=max(maximum,abs(expected-samples[offset+i].advantage),
                    abs(expected+t['old_value']-samples[offset+i].target))
            offset+=len(stream)
    require(maximum < 1e-10, 'Closed-form same-player GAE mismatch')
    return samples, {'samples':len(samples),'preview_samples':sum(s.phase=='preview' for s in samples),
        'maximum_behavior_errors':errors,'maximum_gae_error':maximum,'packing_seconds':packing,
        'behavior_and_gae_audit_seconds':time.perf_counter()-begin}


def coordinate_audit(games):
    count=0;next_count=0
    for g in games:
        for stream in g['trajectories']:
            for row in stream:
                actor=from_json(row['actor']);chart=canonical(actor)
                transformed=relabel(actor,roster=(5,3,0,2,1,4),opponent_preview=(4,0,3,5,2,1),
                    ally=(0,1) if actor.phase=='preview' else (1,0),foe=(0,1) if actor.phase=='preview' else (1,0))
                other=canonical(transformed)
                require(chart.actor.as_json()==other.actor.as_json(), 'Coordinate actor equivalence failed')
                require(chart.to_original[chart.to_canonical[row['candidate']]]==row['candidate'],
                    'Legal candidate pullback failed')
                count+=1
                following=from_json(row['next_actor']);following_chart=canonical(following)
                changed=relabel(following,roster=(5,3,0,2,1,4),opponent_preview=(4,0,3,5,2,1),
                    ally=(0,1) if following.phase=='preview' else (1,0),foe=(0,1) if following.phase=='preview' else (1,0))
                require(canonical(changed).actor.as_json()==following_chart.actor.as_json(),'Next/terminal actor coordinate drift')
                next_count+=1
    return {'actors':count,'next_actors':next_count,'passed':True}


def finish(batch, deadline=math.inf):
    begin=time.perf_counter()
    while not batch.done:
        require(time.perf_counter()<deadline, 'Bounded wall guard reached; no extension')
        batch.tick()
    require(parameter_hash(batch.policy.model)==batch.policy.version, 'Behavior changed during collection')
    games=[batch.completed[r['id']] for r in batch.rows]
    return games,time.perf_counter()-begin


def state_target(model, optimizer, batch):
    return {'model':parameter_hash(model),'optimizer':state_hash(optimizer.state_dict()),
        'global_rng':state_hash(rng_state()),'player_rng':digest(batch.policy.state()['generators'])}


def resume(out, plan, sha, checkpoint, checkpoint_sha, contract_path):
    out=fresh_output(out);m,_,cap,admission=load_plan(plan,sha)
    c=archive.strict_json(contract_path);device=c['runtime']['device']
    seed_runtime(m['design']['seed']);expected=contract(m,plan,device,c['pool_width'])
    require(c==expected, 'Resume runtime/session contract changed')
    model=CoordinateModel(m['learner']['model'],m['vocabulary']).to(device).eval()
    optimizer=optimizer_for(model,m['learner']);out.mkdir()
    with ThreeTeamTrainingPool(cap,c['pool_width'],admission=admission) as pool:
        batch,cursor=resume_checkpoint(checkpoint,checkpoint_sha,model,optimizer,pool,c)
        prefixes=sum(len(s.history) for s in batch.sessions.values())
        games,seconds=finish(batch,time.perf_counter()+m['design']['wall_seconds'])
    records=write_games(out/'games',batch.rows,games,batch.policy.version)
    complete(games)
    target=state_target(model,optimizer,batch)
    return seal(out,{'schema':'three-team-neural-resume-v1','plan':binding(Path(plan)),
        'checkpoint':binding(Path(checkpoint)),'contract':binding(Path(contract_path)),
        'cursor':cursor,'target':target,'prefix_replay_boundaries':prefixes,'games':len(games),
        'boundaries':sum(g['boundaries'] for g in games),'game_hashes':[r['storage']['sha256'] for r in records],
        'collection_seconds':seconds,'optimizer_steps':0,'training_credit':0,'strength':'unmeasured'})


def run_child(args, folder, timeout):
    folder.mkdir();write_json(folder/'invocation.json',{'args':args,'cwd':str(ROOT)})
    begin=time.perf_counter()
    with (folder/'stdout.txt').open('xb') as so,(folder/'stderr.txt').open('xb') as se:
        child=subprocess.Popen(args,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=so,stderr=se)
        write_json(folder/'child.json',{'pid':child.pid});timedout=False
        try:code=child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:timedout=True;child.kill();code=child.wait()
    write_json(folder/'command.json',{'actual_exit':code,'timeout':timedout,'seconds':time.perf_counter()-begin})
    require(code==0 and not timedout, 'Fresh-process recovery command failed; retain evidence')


def benchmark(out, m, rows, cap, admission):
    out.mkdir();results=[];comparisons=[]
    for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
        prior=None
        for width in (1,m['design']['pool_width']):
            seed_runtime(m['design']['seed']);model=CoordinateModel(m['learner']['model'],m['vocabulary']).to(device).eval()
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            with ThreeTeamTrainingPool(cap,width,admission=admission) as pool:
                # Warm with real actor-only inputs before the execution timer.
                from .smoke_model import encode
                first=rows[0]
                view=pool.reset_training(0,[cap.team_ids[t] for t in first['teams']],first['seed'],
                    information_mode=first['mode'],permutations=first['permutations'])[0]
                sample=encode(canonical(view.actor).actor,model.config)
                with torch.no_grad():
                    for _ in range(3):model(collate([sample],device))
                if device=='cuda':torch.cuda.synchronize()
                begin=time.perf_counter()
                batch=collector(pool,cap.team_ids,model,rows,maximum_batch=m['design']['maximum_inference_batch'],training=True)
                games,_=finish(batch)
                if device=='cuda':torch.cuda.synchronize()
                seconds=time.perf_counter()-begin
            records=write_games(out/f'{device}-{width}',rows,games,batch.policy.version)
            samples,checks=checked_samples(games,model,batch.policy.version,m['learner'])
            tensors=collate([s.encoded for s in samples[:16]],device)
            if device=='cuda':torch.cuda.synchronize()
            begin=time.perf_counter()
            for _ in range(4):
                model.zero_grad(set_to_none=True);lp,v,h=model(tensors)
                (-lp[:,0].mean()+v.square().mean()-.01*h.mean()).backward()
            if device=='cuda':torch.cuda.synchronize()
            backward=(time.perf_counter()-begin)/4
            # Fixed two full-rollout passes, estimated samples from these18 games.
            projected=seconds*(72/len(rows))+backward*(72*len(samples)/len(rows)/16)*2
            results.append({'device':device,'width':width,'games':len(rows),
                'boundaries':sum(g['boundaries'] for g in games),'collection_seconds':seconds,
                'games_per_collection_second':len(rows)/seconds,'model':dict(batch.policy.metrics),
                'microbatch16_forward_backward_seconds':backward,'projected_round_seconds':projected,
                'scope':'Collection plus two gradient passes only; excludes packing/storage/audit/startup',
                'gpu_peak':gpu_memory(device),'checks':checks,'optimizer_steps':0})
            if prior is not None:
                past,oldrecords=prior
                require([r['semantic_sha256'] for r in records]==[r['semantic_sha256'] for r in oldrecords],
                    'Inference batch width changed semantic trajectories')
                errors={k:max(abs(a[k]-b[k]) for ga,gb in zip(past,games,strict=True)
                    for sa,sb in zip(ga['trajectories'],gb['trajectories'],strict=True)
                    for a,b in zip(sa,sb,strict=True)) for k in ('old_log_probability','old_value')}
                require(max(errors.values())<=m['learner']['no_update_log_ratio_tolerance'], 'Batch probability drift')
                comparisons.append({'device':device,'semantic_match':True,'maximum_errors':errors})
            prior=games,records
            write_json(out/'progress.json',{'measurements':results,'comparisons':comparisons})
    chosen=min(results,key=lambda r:r['projected_round_seconds'])
    return {'measurements':results,'comparisons':comparisons,'recommended_device':chosen['device'],
        'recommended_width':chosen['width'],'executions':sum(r['games'] for r in results),
        'boundaries':sum(r['boundaries'] for r in results),'warmup_preview_resets':len(results),'passed':True}


def run(out,plan,sha):
    from scripts.check_selfplay_runtime import ReferenceAdapter
    from . import coordinate_tasks
    out=fresh_output(out);m,rows,cap,admission=load_plan(plan,sha);out.mkdir()
    begin=time.perf_counter();c=m['design'];deadline=begin+c['wall_seconds']
    device='cpu';seed_runtime(c['seed'])
    model=CoordinateModel(m['learner']['model'],m['vocabulary']).eval();optimizer=optimizer_for(model,m['learner'])
    initial=parameter_hash(model);ct=contract(m,plan,device,c['pool_width']);write_json(out/'contract.json',ct)
    save_checkpoint(out/'initial',model,optimizer,ct,{'round':0,'games':0,'optimizer_steps':0})
    with ThreeTeamTrainingPool(cap,c['pool_width'],admission=admission) as pool:
        collect_begin=time.perf_counter()
        batch=collector(pool,cap.team_ids,model,rows['diagnostic'],maximum_batch=c['maximum_inference_batch'],training=True)
        for _ in range(c['pause_after_ticks']):batch.tick()
        require(batch.sessions, 'Unfinished checkpoint required')
        prefix=sum(len(s.history) for s in batch.sessions.values())
        checkpoint_begin=time.perf_counter()
        pause=session_checkpoint.save(out/'live',model,optimizer,batch,ct,{'round':0,'games':0,'optimizer_steps':0})
        checkpoint_seconds=time.perf_counter()-checkpoint_begin
        native,_=finish(batch,deadline)
        seconds=time.perf_counter()-collect_begin-checkpoint_seconds
    records=write_games(out/'native',rows['diagnostic'],native,batch.policy.version)
    samples,checks=checked_samples(native,model,batch.policy.version,m['learner'])
    coordinates=coordinate_audit(native);target=state_target(model,optimizer,batch)
    args=[sys.executable,'-u',str(ROOT/'scripts/train_selfplay_three_team.py'),'resume-diagnostic',
        '--out',str(out/'resumed'),'--plan',str(Path(plan).resolve()),'--sha256',sha,
        '--checkpoint',str(pause),'--checkpoint-sha256',file_hash(pause),'--contract',str(out/'contract.json')]
    run_child(args,out/'resume-command',max(1,deadline-time.perf_counter()))
    replay=archive.manifest(out/'resumed/run-manifest.json')
    require(replay['target']==target and replay['game_hashes']==[r['storage']['sha256'] for r in records]
        and replay['prefix_replay_boundaries']==prefix,'Fresh-process exact recovery diverged')
    reference=ReferenceAdapter(cap);reference.width=c['pool_width']
    try:
        reference_begin=time.perf_counter()
        other=collector(reference,cap.team_ids,model,rows['diagnostic'],maximum_batch=c['maximum_inference_batch'],training=False)
        ref,_=finish(other,deadline)
        refseconds=time.perf_counter()-reference_begin
    finally:reference.close()
    refrecords=write_games(out/'reference',rows['diagnostic'],ref,other.policy.version)
    full_hashes=matching_trajectories(native,ref)
    require(parameter_hash(model)==initial and not optimizer.state,'Diagnostic battle model/optimizer changed')
    measured=benchmark(out/'benchmark',m,rows['benchmark'],cap,admission)
    taskdevice='cuda' if torch.cuda.is_available() else 'cpu'
    tasks=coordinate_tasks.run(out/'tasks',taskdevice,m['coordinates'],m['learner'],m['vocabulary'],
        archive.strict_json(archive.checked(m['dex'])),m['sources'])
    taskresult=archive.manifest(tasks)
    require(taskresult['passed'] is True,'Synthetic learnability gates failed; preserve failure')
    # Final closing checks occur outside every collection timer.
    load_plan(plan,sha)
    executed=3*len(native)+measured['executions']
    return seal(out,{'schema':'three-team-learner-diagnostic-v1','plan':binding(Path(plan)),
        'source_digest':m['source_digest'],'admission':m['admission'],'passed':True,
        'native_games':len(native),'native_boundaries':sum(g['boundaries'] for g in native),
        'native_collection_seconds':seconds,'reference_collection_seconds':refseconds,
        'checkpoint_seconds':checkpoint_seconds,
        'checks':checks,'coordinate_checks':coordinates,'resume_pass':True,'reference_pass':True,
        'full_trajectory_hashes':full_hashes,
        'resume':binding(out/'resumed/run-manifest.json'),'prefix_replay_boundaries':prefix,
        'tasks':binding(tasks),'tasks_pass':True,'benchmark':measured,'benchmark_pass':True,
        'initial_parameter_sha256':initial,'parameter_count':sum(p.numel() for p in model.parameters()),
        'complete_game_executions':executed,'boundary_executions':3*sum(g['boundaries'] for g in native)+measured['boundaries'],
        'optimizer_steps':0,'training_credit':0,'synthetic_updates_separate':True,
        'synthetic_optimizer_steps':sum(r['steps'] for r in taskresult['results']),
        'optimizer_step_scope':'optimizer_steps counts battle PPO only; synthetic_optimizer_steps counts separate toy AdamW updates',
        'seconds':time.perf_counter()-begin,'training_teams_admitted':3,'strength':'unmeasured',
        'learner_review_required':True,'learner_scaling_allowed':False})
