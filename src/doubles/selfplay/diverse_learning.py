"""Incremental reference learning, actor-only auditing and exact live recovery.

These helpers also power disposable bounded integration diagnostics. Only the
review/launch-gated campaign entry point grants primary training credit.
"""
from __future__ import annotations
import copy
from pathlib import Path
import time
import numpy as np
import torch

from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .diverse_coordinates import canonical
from .batched_pilot import optimizer_for, gpu_memory
from .campaign_preparation import binding, seal
from .coordinate_policy import CoordinateModel
from .diverse_opponents import DiverseCollector, DiversePopulation, JointHeuristic
from .experiment_population import learner_samples
from .experiment_storage import GameWriter, checked_index, read_batch
from .learning_experiment import audit_update, target, population_rng
from .provenance import digest, file_hash, write_json
from .restricted_capability import require
from .rollout_storage import loads
from .session_checkpoint import source_guard
from .smoke_model import from_json, encode, seed_runtime, parameter_hash
from .smoke_ppo import Sample, gae, evaluate_samples, update, state_hash, restore_rng
from .three_team_pilot_audit import validate_stream, optimizer_check


def model_from_parent(m, row, device):
    manifest=archive.manifest(archive.checked(row['checkpoint']))
    state=torch.load(archive.checked(manifest['artifacts']['state.pt']),map_location='cpu',weights_only=True)
    require(state_hash(state)==manifest['state_sha256'] and state['contract']==manifest['contract']
        and state['cursor']==manifest['cursor'], 'Parent checkpoint state changed')
    model=CoordinateModel(m['learner']['model'],m['vocabulary']).to(device).eval()
    model.load_state_dict(state['models']['learner'],strict=True)
    require(parameter_hash(model)==row['parameters']==manifest['versions']['learner'], 'Parent architecture/vocabulary/parameters changed')
    return model,state


def initialize(m,seed):
    c=m['design'];device=c['device'];seed_runtime(seed)
    if device=='cuda':
        # Parent and exactly one recovery child may overlap. Limit each to
        # half the aggregate PyTorch reservation budget, without changing math.
        torch.cuda.set_per_process_memory_fraction(min(1.,c['gpu_reserved_bytes']/c['maximum_cuda_processes']/torch.cuda.get_device_properties(0).total_memory))
    parent_seed=c['parent_seeds'][c['training_seeds'].index(seed)]
    models={};parent_state=None
    for i,row in enumerate(m['parent_checkpoints']):
        model,state=model_from_parent(m,row,device);models[f'prior-{i}']=model
        if row['seed']==parent_seed and row['arm']=='latest':
            models['predecessor']=model;parent_state=state
    require(parent_state is not None,'Missing exact latest-arm parent')
    models['learner']=copy.deepcopy(models['predecessor']).eval();models['current']=models['learner']
    optimizer=optimizer_for(models['learner'],m['learner']);optimizer.load_state_dict(parent_state['optimizer'])
    prior_steps=parent_state['cursor']['steps'];optimizer_check(optimizer.state_dict(),m['learner'],prior_steps)
    # Model construction must not consume the continuing parent's global RNG.
    restore_rng(parent_state['rng'])
    return models,optimizer,prior_steps


def restore(path,models,optimizer,pool,contract,heuristic):
    source_guard(contract)
    m=archive.manifest(path);require(m['schema']=='population-checkpoint-v1' and m['contract']==contract,'Diverse checkpoint contract drift')
    state=torch.load(archive.checked(m['artifacts']['state.pt']),map_location='cpu',weights_only=True)
    require(state_hash(state)==m['state_sha256'] and state['contract']==contract and state['cursor']==m['cursor']
        and set(state['models'])==set(models), 'Diverse checkpoint state drift')
    for k,v in models.items():v.load_state_dict(state['models'][k],strict=True)
    require({k:parameter_hash(v) for k,v in models.items()}==m['versions'], 'Diverse checkpoint parameter drift')
    optimizer.load_state_dict(state['optimizer'])
    collector=None if state['collector'] is None else DiverseCollector.recover(pool,models,
        loads(bytes(state['collector'].tolist())),heuristic)
    restore_rng(state['rng'])
    return collector,state['cursor']


def pack_and_audit(models,pop,games,rows,config):
    """One typed packing pass; both streams audited, only learner returns enter PPO."""
    require(len(rows)==len(games)>0,'Exact complete diverse batch required')
    groups={k:[] for k in pop.banks};samples=[]
    for row,game in zip(rows,games,strict=True):
        versions=pop.versions(row)
        for side in range(2):
            stream=validate_stream(game,side,versions[side]);role=pop.role((row['id'],side))
            advantages,targets=gae([t['reward'] for t in stream],[t['old_value'] for t in stream],
                [t['terminated'] for t in stream],config['gamma'],config['gae_lambda'])
            for t,advantage,value_target in zip(stream,advantages,targets,strict=True):
                actor=from_json(t['actor'])
                if role=='heuristic':
                    d=pop.heuristic.decision(actor)
                    require((t['candidate'],t['old_log_probability'],t['old_value'],t['policy_version'])==
                        (d.candidate,d.log_probability,d.value,d.version),'Heuristic actor-only behavior changed')
                elif role=='uniform':
                    import math
                    n=len(actor.preview_orders if actor.phase=='preview' else actor.pairs)
                    require(t['old_value']==0 and abs(t['old_log_probability']+math.log(n))<1e-12,'Uniform behavior changed')
                else:
                    chart=canonical(actor)
                    sample=Sample(encode(chart.actor,config['model']),chart.to_canonical[t['candidate']],
                        t['old_log_probability'],t['old_value'],float(advantage) if role=='learner' else 0.,
                        float(value_target) if role=='learner' else 0.,t['phase'],side,versions[side])
                    groups[role].append(sample)
                    if role=='learner':samples.append(sample)
    errors={}
    for role,part in groups.items():
        if not part:continue
        logs,values,_=evaluate_samples(models[role],part,config['microbatch'])
        error=max(float(np.max(np.abs(logs-[s.log_probability for s in part]))),
            float(np.max(np.abs(values-[s.old_value for s in part]))))
        require(error<=5e-4,'Diverse behavior probability/value reproduction failed:'+role)
        errors[role]=error
    require(samples and {s.version for s in samples}=={pop.version('learner')},'Learner-only behavior mask changed')
    # Independent expanded GAE, including the final player-local terminal step.
    cursor=0
    for game,row in zip(games,rows,strict=True):
        stream=game['trajectories'][row['learner_side']]
        for n,t in enumerate(stream):
            expanded=sum(config['gae_lambda']**(j-n)*(cast['reward']+
                (0 if cast['terminated'] else config['gamma']*stream[j+1]['old_value'])-cast['old_value'])
                *config['gamma']**(j-n) for j,cast in enumerate(stream[n:],n))
            require(abs(samples[cursor].advantage-expanded)<1e-9,'Diverse expanded learner GAE drift');cursor+=1
    return samples,errors


def collect(pool,ids,models,rows,m,deadline,*,training=False,failure=None):
    c=m['design'];heuristic=JointHeuristic(archive.strict_json(archive.checked(m['dex'])))
    batch=DiverseCollector(pool,ids,models,rows,heuristic=heuristic,
        maximum_batch=c['maximum_inference_batch'],maximum_boundaries=c['maximum_boundaries'],training=training)
    start=time.perf_counter();games=batch.finish(deadline,failure_path=failure)
    return games,batch,{'collection_seconds':time.perf_counter()-start,
        'policy_metrics':{k:dict(v.metrics) for k,v in batch.policy.banks.items()}}


def store(folder,rows,games,version):
    writer=GameWriter(folder,rows,version);writer.append(rows,games);return writer.finish()


def rollout(folder,pool,ids,models,optimizer,rows,m,contract,cursor,deadline,*,training=False,pause=False):
    """Complete collection, serialization, update and independent boundary audit."""
    folder.mkdir();c=m['design'];heuristic=JointHeuristic(archive.strict_json(archive.checked(m['dex'])))
    batch=DiverseCollector(pool,ids,models,rows,heuristic=heuristic,maximum_batch=c['maximum_inference_batch'],
        maximum_boundaries=c['maximum_boundaries'],training=training)
    saved=None;start=time.perf_counter()
    if pause:
        for _ in range(2):batch.tick()
        require(batch.sessions and optimizer.state,'Live recovery needs nonempty optimizer state')
        saved=checkpoint.save(folder/'live',models,optimizer,batch,contract,cursor)
    games=batch.finish(deadline,failure_path=folder/'collection-failure');collection=time.perf_counter()-start
    player_rng=population_rng(batch.policy);start=time.perf_counter()
    records=store(folder/'games',rows,games,parameter_hash(models['learner']))
    serialization=time.perf_counter()-start
    # Release raw trajectories before read-back; at most one rollout is owned.
    del games;batch.completed={}
    start=time.perf_counter();games=read_batch(folder/'games',rows,records)
    samples,errors=pack_and_audit(models,batch.policy,games,rows,m['learner'])
    packing_audit=time.perf_counter()-start
    before=copy.deepcopy(models['learner']).eval();start=time.perf_counter()
    metrics=update(models['learner'],optimizer,samples,m['learner']);update_seconds=time.perf_counter()-start
    start=time.perf_counter();audit=audit_update(metrics,samples,before,models['learner'],m['learner'])
    audit_seconds=time.perf_counter()-start
    next_cursor={'games':cursor['games']+len(rows),'steps':cursor['steps']+metrics['optimizer_steps']}
    ck=checkpoint.save(folder/'after',models,optimizer,None,contract,next_cursor)
    result={'games':len(rows),'boundaries':sum(g['boundaries'] for g in games),'samples':len(samples),
        'learning':metrics,'update_audit':audit,'behavior_errors':errors,'target':target(models,optimizer,player_rng),
        'hashes':[r['storage']['sha256'] for r in records], 'checkpoint':binding(ck),
        'live':None if saved is None else binding(saved), 'cursor':next_cursor,
        'timing':{'collection':collection,'serialization':serialization,'packing_and_behavior_audit':packing_audit,
            'optimizer':update_seconds,'boundary_audit':audit_seconds},
        'primary_training_credit':len(rows) if training else 0,
        'disposable_validation_games':0 if training else len(rows),
        'gpu_peak':gpu_memory(c['device']),'gpu_reserved_limit':c['gpu_reserved_bytes']}
    write_json(folder/'rollout.json',result)
    return result


def outcomes(rows,games,ids,pool,seed,opponent,policy,phase):
    return [{'context_id':r['context_id'],'teams':r['teams'],'mode':r['mode'],'learner_side':r['learner_side'],
        'families':[pool['teams'][ids[t]]['family_id'] for t in r['teams']],
        'seed':seed,'opponent':opponent,'policy':policy,'phase':phase,
        'selected_opponent':r['opponent'],'reward':g['rewards'][r['learner_side']]} for r,g in zip(rows,games,strict=True)]


def evaluation_chunk(writer,pool,ids,models,rows,m,seed,opponent,policy,phase,deadline,folder):
    begin=time.perf_counter();games,batch,timing=collect(pool,ids,models,rows,m,deadline,failure=folder/'failure')
    start=time.perf_counter();writer.append(rows,games);timing['serialization_seconds']=time.perf_counter()-start
    start=time.perf_counter();_,errors=pack_and_audit(models,batch.policy,games,rows,m['learner'])
    timing['behavior_audit_seconds']=time.perf_counter()-start
    result=outcomes(rows,games,ids,m['pool'],seed,opponent,policy,phase)
    return result,dict(timing,complete_games=len(games),boundaries=sum(g['boundaries'] for g in games),
        total_seconds=time.perf_counter()-begin,errors=errors,gpu_peak=gpu_memory(m['design']['device']))


def evaluate(folder,pool,ids,models,base_rows,m,seed,phase,deadline):
    from .diverse_design import opponent_rows
    folder.mkdir();result=[];timings=[];final=models['learner'];width=m['design']['evaluation_chunk_games']
    try:
        for policy in m['design']['evaluation_policies']:
            models['learner']=final if policy=='final' else models['predecessor']
            for opponent in m['design']['evaluation_opponents']:
                rows=opponent_rows(base_rows,opponent);destination=folder/f'{policy}-{opponent}'
                writer=GameWriter(destination,rows,parameter_hash(models['learner']))
                for start in range(0,len(rows),width):
                    values,timing=evaluation_chunk(writer,pool,ids,models,rows[start:start+width],m,
                        seed,opponent,policy,phase,deadline,destination)
                    result+=values;timings.append(dict(timing,policy=policy,opponent=opponent))
                writer.finish()
    finally:models['learner']=final
    write_json(folder/'outcomes.json',result);write_json(folder/'timings.json',timings)
    return result
