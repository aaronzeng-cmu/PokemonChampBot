"""Complete-episode, same-player terminal PPO and boundary-only safe checkpoints."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import random
import hashlib

import numpy as np
import torch

from . import archival_contract as archive
from .campaign_preparation import binding
from .provenance import digest,write_json,file_hash
from .restricted_capability import require
from .smoke_model import encode,from_json,collate,parameter_hash


def gae(rewards,values,terminated,gamma=1.,lam=.95):
    require(len(rewards)==len(values)==len(terminated)>0 and terminated[-1]
            and not any(terminated[:-1]),'Complete single-player episode required')
    advantages=np.zeros(len(values),dtype=np.float64);carry=0.
    for i in range(len(values)-1,-1,-1):
        nxt=0. if terminated[i] else values[i+1]
        delta=rewards[i]+gamma*nxt-values[i]
        carry=delta+gamma*lam*(not terminated[i])*carry;advantages[i]=carry
    return advantages,advantages+np.array(values)


@dataclass
class Sample:
    encoded:object
    candidate:int
    log_probability:float
    old_value:float
    advantage:float
    target:float
    phase:str
    side:int
    version:str


def prepare_game(game,model_config,version,gamma=1.,lam=.95):
    # Reject an entire censored game. The caller separately counts its cutoff.
    require(game['complete'] and game['terminated'] and not game['truncated'],'Incomplete games cannot train')
    require(sum(game['rewards'])==0 and all(r in (-1,0,1) for r in game['rewards']),'Signed zero-sum result required')
    result=[]
    for side,rows in enumerate(game['trajectories']):
        require(bool(rows) and rows[-1]['terminated'] and not rows[-1]['bootstrap_allowed'],'True terminal must not bootstrap')
        require(sum(t['reward'] for t in rows)==game['rewards'][side]
                and all(t['reward']==0 for t in rows[:-1]),'Terminal reward attribution changed')
        for i,t in enumerate(rows):
            require(t['side']==side and t['policy_version']==version and not t['truncated']
                    and t['episode']==rows[0]['episode'],'Mixed player/episode/behavior version')
            if i+1<len(rows):
                require(not t['terminated'] and t['bootstrap_allowed'] and t['next_actor']==rows[i+1]['actor'],
                        'Same-player next-decision chain is broken')
        advantages,targets=gae([t['reward'] for t in rows],[t['old_value'] for t in rows],
            [t['terminated'] for t in rows],gamma,lam)
        for t,a,target in zip(rows,advantages,targets,strict=True):
            encoded=encode(from_json(t['actor']),model_config)
            require(0<=t['candidate']<len(encoded.candidates),'Stored action outside original legality')
            result.append(Sample(encoded,t['candidate'],t['old_log_probability'],t['old_value'],
                float(a),float(target),t['phase'],side,version))
    return result


def evaluate_samples(model,samples,microbatch):
    device=next(model.parameters()).device;logs=[];values=[];entropies=[]
    with torch.no_grad():
        for offset in range(0,len(samples),microbatch):
            part=samples[offset:offset+microbatch];batch=collate([s.encoded for s in part],device)
            lp,v,h=model(batch);idx=torch.tensor([s.candidate for s in part],device=device)
            logs.extend(lp.gather(1,idx[:,None]).flatten().cpu().tolist());values.extend(v.cpu().tolist());entropies.extend(h.cpu().tolist())
    return np.array(logs),np.array(values),np.array(entropies)


def update(model,optimizer,samples,config):
    require(bool(samples) and len({s.version for s in samples})==1,'One frozen behavior batch required')
    model.eval();device=next(model.parameters()).device
    old=np.array([s.log_probability for s in samples]);oldvalues=np.array([s.old_value for s in samples])
    logs,values,entropy=evaluate_samples(model,samples,config['microbatch'])
    no_update=float(np.max(np.abs(logs-old)));value_error=float(np.max(np.abs(values-oldvalues)))
    require(no_update<=config['no_update_log_ratio_tolerance'] and value_error<=config['no_update_log_ratio_tolerance'],
            'Behavior-policy probability/value reproduction failed')
    advantage=np.array([s.advantage for s in samples],dtype=np.float64)
    mean,std=float(advantage.mean()),float(advantage.std());normalized=(advantage-mean)/max(std,1e-8)
    before=parameter_hash(model);epochs=[]
    for epoch in range(config['epochs']):
        optimizer.zero_grad(set_to_none=True);order=torch.randperm(len(samples)).tolist()
        metrics={'policy_loss':0.,'value_loss':0.,'entropy':0.,'approximate_kl':0.,'clip_fraction':0.}
        for offset in range(0,len(order),config['microbatch']):
            indices=order[offset:offset+config['microbatch']];part=[samples[i] for i in indices]
            batch=collate([s.encoded for s in part],device);lp,v,h=model(batch)
            idx=torch.tensor([s.candidate for s in part],device=device)
            logp=lp.gather(1,idx[:,None]).flatten();oldlp=torch.tensor(old[indices],device=device,dtype=torch.float32)
            adv=torch.tensor(normalized[indices],device=device,dtype=torch.float32)
            target=torch.tensor([s.target for s in part],device=device,dtype=torch.float32)
            delta=logp-oldlp;ratio=delta.exp()
            policy=-torch.minimum(ratio*adv,ratio.clamp(1-config['clip_ratio'],1+config['clip_ratio'])*adv).mean()
            value=(v-target).square().mean();ent=h.mean();loss=policy+config['value_coefficient']*value-config['entropy_coefficient']*ent
            require(bool(torch.isfinite(loss)) and bool(torch.isfinite(ratio).all()),'Nonfinite PPO objective')
            weight=len(part)/len(samples);(loss*weight).backward()
            metrics['policy_loss']+=float(policy.detach())*weight;metrics['value_loss']+=float(value.detach())*weight
            metrics['entropy']+=float(ent.detach())*weight
            metrics['approximate_kl']+=float(((ratio-1)-delta).mean().detach())*weight
            metrics['clip_fraction']+=float(((ratio-1).abs()>config['clip_ratio']).float().mean())*weight
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['max_gradient_norm'],error_if_nonfinite=True)
        require(float(norm)>0,'Zero learner gradient')
        optimizer.step()
        require(all(bool(torch.isfinite(p).all()) for p in model.parameters()),'Nonfinite updated parameters')
        after_logs,after_values,_=evaluate_samples(model,samples,config['microbatch'])
        log_ratio=after_logs-old;kl=float(np.mean(np.expm1(log_ratio)-log_ratio))
        metrics.update(epoch=epoch,gradient_norm_before_clip=float(norm),post_update_approximate_kl=kl,
            post_update_value_mse=float(np.mean((after_values-np.array([s.target for s in samples]))**2)))
        epochs.append(metrics)
        if kl>config['target_kl']:break
    require(parameter_hash(model)!=before,'Optimizer did not change parameters')
    return {'samples':len(samples),'preview_samples':sum(s.phase=='preview' for s in samples),
        'samples_per_player':[sum(s.side==i for s in samples) for i in range(2)],
        'behavior_version':samples[0].version,'no_update_max_abs_log_ratio':no_update,
        'no_update_max_abs_value_error':value_error,'advantage_mean':mean,'advantage_std':std,
        'initial_entropy':float(entropy.mean()),'initial_value_mse':float(np.mean((values-np.array([s.target for s in samples]))**2)),
        'epochs':epochs,'optimizer_steps':len(epochs),'parameter_before':before,'parameter_after':parameter_hash(model),
        'stopped_for_kl':epochs[-1]['post_update_approximate_kl']>config['target_kl']}


def rng_state():
    np_state=np.random.get_state()
    return {'python':random.getstate(),'numpy':[np_state[0],np_state[1].tolist(),*np_state[2:]],
        'torch':torch.get_rng_state(),'cuda':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state['python']);n=state['numpy'];np.random.set_state((n[0],np.array(n[1],dtype=np.uint32),*n[2:]))
    torch.set_rng_state(state['torch'])
    if state['cuda']:torch.cuda.set_rng_state_all(state['cuda'])


def state_hash(value):
    if torch.is_tensor(value):
        return digest({'tensor':hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest(),
            'dtype':str(value.dtype),'shape':list(value.shape)})
    if isinstance(value,dict):return digest([(str(type(k)),str(k),state_hash(v)) for k,v in sorted(value.items(),key=lambda r:(str(type(r[0])),str(r[0])))])
    if isinstance(value,(list,tuple)):return digest([state_hash(v) for v in value])
    return digest(value)


def save_checkpoint(folder,model,optimizer,contract,cursor,*,pending_games=0):
    folder=Path(folder);require(not folder.exists() and pending_games==0,'Fresh complete-episode checkpoint boundary required')
    folder.mkdir();temporary=folder/'state.pt.partial';path=folder/'state.pt'
    state={'schema':'restricted-ppo-checkpoint-state-v1','contract':contract,'cursor':cursor,
        'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':rng_state(),'pending_games':0}
    with temporary.open('xb') as stream:torch.save(state,stream);stream.flush();os.fsync(stream.fileno())
    os.replace(temporary,path)
    payload={'schema':'restricted-ppo-checkpoint-v1','contract':contract,'cursor':cursor,
        'parameter_sha256':parameter_hash(model),'state_sha256':state_hash(state),
        'checkpoint_scope':'Complete episodes only; no pending games, recurrence or league',
        'artifacts':{'state.pt':binding(path)}}
    write_json(folder/'run-manifest.json',payload|{'manifest_sha256':digest(payload)})
    return folder/'run-manifest.json'


def load_checkpoint(path,expected_sha256,model,optimizer,contract):
    path=Path(path);require(file_hash(path)==expected_sha256,'Checkpoint manifest hash changed')
    m=archive.manifest(path);require(m['schema']=='restricted-ppo-checkpoint-v1' and m['contract']==contract,'Checkpoint contract mismatch')
    source=archive.checked(m['artifacts']['state.pt'])
    state=torch.load(source,map_location='cpu',weights_only=True)
    require(state['schema']=='restricted-ppo-checkpoint-state-v1' and state['contract']==contract
            and state['pending_games']==0 and state['cursor']==m['cursor'] and state_hash(state)==m['state_sha256'],
            'Checkpoint state/cursor changed')
    model.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer']);restore_rng(state['rng'])
    require(parameter_hash(model)==m['parameter_sha256'],'Checkpoint parameters differ')
    return state['cursor']
