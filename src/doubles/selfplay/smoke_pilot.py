"""Bounded admitted PPO pipeline, exact boundary resume and live reference transfer."""
from __future__ import annotations

import copy
import gzip
import json
import math
import os
from pathlib import Path
import random
import shutil
import time

import numpy as np
import torch

from . import archival_contract as archive
from .campaign_preparation import binding,fresh_output,seal
from .provenance import canonical_bytes,digest,file_hash,write_json
from .restricted_capability import ROOT,RestrictedCapability,require
from .restricted_admission import RestrictedAdmission
from .restricted_collector import UniformPolicy,collect_game
from .training_adapter import RestrictedTrainingPool
from .smoke_model import (FEATURE_VERSION,ACTION_VERSION,SmokeModel,NeuralPolicy,
    from_json,encode,collate,parameter_hash,seed_runtime)
from .smoke_ppo import prepare_game,update,save_checkpoint,load_checkpoint,state_hash,rng_state
from .validation_sources import import_closure

CONFIG='config/selfplay/ppo_smoke.json'
EXTRA={CONFIG,'src/doubles/selfplay/smoke_model.py','src/doubles/selfplay/smoke_ppo.py',
    'src/doubles/selfplay/smoke_pilot.py','scripts/train_selfplay_smoke.py',
    'scripts/benchmark_selfplay_smoke.py','tests/selfplay/test_smoke_model.py',
    'tests/selfplay/test_smoke_ppo.py','tests/selfplay/test_smoke_checkpoint.py',
    'tests/selfplay/test_smoke_integration.py'}


def assets():
    c=archive.strict_json(ROOT/CONFIG)
    require(c['schema']=='restricted-ppo-smoke-v1' and c['gamma']==1. and c['rounds']==2
            and c['games_per_round']==64 and c['epochs']==2,'Bounded smoke configuration changed')
    caprow=c['capability'];cap=RestrictedCapability(ROOT/caprow['path'],caprow['sha256'])
    admission_path=ROOT/c['admission'];admrow=binding(admission_path)
    admission=RestrictedAdmission(cap,admission_path,admrow['sha256'])
    build=archive.manifest(cap.build_path);dex_path=archive.checked(build['artifacts']['dex.json']);dex=archive.strict_json(dex_path)
    vocabulary={k:max(row['numeric_id'] for row in dex[k]) for k in ('species','moves','items','abilities','natures')}
    return c,cap,admission,admrow,dex_path,vocabulary


def schedules(config):
    rng=random.Random(config['seed']);train=[];evaluation=[]
    def row(i):
        return {'id':i,'teams':list(((0,0),(1,0),(0,1),(1,1))[i%4]),'mode':('cts','ots')[(i//4)%2],
            'seed':[rng.randrange(65536) for _ in range(4)],'permutations':[rng.sample(list(range(6)),6) for _ in range(2)],
            'policy_seeds':[rng.randrange(2**31) for _ in range(2)]}
    for i in range(config['rounds']*config['games_per_round']):train.append(row(i))
    for i in range(config['evaluation_games_per_baseline']):evaluation.append(row(10000+i)|{'learner_side':(i//8)%2})
    require(len({tuple(r['seed']) for r in train+evaluation})==len(train)+len(evaluation),'Repeated pilot seed')
    return train,evaluation


def environment(device):
    return {'torch':str(torch.__version__),'numpy':str(np.__version__),'torch_module':binding(Path(torch.__file__)),
        'numpy_module':binding(Path(np.__file__)),'device':device,'threads':torch.get_num_threads(),
        'cuda_build':torch.version.cuda,'gpu':torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        'deterministic':torch.are_deterministic_algorithms_enabled(),'tf32':False,'dropout':0,
        'sdpa':'math','precision':'float32','cublas_workspace':os.environ.get('CUBLAS_WORKSPACE_CONFIG')}


def stable_game(game):
    return dict(game,trajectories=[[{k:v for k,v in t.items() if k!='episode'} for t in rows]
        for rows in game['trajectories']])


def save_game(path,game):
    data=canonical_bytes(stable_game(game))
    with gzip.GzipFile(filename=str(path),mode='xb',compresslevel=1,mtime=0) as stream:stream.write(data)
    return __import__('hashlib').sha256(data).hexdigest()


def policy_metrics(policies):
    return {'calls':sum(getattr(p,'calls',0) for p in policies),
        'encoding_seconds':sum(getattr(p,'encoding_seconds',0) for p in policies),
        'inference_seconds':sum(getattr(p,'inference_seconds',0) for p in policies),
        'maximum_context_chunks':max(getattr(p,'maximum_context_chunks',0) for p in policies)}


def collect_round(out,pool,cap,model,rows,config,deadline):
    out.mkdir();behavior=copy.deepcopy(model).eval();version=parameter_hash(behavior)
    samples=[];receipts=[];collection=packing=writing=0.;encoding=inference=0.;calls=maxchunks=0;cutoffs=0
    for row in rows:
        require(time.perf_counter()<deadline,'Pilot wall cap reached; no automatic extension')
        policies=[NeuralPolicy(behavior,s,version) for s in row['policy_seeds']]
        start=time.perf_counter()
        game=collect_game(pool,0,[cap.team_ids[t] for t in row['teams']],row['seed'],policies,
            information_mode=row['mode'],permutations=row['permutations'],maximum_boundaries=config['maximum_boundaries'],training=True)
        elapsed=time.perf_counter()-start;collection+=elapsed;m=policy_metrics(policies)
        encoding+=m['encoding_seconds'];inference+=m['inference_seconds'];calls+=m['calls'];maxchunks=max(maxchunks,m['maximum_context_chunks'])
        start=time.perf_counter();game_sha=save_game(out/f'game-{row["id"]:04}.json.gz',game);writing+=time.perf_counter()-start
        start=time.perf_counter()
        if game['complete']:samples.extend(prepare_game(game,model.config,version,config['gamma'],config['gae_lambda']))
        else:cutoffs+=1
        packing+=time.perf_counter()-start
        receipt={'id':row['id'],'complete':game['complete'],'truncated':game['truncated'],'boundaries':game['boundaries'],
            'actor_decisions':game['actor_decisions'],'rewards':game['rewards'],'trajectory_sha256':game_sha,
            'behavior_version':version,'collection_seconds':elapsed,'model':m}
        receipts.append(receipt);write_json(out/'progress.json',{'games':len(receipts),'cutoffs':cutoffs,'last':receipt})
    require(parameter_hash(behavior)==version,'Behavior policy changed during collection')
    write_json(out/'games.json',receipts)
    return samples,{'attempted_games':len(rows),'complete_games':len(rows)-cutoffs,'discarded_cutoffs':cutoffs,
        'boundaries':sum(r['boundaries'] for r in receipts),'actor_decisions':sum(r['actor_decisions'] for r in receipts),
        'behavior_version':version,'game_hashes':[r['trajectory_sha256'] for r in receipts],
        'trajectory_sha256':digest([r['trajectory_sha256'] for r in receipts]),
        'collection_seconds':collection,'learner_packing_seconds':packing,'serialization_seconds':writing,
        'model_encoding_seconds':encoding,'model_inference_seconds':inference,'model_calls':calls,
        'maximum_context_chunks':maxchunks,'complete_games_per_collection_second':(len(rows)-cutoffs)/collection}


def evaluate(out,pool,cap,model,initial,rows,config,deadline=math.inf):
    from scripts.check_selfplay_runtime import ReferenceAdapter
    out.mkdir();reference=ReferenceAdapter(cap);results=[]
    try:
        for baseline in ('uniform','frozen-initial'):
            for backend,env in (('native',pool),('reference',reference)):
                for row in rows:
                    require(time.perf_counter()<deadline,'Evaluation wall cap reached')
                    version=parameter_hash(model);policies=[None,None];learner=row['learner_side']
                    policies[learner]=NeuralPolicy(model,row['policy_seeds'][learner],version)
                    other=1-learner
                    policies[other]=(UniformPolicy(row['policy_seeds'][other]) if baseline=='uniform' else
                        NeuralPolicy(initial,row['policy_seeds'][other],parameter_hash(initial)))
                    begin=time.perf_counter()
                    game=collect_game(env,0,[cap.team_ids[t] for t in row['teams']],row['seed'],policies,
                        information_mode=row['mode'],permutations=row['permutations'],maximum_boundaries=config['maximum_boundaries'],training=backend=='native')
                    seconds=time.perf_counter()-begin
                    require(game['complete'],'Incomplete transfer evaluation; do not score as draw')
                    sha=save_game(out/f'{baseline}-{backend}-{row["id"]}.json.gz',game)
                    results.append({'baseline':baseline,'backend':backend,'id':row['id'],'learner_side':learner,
                        'reward':game['rewards'][learner],'boundaries':game['boundaries'],'trajectory_sha256':sha,
                        'seconds':seconds,'model':policy_metrics(policies)})
                    write_json(out/'progress.json',{'completed_games':len(results),'last':results[-1]})
    finally:reference.close()
    for baseline in ('uniform','frozen-initial'):
        n=[r for r in results if r['baseline']==baseline and r['backend']=='native'];r=[r for r in results if r['baseline']==baseline and r['backend']=='reference']
        require([(x['id'],x['trajectory_sha256']) for x in n]==[(x['id'],x['trajectory_sha256']) for x in r],
                'Neural-policy native/reference transfer mismatch')
    write_json(out/'games.json',results)
    outcomes={baseline:{name:sum(r['reward']==value for r in results if r['baseline']==baseline and r['backend']=='reference')
        for name,value in [('wins',1),('losses',-1),('draws',0)]} for baseline in ('uniform','frozen-initial')}
    return {'matched':True,'games':len(results),'unique_games_per_baseline':len(rows),'outcomes':outcomes,
        'boundaries':sum(r['boundaries'] for r in results),'seconds':sum(r['seconds'] for r in results),
        'strength_claim':False,'limitation':'Small fixed-seed pipeline transfer check on two teams; no competitive strength estimate'}


def benchmark(out):
    out=fresh_output(out);config,cap,adm,admrow,dex,vocab=assets();seed_runtime(config['seed'])
    model=SmokeModel(config['model'],vocab).eval()
    with RestrictedTrainingPool(cap,1,admission=adm) as pool:
        train,_=schedules(config);actors=[]
        for row in train[:8]:
            policies=[NeuralPolicy(model,s,parameter_hash(model)) for s in row['policy_seeds']]
            seen=[]
            class Recording:
                def __init__(self,p):self.policy=p
                def select(self,actor):seen.append(actor);return self.policy.select(actor)
            game=collect_game(pool,0,[cap.team_ids[t] for t in row['teams']],row['seed'],
                [Recording(p) for p in policies],information_mode=row['mode'],permutations=row['permutations'],training=True)
            require(game['complete'],'Calibration cutoff; report before launching pilot')
            actors.extend(seen[:2]+seen[-4:])
    encoded=[encode(a,config['model']) for a in actors];results=[]
    for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
        m=copy.deepcopy(model).to(device);b=collate([encoded[i*len(encoded)//16] for i in range(16)],device)
        for _ in range(3):
            with torch.no_grad():m(b)
        if device=='cuda':torch.cuda.synchronize()
        start=time.perf_counter()
        for i in range(96):
            with torch.no_grad():m(collate([encoded[i%len(encoded)]],device))
        if device=='cuda':torch.cuda.synchronize()
        inference=(time.perf_counter()-start)/96
        start=time.perf_counter()
        for _ in range(4):
            m.zero_grad(set_to_none=True);lp,v,h=m(b);loss=-lp[:,0].mean()+v.square().mean()-.01*h.mean();loss.backward()
        if device=='cuda':torch.cuda.synchronize()
        backward=(time.perf_counter()-start)/4
        results.append({'device':device,'single_actor_forward_with_transfer_seconds':inference,
            'microbatch16_forward_backward_seconds':backward,
            'projected_relative_model_seconds':6000*inference+750*backward,
            'gpu_peak_allocated_bytes':torch.cuda.max_memory_allocated() if device=='cuda' else 0})
    recommended=min(results,key=lambda r:r['projected_relative_model_seconds'])['device']
    out.mkdir()
    names=import_closure(ROOT,set(cap._document['sources'])|EXTRA)
    sources={n:file_hash(ROOT/n) for n in sorted(names)}
    return seal(out,{'schema':'ppo-smoke-device-preflight-v1','capability':binding(cap.path),'admission':admrow,
        'config':binding(ROOT/CONFIG),'parameter_count':sum(p.numel() for p in model.parameters()),
        'measurements':results,'recommended_device':recommended,'host':environment('calibration'),
        'sources':sources,'source_digest':digest(sources),'calibration_complete_games':8,
        'context_chunk_range':[min(len(r.context) for r in encoded),max(len(r.context) for r in encoded)],
        'projection':'Device ranking only, not runtime estimate:6000 single-actor calls+750 microbatch16 fwd/back calls; preview and late-game states from8 complete balanced admitted games',
        'pilot_training_started':False,'strength':'unmeasured'})


def run(out,device,wall_seconds=900):
    out=fresh_output(out);config,cap,adm,admrow,dex,vocab=assets();seed_runtime(config['seed'])
    require(device in ('cpu','cuda') and (device!='cuda' or torch.cuda.is_available()),'Unavailable device')
    import psutil
    require(psutil.virtual_memory().available>4*2**30 and shutil.disk_usage(ROOT).free>2*2**30,'Insufficient local smoke resources')
    names=import_closure(ROOT,set(cap._document['sources'])|EXTRA);hashes={n:file_hash(ROOT/n) for n in sorted(names)}
    train,ev=schedules(config);contract={'config':config,'sources':hashes,'source_digest':digest(hashes),
        'capability':binding(cap.path),'admission':admrow,'dex':binding(dex),'feature_version':FEATURE_VERSION,
        'action_version':ACTION_VERSION,'runtime':environment(device),'train_schedule_sha256':digest(train),
        'evaluation_schedule_sha256':digest(ev),'vocabulary':vocab,'initialization':'from-scratch seeded PyTorch; no BC/pretrained policy'}
    out.mkdir();write_json(out/'contract.json',contract);write_json(out/'train-schedule.json',train);write_json(out/'evaluation-schedule.json',ev)
    for name in names:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    begin=time.perf_counter();cpu=time.process_time();deadline=begin+wall_seconds
    model=SmokeModel(config['model'],vocab).to(device).eval();initial=copy.deepcopy(model).eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'],
        betas=tuple(config['adam_betas']),eps=config['adam_epsilon'])
    initial_checkpoint=save_checkpoint(out/'checkpoint-initial',model,optimizer,contract,{'round':0,'games':0,'optimizer_steps':0})
    rounds=[];checkpoints=[];steps=0
    try:
        with RestrictedTrainingPool(cap,1,admission=adm) as pool:
            for i in range(config['rounds']):
                part=train[i*config['games_per_round']:(i+1)*config['games_per_round']]
                samples,collected=collect_round(out/f'round-{i}',pool,cap,model,part,config,deadline)
                require(bool(samples),'No complete samples available')
                start=time.perf_counter();metrics=update(model,optimizer,samples,config);seconds=time.perf_counter()-start
                steps+=metrics['optimizer_steps'];rounds.append({'collection':collected,'learning':metrics,'update_seconds':seconds})
                checkpoint=save_checkpoint(out/f'checkpoint-{i+1}',model,optimizer,contract,
                    {'round':i+1,'games':(i+1)*config['games_per_round'],'optimizer_steps':steps})
                checkpoints.append(checkpoint);write_json(out/'progress.json',{'phase':'trained','round':i+1,'games':(i+1)*config['games_per_round'],'optimizer_steps':steps})
                del samples
            target={'model':parameter_hash(model),'optimizer':state_hash(optimizer.state_dict()),'rng':state_hash(rng_state())}
            resumed=SmokeModel(config['model'],vocab).to(device).eval()
            resumed_optimizer=torch.optim.AdamW(resumed.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay'],
                betas=tuple(config['adam_betas']),eps=config['adam_epsilon'])
            cursor=load_checkpoint(checkpoints[0],file_hash(checkpoints[0]),resumed,resumed_optimizer,contract)
            require(cursor['round']==1,'Unexpected resume cursor')
            samples,recollected=collect_round(out/'resume-round-1',pool,cap,resumed,train[config['games_per_round']:],config,deadline)
            start=time.perf_counter();relearned=update(resumed,resumed_optimizer,samples,config);resume_update=time.perf_counter()-start
            require(recollected['game_hashes']==rounds[1]['collection']['game_hashes'],'Resumed rollout differs')
            actual={'model':parameter_hash(resumed),'optimizer':state_hash(resumed_optimizer.state_dict()),'rng':state_hash(rng_state())}
            require(target==actual and relearned==rounds[1]['learning'],'Resumed model/optimizer/RNG/update differs')
            resume={'matched':True,'cursor':cursor,'primary_state':target,'resumed_state':actual,
                'replayed_games':recollected['complete_games'],'replay_optimizer_steps':relearned['optimizer_steps'],
                'collection':recollected,'update_seconds':resume_update}
            write_json(out/'resume.json',resume);del samples
            transfer=evaluate(out/'evaluation',pool,cap,model,initial,ev,config,deadline)
        require(all(file_hash(ROOT/n)==h for n,h in hashes.items()),'Pilot source changed during execution')
        completed=sum(r['collection']['complete_games'] for r in rounds);cutoffs=sum(r['collection']['discarded_cutoffs'] for r in rounds)
        require(completed==len(train) and cutoffs==0,'Bounded complete-game target not met; retain cutoff evidence')
        summary={'schema':'restricted-ppo-smoke-result-v1','pipeline_pass':True,'contract':binding(out/'contract.json'),
            'source_digest':contract['source_digest'],'source_count':len(hashes),'admission':admrow,
            'admitted_teams':2,'complete_training_games':completed,'attempted_training_games':len(train),'discarded_cutoffs':cutoffs,
            'target_complete_games_met':completed==len(train),'learner_decisions':sum(r['learning']['samples'] for r in rounds),
            'parameter_count':sum(p.numel() for p in model.parameters()),'rounds':rounds,'optimizer_steps':steps,
            'actual_optimizer_step_executions_including_resume':steps+resume['replay_optimizer_steps'],
            'resume':resume,'reference_evaluation':transfer,'initial_parameter_sha256':parameter_hash(initial),
            'final_parameter_sha256':parameter_hash(model),'elapsed_seconds':time.perf_counter()-begin,
            'parent_cpu_seconds':time.process_time()-cpu,'device':device,'torch_threads':torch.get_num_threads(),
            'checkpoints':[binding(initial_checkpoint),*[binding(p) for p in checkpoints]],
            'strength':'unmeasured','scope':'Two-team functional pipeline only; scaling performance and full P4/P5 acceptance remain open'}
        write_json(out/'result.json',summary);return seal(out,summary)
    except BaseException as exc:
        write_json(out/'failure.json',{'type':type(exc).__name__,'message':str(exc),'elapsed_seconds':time.perf_counter()-begin,
            'parent_cpu_seconds':time.process_time()-cpu,'optimizer_steps_completed':steps,'training_rounds':len(rounds)})
        raise
