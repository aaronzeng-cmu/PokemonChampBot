"""Review-gated144-game PPO integration and144-backend transfer evaluation.

This module is prepared, but no optimizer step is authorized by runtime admission
alone. The exact independent review fixes one canonical fresh output directory.
"""
from __future__ import annotations

import copy
from pathlib import Path
import shutil
import sys
import time

import torch

from . import archival_contract as archive, session_checkpoint
from .batched_pilot import optimizer_for, write_games, semantic_game, gpu_memory
from .campaign_preparation import binding, fresh_output, seal
from .coordinate_policy import CoordinateModel, CoordinatePolicy, collector, prepare, resume_checkpoint
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .restricted_collector import collect_game, UniformPolicy
from .smoke_model import seed_runtime, parameter_hash
from .smoke_ppo import save_checkpoint, update
from .three_team_adapter import ThreeTeamTrainingPool
from .three_team_learner import accepted_review, contract
from .three_team_learner_diagnostic import checked_samples, finish, state_target, run_child, complete


def authority(plan,sha,diagnostic,diagnostic_sha,review,review_sha,out):
    m,d,r=accepted_review(plan,sha,diagnostic,diagnostic_sha,review,review_sha,out)
    require(d['benchmark']['recommended_device'] in ('cpu','cuda')
        and d['benchmark']['recommended_width'] in (1,6),'Reviewed device/batch selection changed')
    return m,d,r


def pilot_contract(m,d,plan,diagnostic,review):
    result=contract(m,plan,d['benchmark']['recommended_device'],d['benchmark']['recommended_width'])
    reviewed_runtime=archive.strict_json(Path(diagnostic).parent/'contract.json')['runtime']
    require(result['runtime']==dict(reviewed_runtime,device=d['benchmark']['recommended_device']),
        'Reviewed learner environment changed; exact diagnostic runtime required')
    return result | {'diagnostic':binding(Path(diagnostic)),'independent_learner_review':binding(Path(review))}


def resume(out,plan,sha,diagnostic,diagnostic_sha,review,review_sha,pilot_root,checkpoint,checkpoint_sha,contract_path):
    root=Path(pilot_root).resolve();out=fresh_output(out)
    m,d,_=authority(plan,sha,diagnostic,diagnostic_sha,review,review_sha,root)
    require(out==root/'fresh-process-resume' and Path(checkpoint).resolve()==root/'live/run-manifest.json'
        and Path(contract_path).resolve()==root/'contract.json','Resume must belong to the one approved pilot')
    from .three_team_learner import load_plan
    _,_,cap,admission=load_plan(plan,sha)
    ct=archive.strict_json(contract_path);seed_runtime(m['design']['seed'])
    require(ct==pilot_contract(m,d,plan,diagnostic,review),'Pilot resume contract changed')
    device=ct['runtime']['device'];model=CoordinateModel(m['learner']['model'],m['vocabulary']).to(device).eval()
    optimizer=optimizer_for(model,m['learner']);out.mkdir()
    with ThreeTeamTrainingPool(cap,ct['pool_width'],admission=admission) as pool:
        batch,cursor=resume_checkpoint(checkpoint,checkpoint_sha,model,optimizer,pool,ct)
        require(optimizer.state and cursor['round']==1,'Nonempty optimizer and second round required')
        prefixes=sum(len(s.history) for s in batch.sessions.values());games,_=finish(batch)
    records=write_games(out/'games',batch.rows,games,batch.policy.version)
    samples,checks=checked_samples(games,model,batch.policy.version,m['learner'])
    learning=update(model,optimizer,samples,m['learner'])
    return seal(out,{'schema':'three-team-ppo-resume-v1','plan':binding(Path(plan)),
        'checkpoint':binding(Path(checkpoint)),'contract':binding(Path(contract_path)),
        'cursor':cursor,'target':state_target(model,optimizer,batch),'learning':learning,'checks':checks,
        'prefix_replay_boundaries':prefixes,'game_hashes':[r['storage']['sha256'] for r in records],
        'complete_games':len(games),'optimizer_replay_steps':learning['optimizer_steps'],
        'new_training_credit':0,'strength':'unmeasured'})


def evaluate(out,pool,cap,model,initial,rows,c,deadline):
    from scripts.check_selfplay_runtime import ReferenceAdapter
    out.mkdir();reference=ReferenceAdapter(cap);results=[];outcomes={}
    try:
        for baseline in c['baselines']:
            versions={}
            for backend,env in (('native',pool),('reference',reference)):
                games=[]
                for row in rows:
                    require(time.perf_counter()<deadline,'Evaluation wall guard; no replacement')
                    side=row['learner_side'];policies=[None,None]
                    policies[side]=CoordinatePolicy(model,row['policy_seeds'][side],parameter_hash(model))
                    policies[1-side]=UniformPolicy(row['policy_seeds'][1-side]) if baseline=='uniform' else CoordinatePolicy(
                        initial,row['policy_seeds'][1-side],parameter_hash(initial))
                    begin=time.perf_counter()
                    game=collect_game(env,0,[cap.team_ids[t] for t in row['teams']],row['seed'],policies,
                        information_mode=row['mode'],permutations=row['permutations'],
                        maximum_boundaries=c['maximum_boundaries'],training=backend=='native')
                    complete([game]);games.append(game)
                    results.append({'id':row['id'],'baseline':baseline,'backend':backend,'learner_side':side,
                        'reward':game['rewards'][side],'boundaries':game['boundaries'],
                        'semantic_sha256':digest(semantic_game(game)),'execution_seconds':time.perf_counter()-begin})
                    write_json(out/'progress.json',{'completed_executions':len(results),'last':results[-1]})
                versions[backend]=write_games(out/f'{baseline}-{backend}',rows,games,parameter_hash(model))
            require([r['semantic_sha256'] for r in versions['native']]==[r['semantic_sha256'] for r in versions['reference']],
                'Learned native/reference trajectory mismatch')
            outcomes[baseline]={name:sum(r['reward']==reward for r in results if r['backend']=='reference' and r['baseline']==baseline)
                for name,reward in (('wins',1),('losses',-1),('draws',0))}
    finally:reference.close()
    write_json(out/'games.json',results)
    return {'backend_executions':len(results),'boundaries':sum(r['boundaries'] for r in results),
        'unique_contexts_per_baseline':len(rows),'matched':True,'outcomes':outcomes,
        'strength_claim':False,'scope':'Small fixed-seed three-team transfer diagnostic, not broad strength measurement'}


def run(out,plan,sha,diagnostic,diagnostic_sha,review,review_sha):
    import psutil
    out=fresh_output(out);m,d,r=authority(plan,sha,diagnostic,diagnostic_sha,review,review_sha,out)
    from .three_team_learner import load_plan
    _,rows,cap,admission=load_plan(plan,sha);c=m['design']
    require(psutil.virtual_memory().available>6*2**30 and shutil.disk_usage(ROOT).free>3*2**30,
        'Insufficient bounded pilot resources')
    device=d['benchmark']['recommended_device'];seed_runtime(c['seed'])
    ct=pilot_contract(m,d,plan,diagnostic,review);out.mkdir() # atomic canonical one-attempt claim
    write_json(out/'contract.json',ct);write_json(out/'schedule.json',rows)
    model=CoordinateModel(m['learner']['model'],m['vocabulary']).to(device).eval()
    initial=copy.deepcopy(model).eval();optimizer=optimizer_for(model,m['learner'])
    require(parameter_hash(model)==d['initial_parameter_sha256'],'From-scratch initialization changed')
    begin=time.perf_counter();deadline=begin+c['wall_seconds'];rounds=[];steps=0
    save_checkpoint(out/'initial',model,optimizer,ct,{'round':0,'games':0,'optimizer_steps':0})
    with ThreeTeamTrainingPool(cap,ct['pool_width'],admission=admission) as pool:
        for i in range(c['rounds']):
            schedule=rows['training'][i*72:(i+1)*72]
            start=time.perf_counter();checkpoint_seconds=0.
            batch=collector(pool,cap.team_ids,model,schedule,maximum_batch=c['maximum_inference_batch'],
                maximum_boundaries=c['maximum_boundaries'],training=True)
            for _ in range(c['pause_after_ticks']):batch.tick()
            if i==1:
                require(optimizer.state and batch.sessions,'Nonempty optimizer/live pilot checkpoint required')
                save_start=time.perf_counter()
                pause=session_checkpoint.save(out/'live',model,optimizer,batch,ct,{'round':1,'games':72,'optimizer_steps':steps})
                checkpoint_seconds=time.perf_counter()-save_start
            games,_=finish(batch,deadline);seconds=time.perf_counter()-start-checkpoint_seconds
            start=time.perf_counter();records=write_games(out/f'round-{i}',schedule,games,batch.policy.version)
            writing=time.perf_counter()-start;samples,checks=checked_samples(games,model,batch.policy.version,m['learner'])
            start=time.perf_counter();learning=update(model,optimizer,samples,m['learner']);update_seconds=time.perf_counter()-start
            steps+=learning['optimizer_steps'];target=state_target(model,optimizer,batch)
            rounds.append({'round':i,'complete_games':len(games),'boundaries':sum(g['boundaries'] for g in games),
                'collection_seconds':seconds,'serialization_seconds':writing,'checkpoint_seconds':checkpoint_seconds,
                'update_seconds':update_seconds,'checks':checks,'learning':learning,'target':target,
                'game_hashes':[r['storage']['sha256'] for r in records]})
            save_checkpoint(out/f'checkpoint-{i+1}',model,optimizer,ct,{'round':i+1,'games':72*(i+1),'optimizer_steps':steps})
            write_json(out/'progress.json',{'phase':'training','rounds':rounds})
        args=[sys.executable,'-u',str(ROOT/'scripts/train_selfplay_three_team.py'),'resume-pilot','--out',str(out/'fresh-process-resume'),
            '--plan',str(Path(plan).resolve()),'--sha256',sha,'--diagnostic',str(Path(diagnostic).resolve()),
            '--diagnostic-sha256',diagnostic_sha,'--review',str(Path(review).resolve()),'--review-sha256',review_sha,
            '--pilot-root',str(out),'--checkpoint',str(pause),'--checkpoint-sha256',file_hash(pause),'--contract',str(out/'contract.json')]
        run_child(args,out/'resume-command',max(1,deadline-time.perf_counter()))
        replay=archive.manifest(out/'fresh-process-resume/run-manifest.json')
        require(all(replay[k]==rounds[-1][k] for k in ('target','learning','game_hashes')), 'Pilot optimizer/RNG recovery diverged')
        evaluation=evaluate(out/'evaluation',pool,cap,model,initial,rows['evaluation'],c,deadline)
    load_plan(plan,sha)
    require(sum(r['complete_games'] for r in rounds)==144 and evaluation['backend_executions']==144,
        'Exact bounded pilot floors failed')
    return seal(out,{'schema':'three-team-bounded-ppo-pilot-v1','plan':binding(Path(plan)),
        'independent_review':binding(Path(review)),'contract':binding(out/'contract.json'),'rounds':rounds,
        'unique_training_games':144,'optimizer_steps':steps,'cutoffs':0,'resume_pass':True,
        'fresh_process_resume':binding(out/'fresh-process-resume/run-manifest.json'),'evaluation':evaluation,
        'seconds':time.perf_counter()-begin,'gpu_peak':gpu_memory(device),'pipeline_pass':True,
        'training_teams_admitted':3,'learner_scaling_allowed':False,'strength':'unmeasured'})
