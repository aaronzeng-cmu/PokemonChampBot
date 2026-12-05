"""Source-bound P4 coordinate/tasks and bounded admitted PPO integration."""
from __future__ import annotations

import copy
import math
import shutil
import subprocess
import sys
import time

import torch

from . import archival_contract as archive
from . import coordinate_tasks
from . import session_checkpoint
from .batched_pilot import (EXTRA as BATCH_EXTRA, OLD_EXTRA, schedules, optimizer_for,
    write_games, gpu_memory)
from .campaign_preparation import binding, fresh_output, seal
from .coordinate_policy import (CoordinateModel, CoordinatePolicy, collector, prepare, resume_checkpoint, FEATURE_VERSION, MODEL_VERSION)
from .provenance import digest,file_hash,write_json
from .restricted_capability import ROOT,require
from .restricted_collector import UniformPolicy,collect_game
from .smoke_model import seed_runtime,parameter_hash,encode,collate,ACTION_VERSION
from .smoke_pilot import assets,environment,save_game,policy_metrics
from .smoke_ppo import update,save_checkpoint,state_hash,rng_state
from .training_adapter import RestrictedTrainingPool
from .validation_sources import import_closure

CONFIG='config/selfplay/coordinate_pilot.json'
EXTRA={CONFIG,'src/doubles/selfplay/actor_coordinates.py','src/doubles/selfplay/coordinate_policy.py',
    'src/doubles/selfplay/coordinate_tasks.py','src/doubles/selfplay/coordinate_pilot.py',
    'scripts/train_selfplay_coordinates.py','tests/selfplay/test_actor_coordinates.py',
    'tests/selfplay/test_coordinate_integration.py','tests/selfplay/test_coordinate_tasks.py'}


def configuration():
    c=archive.strict_json(ROOT/CONFIG)
    require(c['schema']=='restricted-coordinate-policy-pilot-v1' and c['rounds']==2 and c['games_per_round']==64
            and c['pool_width']==8 and c['maximum_inference_batch']==16 and c['pause_after_ticks']==5
            and c['tasks']['steps']==200,'Bounded coordinate design changed')
    return c


def sources(cap):
    names=import_closure(ROOT,set(cap._document['sources'])|OLD_EXTRA|BATCH_EXTRA|EXTRA)
    return {name:file_hash(ROOT/name) for name in sorted(names)}


def _freeze(out, hashes):
    for name in hashes:
        path=out/'source'/name;path.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,path)


def tasks(out,device):
    c=configuration();old,cap,_,_,dex,vocab=assets()
    return coordinate_tasks.run(out,device,c,old,vocab,archive.strict_json(dex),sources(cap))


def benchmark(out):
    out=fresh_output(out);c=configuration();old,cap,admission,admrow,dex,vocab=assets()
    _,rows,_=schedules(c);hashes=sources(cap);out.mkdir();_freeze(out,hashes);write_json(out/'schedule.json',rows)
    results=[];comparisons=[]
    for device in (['cpu','cuda'] if torch.cuda.is_available() else ['cpu']):
        previous=None
        for width in (1,c['pool_width']):
            seed_runtime(c['seed']);model=CoordinateModel(old['model'],vocab).to(device).eval()
            if device=='cuda':torch.cuda.reset_peak_memory_stats()
            with RestrictedTrainingPool(cap,width,admission=admission) as pool:
                batch=collector(pool,cap.team_ids,model,rows,maximum_batch=c['maximum_inference_batch'],training=True)
                from .actor_coordinates import canonical
                warm=encode(canonical(batch.sessions[0].views[0].actor).actor,model.config)
                for _ in range(3):
                    with torch.no_grad():model(collate([warm],device))
                if device=='cuda':torch.cuda.synchronize()
                start=time.perf_counter();games=batch.finish();seconds=time.perf_counter()-start
            require(all(g['complete'] for g in games),'Coordinate benchmark cutoff')
            case=f'{device}-width-{width}';records=write_games(out/case,rows,games,batch.policy.version)
            samples=[s for g in games for s in prepare(g,model.config,batch.policy.version)]
            tensors=collate([s.encoded for s in samples[:16]],device);start=time.perf_counter()
            for _ in range(4):
                model.zero_grad(set_to_none=True);lp,v,h=model(tensors)
                (-lp[:,0].mean()+v.square().mean()-.01*h.mean()).backward()
            if device=='cuda':torch.cuda.synchronize()
            backward=(time.perf_counter()-start)/4
            results.append({'case':case,'device':device,'width':width,'games':16,
                'boundaries':sum(g['boundaries'] for g in games),'collection_seconds':seconds,
                'games_per_collection_second':16/seconds,'model':dict(batch.policy.metrics),
                'microbatch16_forward_backward_seconds':backward,'gpu_peak':gpu_memory(device),
                'projected_round_seconds':seconds*4+backward*(64*sum(g['actor_decisions'] for g in games)/16/16)*2,
                'scope':'Admitted training reset, no optimizer;64-game collection plus two gradient passes projected, excluding packing/storage/audit'})
            if previous is not None:
                past,prior=previous
                require([r['semantic_sha256'] for r in records]==[r['semantic_sha256'] for r in prior],
                    'Coordinate batch width changed actions/actors/journals/results')
                errors={key:max(abs(a[key]-b[key]) for ga,gb in zip(past,games,strict=True)
                    for sa,sb in zip(ga['trajectories'],gb['trajectories'],strict=True)
                    for a,b in zip(sa,sb,strict=True)) for key in ('old_log_probability','old_value')}
                require(max(errors.values())<old['no_update_log_ratio_tolerance'],'Coordinate batching numerical mismatch')
                comparisons.append({'device':device,'semantic_trajectory_match':True,'maximum_absolute_errors':errors})
            previous=games,records
            write_json(out/'progress.json',{'cases':results,'comparisons':comparisons})
    chosen=min(results,key=lambda r:r['projected_round_seconds'])
    session_checkpoint.source_guard({'sources':hashes,'source_digest':digest(hashes)})
    return seal(out,{'schema':'coordinate-policy-benchmark-v1','sources':hashes,'source_digest':digest(hashes),
        'feature_version':FEATURE_VERSION,'model_version':MODEL_VERSION,'admission':admrow,'capability':binding(cap.path),'dex':binding(dex),
        'config':binding(ROOT/CONFIG),'measurements':results,'comparisons':comparisons,
        'recommended_device':chosen['device'],'recommended_width':chosen['width'],'pipeline_pass':True,
        'unique_contexts':16,'executions':len(results)*16,'optimizer_steps':0,'new_training_credit':0,'strength':'unmeasured'})


def evaluate(out,pool,cap,model,initial,rows,c,deadline=math.inf):
    from scripts.check_selfplay_runtime import ReferenceAdapter
    out.mkdir();reference=ReferenceAdapter(cap);results=[]
    try:
        for baseline in ('uniform','frozen-initial'):
            for backend,env in (('native',pool),('reference',reference)):
                for row in rows:
                    require(time.perf_counter()<deadline,'Coordinate evaluation wall cap')
                    side=row['learner_side'];policies=[None,None]
                    policies[side]=CoordinatePolicy(model,row['policy_seeds'][side],parameter_hash(model))
                    policies[1-side]=(UniformPolicy(row['policy_seeds'][1-side]) if baseline=='uniform' else
                        CoordinatePolicy(initial,row['policy_seeds'][1-side],parameter_hash(initial)))
                    start=time.perf_counter()
                    game=collect_game(env,0,[cap.team_ids[t] for t in row['teams']],row['seed'],policies,
                        information_mode=row['mode'],permutations=row['permutations'],maximum_boundaries=c['maximum_boundaries'],
                        training=backend=='native')
                    require(game['complete'],'Incomplete coordinate evaluation is not a draw')
                    sha=save_game(out/f'{baseline}-{backend}-{row["id"]}.json.gz',game)
                    results.append({'id':row['id'],'baseline':baseline,'backend':backend,'learner_side':side,
                        'reward':game['rewards'][side],'trajectory_sha256':sha,'boundaries':game['boundaries'],
                        'seconds':time.perf_counter()-start,'model':policy_metrics(policies),
                        'coordinate_seconds':sum(getattr(p,'coordinate_seconds',0.) for p in policies)})
                    write_json(out/'progress.json',{'completed_games':len(results),'last':results[-1]})
    finally:reference.close()
    for baseline in ('uniform','frozen-initial'):
        native=[(r['id'],r['trajectory_sha256']) for r in results if r['baseline']==baseline and r['backend']=='native']
        ref=[(r['id'],r['trajectory_sha256']) for r in results if r['baseline']==baseline and r['backend']=='reference']
        require(native==ref,'Coordinate native/reference complete trajectory mismatch')
    write_json(out/'games.json',results)
    outcomes={b:{name:sum(r['reward']==v for r in results if r['baseline']==b and r['backend']=='reference')
        for name,v in (('wins',1),('losses',-1),('draws',0))} for b in ('uniform','frozen-initial')}
    return {'matched':True,'games':len(results),'unique_games_per_baseline':len(rows),'outcomes':outcomes,
        'boundaries':sum(r['boundaries'] for r in results),'strength_claim':False,'scope':'Small fixed-seed two-team transfer check'}


def resume(out,checkpoint,checkpoint_sha,contract_path):
    out=fresh_output(out);out.mkdir();contract=archive.strict_json(contract_path)
    c=contract['coordinate_config'];old,cap,admission,_,_,vocab=assets();device=contract['runtime']['device']
    seed_runtime(c['seed']);require(environment(device)==contract['runtime'],'Coordinate resume environment changed')
    model=CoordinateModel(old['model'],vocab).to(device).eval();optimizer=optimizer_for(model,old)
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    with RestrictedTrainingPool(cap,contract['pool_width'],admission=admission) as pool:
        batch,cursor=resume_checkpoint(checkpoint,checkpoint_sha,model,optimizer,pool,contract)
        prefixes=sum(len(s.history) for s in batch.sessions.values());games=batch.finish()
    records=write_games(out/'games',batch.rows,games,batch.policy.version)
    samples=[s for g in games if g['complete'] for s in prepare(g,model.config,batch.policy.version)]
    metrics=update(model,optimizer,samples,old)
    target={'model':parameter_hash(model),'optimizer':state_hash(optimizer.state_dict()),
        'rng':state_hash(rng_state()),'player_generators':digest(batch.policy.state()['generators'])}
    return seal(out,{'schema':'coordinate-policy-fresh-process-resume-v1','checkpoint':binding(checkpoint),
        'contract':binding(contract_path),'cursor':cursor,'target':target,'learning':metrics,
        'games':len(games),'complete_games':sum(g['complete'] for g in games),'prefix_replay_boundaries':prefixes,
        'game_hashes':[r['storage']['sha256'] for r in records],'gpu_peak':gpu_memory(device),
        'optimizer_replay_steps':metrics['optimizer_steps'],'new_training_credit':0})


def run(out,benchmark_path,tasks_path,wall_seconds=900):
    import psutil
    out=fresh_output(out);c=configuration();old,cap,admission,admrow,dex,vocab=assets()
    bench=archive.manifest(benchmark_path);toy=archive.manifest(tasks_path);hashes=sources(cap)
    require(bench['schema']=='coordinate-policy-benchmark-v1' and bench['pipeline_pass'] and bench['sources']==hashes,
            'Passing exact coordinate benchmark required')
    require(toy['schema']=='canonical-policy-curated-tasks-v1' and toy['passed'] and toy['sources']==hashes
            and toy['config']==c['tasks'] and toy['training_credit']==0,'Passing exact curated task gates required')
    require(psutil.virtual_memory().available>6*2**30 and shutil.disk_usage(ROOT).free>3*2**30,'Insufficient coordinate pilot resources')
    device,width=bench['recommended_device'],bench['recommended_width'];seed_runtime(c['seed'])
    train,_,ev=schedules(c)
    contract={'schema':'restricted-coordinate-learner-contract-v1','coordinate_config':c,'learner_config':old,
        'sources':hashes,'source_digest':digest(hashes),'capability':binding(cap.path),'admission':admrow,
        'dex':binding(dex),'vocabulary':vocab,'runtime':environment(device),'pool_width':width,
        'benchmark':binding(benchmark_path),'curated_tasks':binding(tasks_path),'feature_version':FEATURE_VERSION,
        'model_version':MODEL_VERSION,
        'action_version':ACTION_VERSION,'storage_version':'actor-context-gzip-v1','collector_version':'canonical-batched-collector-v1',
        'train_schedule_sha256':digest(train),'evaluation_schedule_sha256':digest(ev),
        'initialization':'Independent from scratch; no diagnostic task weights, BC or prior checkpoint import'}
    out.mkdir();_freeze(out,hashes);write_json(out/'contract.json',contract)
    write_json(out/'train-schedule.json',train);write_json(out/'evaluation-schedule.json',ev)
    model=CoordinateModel(old['model'],vocab).to(device).eval();initial=copy.deepcopy(model).eval()
    optimizer=optimizer_for(model,old);begin=time.perf_counter();cpu=time.process_time();deadline=begin+wall_seconds
    save_checkpoint(out/'checkpoint-initial',model,optimizer,contract,{'round':0,'games':0,'optimizer_steps':0})
    if device=='cuda':torch.cuda.reset_peak_memory_stats()
    rounds=[];steps=0;pause=None;target=None
    with RestrictedTrainingPool(cap,width,admission=admission) as pool:
        for i in range(c['rounds']):
            rows=train[i*64:(i+1)*64];batch=collector(pool,cap.team_ids,model,rows,
                maximum_batch=c['maximum_inference_batch'],maximum_boundaries=c['maximum_boundaries'],training=True)
            start=time.perf_counter();pause_seconds=0.
            for _ in range(c['pause_after_ticks']):batch.tick()
            if i==1:
                require(optimizer.state and batch.sessions,'Coordinate live resume needs nonempty optimizer and unfinished games')
                paused_at=time.perf_counter()
                pause=session_checkpoint.save(out/'checkpoint-live',model,optimizer,batch,contract,
                    {'round':1,'games_before_round':64,'optimizer_steps':steps})
                pause_seconds=time.perf_counter()-paused_at
            while not batch.done:
                require(time.perf_counter()<deadline,'Coordinate pilot wall guard; no extension')
                batch.tick()
            games=[batch.completed[r['id']] for r in rows];collection=time.perf_counter()-start-pause_seconds
            start=time.perf_counter();records=write_games(out/f'round-{i}',rows,games,batch.policy.version);writing=time.perf_counter()-start
            start=time.perf_counter();samples=[s for g in games if g['complete'] for s in prepare(g,model.config,batch.policy.version)]
            packing=time.perf_counter()-start;start=time.perf_counter();learning=update(model,optimizer,samples,old);seconds=time.perf_counter()-start
            steps+=learning['optimizer_steps']
            rounds.append({'round':i,'complete_games':sum(g['complete'] for g in games),'discarded_cutoffs':sum(not g['complete'] for g in games),
                'boundaries':sum(g['boundaries'] for g in games),'actor_decisions':sum(g['actor_decisions'] for g in games),
                'model':dict(batch.policy.metrics),'collection_seconds':collection,'serialization_and_hash_seconds':writing,
                'packing_seconds':packing,'update_seconds':seconds,'pause_checkpoint_seconds':pause_seconds,
                'game_hashes':[r['storage']['sha256'] for r in records],'learning':learning})
            if i==1:
                target={'target':{'model':parameter_hash(model),'optimizer':state_hash(optimizer.state_dict()),
                    'rng':state_hash(rng_state()),'player_generators':digest(batch.policy.state()['generators'])},
                    'game_hashes':rounds[-1]['game_hashes'],'learning':learning}
                write_json(out/'resume-target.json',target)
            save_checkpoint(out/f'checkpoint-{i+1}',model,optimizer,contract,{'round':i+1,'games':(i+1)*64,'optimizer_steps':steps})
            write_json(out/'progress.json',{'phase':'training','completed_rounds':i+1,'rounds':rounds});del samples
        primary_gpu=gpu_memory(device)
        args=[sys.executable,'-u',str(ROOT/'scripts/train_selfplay_coordinates.py'),'--mode','resume','--out',str(out/'fresh-process-resume'),
            '--checkpoint',str(pause),'--checkpoint-sha',file_hash(pause),'--contract',str(out/'contract.json')]
        write_json(out/'resume-invocation.json',{'args':args,'cwd':str(ROOT)});start=time.perf_counter()
        with (out/'resume-stdout.txt').open('xb') as so,(out/'resume-stderr.txt').open('xb') as se:
            child=subprocess.Popen(args,cwd=ROOT,stdout=so,stderr=se);write_json(out/'resume-process.json',{'pid':child.pid})
            try:code=child.wait(timeout=max(1,deadline-time.perf_counter()))
            except subprocess.TimeoutExpired:
                child.kill();code=child.wait();write_json(out/'resume-exit.json',{'actual_exit':code,'timeout':True});raise
        write_json(out/'resume-exit.json',{'actual_exit':code,'timeout':False,'seconds':time.perf_counter()-start})
        require(code==0,'Coordinate fresh-process resume command failed')
        replay=archive.manifest(out/'fresh-process-resume/run-manifest.json')
        require(all(replay[k]==target[k] for k in ('target','game_hashes','learning')),'Coordinate resume diverged')
        evaluation=evaluate(out/'evaluation',pool,cap,model,initial,ev,old,deadline)
    session_checkpoint.source_guard(contract)
    require(sum(r['complete_games'] for r in rounds)==128 and not any(r['discarded_cutoffs'] for r in rounds),
            'Prospective128-game target failed; never replace/extend samples')
    return seal(out,{'schema':'restricted-coordinate-ppo-pilot-v1','contract':binding(out/'contract.json'),
        'source_count':len(hashes),'source_digest':digest(hashes),'feature_version':FEATURE_VERSION,
        'admission':admrow,'capability':binding(cap.path),'parameter_count':sum(p.numel() for p in model.parameters()),
        'rounds':rounds,'optimizer_steps':steps,'unique_training_games':128,
        'training_boundaries':sum(r['boundaries'] for r in rounds),'learner_decisions':sum(r['actor_decisions'] for r in rounds),
        'discarded_cutoffs':0,'fresh_process_resume':binding(out/'fresh-process-resume/run-manifest.json'),'resume_pass':True,
        'evaluation':evaluation,'primary_training_gpu_peak':primary_gpu,'full_parent_gpu_peak':gpu_memory(device),'child_gpu_peak':replay['gpu_peak'],
        'seconds':time.perf_counter()-begin,'parent_cpu_seconds':time.process_time()-cpu,'pipeline_pass':True,
        'admitted_teams':2,'strength':'unmeasured','scope':'P4 coordinate/tasks plus bounded integration; no broad P3/P4/P5 completion'})
