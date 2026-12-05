"""One approved diverse continuation campaign, recovery and passive artifact audit."""
from __future__ import annotations
import copy
from pathlib import Path
import sys
import time

from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .campaign_preparation import binding, fresh_output, seal
from .diverse_design import authority, load, load_corpora, exposure, opponent_rows
from .diverse_learning import initialize, restore, rollout, evaluate, collect, store, pack_and_audit, outcomes
from .diverse_opponents import DiversePopulation, JointHeuristic
from .diverse_scope import DiversePool
from .diverse_statistics import final_statistics
from .experiment_design import worker_claim
from .experiment_storage import checked_index, read_batch
from .learning_experiment import audit_update, target, population_rng
from .provenance import file_hash, write_json, digest
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import parameter_hash
from .smoke_ppo import update, state_hash, rng_state
from .smoke_pilot import environment
from .batched_pilot import gpu_memory
from .three_team_pilot_audit import exact_manifest, normal_exit, optimizer_check


def contract(m,proposal,seed,*,diagnostic=False):
    return {'schema':'diverse-reference-session-v1','proposal':binding(Path(proposal)),
        'sources':m['sources'],'source_digest':m['source_digest'],'pool_sha256':digest(m['pool']),
        'seed':seed,'runtime':environment(m['design']['device']),'diagnostic':diagnostic}


def recovery(proposal,sha,integration,approval,root,saved,out,*,diagnostic=False):
    m=load(proposal,sha) if diagnostic else authority(proposal,sha,integration,approval,root)
    root=Path(root).resolve();saved=Path(saved).resolve();out=fresh_output(Path(out))
    require(saved.is_relative_to(root) and out==saved.parent/'replay','Recovery must belong to exact parent output')
    ct=archive.envelope(saved)['contract'];seed=ct['seed']
    require(saved==root/str(seed)/'round-1/live/run-manifest.json',
        'Recovery is limited to the one frozen live checkpoint per seed; copied prefixes rejected')
    if not diagnostic:
        import os,psutil
        born=archive.strict_json(root.parent/(root.name+'.host/child.json'))
        require(os.getppid()==born['pid'] and psutil.Process(born['pid']).create_time()==born['created'],
            'Only the original canonical worker may launch production recovery')
    # A cold child starts with Torch's default thread/determinism settings.
    # Establish the continuing runtime before fingerprint comparison; loading
    # the saved live checkpoint below restores the actual continuation RNG.
    models,optimizer,prior_steps=initialize(m,seed)
    require(ct==contract(m,proposal,seed,diagnostic=diagnostic),'Recovery contract/runtime drift')
    corpora=load_corpora(m)
    heuristic=JointHeuristic(archive.strict_json(archive.checked(m['dex'])));out.mkdir()
    with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),
            admission=None if diagnostic else integration,width=m['design']['pool_width'],optimized=True) as pool:
        batch,cursor=restore(saved,models,optimizer,pool,ct,heuristic)
        require(batch is not None and optimizer.state and cursor['games']>0,'Nonempty live continuation recovery required')
        prefixes=sum(len(s.history) for s in batch.sessions.values())
        games=batch.finish(failure_path=out/'failure');rng=population_rng(batch.policy)
        records=store(out/'games',batch.rows,games,parameter_hash(models['learner']))
        samples,errors=pack_and_audit(models,batch.policy,games,batch.rows,m['learner'])
        metrics=update(models['learner'],optimizer,samples,m['learner'])
    return seal(out,{'schema':'diverse-reference-recovery-v1','target':target(models,optimizer,rng),
        'learning':metrics,'hashes':[r['storage']['sha256'] for r in records],
        'prefix_boundaries':prefixes,'complete_replays':len(games),'new_training_credit':0,
        'proposal':binding(Path(proposal)),'behavior_errors':errors,'gpu_peak':gpu_memory(m['design']['device'])})


def recover_child(proposal,sha,integration,approval,root,live,*,diagnostic=False):
    from .diverse_host import run_owned
    live=Path(live)
    args=[sys.executable,'-u',str(ROOT/'scripts/selfplay_diverse_learning.py'),'_recover',
        '--proposal',str(Path(proposal).resolve()),'--sha256',sha,'--root',str(Path(root).resolve()),
        '--saved',str(live/'run-manifest.json'),'--out',str(live/'replay')]
    if diagnostic:args+=['--diagnostic']
    else:
        args+=['--integration',integration['path'],'--integration-sha256',integration['sha256'],
            '--approval',approval['path'],'--approval-sha256',approval['sha256']]
    command=run_owned(args,live.parent/'recovery-command',{'wall_seconds':900,'cpu_seconds':1800,
        'rss_bytes':8*2**30,'output_bytes':4*2**30},[live/'replay'])
    require(command['normal_completion'],'Fresh-process recovery failed; preserve without retry')
    return exact_manifest(live/'replay/run-manifest.json')


def check_recovery(replay,r):
    require(all(replay[k]==r[k] for k in ('target','learning','hashes'))
        and replay['prefix_boundaries']>0 and replay['complete_replays']==r['games']
        and replay['new_training_credit']==0,'Recovery state/optimizer/RNG/trajectory parity failure')
    require(replay['gpu_peak']['reserved_bytes']+r['gpu_peak']['reserved_bytes']<=r['gpu_reserved_limit'],
        'Aggregate parent/recovery PyTorch reservation exceeds frozen cap')


def learned_control(folder,m,proposal,corpora,models,rows,deadline):
    """Same reference simulator, original versus cached-projector adapter.

    This is reference adapter equivalence, never native cohort-mechanics parity.
    """
    folder.mkdir();ids=m['pool']['selected']['train'];rows=opponent_rows(rows,'predecessor');results={}
    for label,optimized in (('original',False),('cached',True)):
        from .experiment_storage import GameWriter
        writer=GameWriter(folder/label,rows,parameter_hash(models['learner']))
        with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),
                width=m['design']['pool_width'],optimized=optimized) as pool:
            for start in range(0,len(rows),32):
                _control_chunk(writer,pool,ids,models,rows[start:start+32],m,deadline,folder/f'{label}-{start}-failure')
        results[label]=writer.finish()
    require([r['semantic_sha256'] for r in results['original']]==[r['semantic_sha256'] for r in results['cached']],
        'Learned original/cached reference trajectories diverged')
    write_json(folder/'control.json',{'passed':True,'backend_executions':2*len(rows),
        'scope':'Same reference engine; adapter/projector equivalence only'})


def _control_chunk(writer,pool,ids,models,rows,m,deadline,failure):
    games,batch,_=collect(pool,ids,models,rows,m,deadline,failure=failure)
    pack_and_audit(models,batch.policy,games,rows,m['learner']);writer.append(rows,games)


def audit_learned_control(folder,m,models,rows):
    results=[];rows=opponent_rows(rows,'predecessor')
    for label in ('original','cached'):
        index=checked_index(folder/label,rows);results.append(index)
        for start in range(0,len(rows),32):
            part=rows[start:start+32];games=read_batch(folder/label,part,index[start:start+32])
            pack_and_audit(models,DiversePopulation(models,part,m['design']['maximum_inference_batch'],
                JointHeuristic(archive.strict_json(archive.checked(m['dex'])))),games,part,m['learner']);del games
    require([r['semantic_sha256'] for r in results[0]]==[r['semantic_sha256'] for r in results[1]],'Saved learned reference control mismatch')
    return 2*len(rows)


def execute(proposal,sha,integration,approval,out):
    m=authority(proposal,sha,integration,approval,out);worker_claim(m);out=fresh_output(Path(out));out.mkdir()
    c=m['design'];corpora=load_corpora(m);schedule=archive.strict_json(archive.checked(m['schedule']))
    begin=time.perf_counter();deadline=begin+c['wall_seconds'];summaries=[];all_outcomes=[]
    # Calibration is frozen, development-only, and cannot alter this proposal.
    from .diverse_diagnostic import calibration
    calibration(out/'calibration',m,proposal,corpora,deadline,full=True)
    for seed in c['training_seeds']:
        folder=out/str(seed);folder.mkdir();models,optimizer,prior_steps=initialize(m,seed)
        ct=contract(m,proposal,seed);write_json(folder/'contract.json',ct)
        cursor={'games':0,'steps':prior_steps};checkpoint.save(folder/'initial',models,optimizer,None,ct,cursor)
        rounds=[]
        with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),width=c['pool_width'],
                admission=integration,optimized=True) as pool:
            ids=m['pool']['selected']['train']
            for i,start in enumerate(range(0,c['games_per_seed'],c['games_per_rollout'])):
                rows=opponent_rows(schedule[str(seed)]['train'][start:start+c['games_per_rollout']],'current')
                r=rollout(folder/f'round-{i}',pool,ids,models,optimizer,rows,m,ct,cursor,deadline,training=True,pause=i==1)
                cursor=r['cursor'];rounds.append(r)
                if i==1:check_recovery(recover_child(proposal,sha,integration,approval,out,folder/'round-1/live'),r)
                write_json(folder/'rounds.json',rounds)
                write_json(out/'progress.json',{'seed':seed,'primary_games_this_seed':cursor['games'],
                    'optimizer_steps_this_seed':cursor['steps']-prior_steps,'completed_runs':summaries})
            write_json(folder/'exposure.json',exposure(opponent_rows(schedule[str(seed)]['train'],'current'),ids,m['pool']['teams']))
        # Each adapter has exactly one split; held-out IDs cannot reset training.
        for split in ('train','development','final'):
            with DiversePool(m,binding(Path(proposal)),corpora,archive.checked(m['build']),purpose=split,
                    width=c['pool_width'],admission=integration,optimized=True) as pool:
                all_outcomes+=evaluate(folder/(split+'-evaluation'),pool,m['pool']['selected'][split],models,
                    schedule[str(seed)][split+'-evaluation'],m,seed,split+'-evaluation',deadline)
        from .diverse_design import contexts
        rows=schedule[str(seed)]['learned-control']
        learned_control(folder/'learned-control',m,proposal,corpora,models,rows,deadline)
        summaries.append({'seed':seed,'games':cursor['games'],'optimizer_steps':cursor['steps']-prior_steps,
            'parent_optimizer_steps':prior_steps,'final_parameters':parameter_hash(models['learner'])})
        del models,optimizer
    write_json(out/'outcomes.json',all_outcomes)
    statistics=final_statistics(all_outcomes,m,schedule);write_json(out/'statistics.json',statistics);source_guard(m)
    return seal(out,{'schema':'diverse-learning-result-v1','proposal':binding(Path(proposal)),
        'integration':integration,'approval':approval,'runs':summaries,'statistics':statistics,
        'seconds':time.perf_counter()-begin,'execution_complete':True,'artifact_audit_complete':False,
        'new_native_team_admissions':0,'competitive_strength_claim':False})


def audit_round(folder,m,models,optimizer,ct,rows,before_checkpoint,prior_steps):
    """Read-only re-evaluation; reject frozen weights and fabricated PPO metrics."""
    heuristic=JointHeuristic(archive.strict_json(archive.checked(m['dex'])))
    _,cursor=restore(before_checkpoint,models,optimizer,None,ct,heuristic)
    optimizer_check(optimizer.state_dict(),m['learner'],prior_steps)
    records=checked_index(folder/'games',rows);games=read_batch(folder/'games',rows,records)
    pop=DiversePopulation(models,rows,m['design']['maximum_inference_batch'],heuristic)
    samples,errors=pack_and_audit(models,pop,games,rows,m['learner']);before=copy.deepcopy(models['learner']).eval()
    r=archive.strict_json(folder/'rollout.json')
    require(r['hashes']==[x['storage']['sha256'] for x in records] and r['samples']==len(samples)
        and r['games']==len(rows) and r['boundaries']==sum(g['boundaries'] for g in games)
        and r['learning']['parameter_before']==parameter_hash(before),'Diverse rollout receipt drift')
    import torch
    for row,game in zip(rows,games,strict=True):
        for side,stream in enumerate(game['trajectories']):
            key=(row['id'],side);role=pop.role(key)
            if role=='heuristic':continue
            gen=pop.uniform[key] if role=='uniform' else pop.banks[role].generators[key]
            for t in stream:
                a=t['actor'];n=len(a['preview_orders'] if a['phase']=='preview' else a['pairs'])
                torch.multinomial(torch.ones(n,device=pop.device),1,generator=gen)
    require(population_rng(pop)==r['target']['player_rng'],'Diverse player RNG consumption drift')
    _,next_cursor=restore(folder/'after/run-manifest.json',models,optimizer,None,ct,heuristic)
    require(next_cursor==r['cursor']=={'games':cursor['games']+len(rows),
        'steps':prior_steps+r['learning']['optimizer_steps']},'Diverse update cursor drift')
    optimizer_check(optimizer.state_dict(),m['learner'],next_cursor['steps'])
    verified=audit_update(r['learning'],samples,before,models['learner'],m['learner'])
    require(verified==r['update_audit'] and r['target']['optimizer']==state_hash(optimizer.state_dict())
        and r['target']['global_rng']==state_hash(rng_state())
        and r['target']['versions']=={k:parameter_hash(v) for k,v in models.items()}
        and all(parameter_hash(models[f'prior-{i}'])==row['parameters'] for i,row in enumerate(m['parent_checkpoints']))
        and parameter_hash(models['current'])==parameter_hash(models['learner']), 'Diverse audited update/frozen state drift')
    return verified,next_cursor


def audit_evaluation(folder,m,models,rows,ids,seed,phase):
    result=[];c=m['design'];final=models['learner'];heuristic=JointHeuristic(archive.strict_json(archive.checked(m['dex'])))
    try:
        for policy in c['evaluation_policies']:
            models['learner']=final if policy=='final' else models['predecessor']
            for opponent in c['evaluation_opponents']:
                scheduled=opponent_rows(rows,opponent);path=folder/f'{policy}-{opponent}';index=checked_index(path,scheduled)
                for start in range(0,len(scheduled),c['evaluation_chunk_games']):
                    part=scheduled[start:start+c['evaluation_chunk_games']]
                    games=read_batch(path,part,index[start:start+len(part)])
                    pop=DiversePopulation(models,part,c['maximum_inference_batch'],heuristic)
                    pack_and_audit(models,pop,games,part,m['learner'])
                    result+=outcomes(part,games,ids,m['pool'],seed,opponent,policy,phase)
                    del games,pop
    finally:models['learner']=final
    require(result==archive.strict_json(folder/'outcomes.json'),'Diverse evaluation outcome drift')
    return result


def audit(proposal,sha,result,out):
    m=load(proposal,sha);root=Path(result).parent;release=exact_manifest(result)
    require(release['proposal']==binding(Path(proposal)) and release['execution_complete'] is True,'Wrong diverse result')
    c=m['design'];rows=archive.strict_json(archive.checked(m['schedule']));outcomes_all=[];updates=[]
    counts={'primary_training_games':0,'evaluation_games':0,'recovery_replays':0,'learned_reference_control_executions':0}
    for seed in c['training_seeds']:
        folder=root/str(seed);models,optimizer,prior_steps=initialize(m,seed);ct=contract(m,proposal,seed)
        for i,start in enumerate(range(0,c['games_per_seed'],c['games_per_rollout'])):
            before=folder/('initial' if i==0 else f'round-{i-1}/after')/'run-manifest.json'
            selected=opponent_rows(rows[str(seed)]['train'][start:start+c['games_per_rollout']],'current')
            verified,cursor=audit_round(folder/f'round-{i}',m,models,optimizer,ct,selected,before,prior_steps)
            updates.append({'seed':seed,'round':i,'audit':verified});prior_steps=cursor['steps']
            counts['primary_training_games']+=len(selected)
            if i==1:
                normal_exit(archive.strict_json(folder/'round-1/recovery-command/command.json'),outer=True)
                check_recovery(exact_manifest(folder/'round-1/live/replay/run-manifest.json'),archive.strict_json(folder/'round-1/rollout.json'))
                counts['recovery_replays']+=len(selected)
        for split in ('train','development','final'):
            values=audit_evaluation(folder/(split+'-evaluation'),m,models,rows[str(seed)][split+'-evaluation'],
                m['pool']['selected'][split],seed,split+'-evaluation')
            outcomes_all+=values;counts['evaluation_games']+=len(values)
        from .diverse_design import contexts
        counts['learned_reference_control_executions']+=audit_learned_control(folder/'learned-control',m,models,rows[str(seed)]['learned-control'])
    from .diverse_diagnostic import audit_calibration
    counts['calibration_executions']=audit_calibration(root/'calibration',m,proposal,full=True)
    require(all(counts[k]==m['budget'][k] for k in counts),'Diverse exact execution floors failed')
    statistics=final_statistics(outcomes_all,m,rows)
    require(outcomes_all==archive.strict_json(root/'outcomes.json') and statistics==release['statistics']
        ==archive.strict_json(root/'statistics.json'),'Diverse final statistics failed reproduction')
    out=fresh_output(Path(out));out.mkdir();write_json(out/'update-audits.json',updates);source_guard(m)
    return seal(out,{'schema':'diverse-learning-audit-v1','proposal':binding(Path(proposal)),
        'result':binding(Path(result)),'verified_counts':counts,'verified_updates':len(updates),
        'statistics':statistics,'passed':True,'competitive_strength_claim':False})
