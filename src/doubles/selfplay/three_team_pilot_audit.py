"""Read-only audit of the accepted three-team PPO pilot, recovery and evaluation.

No battle reset or optimizer update occurs here. Keep this auditor separate from
the327 accepted execution sources. Exact source, schedule and artifact membership
checks bind its results; file hashes and semantic trajectory hashes have distinct
roles. Recovery replays and paired backends never receive new learning credit.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path
import shutil
import time

import numpy as np
import torch

from . import archival_contract as archive, rollout_storage as storage
from .actor_coordinates import canonical
from .batched_pilot import semantic_game, optimizer_for
from .batched_rollout import actor_hash
from .campaign_preparation import binding, fresh_output, seal
from .coordinate_policy import CoordinateModel, prepare
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import seed_runtime, parameter_hash, from_json, encode
from .smoke_ppo import evaluate_samples, Sample, state_hash
from .three_team_learner import load_plan, accepted_review
from .three_team_learner_pilot import pilot_contract
from .three_team_learner_diagnostic import checked_samples
from .validation_sources import import_closure

EXTRA = {'src/doubles/selfplay/three_team_pilot_audit.py',
    'scripts/audit_selfplay_three_team_pilot.py', 'tests/selfplay/test_three_team_pilot_audit.py'}


def exact_manifest(path):
    path=Path(path).resolve();m=archive.manifest(path)
    actual={p.relative_to(path.parent).as_posix() for p in path.parent.rglob('*') if p.is_file() and p!=path}
    require(actual==set(m['artifacts']), 'Sealed artifact membership changed')
    require(all(Path(row['path']).resolve()==(path.parent/name).resolve()
        for name,row in m['artifacts'].items()), 'Artifact name/path substitution')
    return m


def normal_exit(command, *, outer=False):
    key='exit_code' if outer else 'actual_exit'
    require(type(command.get(key)) is int and command[key]==0 and command.get('timeout') is False,
        'Durable normal integer-zero exit required')
    if outer:
        require(command.get('normal_completion') is True
            and command.get('surviving_descendants_before_cleanup')==[]
            and command.get('owned_cleanup_pids')==[], 'Incomplete process-tree completion')


def finite_tree(value):
    if isinstance(value,dict):return all(finite_tree(v) for v in value.values())
    if isinstance(value,(list,tuple)):return all(finite_tree(v) for v in value)
    if isinstance(value,float):return math.isfinite(value)
    if torch.is_tensor(value):return bool(torch.isfinite(value).all())
    return True


def load_group(folder, rows):
    folder=Path(folder);records=archive.strict_json(folder/'games.json')
    require(type(records) is list and [r['id'] for r in records]==[r['id'] for r in rows],
        'Missing, duplicate, reordered or foreign scheduled game')
    expected={f'game-{r["id"]}.json.gz' for r in rows}|{'games.json'}
    require({p.name for p in folder.iterdir() if p.is_file()}==expected
        and all(p.is_file() for p in folder.iterdir()), 'Stored game membership changed')
    games=[]
    for row,record in zip(rows,records,strict=True):
        require(record['file']==f'game-{row["id"]}.json.gz', 'Game filename substitution')
        path=folder/record['file'];require(path.stat().st_size==record['storage']['bytes'], 'Stored size differs')
        game=storage.read(path,record['storage']['sha256'])
        require(game['complete'] is True and game['terminated'] is True and game['truncated'] is False,
            'Partial or censored game cannot pass')
        require(record['complete'] is True and all(record[k]==game[k] for k in ('boundaries','actor_decisions','rewards'))
            and digest(semantic_game(game))==record['semantic_sha256'], 'Game receipt differs from stored values')
        games.append(game)
    return records,games


def validate_stream(game,side,version):
    require(type(game['boundaries']) is int and game['boundaries']>0
        and len(game['trajectories'])==2 and len(game['rewards'])==2
        and all(type(v) is int and v in (-1,0,1) for v in game['rewards'])
        and sum(game['rewards'])==0 and sum(map(len,game['trajectories']))==game['actor_decisions'],
        'Malformed result/decision counts')
    rows=game['trajectories'][side];require(rows, 'Missing player decisions')
    last=-1
    for i,t in enumerate(rows):
        require(type(t['candidate']) is int and type(t['side']) is int and t['side']==side
            and type(t['boundary']) is int and last<t['boundary']<game['boundaries']
            and t['episode']==rows[0]['episode'] and t['policy_version']==version
            and t['phase']==t['actor']['phase'] and t['phase'] not in ('wait','terminal')
            and t['truncated'] is False and math.isfinite(t['old_log_probability']) and t['old_log_probability']<=0
            and math.isfinite(t['old_value']) and -1<=t['old_value']<=1, 'Invalid actor/player/behavior clock')
        last=t['boundary']
        if i+1<len(rows):
            require(t['reward']==0 and t['terminated'] is False and t['bootstrap_allowed'] is True
                and t['next_actor']==rows[i+1]['actor'], 'Raw same-player chain changed')
        else:
            require(t['terminated'] is True and t['bootstrap_allowed'] is False
                and t['reward']==game['rewards'][side] and t['next_actor']['phase']=='terminal', 'Terminal reward/bootstrap changed')
        actor=from_json(t['actor']);count=len(actor.preview_orders if actor.phase=='preview' else actor.pairs)
        require(0<=t['candidate']<count, 'Illegal stored candidate')
    return rows


def optimizer_check(state, config, steps):
    require(finite_tree(state), 'Nonfinite optimizer/checkpoint state')
    require(all(g['lr']==config['learning_rate'] and g['weight_decay']==config['weight_decay']
        and tuple(g['betas'])==tuple(config['adam_betas']) and g['eps']==config['adam_epsilon']
        for g in state['param_groups']), 'Optimizer settings changed')
    require(bool(state['state'])==(steps>0), 'Unexpected optimizer initialization')
    for row in state['state'].values():
        require(set(row)=={'step','exp_avg','exp_avg_sq'} and float(row['step'])==steps
            and row['exp_avg'].shape==row['exp_avg_sq'].shape and bool((row['exp_avg_sq']>=0).all()),
            'AdamW state/step count changed')


def checkpoint(path,contract,model,config,steps,live=False):
    m=exact_manifest(path);state=torch.load(archive.checked(m['artifacts']['state.pt']),map_location='cpu',weights_only=True)
    require(m['schema']==('learner-native-session-checkpoint-v1' if live else 'restricted-ppo-checkpoint-v1'),
        'Wrong checkpoint envelope schema')
    schema='learner-native-session-state-v1' if live else 'restricted-ppo-checkpoint-state-v1'
    require(state['schema']==schema and state['contract']==contract and m['contract']==contract
        and state['cursor']==m['cursor'] and state_hash(state)==m['state_sha256'], 'Checkpoint state/contract drift')
    model.load_state_dict(state['model'],strict=True)
    require(parameter_hash(model)==m['parameter_sha256'], 'Checkpoint parameter hash differs')
    optimizer_check(state['optimizer'],config,steps)
    if not live:require(state['pending_games']==0, 'Pending game in complete checkpoint')
    return m,state


def generator_states(rows,games,device,prefixes=None):
    """Reproduce stream advancement from candidate counts, without choosing actions.

    For the fixed num_samples=1, positive float32 law, multinomial RNG consumption
    depends on shape/device, not the probability values. CPU/CUDA regressions
    separately check this before using it to audit saved stream states.
    """
    result=[]
    for row,game in zip(rows,games,strict=True):
        for side in (0,1):
            generator=torch.Generator(device=device).manual_seed(row['policy_seeds'][side])
            for t in game['trajectories'][side]:
                if prefixes is not None and t['boundary']>=prefixes.get(row['id'],0):continue
                actor=t['actor'];count=len(actor['preview_orders'] if actor['phase']=='preview' else actor['pairs'])
                torch.multinomial(torch.ones(count,dtype=torch.float32,device=device),1,generator=generator)
            result.append({'game':row['id'],'side':side,'state':generator.get_state().tolist()})
    return sorted(result,key=lambda r:(r['game'],r['side']))


def stream_samples(rows,side,config,version):
    result=[]
    for t in rows:
        chart=canonical(from_json(t['actor']))
        result.append(Sample(encode(chart.actor,config),chart.to_canonical[t['candidate']],
            t['old_log_probability'],t['old_value'],0.,0.,t['phase'],side,version))
    return result


def behavior_check(model,samples,config):
    require(samples, 'Empty behavior audit')
    logs,values,entropy=evaluate_samples(model,samples,config['microbatch'])
    error={'log_probability':float(np.max(np.abs(logs-[s.log_probability for s in samples]))),
        'value':float(np.max(np.abs(values-[s.old_value for s in samples])))}
    require(max(error.values())<=config['no_update_log_ratio_tolerance'], 'Stored behavior probability/value differs')
    return logs,values,entropy,error


def learning_check(metrics,samples,before_model,after_model,config):
    require(finite_tree(metrics) and metrics['samples']==len(samples)
        and metrics['preview_samples']==sum(s.phase=='preview' for s in samples)
        and metrics['samples_per_player']==[sum(s.side==p for s in samples) for p in (0,1)]
        and metrics['parameter_before']==parameter_hash(before_model)
        and metrics['parameter_after']==parameter_hash(after_model)
        and metrics['parameter_before']!=metrics['parameter_after'], 'Learning metrics/model boundary changed')
    logs,values,entropy,error=behavior_check(before_model,samples,config)
    advantages=np.array([s.advantage for s in samples]);targets=np.array([s.target for s in samples])
    expected={'advantage_mean':float(advantages.mean()),'advantage_std':float(advantages.std()),
        'initial_entropy':float(entropy.mean()),'initial_value_mse':float(np.mean((values-targets)**2)),
        'no_update_max_abs_log_ratio':error['log_probability'],'no_update_max_abs_value_error':error['value']}
    for name,value in expected.items():require(abs(metrics[name]-value)<1e-9, 'Initial PPO summary changed: '+name)
    after_logs,after_values,_=evaluate_samples(after_model,samples,config['microbatch'])
    delta=after_logs-np.array([s.log_probability for s in samples])
    kl=float(np.mean(np.expm1(delta)-delta));mse=float(np.mean((after_values-targets)**2))
    epochs=metrics['epochs']
    require(type(metrics['optimizer_steps']) is int and 1<=metrics['optimizer_steps']<=config['epochs']
        and len(epochs)==metrics['optimizer_steps']
        and [e['epoch'] for e in epochs]==list(range(len(epochs)))
        and all(e['gradient_norm_before_clip']>0 for e in epochs)
        and abs(kl-epochs[-1]['post_update_approximate_kl'])<1e-9
        and abs(mse-epochs[-1]['post_update_value_mse'])<1e-9
        and metrics['stopped_for_kl']==(kl>config['target_kl']), 'Final PPO validation/step count changed')
    return {'samples':len(samples),'behavior_errors':error,'initial_entropy':expected['initial_entropy'],
        'initial_value_mse':expected['initial_value_mse'],'final_value_mse':mse,'final_approximate_kl':kl,
        'optimizer_steps':len(epochs),'phase_counts':dict(Counter(s.phase for s in samples)),
        'scope':'All pre-update behavior/GAE, initial summaries and final KL/value MSE recomputed; intermediate epoch gradients checked finite and bound by exact recovery'}


def audit(path,sha,command_path,out):
    begin=time.perf_counter();out=fresh_output(out);path=Path(path).resolve()
    require(file_hash(path)==sha,'Pilot manifest hash changed')
    command_path=Path(command_path).resolve();command=archive.strict_json(command_path);normal_exit(command,outer=True)
    require(archive.strict_json(command_path.parent/'power-released.json')['released'] is True,'Power hold not released')
    m=exact_manifest(path);root=path.parent
    require(m['schema']=='three-team-bounded-ppo-pilot-v1' and m['pipeline_pass'] is True
        and m['training_teams_admitted']==3 and m['learner_scaling_allowed'] is False
        and m['strength']=='unmeasured' and m['unique_training_games']==144 and m['cutoffs']==0, 'Wrong completed pilot scope')
    plan=archive.checked(m['plan']);p,rows,cap,admission=load_plan(plan,m['plan']['sha256'])
    review_path=archive.checked(m['independent_review']);review=archive.manifest(review_path)
    diagnostic_path=archive.checked(review['diagnostic'])
    _,diagnostic,_=accepted_review(plan,m['plan']['sha256'],diagnostic_path,review['diagnostic']['sha256'],
        review_path,m['independent_review']['sha256'],root)
    seed_runtime(p['design']['seed']);ct=pilot_contract(p,diagnostic,plan,diagnostic_path,review_path)
    require(archive.strict_json(archive.checked(m['contract']))==ct
        and archive.strict_json(root/'schedule.json')==rows, 'Executed contract/schedule differs')
    invocation=archive.strict_json(command_path.parent/'invocation.json')
    require(invocation['cwd']==str(ROOT) and invocation['outer_wall_seconds']<=960 and invocation['power_hold'] is True,
        'Unbound outer execution contract')
    accepted_argv=archive.strict_json(review_path.parent.parent/'review/pilot-command.json')['args']
    require(invocation['args']==accepted_argv,'Actual pilot argv differs from independent acceptance')
    device=ct['runtime']['device'];config=p['learner'];out.mkdir()
    def model():return CoordinateModel(config['model'],p['vocabulary']).to(device).eval()
    before=model();after=model()
    init,initial=checkpoint(root/'initial/run-manifest.json',ct,before,config,0)
    require(init['cursor']=={'round':0,'games':0,'optimizer_steps':0}
        and init['parameter_sha256']==diagnostic['initial_parameter_sha256'], 'Pilot initialization/cursor changed')
    groups=[];rounds=[];states=[initial];steps=0;all_records=[];all_games=[]
    for i in (0,1):
        schedule=rows['training'][i*72:(i+1)*72];recorded=m['rounds'][i]
        records,games=load_group(root/f'round-{i}',schedule)
        require(recorded['round']==i and recorded['complete_games']==72
            and recorded['boundaries']==sum(g['boundaries'] for g in games)
            and recorded['game_hashes']==[r['storage']['sha256'] for r in records]
            and all(r['behavior_version']==parameter_hash(before) for r in records),'Round schedule/count boundary changed')
        for game in games:
            for side in (0,1):validate_stream(game,side,parameter_hash(before))
        samples,checks=checked_samples(games,before,parameter_hash(before),config)
        for key in ('samples','preview_samples','maximum_behavior_errors','maximum_gae_error'):
            require(checks[key]==recorded['checks'][key],'Stored raw behavior/GAE checks differ')
        steps+=recorded['learning']['optimizer_steps']
        cm,state=checkpoint(root/f'checkpoint-{i+1}/run-manifest.json',ct,after,config,steps)
        require(cm['cursor']=={'round':i+1,'games':(i+1)*72,'optimizer_steps':steps},'Complete checkpoint cursor changed')
        summary=learning_check(recorded['learning'],samples,before,after,config)
        expected_target={'model':parameter_hash(after),'optimizer':state_hash(state['optimizer']),
            'global_rng':state_hash(state['rng']),'player_rng':digest(generator_states(schedule,games,device))}
        require(recorded['target']==expected_target,'Final model/optimizer/global/player RNG target changed')
        outcomes={'p0_wins':sum(g['rewards'][0]==1 for g in games),'p1_wins':sum(g['rewards'][0]==-1 for g in games),
            'draws':sum(g['rewards'][0]==0 for g in games)}
        rounds.append(summary|{'round':i,'boundaries':recorded['boundaries'],'outcomes':outcomes,'target':expected_target})
        states.append(state);all_records.append(records);all_games.append(games if i==1 else None)
        groups.append({'name':f'round-{i}','games':72,'boundaries':sum(g['boundaries'] for g in games),
            'decisions':sum(g['actor_decisions'] for g in games),'training_credit':72})
        before.load_state_dict(state['model'])
        write_json(out/'progress.json',{'phase':'training-audit','rounds':rounds})
        del samples
    require(steps==m['optimizer_steps'] and 1<=steps<=4,'Primary optimizer budget differs')
    live,lstate=checkpoint(root/'live/run-manifest.json',ct,before,config,rounds[0]['optimizer_steps'],live=True)
    require(live['cursor']=={'round':1,'games':72,'optimizer_steps':rounds[0]['optimizer_steps']}
        and state_hash(lstate['model'])==state_hash(states[1]['model'])
        and state_hash(lstate['optimizer'])==state_hash(states[1]['optimizer'])
        and state_hash(lstate['rng'])==state_hash(states[1]['rng']), 'Live checkpoint is not the second frozen behavior')
    bank=storage.loads(bytes(lstate['collector'].tolist()));second=rows['training'][72:]
    require(bank['rows']==second and bank['team_ids']==p['team_ids'] and bank['width']==ct['pool_width']
        and bank['training'] is True and bank['ticks']==p['design']['pause_after_ticks']
        and bank['policy']['version']==live['parameter_sha256'] and bank['sessions'], 'Live collector scope changed')
    by_id={r['id']:g for r,g in zip(second,all_games[1],strict=True)};prefixes={};prefix_boundaries=0
    for row in bank['completed']:
        require(row['id'] not in prefixes and row['game']==by_id[row['id']], 'Saved completed game differs')
        prefixes[row['id']]=row['game']['boundaries']
    for entry in bank['sessions']:
        session=entry['state'];identity=session['spec']['id'];history=session['history']
        require(identity not in prefixes and session['spec']==next(r for r in second if r['id']==identity)
            and session['team_ids']==[p['team_ids'][t] for t in session['spec']['teams']]
            and session['version']==live['parameter_sha256'],'Live session schedule changed')
        game=by_id[identity];prefixes[identity]=len(history);prefix_boundaries+=len(history)
        for n,h in enumerate(history):
            if n+1<len(history):require(h['after']==history[n+1]['before'],'Committed actor hash chain changed')
            for side in (0,1):
                decision=next((t for t in game['trajectories'][side] if t['boundary']==n),None)
                if decision is None:require(h['decisions'][side] is None,'Unexpected committed wait choice')
                else:
                    expected={'candidate':decision['candidate'],'log_probability':decision['old_log_probability'],
                        'value':decision['old_value'],'version':decision['policy_version']}
                    require(h['decisions'][side]==expected and h['before'][side]==actor_hash(from_json(decision['actor'])),
                        'Committed decision/actor differs from completed round')
    require(set(prefixes)=={r['id'] for r in second[:bank['cursor']]}
        and len(bank['sessions'])==live['pending_games'] and len(bank['completed'])==live['completed_games']
        and bank['policy']['generators']==generator_states(second,all_games[1],device,prefixes), 'Live schedule/player RNG coverage changed')
    replay=exact_manifest(archive.checked(m['fresh_process_resume']))
    require(replay['schema']=='three-team-ppo-resume-v1' and replay['complete_games']==72
        and replay['new_training_credit']==0 and replay['prefix_replay_boundaries']==prefix_boundaries
        and replay['optimizer_replay_steps']==m['rounds'][1]['learning']['optimizer_steps']
        and all(replay[k]==m['rounds'][1][k] for k in ('target','learning','game_hashes')), 'Recovery result differs')
    normal_exit(archive.strict_json(root/'resume-command/command.json'))
    args=archive.strict_json(root/'resume-command/invocation.json')['args']
    require(args[3]=='resume-pilot' and args[args.index('--checkpoint')+1]==str(root/'live/run-manifest.json')
        and args[args.index('--checkpoint-sha256')+1]==file_hash(root/'live/run-manifest.json'), 'Recovery invocation changed')
    records,replayed=load_group(root/'fresh-process-resume/games',second)
    require(replayed==all_games[1] and [r['storage']['sha256'] for r in records]==replay['game_hashes'], 'Recovery files differ')
    groups.append({'name':'recovery','games':72,'boundaries':sum(g['boundaries'] for g in replayed),
        'decisions':sum(g['actor_decisions'] for g in replayed),'training_credit':0})
    del replayed,bank,lstate,games,all_games
    # Complete the mixed-policy evaluation audit using the correct model per side.
    initial_model=model();initial_model.load_state_dict(states[0]['model'])
    final_model=model();final_model.load_state_dict(states[2]['model'])
    expected_versions={'learner':parameter_hash(final_model),'frozen-initial':parameter_hash(initial_model),'uniform':'uniform-diagnostic-v1'}
    evaluation=[];outcomes={};pair_errors={};eval_rows=rows['evaluation'];log_rows=archive.strict_json(root/'evaluation/games.json')
    require(len(log_rows)==144 and len({(r['baseline'],r['backend'],r['id']) for r in log_rows})==144,'Evaluation ledger coverage changed')
    for baseline in p['design']['baselines']:
        compare={}
        for backend in ('native','reference'):
            records,games=load_group(root/f'evaluation/{baseline}-{backend}',eval_rows);compare[backend]=games
            samples={'learner':[],'frozen-initial':[]};count_uniform=0;cell_rows=[]
            for row,record,game in zip(eval_rows,records,games,strict=True):
                side=row['learner_side']
                for player in (0,1):
                    role='learner' if player==side else baseline;stream=validate_stream(game,player,expected_versions[role])
                    if role=='uniform':
                        for t in stream:
                            actor=t['actor'];count=len(actor['preview_orders'] if actor['phase']=='preview' else actor['pairs'])
                            require(abs(t['old_log_probability']+math.log(count))<1e-12 and t['old_value']==0., 'Uniform behavior changed')
                            count_uniform+=1
                    else:samples[role].extend(stream_samples(stream,player,config['model'],expected_versions[role]))
                summary=next(r for r in log_rows if (r['baseline'],r['backend'],r['id'])==(baseline,backend,row['id']))
                require(summary['learner_side']==side and summary['reward']==game['rewards'][side]
                    and summary['boundaries']==game['boundaries'] and summary['semantic_sha256']==record['semantic_sha256']
                    and math.isfinite(summary['execution_seconds']) and summary['execution_seconds']>0,'Evaluation summary differs')
                cell_rows.append({'id':row['id'],'teams':row['teams'],'mode':row['mode'],'learner_side':side,'reward':game['rewards'][side]})
            checks={}
            for role,selected in samples.items():
                if selected:
                    _,_,_,error=behavior_check(final_model if role=='learner' else initial_model,selected,config)
                    checks[role]={'decisions':len(selected),'maximum_errors':error}
            evaluation.append({'baseline':baseline,'backend':backend,'games':36,'cells':cell_rows,'behavior':checks,'uniform_decisions':count_uniform})
            groups.append({'name':f'{baseline}-{backend}','games':36,'boundaries':sum(g['boundaries'] for g in games),
                'decisions':sum(g['actor_decisions'] for g in games),'training_credit':0})
            write_json(out/'progress.json',{'phase':'evaluation-audit','groups':groups})
        require([digest(semantic_game(g)) for g in compare['native']]==[digest(semantic_game(g)) for g in compare['reference']],
            'Evaluation actor/action/journal/reward trajectory mismatch')
        error={k:max(abs(a[k]-b[k]) for gn,gr in zip(compare['native'],compare['reference'],strict=True)
            for sn,sr in zip(gn['trajectories'],gr['trajectories'],strict=True) for a,b in zip(sn,sr,strict=True))
            for k in ('old_log_probability','old_value')}
        require(max(error.values())<=config['no_update_log_ratio_tolerance'],'Native/reference policy-float mismatch')
        pair_errors[baseline]=error
        outcomes[baseline]={name:sum(game['rewards'][row['learner_side']]==reward for game,row in zip(compare['reference'],eval_rows,strict=True))
            for name,reward in (('wins',1),('losses',-1),('draws',0))}
    require(m['evaluation']['backend_executions']==144 and m['evaluation']['matched'] is True
        and m['evaluation']['outcomes']==outcomes
        and m['evaluation']['boundaries']==sum(g['boundaries'] for g in groups if g['name'] not in ('round-0','round-1','recovery')),
        'Evaluation rollup differs')
    require(sum(g['games'] for g in groups)==360 and sum(g['training_credit'] for g in groups)==144,'Execution/learning credit accounting differs')
    hashes={n:file_hash(ROOT/n) for n in sorted(import_closure(ROOT,set(p['sources'])|EXTRA))}
    require(all(hashes[n]==sha for n,sha in p['sources'].items()),'Accepted execution sources changed')
    source_guard(p);admission.guard(cap)
    for name in hashes:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    write_json(out/'groups.json',groups);write_json(out/'evaluation.json',evaluation)
    return seal(out,{'schema':'three-team-complete-ppo-pilot-audit-v1','pilot':binding(path),'actual_execution':binding(command_path),
        'plan':m['plan'],'review':m['independent_review'],'admission':p['admission'],'contract':m['contract'],
        'sources':hashes,'source_digest':digest(hashes),'accepted_execution_source_digest':p['source_digest'],
        'checkpoints_verified':4,'complete_backend_executions':360,'unique_training_games':144,
        'recovery_game_replays':72,'evaluation_backend_executions':144,'unique_evaluation_contexts':36,
        'boundaries':sum(g['boundaries'] for g in groups),'actor_decisions':sum(g['decisions'] for g in groups),
        'primary_optimizer_steps':steps,'recovery_optimizer_steps':replay['optimizer_replay_steps'],
        'new_audit_optimizer_steps':0,'new_audit_battles':0,'rounds':rounds,'recovery_pass':True,
        'committed_prefix_boundaries':prefix_boundaries,'evaluation_outcomes':outcomes,'evaluation_pair_errors':pair_errors,
        'behavior_and_gae_pass':True,'source_bindings_pass':True,'artifact_membership_pass':True,
        'passed':True,'seconds':time.perf_counter()-begin,'training_teams_admitted':3,
        'learner_scaling_allowed':False,'strength':'unmeasured','scope':'Functional end-to-end learning; tiny fixed-seed transfer evaluation'})
