"""P3BJ consolidated repair: positive worker/auditor boundary and corruption controls."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import copy
from pathlib import Path
import pytest
import torch
from src.doubles.selfplay import learning_experiment as exp, experiment_design as design
from src.doubles.selfplay import experiment_checkpoint as checkpoint
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.experiment_population import Population, learner_samples
from src.doubles.selfplay.coordinate_tasks import dataset
from src.doubles.selfplay.provenance import digest, file_hash, write_json
from src.doubles.selfplay.campaign_preparation import binding, seal
from src.doubles.selfplay.smoke_model import parameter_hash
from src.doubles.selfplay.smoke_ppo import rng_state, restore_rng
from src.doubles.selfplay.three_team_learner import assets
from src.doubles.selfplay.restricted_capability import ROOT


def test_complete_parity_all_seeds_and_diagnostic():
    c=archive.strict_json(ROOT/design.CONFIG);s=design.all_schedules(c)
    expected={((a,b),mode,side) for a in range(3) for b in range(3) for mode in ('cts','ots') for side in (0,1)}
    allseeds=[]
    for seed in c['training_seeds']+[2026102608]:
        rows=s[str(seed)]['parity'] if str(seed) in s else design.parity_schedule(seed,36)
        assert len(rows)==36
        assert {(tuple(r['teams']),r['mode'],r['learner_side']) for r in rows}==expected
        assert len({tuple(r['seed']) for r in rows})==36
        allseeds.extend(tuple(r['seed']) for r in rows)
    assert len(set(allseeds))==len(allseeds)
    assert design.budgets(c)['parity_backend_executions']==432
    assert design.budgets(c)['total_backend_executions']==37488
    with pytest.raises(ValueError):design.parity_schedule(1,4)


@pytest.fixture(scope='module')
def fixture_data():
    a=assets();config=a[1];c=archive.strict_json(ROOT/design.CONFIG)
    seed=2026102609;c.update(training_seeds=[seed],arms=['latest'],games_per_arm_seed=4,
        games_per_rollout=4,checkpoint_games=[4],device='cuda' if torch.cuda.is_available() else 'cpu')
    m={'design':c,'learner':config,'vocabulary':a[-1]}
    models=exp.make_models(m,seed);optimizer=exp.optimizer_for(models['learner'],config)
    before_models=copy.deepcopy(models);before_rng=rng_state();before_opt=copy.deepcopy(optimizer.state_dict())
    tasks=dataset(archive.strict_json(a[-2]))['coordinated-targeting']
    rows=[dict(r,learner_side=i%2,opponent='current') for i,r in enumerate(design.schedule(seed,'train',4))]
    pop=Population(models,rows,12);games=[]
    for i,row in enumerate(rows):
        actor=tasks[i]['actor'];ds=pop.select_many([((row['id'],side),actor) for side in (0,1)])
        terminal=dict(actor.as_json(),phase='terminal',pairs=[],preview_orders=[])
        trajectories=[]
        for side in (0,1):
            d=ds[(row['id'],side)];reward=1 if side==row['learner_side'] else -1
            trajectories.append([{'episode':'synthetic-one-step-'+str(i),'side':side,'boundary':0,
                'actor':actor.as_json(),'candidate':d.candidate,'old_log_probability':d.log_probability,
                'old_value':d.value,'policy_version':d.version,'phase':actor.phase,'reward':reward,
                'terminated':True,'truncated':False,'bootstrap_allowed':False,'next_actor':terminal}])
        games.append({'complete':True,'terminated':True,'truncated':False,'boundaries':1,'actor_decisions':2,
            'trajectories':trajectories,'rewards':[t[0]['reward'] for t in trajectories],
            'terminal_reason':'synthetic-one-step','owned_snapshots':0})
    samples=learner_samples(games,rows,pop,config);players=exp.population_rng(pop)
    models['previous']=copy.deepcopy(models['learner'])
    metrics=exp.update(models['learner'],optimizer,samples,config)
    after_models=copy.deepcopy(models);after_opt=copy.deepcopy(optimizer.state_dict());after_rng=rng_state()
    return dict(m=m,rows=rows,games=games,samples=samples,metrics=metrics,players=players,
        before_models=before_models,before_opt=before_opt,before_rng=before_rng,
        after_models=after_models,after_opt=after_opt,after_rng=after_rng)


def test_valid_masked_update_boundary_passes(fixture_data):
    f=fixture_data
    summary=exp.audit_update(f['metrics'],f['samples'],f['before_models']['learner'],f['after_models']['learner'],f['m']['learner'])
    assert summary['samples']==4 and f['metrics']['samples_per_player']==[2,2]
    assert f['metrics']['parameter_before']!=f['metrics']['parameter_after']


@pytest.mark.parametrize('field', ['advantage_mean','advantage_std','initial_entropy','initial_value_mse',
    'no_update_max_abs_log_ratio','no_update_max_abs_value_error','preview_samples','samples_per_player',
    'final_kl','final_value_mse','stopped_for_kl','optimizer_steps','parameter_before','parameter_after'])
def test_each_reported_update_boundary_rejects_mutation(fixture_data,field):
    f=fixture_data;metrics=copy.deepcopy(f['metrics'])
    if field=='final_kl':metrics['epochs'][-1]['post_update_approximate_kl']=12345.
    elif field=='final_value_mse':metrics['epochs'][-1]['post_update_value_mse']=12345.
    elif field=='stopped_for_kl':metrics[field]=not metrics[field]
    elif field=='samples_per_player':metrics[field]=[4,0]
    elif field=='optimizer_steps':metrics[field]=True
    elif field.startswith('parameter_'):metrics[field]='wrong'
    else:metrics[field]=12345.
    with pytest.raises(ValueError):
        exp.audit_update(metrics,f['samples'],f['before_models']['learner'],f['after_models']['learner'],f['m']['learner'])


def test_unchanged_parameters_with_nonempty_optimizer_reject(fixture_data):
    f=fixture_data;metrics=copy.deepcopy(f['metrics']);metrics['parameter_after']=metrics['parameter_before']
    assert f['after_opt']['state']
    with pytest.raises(ValueError):
        exp.audit_update(metrics,f['samples'],f['before_models']['learner'],f['before_models']['learner'],f['m']['learner'])


@pytest.mark.parametrize('mutation',[None,'unchanged_parameters','advantage_mean','final_kl','final_value_mse'])
def test_real_worker_to_auditor_path(fixture_data,tmp_path,monkeypatch,mutation):
    # Real synthetic updater, real serialized trajectories, real population
    # checkpoints and real training auditor. Only non-training endpoints are
    # stubbed to keep this an isolated control with zero simulator executions.
    f=fixture_data;m=copy.deepcopy(f['m']);seed=m['design']['training_seeds'][0]
    root=tmp_path/'run';folder=root/f'{seed}-latest';folder.mkdir(parents=True)
    proposal=tmp_path/'proposal.json';proposal.write_text('{}')
    schedule=tmp_path/'schedule.json';write_json(schedule,{str(seed):{'train':f['rows'],'development':[],'holdout':[],'parity':[]}})
    m['schedule']=binding(schedule)
    src={'src/doubles/selfplay/learning_experiment.py':file_hash(ROOT/'src/doubles/selfplay/learning_experiment.py')}
    ct={'sources':src,'source_digest':digest(src)}
    write_json(folder/'contract.json',ct)
    before=copy.deepcopy(f['before_models']);opt=exp.optimizer_for(before['learner'],m['learner'])
    opt.load_state_dict(f['before_opt']);restore_rng(f['before_rng'])
    checkpoint.save(folder/'checkpoint-0',before,opt,None,ct,{'round':0,'games':0,'steps':0})
    post=copy.deepcopy(f['before_models'] if mutation=='unchanged_parameters' else f['after_models'])
    opt=exp.optimizer_for(post['learner'],m['learner']);opt.load_state_dict(f['after_opt']);restore_rng(f['after_rng'])
    metrics=copy.deepcopy(f['metrics']);metrics['parameter_after']=parameter_hash(post['learner'])
    if mutation=='advantage_mean':metrics['advantage_mean']=12345.
    if mutation=='final_kl':metrics['epochs'][-1]['post_update_approximate_kl']=12345.
    if mutation=='final_value_mse':metrics['epochs'][-1]['post_update_value_mse']=12345.
    records=exp.write_games(folder/'round-0',f['rows'],f['games'],metrics['parameter_before'])
    checkpoint.save(folder/'checkpoint-4',post,opt,None,ct,{'round':1,'games':4,'steps':metrics['optimizer_steps']})
    r={'round':0,'games':4,'boundaries':4,'all_decisions':8,'learner_samples':4,
       'learning':metrics,'target':exp.target(post,opt,f['players']),'hashes':[v['storage']['sha256'] for v in records]}
    write_json(folder/'rounds.json',[r]);selection={'selected':4};stats={'fixture':'non-training endpoints excluded'}
    write_json(folder/'development-selection.json',selection)
    write_json(root/'statistics.json',stats);write_json(root/'holdout-outcomes.json',[])
    result=seal(root,{'proposal':binding(proposal),'pipeline_complete':True,'statistics':stats})
    monkeypatch.setattr(design,'load',lambda *a:m)
    monkeypatch.setattr(exp,'select_checkpoint',lambda *a:selection)
    monkeypatch.setattr(exp,'audit_evaluation',lambda *a:[])
    monkeypatch.setattr(exp,'final_statistics',lambda *a:stats)
    real_group=exp.load_group
    monkeypatch.setattr(exp,'load_group',lambda p,rs:([],[]) if 'parity' in str(p) else real_group(p,rs))
    if mutation is None:
        audit=exp.audit(proposal,file_hash(proposal),result,tmp_path/'audit')
        verified=archive.manifest(audit)
        assert verified['passed'] and verified['verified_updates']==1 and verified['verified_counts']['decisions']==4
    else:
        with pytest.raises(ValueError):exp.audit(proposal,file_hash(proposal),result,tmp_path/'audit')


@pytest.mark.parametrize('mutation',[None,'quote','new_teams','source_digest','update_audit','mutations',
    'parity','independent_claim','tests_exit_bool','tests_exit_missing','budget','prior_sha'])
def test_conditional_human_authorization_controls(tmp_path,mutation):
    from src.doubles.selfplay import experiment_repair_acceptance as approval
    p=tmp_path/'proposal.json';p.write_text('{}');pin=binding(p)
    prior={'path':str(approval.PRIOR.resolve()),'sha256':approval.PRIOR_SHA}
    budget={'primary_training_games':24576,'total_backend_executions':37488,'maximum_primary_optimizer_steps':768}
    m={'source_digest':'test-digest','budget':copy.deepcopy(budget),'design':{'parity_contexts_per_arm_seed':36}}
    authorization={'schema':'human-conditional-learning-launch-v1','authorization_quote':approval.AUTHORIZATION,
        'authorization_sha256':digest(approval.AUTHORIZATION),'proposal':pin,'prior_review':prior,
        'budget':budget,'training_teams':3,'new_team_admission':False,'launch_approved':True}
    normal={'exit_code':0,'timeout':False,'normal_completion':True,
        'surviving_descendants_before_cleanup':[],'owned_cleanup_pids':[]}
    if mutation=='tests_exit_bool':normal['exit_code']=True
    if mutation=='tests_exit_missing':normal.pop('exit_code')
    commands={}
    for name in ('tests_command','diagnostic_command','audit_command'):
        path=tmp_path/(name+'.json');write_json(path,normal if name=='tests_command' else dict(normal,exit_code=0))
        commands[name]=binding(path)
    validation={'schema':'learning-experiment-repair-validation-v1','proposal':pin,'source_digest':'test-digest',
        'prior_review':prior,'diagnostic':pin,'passed':True,'valid_masked_update_pass':True,
        'all_corruption_controls_reject':True,'parity_all36_strata_pass':True,'independent_acceptance_claimed':False,
        **commands}
    if mutation=='quote':authorization['authorization_quote']='not authorized'
    if mutation=='new_teams':authorization['new_team_admission']=True
    if mutation=='source_digest':validation['source_digest']='wrong'
    if mutation=='update_audit':validation['valid_masked_update_pass']=False
    if mutation=='mutations':validation['all_corruption_controls_reject']=False
    if mutation=='parity':validation['parity_all36_strata_pass']=False
    if mutation=='independent_claim':validation['independent_acceptance_claimed']=True
    if mutation=='budget':m['budget']['total_backend_executions']=50000
    def envelope(name,body):
        folder=tmp_path/name;folder.mkdir();return binding(seal(folder,body))
    r={'prior_independent_review':prior,'human_authorization':envelope('human',authorization),
       'repair_validation':envelope('validation',validation),'diagnostic':pin}
    if mutation=='prior_sha':r['prior_independent_review']=dict(prior,sha256='0'*64)
    if mutation is None:approval.validate_acceptance(r,m,p)
    else:
        with pytest.raises(ValueError):approval.validate_acceptance(r,m,p)


