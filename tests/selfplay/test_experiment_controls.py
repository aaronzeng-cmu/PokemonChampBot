"""Synthetic PPO and authority controls; never start battles or a long host."""
import copy
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from src.doubles.selfplay import experiment_design as design
from src.doubles.selfplay import experiment_host as host
from src.doubles.selfplay import experiment_checkpoint as checkpoint
from src.doubles.selfplay import experiment_population as population
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.provenance import write_json, file_hash, digest
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.smoke_model import seed_runtime, from_json, parameter_hash
from src.doubles.selfplay.smoke_ppo import update, state_hash, rng_state
from src.doubles.selfplay.coordinate_policy import CoordinateModel
from src.doubles.selfplay.batched_pilot import optimizer_for
from src.doubles.selfplay.coordinate_tasks import dataset
from src.doubles.selfplay.three_team_learner import assets


@pytest.mark.parametrize('name,key,limit', [('wall','seconds','wall_seconds'),('cpu','observed_cpu_lower_bound','cpu_seconds'),
    ('rss','sampled_tree_rss','rss_bytes'),('storage','output_bytes','output_bytes')])
def test_each_hard_host_limit(name,key,limit):
    config=archive.strict_json(ROOT/design.CONFIG)
    sample={'seconds':0,'observed_cpu_lower_bound':0,'sampled_tree_rss':0,'output_bytes':0}
    sample[key]=config[limit];assert host.limit_violation(sample,config) is None
    sample[key]+=1;assert host.limit_violation(sample,config)==name


def test_original_host_identity_and_birth_required(tmp_path,monkeypatch):
    m={'claim':str(tmp_path/'claim.json'),'run_id':'a'*32,'canonical_output':str(tmp_path/'canonical'),'source_digest':'f'*64}
    design.claim(m)
    import os
    original=os.getppid
    monkeypatch.setattr(os,'getppid',lambda:os.getpid())
    design.worker_claim(m)
    monkeypatch.setattr(os,'getppid',original)
    with pytest.raises(ValueError):design.worker_claim(m)


def test_worker_birth_reuse_rejected(tmp_path,monkeypatch):
    m={'claim':str(tmp_path/'claim.json'),'run_id':'a'*32,'canonical_output':str(tmp_path/'canonical'),'source_digest':'f'*64}
    design.claim(m); row=archive.strict_json(Path(m['claim']));row['host_created']+=1;write_json(Path(m['claim']),row)
    import os
    monkeypatch.setattr(os,'getppid',lambda:os.getpid())
    with pytest.raises(ValueError):design.worker_claim(m)


def test_approved_authority_and_launch_scope(monkeypatch,tmp_path):
    p=tmp_path/'proposal.json';p.write_text('{}')
    m={'budget':{'games':8},'run_id':'a'*32,'canonical_output':str(tmp_path/'canonical'),'source_digest':'x'}
    pin={'path':str(p.resolve()),'sha256':file_hash(p)}
    diagnostic={'schema':'learning-experiment-diagnostic-v1','passed':True,'proposal':pin,'battle_ppo_steps':0,'runtime':{'device':'cuda'}}
    r={'schema':'independent-learning-experiment-acceptance-v1','accepted':True,'proposal':pin,'budget':m['budget'],
       'run_id':m['run_id'],'canonical_output':m['canonical_output'],'source_digest':'x','new_team_admission':False,
       'training_teams':3,'launch_approved':True,'diagnostic':pin,'runtime':diagnostic['runtime']}
    monkeypatch.setattr(design,'load',lambda *a:m)
    calls=iter([r,diagnostic])
    monkeypatch.setattr(design.archive,'manifest',lambda *a:next(calls))
    monkeypatch.setattr(design.archive,'checked',lambda *a:p)
    assert design.authority(p,'sha',p,'sha',Path(m['canonical_output']))==m
    calls=iter([r])
    with pytest.raises(ValueError):design.authority(p,'sha',p,'sha',tmp_path/'copied')
    calls=iter([dict(r,launch_approved=False)])
    with pytest.raises(ValueError):design.authority(p,'sha',p,'sha',Path(m['canonical_output']))


def test_synthetic_masked_ppo_frozen_population_and_recovery(tmp_path,monkeypatch):
    # One-step artificial labels on an existing synthetic task actor. No new
    # simulator execution, battle return or training credit is involved.
    a=assets();config=a[1];seed_runtime(902)
    model=CoordinateModel(config['model'],a[-1]).eval()
    models={'learner':model,'current':model,'initial':copy.deepcopy(model),'previous':copy.deepcopy(model)}
    actor=dataset(archive.strict_json(a[-2]))['coordinated-targeting'][0]['actor']
    row=dict(design.schedule(902,'diagnostic',1)[0],learner_side=0,opponent='initial')
    bank=population.Population(models,[row],2)
    decisions=bank.select_many([((0,0),actor),((0,1),actor)])
    terminal=actor.as_json();terminal=dict(terminal,phase='terminal',pairs=[],preview_orders=[])
    trajectories=[]
    for side in range(2):
        d=decisions[(0,side)]
        trajectories.append([{'episode':'synthetic-one-step','side':side,'boundary':0,'actor':actor.as_json(),
            'candidate':d.candidate,'old_log_probability':d.log_probability,'old_value':d.value,'policy_version':d.version,
            'phase':actor.phase,'reward':1 if side==0 else -1,'terminated':True,'truncated':False,
            'bootstrap_allowed':False,'next_actor':terminal}])
    game={'complete':True,'terminated':True,'truncated':False,'boundaries':1,'actor_decisions':2,
          'trajectories':trajectories,'rewards':[1,-1]}
    samples=population.learner_samples([game],[row],bank,config)
    assert len(samples)==1 and samples[0].side==0
    opt=optimizer_for(model,config);frozen=parameter_hash(models['initial'])
    monkeypatch.setattr(checkpoint,'source_guard',lambda *a:None)
    saved=checkpoint.save(tmp_path/'before',models,opt,None,{}, {'synthetic':True})
    result=update(model,opt,samples,config)
    assert result['optimizer_steps'] in (1,2) and parameter_hash(models['initial'])==frozen
    expected=(parameter_hash(model),state_hash(opt.state_dict()),state_hash(rng_state()))
    checkpoint.load(saved,file_hash(saved),models,opt,None,{})
    again=update(model,opt,samples,config)
    assert again==result
    assert (parameter_hash(model),state_hash(opt.state_dict()),state_hash(rng_state()))==expected


@pytest.mark.parametrize('case', ['normal','child-failure','wall','rss','storage','progress-sharing'])
def test_host_complete_failure_and_windows_progress_controls(tmp_path,monkeypatch,case):
    from src.doubles.selfplay import three_team_pilot_audit as audit
    from src.doubles.selfplay import session_checkpoint
    c=archive.strict_json(ROOT/design.CONFIG);c['output_bytes']=1000
    out=tmp_path/'canonical'
    if case=='storage':
        out.mkdir();(out/'data').write_bytes(b'x'*1001)
        # Production authority checks fresh output; the synthetic host fixture
        # creates bytes immediately after the resource preflight instead.
        (out/'data').unlink();out.rmdir()
    m={'design':c,'run_id':'a'*32,'canonical_output':str(out),'claim':str(tmp_path/'claim.json'),
       'source_digest':'f'*64,'budget':{'primary_training_games':8,'recovery_replays':2,'evaluation_games':4,'parity_backend_executions':2}}
    monkeypatch.setattr(host,'authority',lambda *a:m)
    monkeypatch.setattr(host,'claim',lambda *a:None)
    monkeypatch.setattr(host.psutil,'virtual_memory',lambda:SimpleNamespace(available=10*2**30))
    monkeypatch.setattr(host.ctypes.windll.kernel32,'SetThreadExecutionState',lambda *a:1)
    clock=[0.]
    def now():
        clock[0]+=50000 if case=='wall' else 1.
        return clock[0]
    monkeypatch.setattr(host.time,'perf_counter',now)
    monkeypatch.setattr(host.time,'sleep',lambda *a:None)
    child=SimpleNamespace(pid=432100,polls=0,dead=False)
    def poll():
        child.polls+=1
        return None if child.polls==1 else (1 if case=='child-failure' else 0)
    child.poll=poll
    child.wait=lambda **k: (setattr(child,'dead',True) or (1 if case=='child-failure' else 0))
    process=SimpleNamespace(pid=child.pid,create_time=lambda:5.,children=lambda **k:[],
        cpu_times=lambda:SimpleNamespace(user=1.,system=1.),memory_info=lambda:SimpleNamespace(rss=c['rss_bytes']+1 if case=='rss' else 1),
        is_running=lambda:not child.dead,kill=lambda:setattr(child,'dead',True))
    monkeypatch.setattr(host.psutil,'Process',lambda *a:process)
    def popen(*a,**k):
        (tmp_path/'review.json').write_text('{}')
        out.mkdir(exist_ok=True); (out/'run-manifest.json').write_text('{}')
        audit_folder = out.parent/(out.name+'.audit'); audit_folder.mkdir(); (audit_folder/'run-manifest.json').write_text('{}')
        if case=='storage':
            (out/'data').write_bytes(b'x'*1001)
        return child
    monkeypatch.setattr(host.subprocess,'Popen',popen)
    if case=='progress-sharing':
        def denied(*a): raise PermissionError('synthetic Windows reader')
        monkeypatch.setattr(host.os,'replace',denied)
    pin={'path':str((tmp_path/'proposal.json').resolve()),'sha256':'unused'}
    (tmp_path/'proposal.json').write_text('{}');pin['sha256']=file_hash(tmp_path/'proposal.json')
    a={'passed':True,'proposal':pin,'verified_counts':{'games':8,'replays':2,'evaluation':4,'parity':2}}
    monkeypatch.setattr(audit,'exact_manifest',lambda *a_:a)
    monkeypatch.setattr(session_checkpoint,'source_guard',lambda *a_:None)
    monkeypatch.setattr(host,'seal',lambda folder,payload:payload)
    if case in ('normal','progress-sharing'):
        assert host.launch(tmp_path/'proposal.json','sha',tmp_path/'review.json','sha',out)['pipeline_pass'] is True
    else:
        with pytest.raises(ValueError):host.launch(tmp_path/'proposal.json','sha',tmp_path/'review.json','sha',out)
    command=archive.strict_json(tmp_path/(m['run_id']+'.host')/'command.json')
    assert command['normal_completion'] == (case in ('normal','progress-sharing'))
    assert archive.strict_json(tmp_path/(m['run_id']+'.host')/'power-released.json')['released'] is True


def test_censored_collector_preserves_all_committed_evidence(tmp_path):
    obj=population.PopulationCollector.__new__(population.PopulationCollector)
    obj.sessions={};obj.cursor=1;obj.rows=[{'id':0}];obj.ticks=7
    obj.policy=SimpleNamespace(guard=lambda:None)
    obj.completed={0:{'complete':False,'terminated':False,'truncated':True,'marker':'keep'}}
    with pytest.raises(ValueError):obj.finish(failure_path=tmp_path/'failure')
    from src.doubles.selfplay.rollout_storage import loads
    saved=loads((tmp_path/'failure/committed-evidence.json.gz').read_bytes())
    assert saved['completed']['0']['marker']=='keep'
    assert archive.strict_json(tmp_path/'failure/failure.json')['retry_allowed'] is False


def test_runtime_gate_initializes_determinism_before_fingerprint():
    from src.doubles.selfplay.learning_experiment import reviewed_runtime
    torch.set_num_threads(3);torch.use_deterministic_algorithms(False)
    c=archive.strict_json(ROOT/design.CONFIG);c['device']='cpu'
    result=reviewed_runtime(c)
    assert result['threads']==1 and result['deterministic'] is True


@pytest.mark.parametrize('case',['normal','failure','timeout'])
def test_actual_outer_capture_and_failures(tmp_path,monkeypatch,case):
    from src.doubles.selfplay import three_team_pilot_audit as audit
    c=archive.strict_json(ROOT/design.CONFIG)
    out=tmp_path/'canonical';run_id='b'*32
    proposal=tmp_path/'proposal.json';proposal.write_text('{}')
    review=tmp_path/'review.json';review.write_text('{}')
    release=tmp_path/(run_id+'.host')/'run-manifest.json';release.parent.mkdir();release.write_text('{}')
    m={'design':c,'run_id':run_id,'source_digest':'x'}
    monkeypatch.setattr(host,'authority',lambda *a:m)
    clock=[0.]
    def now():clock[0]+=50000 if case=='timeout' else .1;return clock[0]
    monkeypatch.setattr(host.time,'perf_counter',now)
    child=SimpleNamespace(pid=9991,polls=0,dead=False)
    def poll():child.polls+=1;return None if child.polls==1 else (1 if case=='failure' else 0)
    child.poll=poll;child.wait=lambda **k: (setattr(child,'dead',True) or (1 if case=='failure' else 0))
    process=SimpleNamespace(pid=9991,create_time=lambda:5.,children=lambda **k:[],
        is_running=lambda:not child.dead,kill=lambda:setattr(child,'dead',True))
    monkeypatch.setattr(host.psutil,'Process',lambda *a:process)
    monkeypatch.setattr(host.subprocess,'Popen',lambda *a,**k:child)
    monkeypatch.setattr(host,'seal',lambda folder,payload:payload)
    monkeypatch.setattr(audit,'exact_manifest',lambda *a:{'pipeline_pass':True})
    if case=='normal':
        assert host.capture(proposal,'sha',review,'sha',out)['actual_host_exit']==0
    else:
        with pytest.raises(ValueError):host.capture(proposal,'sha',review,'sha',out)
    command=archive.strict_json(tmp_path/(run_id+'.outer')/'command.json')
    assert type(command['actual_exit']) is int
    assert command['timeout'] == (case=='timeout')
    with pytest.raises(FileExistsError):host.capture(proposal,'sha',review,'sha',out)



