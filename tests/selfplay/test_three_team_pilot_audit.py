"""Reject altered membership, clocks, exits and optimizer/RNG claims."""
import copy
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import math
from pathlib import Path
import pytest
import torch

from src.doubles.selfplay import three_team_pilot_audit as audit
from src.doubles.selfplay import archival_contract as archive,rollout_storage as storage
from src.doubles.selfplay.campaign_preparation import seal
from src.doubles.selfplay.provenance import digest,file_hash,write_json
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.smoke_model import from_json


@pytest.mark.parametrize('change',['nonzero','bool','missing','timeout','survivor','cleanup','normal'])
def test_outer_exit_must_be_durable_clean_and_integer_zero(change):
    row={'exit_code':0,'timeout':False,'normal_completion':True,'surviving_descendants_before_cleanup':[],
         'owned_cleanup_pids':[]}
    if change=='normal':audit.normal_exit(row,outer=True);return
    if change=='nonzero':row['exit_code']=1
    elif change=='bool':row['exit_code']=False
    elif change=='missing':del row['exit_code']
    elif change=='timeout':row['timeout']=True
    elif change=='survivor':row['surviving_descendants_before_cleanup']=[123]
    else:row['owned_cleanup_pids']=[123]
    with pytest.raises(ValueError):audit.normal_exit(row,outer=True)


@pytest.mark.parametrize('code',[None,False,1,-1])
def test_child_exit_does_not_treat_missing_or_bool_as_success(code):
    with pytest.raises(ValueError):audit.normal_exit({'actual_exit':code,'timeout':False})


def test_manifest_rejects_added_file_and_name_substitution(tmp_path):
    folder=tmp_path/'capsule';folder.mkdir();(folder/'data').write_text('original')
    manifest=seal(folder,{'schema':'fixture'})
    audit.exact_manifest(manifest)
    (folder/'extra').write_text('unrecorded')
    with pytest.raises(ValueError,match='membership'):audit.exact_manifest(manifest)
    other=tmp_path/'substitution';other.mkdir();(other/'data').write_text('original')
    m=archive.strict_json(manifest);m['artifacts']={'data':{'path':str(other/'data'),'sha256':file_hash(other/'data')}}
    payload={k:v for k,v in m.items() if k!='manifest_sha256'};write_json(manifest,payload|{'manifest_sha256':digest(payload)})
    # Remove only the explicitly created fixture extra to isolate the name/path case.
    (folder/'extra').unlink()
    with pytest.raises(ValueError,match='substitution'):audit.exact_manifest(manifest)


@pytest.fixture(scope='module')
def saved():
    root=ROOT/'tmp/selfplay-p3bh-learner-diagnostic-03/native'
    records=archive.strict_json(root/'games.json');r=records[0]
    game=storage.read(root/r['file'],r['storage']['sha256'])
    return game,r['behavior_version']


@pytest.mark.parametrize('field',['side','version','episode','boundary','wait','candidate','next','reward','bootstrap','cutoff'])
def test_evaluation_mixed_policy_stream_validation_is_strict(saved,field):
    original,version=saved;g=copy.deepcopy(original);t=g['trajectories'][0][1]
    audit.validate_stream(original,0,version)
    if field=='side':t['side']=True
    elif field=='version':t['policy_version']='forged'
    elif field=='episode':t['episode']='other'
    elif field=='boundary':t['boundary']=g['trajectories'][0][0]['boundary']
    elif field=='wait':t['phase']='wait'
    elif field=='candidate':t['candidate']=True
    elif field=='next':t['next_actor']=g['trajectories'][0][0]['actor']
    elif field=='reward':t['reward']=1
    elif field=='bootstrap':g['trajectories'][0][-1]['bootstrap_allowed']=True
    else:t['truncated']=True
    with pytest.raises(ValueError):audit.validate_stream(g,0,version)


@pytest.mark.parametrize('device',['cpu','cuda'])
def test_multinomial_rng_advancement_depends_on_shape_not_positive_law(device):
    if device=='cuda' and not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    for count in (1,7,36,180,360):
        a=torch.Generator(device=device).manual_seed(72931);b=torch.Generator(device=device).manual_seed(72931)
        for _ in range(3):
            probs=torch.linspace(-3,3,count,device=device,dtype=torch.float32).softmax(0)
            torch.multinomial(probs,1,generator=a)
            torch.multinomial(torch.ones(count,device=device),1,generator=b)
        assert torch.equal(a.get_state(),b.get_state())


@pytest.mark.parametrize('change',['step','negative-square','rate','nonfinite','missing'])
def test_optimizer_state_validation_rejects_corrupted_claims(change):
    config={'learning_rate':.0003,'weight_decay':.01,'adam_betas':[.9,.999],'adam_epsilon':1e-8}
    value={'param_groups':[{'lr':.0003,'weight_decay':.01,'betas':(.9,.999),'eps':1e-8}],
           'state':{0:{'step':torch.tensor(2.),'exp_avg':torch.zeros(2),'exp_avg_sq':torch.ones(2)}}}
    audit.optimizer_check(value,config,2)
    if change=='step':value['state'][0]['step']+=1
    elif change=='negative-square':value['state'][0]['exp_avg_sq'][0]=-1
    elif change=='rate':value['param_groups'][0]['lr']=.1
    elif change=='nonfinite':value['state'][0]['exp_avg'][0]=float('nan')
    else:value['state']={}
    with pytest.raises(ValueError):audit.optimizer_check(value,config,2)


def test_real_group_has_exact_schedule_and_cannot_rename_files(saved):
    root=ROOT/'tmp/selfplay-p3bh-learner-diagnostic-03/native'
    rows=archive.strict_json(ROOT/'tmp/selfplay-p3bh-learner-plan-04/schedule.json')['diagnostic']
    records,games=audit.load_group(root,rows)
    assert len(records)==len(games)==18
    with pytest.raises(ValueError,match='scheduled'):audit.load_group(root,list(reversed(rows)))
