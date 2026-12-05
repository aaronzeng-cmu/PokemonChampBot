"""New learning contract, sampling, masking, recovery and admission controls."""
import copy
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from src.doubles.selfplay import experiment_design as design
from src.doubles.selfplay import experiment_evaluation as evaluation
from src.doubles.selfplay import experiment_population as population
from src.doubles.selfplay import experiment_checkpoint as checkpoint
from src.doubles.selfplay import archival_contract as archive
from src.doubles.selfplay.provenance import file_hash
from src.doubles.selfplay.restricted_capability import ROOT
from src.doubles.selfplay.smoke_model import from_json, parameter_hash, seed_runtime
from src.doubles.selfplay.smoke_ppo import state_hash
from src.doubles.selfplay.batched_pilot import optimizer_for
from src.doubles.selfplay.rollout_storage import read
from src.doubles.selfplay.coordinate_policy import CoordinateModel
from src.doubles.selfplay.reference_cohort import ReferenceScope, ReferenceCohortAdapter


@pytest.fixture
def c():
    return archive.strict_json(ROOT/design.CONFIG)


def test_exact_design_and_update_accounting(c):
    assert design.validate(c) == c
    b = design.budgets(c)
    assert b['primary_training_games'] == 24576
    assert b['maximum_primary_optimizer_steps'] == 768
    assert b['recovery_replays'] == 384
    assert b['evaluation_games'] == 12096
    assert b['total_backend_executions'] == 37488
    assert c['launch_approved'] is False


@pytest.mark.parametrize('key,value', [('training_seeds', [1,1,2]), ('training_seeds', [1,2]),
    ('training_seeds', [True,2,3]), ('arms', ['population']), ('games_per_rollout', 0),
    ('games_per_rollout', 300), ('games_per_arm_seed', 4097), ('games_per_arm_seed', 16384),
    ('epochs', 3), ('microbatch', 8), ('holdout_contexts', 504), ('holdout_contexts', 512),
    ('development_contexts', 145), ('checkpoint_games', [1024,4096,2048]),
    ('checkpoint_games', [1025,4096]), ('checkpoint_games', [1024,2048]),
    ('population_weights', {'initial': 1}), ('population_weights', {'uniform':.25,'initial':.25,'previous':.6}),
    ('population_weights', {'uniform':-.25,'initial':.25,'previous':1}),
    ('launch_approved', True), ('new_team_admission', True), ('training_teams', 4),
    ('device', 'gpu'), ('parity_contexts_per_arm_seed', 0), ('recovery_rollout', 2), ('wall_seconds', True)])
def test_invalid_design_rejected(c, key, value):
    c[key] = value
    with pytest.raises(ValueError): design.validate(c)


def test_schedules_disjoint_balanced_and_arm_paired(c):
    schedules = design.all_schedules(c)
    assert schedules == design.all_schedules(c)
    rows = [r for s in schedules.values() for phase in s.values() for r in phase]
    assert len(rows) == len({r['context_id'] for r in rows}) == len({tuple(r['seed']) for r in rows})
    for s in schedules.values():
        for name in ('development','holdout'):
            counts = evaluation.strata(s[name])
            assert len(counts) == 36 and len(set(counts.values())) == 1
        a = design.opponents(s['train'], 'latest', c['population_weights'])
        b = design.opponents(s['train'], 'population', c['population_weights'])
        assert all(r['opponent'] == 'current' for r in a)
        assert {r['opponent'] for r in b} == {'uniform','initial','previous'}
        assert [{k:v for k,v in r.items() if k!='opponent'} for r in a] == [{k:v for k,v in r.items() if k!='opponent'} for r in b]
    seed = c['training_seeds'][0]
    assert design.schedule(seed,'train',64,start=64)==schedules[str(seed)]['train'][64:128]


@pytest.mark.parametrize('phase', ['train','development','holdout','parity','diagnostic'])
def test_sampling_domains_deterministic(phase):
    assert design.schedule(2,phase,36) == design.schedule(2,phase,36)
    assert design.schedule(2,phase,36) != design.schedule(3,phase,36)


def test_unknown_sampling_or_arm_rejected(c):
    with pytest.raises(ValueError): design.schedule(1,'final-ish',1)
    with pytest.raises(ValueError): design.opponents([], 'league', c['population_weights'])


@pytest.fixture
def stored():
    folder = ROOT/'tmp/selfplay-p3bi-learner-pilot-01/round-0'
    row = archive.strict_json(folder/'games.json')[0]
    return read(folder/row['file'], row['storage']['sha256'])


class FakePopulation:
    def __init__(self, versions): self._versions = versions
    def versions(self, row): return self._versions
    def version(self, role): return self._versions[0] if role == 'learner' else self._versions[1]


@pytest.mark.parametrize('side', [0,1])
def test_only_learner_stream_and_own_clock(stored, side):
    from src.doubles.selfplay.three_team_learner import assets
    config = assets()[1]; game = copy.deepcopy(stored); version = game['trajectories'][side][0]['policy_version']
    pop = FakePopulation([version,version]); row = {'learner_side': side}
    samples = population.learner_samples([game], [row], pop, config)
    assert len(samples) == len(game['trajectories'][side])
    assert all(s.side == side for s in samples)
    stream = game['trajectories'][side]
    for i,s in enumerate(samples):
        expanded = sum(config['gae_lambda']**(j-i)*(t['reward'] + (0 if t['terminated'] else stream[j+1]['old_value']) - t['old_value'])
            for j,t in enumerate(stream[i:],i))
        assert abs(s.advantage-expanded) < 1e-12
    for t in game['trajectories'][1-side]: t['old_value'] = .9
    changed = population.learner_samples([game], [row], pop, config)
    assert [s.advantage for s in changed] == [s.advantage for s in samples]


@pytest.mark.parametrize('mutation', ['partial','version','chain','clock','reward','candidate','nan','side'])
def test_masking_still_validates_opponent(stored, mutation):
    from src.doubles.selfplay.three_team_learner import assets
    config = assets()[1]; game = copy.deepcopy(stored); versions = [s[0]['policy_version'] for s in game['trajectories']]
    t = game['trajectories'][1][0]
    if mutation == 'partial': game['complete'] = False
    if mutation == 'version': t['policy_version'] = 'wrong'
    if mutation == 'chain': t['next_actor'] = {}
    if mutation == 'clock': t['boundary'] = -1
    if mutation == 'reward': t['reward'] = 1
    if mutation == 'candidate': t['candidate'] = 999999
    if mutation == 'nan': t['old_value'] = float('nan')
    if mutation == 'side': t['side'] = 0
    with pytest.raises(ValueError): population.learner_samples([game], [{'learner_side':0}], FakePopulation(versions), config)


def test_frozen_opponent_has_distinct_behavior(stored):
    from src.doubles.selfplay.three_team_learner import assets
    game=copy.deepcopy(stored); config=assets()[1]; learner=game['trajectories'][0][0]['policy_version']
    for t in game['trajectories'][1]: t['policy_version']='frozen-other'
    samples=population.learner_samples([game],[{'learner_side':0}],FakePopulation([learner,'frozen-other']),config)
    assert {s.version for s in samples} == {learner}


def test_uniform_population_rng_pause_exact(stored):
    from src.doubles.selfplay.three_team_learner import assets
    a=assets(); seed_runtime(72); model=CoordinateModel(a[1]['model'],a[-1]).eval()
    rows=[dict(design.schedule(2,'diagnostic',1)[0],opponent='uniform')]
    rows[0]['learner_side']=0
    p=population.Population({'learner':model},rows,2); actor=from_json(stored['trajectories'][1][0]['actor'])
    key=(0,1); p.select_many([(key,actor)]); state=p.state()
    expected=p.select_many([(key,actor)])
    q=population.Population({'learner':copy.deepcopy(model)},rows,2); q.restore(state)
    assert q.select_many([(key,actor)]) == expected
    with pytest.raises(ValueError): q.select_many([(key,actor),(key,actor)])
    broken=copy.deepcopy(state); broken['uniform'].append(broken['uniform'][0])
    with pytest.raises(ValueError): q.restore(broken)
    with torch.no_grad(): next(model.parameters()).add_(1)
    with pytest.raises(ValueError): p.guard()


def test_context_seed_bootstrap_is_deterministic_and_no_action_n():
    x=[[0,1,.5]*4,[1,1,.5]*4,[0,0,.5]*4]
    a=evaluation.hierarchical_interval(x,seed=2,draws=1000)
    assert a == evaluation.hierarchical_interval(x,seed=2,draws=1000)
    assert a['unique_contexts_per_seed']==12 and a['independent_training_seeds']==3
    assert a['lower95'] <= a['mean'] <= a['upper95']
    with pytest.raises(ValueError): evaluation.hierarchical_interval(x[:2],seed=2)
    with pytest.raises(ValueError): evaluation.hierarchical_interval([[float('nan')]]*3,seed=2)


def test_checkpoint_selection_development_only_tie_earliest():
    records=[{'phase':'development','baseline':'initial','checkpoint':c,'context_id':str(i),'reward':1}
             for c in [64,128] for i in range(3)]
    assert evaluation.select_checkpoint(records,[64,128])['selected']==64
    records[0]['phase']='holdout'
    with pytest.raises(ValueError): evaluation.select_checkpoint(records,[64,128])


@pytest.fixture
def final_records(c):
    schedules=design.all_schedules(c)
    records=[dict(row, training_seed=seed,arm=arm,baseline=baseline,phase='holdout',checkpoint=4096,reward=1 if arm=='population' else -1)
        for seed in c['training_seeds'] for arm in c['arms'] for baseline in c['baselines'] for row in schedules[str(seed)]['holdout']]
    return records,schedules


def test_final_primary_and_paired_arm_contrast(c,final_records):
    rows,schedules=final_records
    result=evaluation.final_statistics(rows,schedules,c)
    assert result['population:primary-gain']['verdict']=='useful-improvement'
    assert result['latest:primary-gain']['verdict']=='below-useful-threshold'
    assert result['population-minus-latest:paired-initial']['mean']==1
    assert result['strength_claim'] is False


@pytest.mark.parametrize('mutation',['duplicate','missing','foreign','phase','checkpoint','stratum','bool-reward'])
def test_final_evaluation_rejects_false_independence(c,final_records,mutation):
    records,schedules=final_records
    if mutation=='duplicate': records[-1]=records[0]
    if mutation=='missing': records.pop()
    if mutation=='foreign': records[-1]['context_id']='other'
    if mutation=='phase': records[-1]['phase']='development'
    if mutation=='checkpoint': records[-1]['checkpoint']=2048
    if mutation=='stratum': records[-1]['teams']=[1,1]
    if mutation=='bool-reward': records[-1]['reward']=True
    with pytest.raises(ValueError): evaluation.final_statistics(records,schedules,c)


def test_canonical_claim_prevents_directory_retry(tmp_path):
    m={'claim':str(tmp_path/'canonical.claim.json'),'run_id':'a'*32,'canonical_output':str(tmp_path/'canonical'), 'source_digest':'f'*64}
    design.claim(m)
    m['canonical_output']=str(tmp_path/'fresh-retry')
    with pytest.raises(FileExistsError): design.claim(m)


@pytest.mark.parametrize('change', ['schema','accepted','budget','source_digest','run_id','canonical_output','team','admit','proposal'])
def test_launch_authority_exact(monkeypatch,tmp_path,change):
    p=tmp_path/'proposal.json';p.write_text('{}')
    m={'budget':{'games':8},'run_id':'a'*32,'canonical_output':str(tmp_path/'canonical'), 'source_digest':'x'}
    r={'schema':'independent-learning-experiment-acceptance-v1','accepted':True,'proposal':{'path':str(p.resolve()),'sha256':file_hash(p)},
       'budget':m['budget'],'run_id':m['run_id'],'canonical_output':m['canonical_output'],'source_digest':'x','new_team_admission':False,'training_teams':3}
    if change=='team':r['training_teams']=4
    elif change=='admit':r['new_team_admission']=True
    elif change=='proposal':r['proposal']={}
    elif change=='budget':r['budget']={}
    elif change=='accepted':r[change]=False
    else:r[change]='wrong'
    monkeypatch.setattr(design,'load',lambda *a:m)
    monkeypatch.setattr(design.archive,'manifest',lambda *a:r)
    monkeypatch.setattr(design.archive,'checked',lambda *a:p)
    with pytest.raises(ValueError):design.authority(p,'sha',p,'reviewsha',Path(m['canonical_output']))


def test_reference_scope_does_not_expand_native():
    base=SimpleNamespace(_corpus=object(),build_path=Path('build'))
    scope=ReferenceScope(base,['one','two'])
    assert scope.validate_reset(['one','one'],'cts') is None
    with pytest.raises(ValueError):scope.validate_reset(['one','third'],'cts')
    with pytest.raises(ValueError):scope.validate_reset(['one','two'],'truth')
    env=ReferenceCohortAdapter.__new__(ReferenceCohortAdapter);env.admission=None
    with pytest.raises(ValueError):env.reset_training(0,['one','two'],[1,2,3,4])


@pytest.mark.parametrize('bad', [True,-1,6])
def test_reference_slot_contract(bad):
    env=ReferenceCohortAdapter.__new__(ReferenceCohortAdapter);env.width=6
    with pytest.raises(ValueError):env.reset_validation(bad,[],[1,2,3,4])


def test_optimizer_fixture_is_separate_from_battle_data():
    from src.doubles.selfplay.experiment_diagnostic import synthetic_warmup
    model=torch.nn.Linear(2,1); models={'learner':model}; c=archive.strict_json(ROOT/'config/selfplay/ppo_smoke.json')
    opt=optimizer_for(model,c); before=parameter_hash(model);synthetic_warmup(models,opt)
    assert opt.state and before!=parameter_hash(model)
    assert all(float(r['step'])==1 for r in opt.state.values())


def test_checkpoint_roundtrip_owns_population_and_rng(tmp_path,monkeypatch):
    monkeypatch.setattr(checkpoint,'source_guard',lambda *a:None)
    seed_runtime(7); learner=torch.nn.Linear(2,1); models={'learner':learner,'initial':copy.deepcopy(learner)}
    config=archive.strict_json(ROOT/'config/selfplay/ppo_smoke.json');opt=optimizer_for(learner,config)
    from src.doubles.selfplay.experiment_diagnostic import synthetic_warmup
    synthetic_warmup(models,opt); expected=state_hash(opt.state_dict()); versions={k:parameter_hash(m) for k,m in models.items()}
    path=checkpoint.save(tmp_path/'checkpoint',models,opt,None,{}, {'steps':1})
    with torch.no_grad():next(learner.parameters()).add_(1)
    batch,cursor=checkpoint.load(path,file_hash(path),models,opt,None,{})
    assert batch is None and cursor=={'steps':1} and state_hash(opt.state_dict())==expected
    assert {k:parameter_hash(m) for k,m in models.items()}==versions
    with pytest.raises(ValueError):checkpoint.load(path,file_hash(path),models,opt,None,{'wrong':True})
    with pytest.raises(ValueError):checkpoint.save(path.parent,models,opt,None,{}, {})

