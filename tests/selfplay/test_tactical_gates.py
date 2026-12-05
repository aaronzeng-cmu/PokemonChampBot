import copy
from pathlib import Path
import pytest
from src.doubles.selfplay import tactical_protocol as p, tactical_statistics as stats
from src.doubles.selfplay import archival_contract as a
from src.doubles.selfplay.provenance import digest
from src.doubles.selfplay.restricted_capability import ROOT


def integration_fixture(monkeypatch):
    m = {'representation_contract':p.representation_contract(),'source_digest': 'source', 'pool': {'selected': {'train': ['t'], 'development': ['d'], 'final': ['f']}}}
    pin = {'path': 'proposal', 'sha256': 'proposal-sha'}
    m['request_correction_contract'] = dict(p.REQUEST_CORRECTION_CONTRACT)
    r = {'schema': 'independent-tactical-learning-integration-v1', 'accepted': True, 'proposal': pin,
        'source_digest': m['source_digest'],'representation_contract_sha256':digest(m['representation_contract']),'typed_migration_accepted':True,'learner_role_controls_accepted':True, 'pool_sha256': digest(m['pool']), 'training_contract_accepted': True,
        'reference_training_team_ids': ['t'], 'fresh_evaluation_only_team_ids': ['f'], 'native_widening_allowed': False,
        'diagnostic': {'path': 'diagnostic'}, 'audit': {'path': 'audit'}, 'report': {'path': 'report'}}
    d = {'schema': 'tactical-learning-integration-diagnostic-v1', 'passed': True, 'proposal': pin,
        'counts': p.diagnostic_counts(), 'primary_training_credit': 0, 'fresh_final_learned_scores_inspected': False}
    r.update(request_correction_contract_sha256=digest(p.REQUEST_CORRECTION_CONTRACT), request_correction_replay_accepted=True)
    v = {'schema': 'tactical-learning-integration-audit-v1', 'passed': True, 'proposal': pin,
        'diagnostic': r['diagnostic'], 'counts': p.diagnostic_counts(), 'verified_ppo_updates': 24,
        'verified_supervised_replays': 6,'verified_typed_migrations':3,'verified_migration_actor_contexts':384, 'primary_training_credit': 0,
        'verified_information_controls': 12, 'verified_tactical_fixtures': 24, 'diagnosis_recomputed': True}
    monkeypatch.setattr(p.archive, 'checked', lambda row: Path(row['path']))
    d.update(corrected_learner_gae_controls=48,request_correction_contract_sha256=digest(p.REQUEST_CORRECTION_CONTRACT))
    v.update(verified_corrected_learner_gae_controls=48,request_correction_contract_sha256=digest(p.REQUEST_CORRECTION_CONTRACT))
    monkeypatch.setattr(p.archive, 'manifest', lambda path: {'review': r, 'diagnostic': d, 'audit': v}[str(path)])
    return m, pin, r, d, v


@pytest.mark.parametrize('section,key,value', [
    ('review', 'schema', 'independent-diverse-reference-integration-v1'), ('review', 'accepted', False),
    ('review', 'request_correction_contract_sha256', 'old'), ('review', 'request_correction_replay_accepted', False),
    ('diagnostic','corrected_learner_gae_controls',47),('audit','verified_corrected_learner_gae_controls',47),
    ('audit','request_correction_contract_sha256','old'),
    ('review', 'proposal', {}), ('review', 'source_digest', 'different'), ('review', 'pool_sha256', 'different'),
    ('review','representation_contract_sha256','bad'),('review','typed_migration_accepted',False),('review','learner_role_controls_accepted',False),('review', 'training_contract_accepted', False), ('review', 'reference_training_team_ids', ['f']),
    ('review', 'fresh_evaluation_only_team_ids', ['t']), ('review', 'native_widening_allowed', True),
    ('diagnostic', 'schema', 'other'), ('diagnostic', 'passed', False), ('diagnostic', 'counts', {}),
    ('diagnostic', 'proposal', {}), ('diagnostic', 'primary_training_credit', 128),
    ('diagnostic', 'fresh_final_learned_scores_inspected', True), ('audit', 'schema', 'other'),
    ('audit', 'passed', False), ('audit', 'proposal', {}), ('audit', 'diagnostic', {}), ('audit', 'counts', {}),
    ('audit', 'verified_information_controls', 11), ('audit', 'verified_tactical_fixtures', 0),
    ('audit', 'diagnosis_recomputed', False), ('audit','verified_typed_migrations',2),('audit','verified_migration_actor_contexts',383),('audit', 'verified_ppo_updates', 23), ('audit', 'verified_supervised_replays', 2), ('audit', 'primary_training_credit', 64)])
def test_new_learning_contract_cannot_use_old_partial_or_forged_review(monkeypatch, section, key, value):
    m, pin, r, d, v = integration_fixture(monkeypatch)
    p.accepted(m, pin, {'path': 'review'})
    {'review': r, 'diagnostic': d, 'audit': v}[section][key] = value
    with pytest.raises(ValueError): p.accepted(m, pin, {'path': 'review'})


@pytest.mark.parametrize('key', ('schema', 'proposal', 'integration', 'source_digest', 'budget', 'run_id', 'canonical_output', 'launch_approved'))
def test_tactical_compute_grant_is_separate_and_cannot_move_to_fresh_directory(monkeypatch, tmp_path, key):
    proposal = tmp_path/'proposal'; proposal.write_text('{}')
    from src.doubles.selfplay.campaign_preparation import binding
    m = {'budget': {'games': 2}, 'source_digest': 's', 'run_id': 'a'*32, 'canonical_output': str(tmp_path/'canonical'), 'design': {}, 'runtime': {}}
    review = {'path': 'review', 'sha256': 'review'}
    grant = {'schema': 'human-tactical-launch-approval-v1', 'launch_approved': True, 'proposal': binding(proposal),
        'integration': review, **{k: m[k] for k in ('budget', 'source_digest', 'run_id', 'canonical_output')}}
    monkeypatch.setattr(p, 'load', lambda *args: (m, {}, {})); monkeypatch.setattr(p, 'accepted', lambda *args: None)
    monkeypatch.setattr(p, 'runtime_fingerprint', lambda *args: {})
    monkeypatch.setattr(p.archive, 'checked', lambda row: proposal); monkeypatch.setattr(p.archive, 'manifest', lambda path: grant)
    assert p.authority(proposal, 'hash', review, {}, tmp_path/'canonical')[0] == m
    with pytest.raises(ValueError): p.authority(proposal, 'hash', review, {}, tmp_path/'copied-run')
    grant[key] = False if key == 'launch_approved' else 'drift'
    with pytest.raises(ValueError): p.authority(proposal, 'hash', review, {}, tmp_path/'canonical')


def synthetic_endpoints():
    c = a.strict_json(ROOT/p.CONFIG)
    pool = {'selected': {s: [f'{s}-{i}' for i in range(n)] for s, n in (('train', 32), ('development', 8), ('final', 16))}}
    pool['teams'] = {t: {'family_id': t+'-family'} for ids in pool['selected'].values() for t in ids}
    m = {'design': c, 'pool': pool}; rows = p.schedules(c, pool); result = []
    for seed in c['training_seeds']:
        for split in ('train', 'development', 'final'):
            for arm in ['parent']+c['arms']:
                for opponent in c['evaluation_opponents']:
                    for r in rows[str(seed)][split]:
                        result.append(dict(seed=seed, arm=arm, phase=split, opponent=opponent, context_id=r['context_id'],
                            teams=r['teams'], learner_side=r['learner_side'], mode=r['mode'], law='stochastic-v1',
                            families=[pool['teams'][pool['selected'][split][i]]['family_id'] for i in r['teams']],
                            selected_opponent=f'prior-{r["ensemble_member"] % 3}' if opponent == 'ensemble' else opponent,
                            reward=1 if arm == c['primary_arm'] else -1))
    return m, rows, result


def cheap_ci(records, *, contrast=False, **kwargs):
    value = sum(r['value'] if contrast else (r['reward']+1)/2 for r in records)/len(records)
    return {'mean': value, 'lower95': value-.01, 'upper95': value+.01}


def test_primary_is_competent_opponent_paired_gain_and_absolute_competence_is_separate(monkeypatch):
    m, rows, records = synthetic_endpoints(); monkeypatch.setattr(stats, 'crossed_interval', cheap_ci)
    report = stats.statistics(records, m, rows)
    assert report['primary']['mean'] == 1 and report['primary']['threshold'] == .1
    assert report['primary']['verdict'] == 'useful-improvement'
    assert report['absolute_competence']['lower95_reaches_threshold'] is True
    assert report['neural_nonregression']['passed'] is True
    assert report['competitive_strength_claim'] is False
    assert report['paired:mixed-vs-control:heuristic']['mean'] == 0
    assert report['paired:typed-teacher-mixed-vs-control:heuristic']['mean'] == 1
    assert report['paired:typed-teacher-mixed-vs-teacher-mixed:heuristic']['mean'] == 1


@pytest.mark.parametrize('mutation', ('missing', 'duplicate', 'law', 'family', 'side', 'reward', 'opponent'))
def test_tactical_endpoint_refuses_pooled_missing_relabelled_or_deterministic_outcomes(monkeypatch, mutation):
    m, rows, records = synthetic_endpoints(); monkeypatch.setattr(stats, 'crossed_interval', cheap_ci)
    if mutation == 'missing': records.pop()
    elif mutation == 'duplicate': records.append(records[0].copy())
    elif mutation == 'law': records[0]['law'] = 'canonical-argmax-evaluation-v1'
    elif mutation == 'family': records[0]['families'] = ['new', 'new']
    elif mutation == 'side': records[0]['learner_side'] = 1-records[0]['learner_side']
    elif mutation == 'reward': records[0]['reward'] = .5
    else: records[0]['selected_opponent'] = 'secret-opponent'
    with pytest.raises(ValueError): stats.statistics(records, m, rows)


def test_all_execution_floors_required_even_when_audit_counts_are_empty():
    keys = ('primary_training_games', 'treatment_evaluation_games', 'shared_baseline_evaluation_games',
        'recovery_replays', 'learned_reference_controls', 'deterministic_ablation_games', 'new_teacher_collection_games')
    m = {'budget': {k: i for i, k in enumerate(keys)}}
    assert p.execution_counts(m) == m['budget'] and p.execution_counts(m) != {}

@pytest.mark.parametrize('mutation', ['missing', 'duplicate', 'false', 'hidden-spread', 'cts-nature', 'ots-nature'])
def test_information_receipt_rejects_missing_or_contradictory_controls(tmp_path, mutation):
    from src.doubles.selfplay.tactical_diagnostic import audit_information
    from src.doubles.selfplay.provenance import write_json
    rows = [dict(side=s, mode=mode, mutation=k, preview_sha256=('ots-nature' if mode == 'ots' and k == 'nature' else 'base'),
        move_sha256='move', passed=True) for s in (0, 1) for mode in ('cts', 'ots') for k in ('original', 'points', 'nature')]
    write_json(tmp_path/'information-controls.json', rows)
    assert audit_information(tmp_path) == 12
    if mutation == 'missing': rows.pop()
    elif mutation == 'duplicate': rows[-1] = rows[0]
    elif mutation == 'false': rows[0]['passed'] = False
    else:
        mode, key = ('cts', 'points') if mutation == 'hidden-spread' else ('cts', 'nature') if mutation == 'cts-nature' else ('ots', 'nature')
        r = next(r for r in rows if r['side'] == 0 and r['mode'] == mode and r['mutation'] == key)
        r['preview_sha256'] = 'base' if mode == 'ots' else 'leak'
    write_json(tmp_path/'information-controls.json', rows)
    with pytest.raises(ValueError): audit_information(tmp_path)

def test_cold_recovery_captures_collection_rng_before_optimizer_mutates_policy(monkeypatch, tmp_path):
    from types import SimpleNamespace
    from src.doubles.selfplay import tactical_campaign as campaign, smoke_ppo
    root=tmp_path/'run'; saved=root/'2026102901/control/round-1/live/run-manifest.json'
    saved.parent.mkdir(parents=True); saved.write_text('{}'); output=saved.parent/'replay'
    contract={'seed':2026102901,'arm':'control'}; model=SimpleNamespace(updated=False)
    optimizer=SimpleNamespace(state={'nonempty':True}); models={'learner':model}
    batch=SimpleNamespace(sessions={0:SimpleNamespace(history=[1,2])}, rows=[{'id':0}], policy='policy')
    batch.finish=lambda **kwargs: ['complete-game']
    monkeypatch.setattr(campaign,'load',lambda *args: ({'dex':{},'learner':{},'design':{'device':'cpu'}},{},{}))
    monkeypatch.setattr(campaign.archive,'envelope',lambda p:{'contract':contract})
    monkeypatch.setattr(campaign.archive,'checked',lambda p:p)
    monkeypatch.setattr(campaign.archive,'strict_json',lambda p:{})
    monkeypatch.setattr(campaign,'initialize',lambda *args:(models,optimizer,256))
    monkeypatch.setattr(campaign,'session_contract',lambda *args:contract)
    monkeypatch.setattr(campaign,'restore',lambda *args,**kwargs:(batch,{'games':64}))
    monkeypatch.setattr(campaign,'pack_and_audit',lambda *args:(['learner-sample'],{}))
    monkeypatch.setattr(campaign,'audit_corrections',lambda *args:0)
    monkeypatch.setattr(campaign,'gpu_memory',lambda *args:{'reserved_bytes':0})
    class Pool:
        def __init__(self,*args,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
    class Writer:
        def __init__(self,*args):pass
        def append(self,*args):pass
        def finish(self):return [{'storage':{'sha256':'raw-game-hash'}}]
    monkeypatch.setattr(campaign,'TacticalPool',Pool);monkeypatch.setattr(campaign,'GameWriter',Writer)
    monkeypatch.setattr(campaign,'parameter_hash',lambda *args:'before')
    def read_rng(pop):
        assert not model.updated, 'Collection guard must not run on post-update weights'
        return {'at-frozen-rollout-boundary':'rng'}
    def update(*args):
        model.updated=True;return {'optimizer_steps':2}
    monkeypatch.setattr(campaign,'population_rng',read_rng);monkeypatch.setattr(smoke_ppo,'update',update)
    monkeypatch.setattr(campaign,'target',lambda m,o,r:{'player_rng':r,'updated':m['learner'].updated})
    monkeypatch.setattr(campaign,'seal',lambda out,payload:payload)
    result=campaign.recovery(saved,'sha',None,None,root,saved,output,diagnostic=True)
    assert result['target']=={'player_rng':{'at-frozen-rollout-boundary':'rng'},'updated':True}
    assert result['learning']=={'optimizer_steps':2} and result['primary_training_credit']==0


def test_different_diagnostic_needs_the_exact_explicit_coverage_bridge(monkeypatch):
    from src.doubles.selfplay import tactical_coverage_bridge as bridge
    m,pin,r,d,v=integration_fixture(monkeypatch)
    old={'path':'old-proposal','sha256':'old'};d['proposal']=v['proposal']=old
    with pytest.raises(ValueError,match='explicit reviewed'):p.accepted(m,pin,{'path':'review'})
    r['diagnostic_bridge']={'path':'bridge','sha256':'bridge-hash'}
    b={'prior_proposal':old,'prior_diagnostic':r['diagnostic'],'prior_audit':r['audit']}
    def checked(*args):
        assert args==(m,pin,r['diagnostic_bridge']);return b
    monkeypatch.setattr(bridge,'verify',checked)
    assert p.accepted(m,pin,{'path':'review'}) is r
    b['prior_diagnostic']={'path':'different'}
    with pytest.raises(ValueError,match='exact prior'):p.accepted(m,pin,{'path':'review'})
