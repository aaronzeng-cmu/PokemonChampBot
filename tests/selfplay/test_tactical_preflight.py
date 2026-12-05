"""Exact-proposal controls for corrected learner GAE and exposure exclusion."""
import copy
from dataclasses import replace
from pathlib import Path
import pytest
import torch
from src.doubles.selfplay import archival_contract as a, tactical_protocol as p
from src.doubles.selfplay import tactical_learning as learning
from src.doubles.selfplay.tactical_preflight import corrected_learner_controls, alternative
from src.doubles.selfplay.coordinate_policy import CoordinateModel
from src.doubles.selfplay.tactical_model import TypedDexModel
from src.doubles.selfplay.smoke_model import seed_runtime, from_json
from src.doubles.selfplay.rollout_storage import loads
from src.doubles.selfplay.restricted_capability import ROOT

@pytest.fixture(scope='module')
def actors():
    m=a.envelope(ROOT/'tmp/selfplay-p3bp-proposal-07/run-manifest.json')
    dex=a.strict_json(a.checked(m['dex']));d=a.envelope(a.checked(m['dataset']))
    selected={}
    for chunk in d['chunks']:
        for label in loads(a.checked(chunk).read_bytes()):
            actor=from_json(label['actor']);mode=int(actor.observation['field'][1])
            if mode not in selected and alternative(actor):selected[mode]=label
        if len(selected)==2:break
    assert len(selected)==2
    return m,dex,list(selected.values())

def models(assets,typed):
    m,dex,_=assets;seed_runtime(2026103001)
    predecessor=CoordinateModel(m['learner']['model'],m['vocabulary']).eval()
    learner=(TypedDexModel(m['learner']['model'],m['vocabulary'],dex).eval() if typed else copy.deepcopy(predecessor).eval())
    return {'learner':learner,'predecessor':predecessor}

@pytest.mark.parametrize('typed',[False,True])
def test_corrected_learner_objective_covers_both_roles_and_modes(actors,typed):
    m,_,labels=actors
    rows=corrected_learner_controls(m,labels,models(actors,typed))
    assert {(r['mode'],r['learner_side']) for r in rows}=={('cts',0),('cts',1),('ots',0),('ots',1)}
    assert all(r['learner_decisions']==2 and r['opponent_decisions']==1
               and r['new_battle_executions']==r['optimizer_steps']==r['primary_credit']==0 for r in rows)

@pytest.mark.parametrize('typed',[False,True])
@pytest.mark.parametrize('mutation',['advantage','target','drop-trace','held-rng'])
def test_objective_controls_reject_corrupted_learning_or_sampling(actors,typed,mutation,monkeypatch):
    m,_,labels=actors;values=models(actors,typed)
    original=learning.pack_and_audit
    def altered(models_,pop,games,rows,config,**kw):
        if mutation=='drop-trace':
            del games[0]['reference_corrections'];del games[0]['trajectories'][rows[0]['learner_side']][0]['request_correction']
        samples,errors=original(models_,pop,games,rows,config,**kw)
        if mutation in ('advantage','target'):
            s=samples[0];samples[0]=replace(s,**{mutation:getattr(s,mutation)+1.})
        return samples,errors
    monkeypatch.setattr(learning,'pack_and_audit',altered)
    if mutation=='held-rng':
        old=learning.TacticalPopulation.select_many
        def redraw(self,requests):
            result=old(self,requests)
            if len(requests)==1:
                row=next(iter(self.specs.values()));key=(row['id'],1-row['learner_side'])
                torch.rand((),device=self.device,generator=self.banks['predecessor'].generators[key])
            return result
        monkeypatch.setattr(learning.TacticalPopulation,'select_many',redraw)
    with pytest.raises(ValueError):corrected_learner_controls(m,labels,values)

def test_fresh_replacement_seeds_and_prior_family_exposures():
    base,corpora=p.base_assets();design=a.strict_json(ROOT/p.CONFIG);p.validate(design)
    pool=p.pool_document(base,corpora,design);exposure=a.strict_json(a.checked(p.EXPOSURE))
    assert design['training_seeds']==[2026103001,2026103002,2026103003]
    assert len(pool['selected']['final'])==16
    assert not {pool['teams'][t]['family_id'] for t in pool['selected']['final']} & set(exposure['excluded_families'])
    for key in ('train','development'):assert pool['selected'][key]==base['pool']['selected'][key]
    budget=p.budget(design,pool)
    assert budget['total_backend_executions']==47424
    assert budget['maximum_additional_correction_replays']==94080
    assert budget['maximum_primary_ppo_steps']==576


@pytest.mark.parametrize('typed',[False,True])
def test_supervised_auditor_checks_objective_at_verified_postfit_boundary(actors,typed,tmp_path,monkeypatch):
    from src.doubles.selfplay import tactical_campaign as campaign
    from src.doubles.selfplay.tactical_supervision import pack_labels
    from src.doubles.selfplay.batched_pilot import optimizer_for
    from src.doubles.selfplay.provenance import digest, file_hash
    from src.doubles.selfplay.tactical_corrections import CONTRACT
    original,_,labels=actors;m=copy.deepcopy(original)
    m['design'].update(device='cpu',teacher_steps=1,teacher_batch=2,teacher_microbatch=1)
    name='src/doubles/selfplay/tactical_preflight.py'
    m.update(sources={name:file_hash(ROOT/name)},request_correction_contract=CONTRACT)
    m['source_digest']=digest(m['sources'])
    arm='typed-teacher-mixed' if typed else 'teacher-mixed'
    rows=copy.deepcopy(labels)
    for i,r in enumerate(rows):r.update(partition=('train','validation')[i],episode_id=f'objective-episode-{i}')
    samples=pack_labels(rows,m['learner']['model'])
    def initialize(*args):
        values=models(actors,typed)
        return values,optimizer_for(values['learner'],m['learner']),256
    monkeypatch.setattr(campaign,'initialize',initialize)
    values,opt,_=initialize();before=corrected_learner_controls(m,labels,values)
    proposal=ROOT/'tmp/selfplay-p3bp-proposal-07/run-manifest.json'
    folder=tmp_path/'warm'
    learning.warm(folder,m,proposal,2026103001,values,opt,samples,diagnostic=True,arm=arm)
    expected=corrected_learner_controls(m,labels,values)
    assert before!=expected
    replay=campaign.audit_warm(folder,m,proposal,2026103001,samples,diagnostic=True,
                               arm=arm,objective_labels=labels)
    assert replay['replayed_exactly'] is True
    assert replay['replayed_corrected_learner_controls']==expected

