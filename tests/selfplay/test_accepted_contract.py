"""An accepted review basis never promotes old evidence or tolerates drift."""
import copy
import pytest
from src.doubles.selfplay import accepted_contract as c
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import digest

def resign(d):
    d['manifest_sha256']=digest({k:v for k,v in d.items() if k!='manifest_sha256'})
    return d

def test_accepted_basis_binds_review_repair_and_separate_future_supplement():
    from src.doubles.selfplay.reviewed_validation import historical_basis
    d=historical_basis()
    assert d['review_status']=='accepted_for_fresh_validation'
    assert d['campaign_status']=='not_frozen' and not d['training_admitted']
    assert 'future_influence' in d['inputs'] and 'repair_evidence' in d['inputs']

def test_historical_acceptance_cannot_approve_changed_current_production():
    with pytest.raises(ValueError,match='Accepted implementation changed'):c.read_contract()

@pytest.mark.parametrize('key,value',[
    ('training_admitted',True),('historical_admission_credit',8),
    ('complete_admission_certificate',True),('campaign_status','passed'),
    ('ordinary_null_interpretation','proven_conditional_iid')])
def test_acceptance_cannot_be_resealed_into_training_or_iid_claim(key,value):
    d=copy.deepcopy(strict_json(c.SPEC));d[key]=value
    with pytest.raises(ValueError):c.validate_document(resign(d))

def test_admission_floors_cannot_be_weakened():
    d=copy.deepcopy(strict_json(c.SPEC));d['requirements']['boundaries']=1000
    with pytest.raises(ValueError):c.validate_document(resign(d))

def test_review_or_source_fingerprint_drift_rejects(monkeypatch):
    d=strict_json(c.SPEC);actual=c.file_hash
    target=c.ROOT/d['inputs']['review']['path']
    monkeypatch.setattr(c,'file_hash',lambda p:'0'*64 if p==target else actual(p))
    with pytest.raises(ValueError,match='Accepted input changed: review'):c.validate_document(d)

def test_missing_future_supplement_is_not_implicit():
    d=copy.deepcopy(strict_json(c.SPEC));d['inputs'].pop('future_influence')
    with pytest.raises(ValueError):c.validate_document(resign(d))

def test_missing_source_dependency_rejects():
    d=copy.deepcopy(strict_json(c.SPEC));d['sources'].pop(next(iter(d['sources'])))
    with pytest.raises(ValueError):c.validate_document(resign(d))
