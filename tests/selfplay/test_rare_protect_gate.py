"""Prospective replacement scope and unreviewed admission rejection."""
import copy
import pytest
from src.doubles.selfplay.rare_protect_gate import assess,specification,require_admission_ready
def test_ready_evidence_does_not_mean_reviewed_gate():
    r=assess();assert r['replacement_evidence_ready'] and not r['gate_accepted'] and not r['admission_campaign_allowed']
    assert r['complementary_fresh_statistical_cells']==22 and not r['historical_family_pass']
@pytest.mark.parametrize('change',['admission','review','rare_cells','frequency_credit','ordinary_floor','alpha','history_credit'])
def test_unfrozen_gate_cannot_bypass_review(change):
    d=copy.deepcopy(specification())
    if change=='admission':d['admission']=True
    elif change=='review':d['review_status']='accepted'
    elif change=='rare_cells':d['replaced_frequency_cells'].append('protect-27')
    elif change=='frequency_credit':d['selected_witness_frequency_credit']=9
    elif change=='ordinary_floor':d['ordinary_family']['minimum_eligible_games']=0
    elif change=='alpha':d['ordinary_family']['familywise_alpha']=1
    elif change=='history_credit':d['historical_admission_credit']=1000
    with pytest.raises(ValueError):assess(d)
@pytest.mark.parametrize('forged',[False,True])
def test_admission_entry_rejects_pending_and_forged_acceptance(forged):
    r=assess()
    if forged:r.update(review_status='accepted',gate_accepted=True,admission_campaign_allowed=True)
    with pytest.raises(ValueError,match='review'):require_admission_ready(r)
