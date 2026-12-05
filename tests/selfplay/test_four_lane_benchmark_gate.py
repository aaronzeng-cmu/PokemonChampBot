"""The isolated four-lane bridge cannot start from diagnostic approval alone."""
from pathlib import Path
import pytest
import scripts.review_gated_selfplay_four_lane_benchmark as F


def proposal():
    return {'schema':'review-required-four-lane-benchmark-proposal-v1','execution_allowed':False,
        'games':32,'lanes':4,'shard_size':4,'maximum_attempts_per_shard':1,'source_digest':'source',
        'long_campaign_allowed':False,'third_team_admission_allowed':False,'learner_scaling_allowed':False}


def approval():
    return {'schema':'independent-four-lane-benchmark-acceptance-v1','accepted':True,'proposal':{'binding':'proposal'},
        'source_digest':'source','only_bounded_benchmark':True,'maximum_games':32,'maximum_lanes':4,
        'long_campaign_allowed':False,'third_team_admission_allowed':False,'learner_scaling_allowed':False}


def test_unreviewed_bridge_has_no_side_effects(tmp_path,monkeypatch):
    monkeypatch.setattr(F,'verify_manifest',lambda p:proposal());monkeypatch.setattr(F,'source_guard',lambda p:None)
    out=tmp_path/'not-created'
    with pytest.raises(ValueError,match='Separate independent review'):F.run(out,Path('proposal.json'),None)
    assert not out.exists()


@pytest.mark.parametrize('key,value',[('accepted',False),('source_digest','other'),('maximum_games',33),('maximum_lanes',5),
    ('only_bounded_benchmark',False),('long_campaign_allowed',True),('third_team_admission_allowed',True),
    ('learner_scaling_allowed',True),('schema','independent-three-team-diagnostic-review-v1')])
def test_wrong_review_is_rejected(tmp_path,monkeypatch,key,value):
    m=proposal();r=approval();r[key]=value
    monkeypatch.setattr(F,'verify_manifest',lambda p:m if str(p)=='proposal.json' else r)
    monkeypatch.setattr(F,'source_guard',lambda p:None);monkeypatch.setattr(F,'binding',lambda p:{'binding':'proposal'})
    with pytest.raises(ValueError,match='does not authorize'):F.require_review(Path('proposal.json'),Path('review.json'))


def test_exact_bounded_review_passes_authority_check_only(monkeypatch):
    m=proposal();r=approval()
    monkeypatch.setattr(F,'verify_manifest',lambda p:m if str(p)=='proposal.json' else r)
    monkeypatch.setattr(F,'source_guard',lambda p:None);monkeypatch.setattr(F,'binding',lambda p:{'binding':'proposal'})
    assert F.require_review(Path('proposal.json'),Path('review.json'))==m
