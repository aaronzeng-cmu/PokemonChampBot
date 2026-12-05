"""Family worklist ordering is conservative and never admits a candidate."""
import copy
import pytest
from scripts import rank_selfplay_diversity as diversity


class Corpus:
    def __init__(self):
        self.rows={t:{'semantic_team_id':t,'family_id':family,'split':'train',
            'sets':[{'species':t}], 'sources':[{'source_url':'fixture:'+t,
                'spread_provenance':[{'status':'imputed'}]}]}
            for t,family in [('accepted','f0'),('variant','f0'),('a','f1'),('b','f2'),('aa','f1')]}

    @property
    def team_ids(self):return tuple(self.rows)

    def team(self,t):return copy.deepcopy(self.rows[t])


def test_new_families_precede_variants_and_costs_never_accumulate(monkeypatch):
    corpus=Corpus();effects={'accepted':['moves:protect'],'variant':['moves:protect'],
        'a':['moves:protect','moves:extra'],'b':['moves:protect','moves:extra'],
        'aa':['moves:protect','moves:extra','moves:another']}
    monkeypatch.setattr(diversity,'requirements',lambda team,*_:effects[team['semantic_team_id']])
    rows,baseline,count=diversity.rank(corpus,{}, {},['accepted'])
    assert [r['semantic_team_id'] for r in rows]==['a','b','variant','aa']
    assert [r['additional_requirement_count'] for r in rows]==[1,1,0,2]
    assert baseline=={'moves:protect'} and count==2
    assert all(r['training_admitted'] is False for r in rows)
    assert rows[0]['spread_provenance_by_source'][0]['statuses']=={'imputed':1}


def test_rank_rejects_held_out_team_before_inclusion(monkeypatch):
    corpus=Corpus();corpus.rows['a']['split']='final'
    monkeypatch.setattr(diversity,'requirements',lambda *_:[])
    with pytest.raises(ValueError,match='training teams only'):diversity.rank(corpus,{}, {},['accepted'])
