import copy
from pathlib import Path
import pytest
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.conditional_chance import game_sample,evaluate
ROOT=Path(__file__).resolve().parents[2]
def design():return strict_json(ROOT/'config/selfplay/conditional_chance.json')
def game(terrain=True):
    roles=['gender','team-tie','entry-insertion','entry-order']+(['entry-terrain'] if terrain else [])+['entry-update']
    return {'id':'g','complete':True,'boundaries':[],'initial':{'callbacks':{'terrain':{'id':'grassyterrain' if terrain else ''}},'chance':{'state':{'startup':{'draws':[{'role':r,'from':0,'to':2,'result':i%2} for i,r in enumerate(roles)]}}}}}
def test_actual_ordered_conditions_select_only_one_branch():
    r=game_sample(game(),design());assert len(r['selected'])==4 and 'entry-insertion-given-team-tie-1' in r['selected']
def test_terrain_absence_is_a_separate_condition():
    r=game_sample(game(False),design());assert 'entry-update-given-terrain-0' in r['selected'] and not any(k.startswith('entry-terrain') for k in r['selected'])
def test_future_condition_rejects():
    g=game();xs=g['initial']['chance']['state']['startup']['draws'];xs[1],xs[2]=xs[2],xs[1]
    with pytest.raises(ValueError,match='Future'):game_sample(g,design())
@pytest.mark.parametrize('change',['role','width','result','terrain'])
def test_unsupported_contexts_reject(change):
    g=game();r=g['initial']['chance']['state']['startup']['draws'][0]
    if change=='role':r['role']='unknown'
    if change=='width':r['to']=3
    if change=='result':r['result']=3
    if change=='terrain':g['initial']['callbacks']['terrain']['id']=''
    with pytest.raises(ValueError):game_sample(g,design())
def test_missing_context_never_passes_precision_or_coverage():
    r=evaluate([],design());assert not r['conditional_family_pass'] and len(r['coverage_missing'])==len(r['precision_missing'])==8
def test_balanced_prospective_family_passes():
    d=design();samples=[{'id':str(i),'complete':True,'boundaries':1,'selected':{c['id']:i%2 for c in d['cells']}} for i in range(512)]
    r=evaluate(samples,d);assert r['conditional_family_pass'] and len(r['tests'])==8 and not r['prior_families_pooled']
def test_duplicates_reject():
    s=game_sample(game(),design())
    with pytest.raises(ValueError):evaluate([s,s],design())
