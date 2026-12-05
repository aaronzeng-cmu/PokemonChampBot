"""Separate initial-state selection and actual counter-729 success evidence."""
import copy,json
from pathlib import Path
from functools import lru_cache
import pytest
from src.doubles.selfplay.rare_protect_success import candidate,passes,design
from scripts.check_selfplay_gen5 import references
from scripts.check_selfplay_rare_protect_success import verify_success_prefix
ROOT=Path(__file__).resolve().parents[2]
@lru_cache(maxsize=1)
def case():
    p=ROOT/'tmp/selfplay-p3ab-success-search-01';s=json.loads((p/'selected-schedule.json').read_text());i=json.loads((p/'search-result.json').read_text())['indices'][0];g=next(references(ROOT/'tmp/selfplay-p3ab-success-witness-01/reference.jsonl'));return s['games'][0],g,i
def test_actual_success_uses_unpatched_complete_game():
    row,g,i=case();assert row['construction_seed']==candidate(i) and passes(candidate(i));events=verify_success_prefix(row,g,i)
    assert g['complete'] and len(events)==6 and all(e['success'] for e in events)
@pytest.mark.parametrize('index',[-1,68719476736,True,1.5])
def test_separate_bound(index):
    with pytest.raises(ValueError):candidate(index)
@pytest.mark.parametrize('change',['counter','pp','position','roll'])
def test_false_success_rejects(change):
    row,g,i=case();g=copy.deepcopy(g);step=g['boundaries'][6]
    if change=='counter':step['state']['mons'][0]['stall_counter']=0
    elif change=='pp':step['state']['mons'][0]['pp'][3]=0
    elif change=='position':step['gen5']['position']+=1
    else:
        e=next(e for e in step['mechanics'] if e['role']=='protect');e['word']=2**32-1
    with pytest.raises(ValueError):verify_success_prefix(row,g,i)
def test_separate_freeze_does_not_extend_first_search():
    from src.doubles.selfplay.rare_protect import design as first
    assert first()['maximum_trials']==268435456 and first()['maximum_witnesses']==8
    assert design()['maximum_trials']==68719476736 and design()['maximum_witnesses']==1
