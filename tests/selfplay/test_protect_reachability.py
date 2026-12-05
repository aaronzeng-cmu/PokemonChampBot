"""Witness extraction requires actual applications joined to the compared stream."""
import copy
import pytest
from scripts.check_selfplay_protect_reachability import protect_events

def game():
    e={'role':'protect','channel':7,'occurrence':0,'word':0,'from':0,'to':81,'result':0,'ordinal':0,'call':{'kind':'chance','returned':True},'move':{'id':'protect'},'application':{'before':{'word':0,'weather':'','source':{'stall':81,'ident':'p1a: r0'}},'lines':['|-singleturn|p1a: r0|Protect']}}
    keys=('channel','occurrence','word','role','from','to','result')
    return {'boundaries':[{'mechanics':[e],'chance':{'state':{'semantic':[{k:e[k] for k in keys}]}},'gen5':{'post_entry_words':[0]}}]}
def test_actual_range_state_and_marker_are_bound():
    d={'protect_counters':[3,9,27,81,243,729]};r=list(protect_events(game(),d));assert r==[{'boundary':0,'counter':81,'ordinal':0,'word':0,'result':0,'success':True}]
def test_semantic_range_mismatch_rejects():
    g=game();g['boundaries'][0]['chance']['state']['semantic'][0]['to']=243
    with pytest.raises(ValueError):list(protect_events(g,{'protect_counters':[81,243]}))
def test_pre_draw_counter_mismatch_rejects():
    g=game();g['boundaries'][0]['mechanics'][0]['application']['before']['source']['stall']=243
    with pytest.raises(ValueError):list(protect_events(g,{'protect_counters':[81,243]}))
def test_missing_application_marker_rejects():
    g=game();g['boundaries'][0]['mechanics'][0]['application']['lines']=[]
    with pytest.raises(ValueError):list(protect_events(g,{'protect_counters':[81]}))
def test_missing_actual_word_rejects():
    g=game();g['boundaries'][0]['gen5']['post_entry_words']=[]
    with pytest.raises(ValueError):list(protect_events(g,{'protect_counters':[81]}))
