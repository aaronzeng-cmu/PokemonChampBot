"""Separate bounded success search. Original search/design/verdicts stay sealed."""
from .rare_protect import design as base_design,contract,validate_schedule
from .closed_driver import strict_json
from .protect_transitions import words,MASK
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
def design():
    d=strict_json(ROOT/'config/selfplay/rare_protect_success.json')
    if d['schema']!='rare-protect-success-search-v1' or d['candidate_offset']!='2026101664' or d['candidate_stride']!='11400714819323198485' or d['maximum_trials']!=68719476736 or d['maximum_witnesses']!=1 or d['protect_word_ordinals']!=[11,13,15,17,19,21] or d['protect_denominators']!=[3,9,27,81,243,729] or d['admission'] is not False:raise ValueError('Frozen separate success search changed')
    return {**base_design(),**d}
def candidate(index):
    d=design()
    if type(index) is not int or not 0<=index<d['maximum_trials']:raise ValueError('Candidate outside separate frozen bound')
    n=(int(d['candidate_offset'])+index*int(d['candidate_stride']))&MASK
    return [(n>>(16*(3-i)))&65535 for i in range(4)]
def passes(seed):
    d=design();xs=words(seed,22)
    return all((xs[i]*n)>>32==0 for i,n in zip(d['protect_word_ordinals'],d['protect_denominators'],strict=True))
