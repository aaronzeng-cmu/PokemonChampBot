"""Isolated Fake Out application/consumption contexts, no natural-game credit."""
from itertools import product
from .protect_transitions import words
SEEDS=([0,0,0,0],[1,2,3,4],[65535]*4,[1234,5678,9012,3456])
FIELDS=('target_slot','user_actions','target_actions','protected','hp','target_status','source_status','existing','ties')
DOMAINS=((2,3),(0,),(0,1),(0,1),(1,100),(0,2,6),(0,2),(0,1),(0,1))
def fixtures():
    return [{'id':f'flinch-unit-{i:05d}',**dict(zip(FIELDS,values,strict=True)),'seed':list(seed)} for i,(*values,seed) in enumerate(product(*DOMAINS,SEEDS))]
def validate(row):
    if set(row)!={'id','seed',*FIELDS} or type(row['id']) is not str or any(type(row[k]) is not int or row[k] not in values for k,values in zip(FIELDS,DOMAINS,strict=True)):raise ValueError('Unsupported isolated flinch context')
    words(row['seed'],0);return row
def csv(row):
    validate(row);return ','.join(map(str,[row['id'],*[row[k] for k in FIELDS],*row['seed']]))
def summarize(row,result):
    first,second,last=result['stages'];return {'id':row['id'],'target_slot':row['target_slot'],'hp_after_hit':first['target_hp'],'flinch_after_hit':first['flinch'],'flinch_after_action':second['flinch'],'flinch_after_residual':last['flinch'],'target_actions':row['target_actions'],'existing':row['existing'],'words_after_hit':len(first['words']),'words_after_action':len(second['words'])}
