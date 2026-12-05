"""Targeted supplied contexts for freeze/defrost/flinch/paralysis control flow."""
from .protect_transitions import seed_before,MASK,C,INV,words
from .flinch_flow import before_move
CASES=((5,0,'scald',True,0),(2,3,'flareblitz',True,0),(2,2,'protect',False,0),(4,0,'makeitrain',False,1))
def fixtures():
    rows=[]
    for uid,slot,move,defrost,target_draws in CASES:
        for status,time in (('',0),('par',0),('frz',1),('frz',2),('frz',3)):
            for word in (0,(1<<32)-1):
                seed=seed_before(word,0)
                for _ in range(target_draws):
                    n=sum(v<<(16*(3-i)) for i,v in enumerate(seed));n=((n-C)*INV)&MASK;seed=[n>>(16*(3-i))&65535 for i in range(4)]
                if words(seed,target_draws+1)[target_draws]!=word:raise ValueError('Unit control word inversion failed')
                rows.append({'id':f'before-{len(rows):02d}','uid':uid,'move_slot':slot,'move':move,'defrost':defrost,'status':status,'time':time,'target':0 if target_draws else 1,'target_draws':target_draws,'seed':seed,'thaw_success':word==0})
    return rows
def csv(row):return ','.join(map(str,[row['id'],row['uid'],row['move_slot'],{'':0,'par':2,'frz':6}[row['status']],row['time'],row['target'],*row['seed']]))
def expected(row):
    result=before_move(row['status'],row['time'],row['defrost'],row['thaw_success'],True,False)
    return {**result,'word_count':row['target_draws']+len(result['draws'])}
