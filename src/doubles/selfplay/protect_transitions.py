"""Explicit isolated transition fixtures, never ordinary battle samples."""
from itertools import product
N=1<<32;MASK=(1<<64)-1;A=0x5D588B656C078965;C=0x269EC3;INV=pow(A,-1,1<<64)
COUNTERS=(0,3,9,27,81,243,729)

def words(seed,count):
    if len(seed)!=4 or any(type(v) is not int or not 0<=v<65536 for v in seed):raise ValueError('Four uint16 seed words required')
    n=sum(v<<(16*(3-i)) for i,v in enumerate(seed));result=[]
    for _ in range(count):n=(n*A+C)&MASK;result.append(n>>32)
    return result

def seed_before(word,low):
    if any(type(x) is not int or not 0<=x<N for x in (word,low)):raise ValueError('U32 word and suffix required')
    n=((((word<<32)|low)-C)*INV)&MASK
    seed=[(n>>(16*(3-i)))&65535 for i in range(4)]
    if words(seed,1)!=[word]:raise ValueError('Inverse seed disagreement')
    return seed

def fixtures():
    rows=[]
    for counter in COUNTERS:
        mass=(N+max(1,counter)-1)//max(1,counter)
        points=sorted({0,N-1,*([mass-1,mass] if counter else [])})
        for word,low,duration,will,ties in product(points,(0,N-1),(1,2) if counter else (0,),(False,True),(False,True)):
            rows.append({'counter':counter,'duration':duration,'will_act':will,'ties':ties,'status':0,'seed':seed_before(word,low)})
        # First draw is paralysis. Include block and pass contexts plus a jointly
        # passing paralysis/Protect context with actual LCG words, not patched RNG.
        seeds=[seed_before(w,l) for w,l in product((0,N-1),(0,N-1))]
        for low in range(256):
            prior=seed_before(0,low);n=sum(v<<(16*(3-i)) for i,v in enumerate(prior))
            if n>>32>=N//8:
                seeds.append(seed_before(n>>32,n&(N-1)));break
        else:raise ValueError('Bounded joint fixture construction failed')
        for seed,duration,will,ties in product(seeds,(1,2) if counter else (0,),(False,True),(False,True)):
            rows.append({'counter':counter,'duration':duration,'will_act':will,'ties':ties,'status':2,'seed':seed})
    return [{'id':f'protect-unit-{i:04d}',**r} for i,r in enumerate(rows)]

def validate(row):
    if set(row)!={'id','counter','duration','will_act','ties','status','seed'} or type(row['id']) is not str or row['counter'] not in COUNTERS or type(row['counter']) is not int or type(row['duration']) is not int or row['duration'] not in ((0,) if row['counter']==0 else (1,2)) or type(row['will_act']) is not bool or type(row['ties']) is not bool or type(row['status']) is not int or row['status'] not in (0,2):raise ValueError('Unsupported isolated Protect context')
    words(row['seed'],0);return row

def csv(row):
    validate(row)
    return ','.join(map(str,[row['id'],row['counter'],row['duration'],int(row['will_act']),int(row['ties']),row['status'],*row['seed']]))
