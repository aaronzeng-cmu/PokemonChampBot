"""Fixed sparse policies, distinct prospective seeds and deterministic allocation."""
from collections import Counter
import random
from .provenance import digest

LONG_WEIGHTS={'protect-streak':1536,'parprotect':768,'deepfreeze':1024,'burn-long':512,'moonblast':512,
    'terrain':512,'hh-direct':1536,'interaction':768,'suffix':512,'uniform':512}
DIAGNOSTIC_WEIGHTS={'protect-streak':40,'parprotect':32,'deepfreeze':32,'burn-long':16,'moonblast':12,
    'terrain':8,'hh-direct':24,'interaction':18,'suffix':6,'uniform':4}
BENCHMARK_WEIGHTS={k:v//256 for k,v in LONG_WEIGHTS.items()}
BRINGS={'protect-streak':([0,4,5,3],[0,4,5,3]),'parprotect':([0,5,4,1],[0,5,4,1]),
    'deepfreeze':([5,4,1,3],[5,4,1,3]),'burn-long':([5,4,1,3],[5,4,1,3]),
    'moonblast':([4,0,3,1],[5,4,0,1]),'terrain':([1,0,4,5],[1,0,4,5]),
    'hh-direct':([3,0,4,5],[5,4,1,3]),'suffix':([0,4,5,3],[0,4,5,3])}


def schedule(weights,seed,excluded=(),origin='prospective-diagnostic'):
    if type(seed) is not int or not 0<=seed<1<<32 or not weights or set(weights)-set(LONG_WEIGHTS):
        raise ValueError('Explicit classified sampling design required')
    if any(type(n) is not int or n<1 for n in weights.values()):raise ValueError('Positive fixed weights required')
    rng=random.Random(seed);seen=set(map(tuple,excluded));rows=[];rejects=0
    for policy,count in weights.items():
        for i in range(count):
            construction=tuple(rng.randrange(65536) for _ in range(4))
            while construction in seen:
                rejects+=1;construction=tuple(rng.randrange(65536) for _ in range(4))
            seen.add(construction);perms=[rng.sample(list(range(6)),6) for _ in range(2)]
            teams=[1,0] if policy=='moonblast' else [2,0] if policy=='hh-direct' else [2,2] if policy=='suffix' else [0,0]
            if policy in ('interaction','uniform'):
                teams=[(i//3)%3,i%3];original=[([0,3,4,5] if t==2 else rng.sample(list(range(6)),4)) for t in teams]
            else:original=BRINGS[policy]
            rows.append({'id':len(rows),'construction_seed':list(construction),'seed':rng.randrange(1<<32),'policy_seed':rng.randrange(1<<32),
                'teams':teams,'permutations':perms,'bring':[perms[s].index(j) for s in range(2) for j in original[s]],
                'mode':'cts' if (i//9 if policy in ('interaction','uniform') else i)%2==0 else 'ots','cap':512,
                'policy':policy,'audit_rng':True,'historical_audit':True,'mechanic_audit':True})
    return {'schema':'native-diversity-schedule-v1','origin':'Project fixed public/own coverage defaults; not disclosed author settings',
        'origin_kind':origin,'schedule_seed':seed,'weights':weights,'seed_collision_rejections':rejects,'certification':True,
        'timing_audit':True,'admission':False,'games':rows}


def allocate(rows,lanes,costs):
    """Offline longest-estimated-work-first; stable ties, no execution outcomes."""
    if type(lanes) is not int or lanes not in (2,4):raise ValueError('Two-lane execution or four-lane proposal required')
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Unique case identities required')
    if set(r['policy'] for r in rows)-set(costs) or any(type(v) not in (int,float) or not 0<v<1e6 for v in costs.values()):
        raise ValueError('Finite positive prospective policy costs required')
    loads=[0.]*lanes;out=[[] for _ in range(lanes)]
    for r in sorted(rows,key=lambda x:(-costs[x['policy']],x['id'])):
        lane=min(range(lanes),key=lambda i:(loads[i],i));out[lane].append(r);loads[lane]+=costs[r['policy']]
    for part in out:part.sort(key=lambda r:r['id'])
    return out,loads


def block_allocation(rows,lanes,costs,size=8):
    if type(size) is not int or size<1 or len(rows)%(lanes*size):raise ValueError('Complete equal-count lane blocks required')
    allocate(rows,lanes,costs)  # validate identities/costs even for an empty block
    blocks=[rows[i:i+size] for i in range(0,len(rows),size)];parts=[[] for _ in range(lanes)];loads=[0.]*lanes
    capacity=len(blocks)//lanes
    for block in sorted(blocks,key=lambda xs:(-sum(costs[r['policy']] for r in xs),xs[0]['id'])):
        choices=[i for i in range(lanes) if len(parts[i])<capacity]
        lane=min(choices,key=lambda i:(loads[i],i));parts[lane].append(block);loads[lane]+=sum(costs[r['policy']] for r in block)
    for part in parts:part.sort(key=lambda xs:xs[0]['id'])
    interleaved=[r for i in range(capacity) for part in parts for r in part[i]]
    return parts,loads,interleaved


def policy_counts(rows):return dict(Counter(r['policy'] for r in rows))


def seed_digest(rows):return digest([r['construction_seed'] for r in rows])
