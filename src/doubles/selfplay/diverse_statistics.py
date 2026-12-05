"""Seed and crossed-family uncertainty for a fixed, paired endpoint."""
from collections import Counter
import numpy as np
from .restricted_capability import require


def crossed_interval(records,*,seed,draws=10000,contrast=False):
    require(type(draws) is int and draws>=1000 and records,'Bootstrap draw/record floor')
    seeds=sorted({r['seed'] for r in records});families=sorted({f for r in records for f in r['families']})
    require(len(seeds)>=3 and len(families)>=8,'Independent seeds and held-out family floors')
    values=[];coordinates=[]
    for r in records:
        v=r['value'] if contrast else (r['reward']+1)/2
        require(np.isfinite(v) and (contrast or r['reward'] in (-1,0,1)),'Invalid bootstrap outcome')
        values.append(v);coordinates.append((seeds.index(r['seed']),*[families.index(f) for f in r['families']]))
    x=np.array(values);ix=np.array(coordinates);rng=np.random.default_rng(seed);est=[]
    for _ in range(draws):
        sw=np.bincount(rng.integers(len(seeds),size=len(seeds)),minlength=len(seeds))
        # The same family weights on both ownerships account for reuse as an
        # opponent; separate resampling per record would create pseudo-n.
        while True:
            fw=np.bincount(rng.integers(len(families),size=len(families)),minlength=len(families))
            weight=sw[ix[:,0]]*fw[ix[:,1]]*fw[ix[:,2]]
            if weight.sum():break
        est.append(float(np.average(x,weights=weight)))
    lo,hi=np.quantile(est,[.025,.975])
    return {'mean':float(x.mean()),'lower95':float(lo),'upper95':float(hi),
        'per_seed':{str(s):float(x[ix[:,0]==i].mean()) for i,s in enumerate(seeds)},
        'per_owned_family':{f:float(np.mean([values[j] for j,r in enumerate(records)
            if r['families'][r['learner_side']]==f])) for f in families},
        'seeds':len(seeds),'families':len(families),'unique_contexts':len(records),'bootstrap_draws':draws,
        'method':'Common seed and crossed family multinomial weights on both owners',
        'limitation':'Three training seed clusters; restricted frozen cohort and opponent suite, no competitive/ladder claim'}


def final_statistics(records,m,schedules):
    c=m['design'];expected=[];table={}
    for r in records:
        key=(r['seed'],r['phase'],r['policy'],r['opponent'],r['context_id'])
        require(key not in table,'Duplicated endpoint outcome');table[key]=r
    for seed in c['training_seeds']:
        for split in ('train','development','final'):
            phase=split+'-evaluation';ids=m['pool']['selected'][split]
            for policy in c['evaluation_policies']:
                for opponent in c['evaluation_opponents']:
                    for row in schedules[str(seed)][phase]:
                        key=(seed,phase,policy,opponent,row['context_id']);expected.append(key)
                        require(key in table,'Missing endpoint outcome');r=table[key]
                        require(all(r[k]==row[k] for k in ('teams','mode','learner_side'))
                            and r['families']==[m['pool']['teams'][ids[t]]['family_id'] for t in row['teams']]
                            and r['selected_opponent']==(f'prior-{row["ensemble_member"]}' if opponent=='ensemble' else opponent)
                            and type(r['reward']) is int and r['reward'] in (-1,0,1), 'Endpoint family/role/outcome drift')
    require(set(expected)==set(table),'Foreign endpoint record')
    report={}
    for split in ('train','development','final'):
        for policy in c['evaluation_policies']:
            for opponent in c['evaluation_opponents']:
                part=[r for r in records if (r['phase'],r['policy'],r['opponent'])==(split+'-evaluation',policy,opponent)]
                ci=crossed_interval(part,seed=c['bootstrap_seed'],draws=c['bootstrap_draws'])
                ci['results']=dict(Counter({name:sum(r['reward']==v for r in part) for name,v in (('wins',1),('draws',0),('losses',-1))}))
                report[f'{split}:{policy}:{opponent}']=ci
    primary=dict(report['final:final:predecessor']);primary['mean']-=.5;primary['lower95']-=.5;primary['upper95']-=.5
    primary['per_seed']={k:v-.5 for k,v in primary['per_seed'].items()}
    primary['per_owned_family']={k:v-.5 for k,v in primary['per_owned_family'].items()}
    primary['minimum_useful_gain']=c['minimum_useful_score_gain']
    primary['verdict']='useful-improvement' if primary['lower95']>primary['minimum_useful_gain'] else (
        'below-useful-threshold' if primary['upper95']<primary['minimum_useful_gain'] else 'inconclusive')
    report['primary_gain']=primary
    for opponent in c['evaluation_opponents']:
        pairs=[]
        for seed in c['training_seeds']:
            for row in schedules[str(seed)]['final-evaluation']:
                a=table[(seed,'final-evaluation','final',opponent,row['context_id'])]
                b=table[(seed,'final-evaluation','predecessor',opponent,row['context_id'])]
                pairs.append(dict(a,value=(a['reward']-b['reward'])/2))
        report['final:paired-increment:'+opponent]=crossed_interval(pairs,seed=c['bootstrap_seed'],draws=c['bootstrap_draws'],contrast=True)
    report['competitive_strength_claim']=False
    return report
