"""Actual application checks and prospective sample/precision gates."""
from __future__ import annotations
import math
from collections import Counter
from scipy.stats import binomtest
from .mechanics_statistics import probability,validate_observations

def cells(d):
    result=[]
    for name,typ,chance in [('brn','status',10),('brn','status',30),('frz','status',10),('par','status',100),('spd','boost',10),('spd','boost',20),('spa','boost',10)]:
        result.append((f'secondary-{name}-{chance}',probability(100,chance)))
    result += [('static-par',probability(10,3)),('thaw',probability(4,1)),('paralysis',probability(8,1))]
    result += [('protect-'+str(n),probability(n,1)) for n in d['protect_counters']]
    result += [('startup-'+role,probability(2,1)) for role in d['entry_roles']]
    par=probability(8,1);protect=probability(3,1)
    result += [('combined-par-block',par),('combined-protect-success',(1-par)*protect),('combined-protect-failure',(1-par)*(1-protect))]
    if len(result)!=25 or d['admission'] is not False or d['complete_supported_domain_contract'] is not False:raise ValueError('Fixed 25-cell diagnostic family required')
    return result

def markers(e,tag,ident,name=None,amount=None):
    count=0
    for line in e['application']['lines']:
        fields=line.split('|')
        if len(fields)>2 and fields[1]==tag and fields[2]==ident and (name is None or len(fields)>3 and fields[3]==name) and (amount is None or len(fields)>4 and fields[4]==str(amount)):count+=1
    return count

def application(e,d):
    ctx=e['application']['before'];role=e['role'];call=e['call'];move=e['move'];who=None;label=None;reason=None
    if ctx['word']!=e['word'] or ctx['weather'] not in ('',):raise ValueError('Unreviewed application context')
    if role=='secondary':
        if not move or move['id'] not in d['secondary']:raise ValueError('Unreviewed secondary move')
        effect=d['secondary'][move['id']]
        if move['secondaries']!=[{'chance':effect['chance']}]:raise ValueError('Changed secondary chance')
        if effect['kind']=='flinch':return {'scope':'transient-flinch-not-certified','eligible':False}
        who=ctx['target'];name=effect['name'];label=f'secondary-{name}-{effect["chance"]}';rolled=e['result']<effect['chance']
        if effect['kind']=='status':
            reason='knockout' if who['hp']==0 else 'existing-status' if who['status'] else 'type-immunity' if {'brn':'Fire','par':'Electric','frz':'Ice'}[name] in who['types'] else None
            actual=markers(e,'-status',who['ident'],name)
        else:
            reason='knockout' if who['hp']==0 else 'lower-stat-cap' if who['boosts'][name]==-6 else None
            actual=markers(e,'-unboost',who['ident'],name,1)
    elif role=='static':
        who=ctx['source'];label='static-par';rolled=call['returned']
        reason='knockout' if who['hp']==0 else 'existing-status' if who['status'] else 'type-immunity' if 'Electric' in who['types'] else None
        actual=markers(e,'-status',who['ident'],'par')
    elif role in ('paralysis','thaw'):
        who=ctx['source'];label=role;rolled=call['returned'];required='par' if role=='paralysis' else 'frz'
        if who is None or who['hp']<=0 or who['status']!=required:raise ValueError('Wrong status mechanic owner')
        actual=markers(e,'cant' if role=='paralysis' else '-curestatus',who['ident'],required)
        if role=='thaw' and markers(e,'cant',who['ident'],'frz')!=int(not rolled):raise ValueError('Freeze application/cant disagreement')
    elif role=='protect':
        who=ctx['source'];n=e['to']-e['from'];label='protect-'+str(n);rolled=call['returned']
        if n not in d['protect_counters'] or who['stall']!=n:raise ValueError('Unreviewed Protect counter')
        actual=markers(e,'-singleturn',who['ident'],'Protect')
    else:return {'scope':'other-mechanic','eligible':False}
    expected=int(bool(rolled) and reason is None)
    if actual!=expected:raise ValueError(f'Applied mechanic mismatch: {label} {who["ident"]} reason={reason} actual={actual} expected={expected} ordinal={e["ordinal"]}')
    return {'scope':'checked-application','label':label,'eligible':reason is None,'success':actual,'blocked':reason,'ordinal':e['ordinal']}

def combined_branch(events):
    p=next((e for e in events if e['role']=='paralysis' and e['move']['id']=='protect' and e['application']['before']['source']['stall']==3 and e['application']['before']['will_act']),None)
    if p is None:return None
    protect=[e for e in events if e['role']=='protect']
    if p['call']['returned']:
        if protect:raise ValueError('Paralysis block consumed Protect chance')
        return 'par-block'
    if len(protect)!=1 or protect[0]['to']-protect[0]['from']!=3:raise ValueError('Missing conditional Protect draw')
    return 'protect-success' if protect[0]['call']['returned'] else 'protect-failure'

def game_sample(game,d):
    count=validate_observations(game);chosen={};coverage=Counter();checks=[];groups={}
    for frame in game['boundaries']:
        for e in frame['mechanics']:
            a=application(e,d);coverage[a['scope']]+=1
            if a['scope']=='checked-application':
                coverage['blocked-'+str(a['blocked'])]+=1
                if a['eligible']:chosen.setdefault(a['label'],a['success'])
            checks.append(a)
            if e['move']:groups.setdefault(e['move']['group'],[]).append(e)
    startup=game['initial']['chance']['state']['startup']['draws']
    genders=game['preview']['constructor_genders']
    for draw in startup:
        role=draw['role']
        width=draw['to']-draw['from']
        if role not in d['entry_roles'] or width not in (1,2):raise ValueError('Unreviewed startup chance consumer')
        if width==1:
            if draw['result']!=draw['from']:raise ValueError('Deterministic startup insertion mismatch')
            continue
        if role=='gender' and genders[draw['uid']//6][draw['uid']%6]!=['M','F'][draw['result']]:raise ValueError('Actual constructor gender mismatch')
        chosen.setdefault('startup-'+role,int(draw['result']==draw['from']))
    branch=None
    for events in groups.values():
        branch=combined_branch(events)
        if branch is not None:break
    if branch:
        for label in ('par-block','protect-success','protect-failure'):chosen['combined-'+label]=int(branch==label)
    return {'id':game['id'],'complete':game['complete'],'boundaries':len(game['boundaries']),'unique_words':count,'selected':chosen,'coverage':dict(coverage),'application_checks':checks,'combined':branch}

def interval(k,n,m,d):
    if not n:return (0.,1.)
    ci=binomtest(k,n).proportion_ci(confidence_level=1-(1-d['confidence'])/m,method='exact');return float(ci.low),float(ci.high)
def width_limit(p,d):return d['deterministic_interval_width'] if p in (0,1) else d['rare_interval_width'] if p<.02 else d['maximum_interval_width']
def nominal_trials(p,d,m=25):
    limit=width_limit(p,d)
    def okay(n):
        return max(interval(k,n,m,d)[1]-interval(k,n,m,d)[0] for k in {math.floor(n*float(p)),math.ceil(n*float(p))})<=limit
    lo=1;hi=d['minimum_eligible_games']
    while not okay(hi):hi*=2
    while lo<hi:
        mid=(lo+hi)//2
        if okay(mid):hi=mid
        else:lo=mid+1
    return max(lo,d['minimum_eligible_games'])

def evaluate(samples,d):
    family=cells(d);m=len(family);tests=[]
    if len({s['id'] for s in samples})!=len(samples):raise ValueError('Duplicate seeded game')
    for label,p in family:
        values=[s['selected'][label] for s in samples if label in s['selected']];n=len(values);k=sum(values);ci=interval(k,n,m,d);limit=width_limit(p,d)
        tests.append({'id':label,'eligible_games':n,'successes':k,'probability':float(p),'exact_probability':[p.numerator,p.denominator],'interval':ci,'width_limit':limit,'nominal_required_games':nominal_trials(p,d,m),'pvalue':float(binomtest(k,n,float(p)).pvalue) if n else None,'coverage_pass':n>=d['minimum_eligible_games'],'precision_pass':ci[1]-ci[0]<=limit,'distribution_rejected':bool(n and binomtest(k,n,float(p)).pvalue<d['familywise_alpha']/m)})
    missing=[t['id'] for t in tests if not t['coverage_pass']];imprecise=[t['id'] for t in tests if not t['precision_pass']];rejected=[t['id'] for t in tests if t['distribution_rejected']]
    return {'tests':tests,'test_count':m,'games':len(samples),'complete_games':sum(s['complete'] for s in samples),'boundaries':sum(s['boundaries'] for s in samples),'unique_words':sum(s['unique_words'] for s in samples),'coverage_missing':missing,'precision_missing':imprecise,'distribution_rejections':rejected,'applied_family_pass':not missing and not imprecise and not rejected,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'strength':'unmeasured'}
