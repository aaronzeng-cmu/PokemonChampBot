"""Natural actual-mechanic receipts and a separate prospective extension gate."""
from fractions import Fraction
from pathlib import Path
from statistics import NormalDist
import json,math
from scipy.stats import binomtest
from .campaign_statistics import family
from .diversity_connected_contract import INTERACTION_FLOORS
from .provenance import file_hash,digest

ROOT=Path(__file__).resolve().parents[3]
DESIGN=ROOT/'config/selfplay/diversity_mechanics_statistics.json'
HISTORICAL_SOURCES=('config/selfplay/campaign_statistics.json','config/selfplay/coverage_statistics.json',
    'config/selfplay/rare_protect_replacement.json','config/selfplay/application_validation_contract.json',
    'src/doubles/selfplay/campaign_statistics.py','src/doubles/selfplay/effects_statistics.py',
    'src/doubles/selfplay/mechanics_statistics.py','tmp/p3ao-independent-review-01/acceptance/run-manifest.json')


def specification():
    d=json.loads(DESIGN.read_text())
    if (d['schema']!='three-team-mechanic-statistics-proposal-v1'
            or d['review_status']!='pending_independent_review'
            or any(d[k] is not False for k in ('admission','admission_campaign_allowed','complete_supported_domain_contract','conditional_iid_claim'))
            or d['diagnostic_only'] is not True):
        raise ValueError('Prospective diagnostic cannot self-approve')
    if set(d['historical_family_sources'])!=set(HISTORICAL_SOURCES):raise ValueError('Incomplete historical statistical source set')
    for name,sha in d['historical_family_sources'].items():
        if file_hash(ROOT/name)!=sha:raise ValueError('Historical statistical lineage drift: '+name)
    if len(family())!=d['historical_cells'] or d['historical_cells']!=22:
        raise ValueError('Exactly twenty-two unchanged historical cells required')
    if d['interaction_minimum_eligible_games']!=INTERACTION_FLOORS:
        raise ValueError('Interaction floors changed')
    if d['highhorsepower']!={'minimum_eligible_games':1000,'probability_numerator':1020054733,
            'probability_denominator':1073741824,'confidence':.99,'maximum_wilson_half_width':.025,'two_sided_binomial_alpha':.01}:
        raise ValueError('High Horsepower proposal changed')
    if d['minimum_complete_games']!=1000 or d['minimum_boundaries']!=100000:
        raise ValueError('Historical execution floors changed')
    return d


def integer(v,lo,hi,label):
    if type(v) is not int or not lo<=v<=hi:raise ValueError('Invalid '+label)
    return v


def validate_event(e,words):
    integer(e['turn'],1,10000,'turn');integer(e['position'],0,len(words),'stream position')
    integer(e['source'],0,11,'source')
    if e['kind']=='hh-accuracy':
        integer(e['target'],0,11,'target')
        a=integer(e['source_accuracy_stage'],-6,6,'accuracy stage');v=integer(e['target_evasion_stage'],-6,6,'evasion stage')
        if type(e['forced']) is not bool or type(e['hit']) is not bool:raise ValueError('Nonboolean accuracy application')
        expected_force='noguard' in (e['source_ability'],e['target_ability'])
        if e['forced']!=expected_force:raise ValueError('Unclassified forced accuracy')
        if e['forced']:
            if e['word'] is not None or e['accuracy'] is not None or e['hit'] is not True:raise ValueError('No Guard consumed a draw or missed')
        else:
            word=integer(e['word'],0,(1<<32)-1,'word')
            if not e['position'] or words[e['position']-1]!=word:raise ValueError('Accuracy word detached from original stream')
            boost=max(-6,min(6,a-v));accuracy=95*(3+boost)//3 if boost>=0 else 95*3//(3-boost)
            if e['accuracy']!=accuracy or e['hit']!=(word*100//(1<<32)<accuracy):raise ValueError('Actual accuracy application differs from integer law')
    elif e['kind']=='tailwind':
        side=integer(e['side'],0,1,'side')
        if e['source']//6!=side:raise ValueError('Foreign Tailwind source')
        if e['action']=='start':expected=4
        elif e['action']=='expire':expected=0
        elif e['action']=='restart-failure':expected=integer(e['duration'],1,4,'retained duration')
        else:raise ValueError('Unknown Tailwind action')
        if e['duration']!=expected:raise ValueError('Tailwind lifecycle changed')
    elif e['kind']=='aerilate-try':
        if e['move']!='hypervoice' or e['type']!='Flying' or type(e['tailwind']) is not bool:raise ValueError('Aerilate type/side application changed')
        if not e['targets'] or len(e['targets'])!=len(e['protected']) or len(set(e['targets']))!=len(e['targets']):raise ValueError('Invalid spread target set')
        for t,blocked in zip(e['targets'],e['protected']):
            integer(t,0,11,'spread target')
            if type(blocked) is not bool:raise ValueError('Invalid Protect application flag')
    elif e['kind']=='aerilate-power':
        integer(e['target'],0,11,'target')
        if (e['move']!='hypervoice' or e['type']!='Flying' or e['marker'] is not True
                or e['base_power']!=90 or e['modified_power']!=108 or type(e['tailwind']) is not bool):
            raise ValueError('Aerilate power/identity application changed')
    else:raise ValueError('Unknown actual mechanic event')
    return e


def sample(game,row,ability_ids):
    """Select by eligibility/order, never by a successful tested return."""
    if (game['complete'] is not True or game['boundaries'][-1]['state']['phase']!=4
            or row.get('perturb','none')!='none' or row.get('mechanic_audit') is False or row.get('audit_rng') is not True):
        raise ValueError('Only complete original-word audited natural games may enter')
    seed=row['construction_seed']
    if not isinstance(seed,list) or len(seed)!=4:raise ValueError('Explicit construction seed required')
    for w in seed:integer(w,0,65535,'construction seed')
    words=game['boundaries'][-1]['words'];prior=[];first=None;coverage={};counts={}
    for boundary,frame in enumerate(game['boundaries']):
        proof=frame['proof'];events=proof['mechanic_events']
        if not isinstance(events,list) or events[:len(prior)]!=prior:raise ValueError('Mechanic trace prefix changed or shrank')
        for ordinal,e in enumerate(events[len(prior):],len(prior)):
            validate_event(e,words);counts[e['kind']]=counts.get(e['kind'],0)+1
            receipt={'boundary':boundary,'ordinal':ordinal,'position':e['position'],'source':e['source']}
            if e['kind']=='hh-accuracy' and not e['forced'] and e['source_accuracy_stage']==e['target_evasion_stage']==0 and first is None:
                first={'success':int(e['hit']),'receipt':receipt,'word':e['word'],'accuracy':e['accuracy']}
            if e['kind']=='tailwind':
                label={'start':'tailwind_start','restart-failure':'tailwind_restart_failure','expire':'tailwind_expiration'}[e['action']]
                coverage.setdefault(label,receipt)
            elif e['kind']=='aerilate-try':
                if any(e['protected']):coverage.setdefault('aerilate_protect_or_immunity',receipt)
                if e['tailwind']:coverage.setdefault('tailwind_aerilate_same_side',receipt)
            elif e['kind']=='aerilate-power':coverage.setdefault('aerilate_hypervoice_damage',receipt)
        prior=events
        # Boundary observations are distinct coverage contexts, not random trials.
        state=frame['state'];effects=frame['effects']
        for side,conditions in enumerate(effects['sides']):
            if not conditions.get('tailwind'):continue
            source=conditions['tailwind']['source'];p=state['mons'][source]
            if source not in state['active'] or p['hp']==0:
                coverage.setdefault('tailwind_source_switch_or_faint',{'boundary':boundary,'source':source,'duration':conditions['tailwind']['duration']})
            for uid in state['active'][side*2:side*2+2]:
                p=state['mons'][uid]
                if p['hp']>0 and p['status']==2:
                    coverage.setdefault('tailwind_paralysis_speed',{'boundary':boundary,'source':uid,'effective_speed':effects['active_speeds'][uid]})
        for a in proof['connected']['queue']['actions']:
            v=a['v']
            if v['choice']['v']!='move' or v['moveid']['v']!='hypervoice':continue
            uid=v['pokemon']['v']
            if state['mons'][uid]['ability']==ability_ids['aerilate']:
                coverage.setdefault('aerilate_pending_suffix',{'boundary':boundary,'source':uid,'move':'hypervoice'})
    return {'id':game['id'],'construction_seed':seed,'boundaries':len(game['boundaries']),
            'highhorsepower':first,'coverage':coverage,'event_counts':counts,'event_sha256':digest(prior)}


def wilson(k,n,confidence):
    if not n:return [0.,1.]
    z=NormalDist().inv_cdf((1+confidence)/2);p=k/n;den=1+z*z/n
    center=(p+z*z/(2*n))/den;half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [max(0.,center-half),min(1.,center+half)]


def evaluate(samples):
    d=specification();seen=set();ids=set()
    for s in samples:
        seed=tuple(s['construction_seed'])
        if seed in seen or s['id'] in ids:raise ValueError('Repeated game/seed cannot create samples')
        seen.add(seed);ids.add(s['id'])
    hh=d['highhorsepower'];chosen=[s['highhorsepower'] for s in samples if s['highhorsepower'] is not None]
    n=len(chosen);k=sum(s['success'] for s in chosen)
    if any(type(s['success']) is not int or s['success'] not in (0,1) for s in chosen):raise ValueError('Nonbinary game sample')
    p=Fraction(hh['probability_numerator'],hh['probability_denominator'])
    ci=wilson(k,n,hh['confidence']);pvalue=float(binomtest(k,n,float(p)).pvalue) if n else None
    coverage=n>=hh['minimum_eligible_games'];precision=(ci[1]-ci[0])/2<=hh['maximum_wilson_half_width']
    distribution=pvalue is not None and pvalue>=hh['two_sided_binomial_alpha']
    interactions={label:{'eligible_games':sum(label in s['coverage'] for s in samples),'minimum':floor} for label,floor in d['interaction_minimum_eligible_games'].items()}
    for v in interactions.values():v['pass']=v['eligible_games']>=v['minimum']
    extension_pass=coverage and precision and distribution and all(v['pass'] for v in interactions.values())
    return {'schema':'three-team-mechanic-statistics-diagnostic-v1','games':len(samples),'boundaries':sum(s['boundaries'] for s in samples),
        'highhorsepower':{'eligible_games':n,'successes':k,'probability':str(p),'confidence_interval':ci,'half_width':(ci[1]-ci[0])/2,
                         'two_sided_pvalue':pvalue,'coverage_pass':coverage,'precision_pass':precision,'distribution_pass':distribution},
        'interactions':interactions,'extension_validation_pass':extension_pass,
        'historical_family':{'cells':22,'status':'not_collected_in_this_extension_diagnostic','sources_unchanged':True,'validation_credit':False},
        'review_status':'pending_independent_review','conditional_iid_claim':False,'admission':False,'complete_supported_domain_contract':False,
        'strength':'unmeasured'}
