"""Predeclared conditional opportunity tests, separate from admission decisions."""
from __future__ import annotations
from collections import Counter
from fractions import Fraction
from scipy.stats import binomtest

WORD_SPACE=1<<32

def probability(width,threshold):
    if not isinstance(width,int) or not isinstance(threshold,int) or width<=0 or not 0<=threshold<=width:raise ValueError('Invalid integer probability')
    return Fraction((threshold*WORD_SPACE+width-1)//width,WORD_SPACE)

def validate_design(d):
    if d['schema']!='mechanic-opportunity-design-v1' or d['admission'] is not False or d['complete_supported_domain_contract'] is not False:raise ValueError('Diagnostic design required')
    if len(d['cells'])!=19 or len({c['id'] for c in d['cells']})!=19 or d['damage']!={'role':'damage','width':16,'bins':16}:raise ValueError('Fixed test family required')
    if d['combined']['cells']!=['miss','hit-crit-low','hit-crit-high','hit-normal-low','hit-normal-high']:raise ValueError('Fixed combined branches required')
    if d['minimum_games_per_cell']<32 or not 0<d['familywise_alpha']<=.01 or not .9<=d['confidence']<1:raise ValueError('Insufficient uncertainty control')
    for c in d['cells']:probability(c['width'],c['threshold'])
    return 40

def validate_observations(game):
    """Bind every observation to the independently compared original semantic trace."""
    words=[]
    keys=('channel','occurrence','word','role','from','to','result')
    for frame in game['boundaries']:
        events=frame['mechanics'];semantic=frame['chance']['state']['semantic']
        if len(events)>len(semantic):raise ValueError('Mechanic observations exceed semantic prefix')
        tail=semantic[-len(events):] if events else []
        if [{k:e[k] for k in keys} for e in events]!=tail:raise ValueError('Mechanic/semantic observation disagreement')
        words.extend(e['word'] for e in events)
        if words!=frame['gen5']['post_entry_words']:raise ValueError('Missing or repeated actual word observation')
    return len(words)

def game_samples(game,d):
    """Each game contributes at most one opportunity to each fixed test family."""
    events=[e for frame in game['boundaries'] for e in frame['mechanics']]
    if [e['ordinal'] for e in events]!=list(range(len(events))):raise ValueError('Repeated, omitted or reordered mechanic events')
    chosen={};opportunities=Counter();damage=None;combined=None;groups={}
    for e in events:
        role=e['role'];width=e['to']-e['from'];value=e['result']-e['from']
        if not 0<=value<width:raise ValueError('Out-of-range mechanic result')
        if e['move']:groups.setdefault(e['move']['group'],[]).append(e)
        call=e['call']
        if role in ('queue-tie','residual-tie','dispatcher-tie'):
            if not call or call['kind']!='shuffle':raise ValueError('Missing original ordering consumer')
            if call['end']-call['start']==2:
                expected=list(call['before']);j=e['result'];start=call['start']
                expected[start],expected[j]=expected[j],expected[start]
                if expected!=call['after']:raise ValueError('Original ordering application disagreement')
        if call and call['kind']=='chance':
            if call['denominator']!=width or e['from']!=0 or call['returned']!=(value<call['numerator']):raise ValueError('Original randomChance result disagreement')
        if role=='critical' and e['move'] and e['move']['target']=='normal' and e['applied_critical']!=call['returned']:raise ValueError('Original critical application disagreement')
        if role==d['damage']['role']:
            if width!=16:raise ValueError('Unreviewed damage distribution')
            if damage is None:damage=value
            opportunities['damage']+=1
        for cell in d['cells']:
            if role!=cell['role'] or width!=cell['width']:continue
            if 'accuracy' in cell and (not call or call.get('numerator')!=cell['accuracy']):continue
            if 'secondary' in cell:
                secondaries=(e['move'] or {}).get('secondaries',[])
                if len(secondaries)!=1:raise ValueError('Unreviewed secondary consumer')
                if secondaries[0]['chance']!=cell['secondary']:continue
            if role in ('paralysis','thaw','protect','static','critical') and (not call or call.get('numerator')!=cell['threshold']):raise ValueError('Unreviewed mechanic threshold')
            opportunities[cell['id']]+=1
            chosen.setdefault(cell['id'],{'success':int(value<cell['threshold']),'ordinal':e['ordinal']})
    c=d['combined']
    for group in groups.values():
        accuracy=[e for e in group if e['role']=='accuracy' and e['move']['id']==c['move'] and e['move']['target']==c['target'] and e['call'] and e['call'].get('numerator')==c['accuracy']]
        if not accuracy:continue
        if len(accuracy)!=1:raise ValueError('Ambiguous single-target combined attack')
        a=accuracy[0];crit=[e for e in group if e['role']=='critical'];roll=[e for e in group if e['role']=='damage']
        if not a['call']['returned']:
            if crit or roll:raise ValueError('Miss consumed damage/crit')
            branch='miss'
        else:
            if len(crit)!=1 or len(roll)!=1 or crit[0]['to']-crit[0]['from']!=c['critical_width'] or roll[0]['to']-roll[0]['from']!=c['damage_width']:raise ValueError('Missing real hit interaction')
            if not a['ordinal']<crit[0]['ordinal']<roll[0]['ordinal']:raise ValueError('Interaction order changed')
            branch='hit-'+('crit' if crit[0]['call']['returned'] else 'normal')+'-'+('low' if roll[0]['result']<c['low_threshold'] else 'high')
        combined={'branch':branch,'ordinal':a['ordinal']};break
    return {'id':game['id'],'complete':game['complete'],'boundaries':len(game['boundaries']),'events':len(events),'selected':chosen,'damage':damage,'combined':combined,'opportunities':dict(opportunities)}

def evaluate(samples,d):
    tests_count=validate_design(d)
    if len({s['id'] for s in samples})!=len(samples):raise ValueError('Duplicate seeded game')
    tests=[]
    def add(label,values,p):
        n=len(values);k=sum(values);alpha=(1-d['confidence'])/tests_count
        result=binomtest(k,n,float(p)) if n else None
        ci=binomtest(k,n).proportion_ci(confidence_level=1-alpha,method='exact') if n else None
        tests.append({'id':label,'eligible_games':n,'successes':k,'expected_probability':float(p),'exact_probability':[p.numerator,p.denominator],
            'pvalue':float(result.pvalue) if result else None,'simultaneous_interval':list(ci) if ci else [0.,1.],
            'coverage_pass':n>=d['minimum_games_per_cell'],'distribution_rejected':bool(result and result.pvalue<d['familywise_alpha']/tests_count)})
    for c in d['cells']:add(c['id'],[s['selected'][c['id']]['success'] for s in samples if c['id'] in s['selected']],probability(c['width'],c['threshold']))
    values=[s['damage'] for s in samples if s['damage'] is not None]
    for i in range(16):add('damage-'+str(i),[int(x==i) for x in values],probability(16,i+1)-probability(16,i))
    c=d['combined'];hit=probability(100,c['accuracy']);crit=probability(c['critical_width'],1);low=probability(c['damage_width'],c['low_threshold'])
    probs=[1-hit,hit*crit*low,hit*crit*(1-low),hit*(1-crit)*low,hit*(1-crit)*(1-low)]
    branches=[s['combined']['branch'] for s in samples if s['combined'] is not None]
    for branch,p in zip(c['cells'],probs,strict=True):add('combined-'+branch,[int(b==branch) for b in branches],p)
    if len(tests)!=tests_count:raise ValueError('Multiple-comparison family drift')
    coverage=[t['id'] for t in tests if not t['coverage_pass']];rejected=[t['id'] for t in tests if t['distribution_rejected']]
    return {'tests':tests,'test_count':tests_count,'bonferroni_threshold':d['familywise_alpha']/tests_count,'coverage_missing':coverage,'distribution_rejections':rejected,
        'complete_games':sum(s['complete'] for s in samples),'games':len(samples),'boundaries':sum(s['boundaries'] for s in samples),'unique_actual_events':sum(s['events'] for s in samples),
        'opportunity_gate_pass':not coverage and not rejected and all(s['complete'] for s in samples),'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'strength':'unmeasured'}
