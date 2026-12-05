"""Fixed first-consumer conditional startup family; no admission or pooling."""
from scipy.stats import binomtest
from .mechanics_statistics import probability
ROLES={'gender','team-tie','entry-insertion','entry-order','entry-terrain','entry-update'}

def game_sample(game,design):
    draws=game['initial']['chance']['state']['startup']['draws'];first={}
    for i,draw in enumerate(draws):
        width=draw['to']-draw['from'];value=draw['result']-draw['from']
        if draw['role'] not in ROLES or width not in (1,2) or type(value) is not int or not 0<=value<width:raise ValueError('Unsupported conditional startup draw')
        if width==2:first.setdefault(draw['role'],(i,value))
    terrain='entry-terrain' in first
    if (game['initial']['callbacks']['terrain']['id']=='grassyterrain')!=terrain:raise ValueError('Actual terrain/conditional-role disagreement')
    chosen={}
    for cell in design['cells']:
        now=first.get(cell['role'])
        if now is None:continue
        if cell['prior']=='terrain-present':
            condition=int(terrain)
            if terrain and first['entry-terrain'][0]>=now[0]:raise ValueError('Future-conditioned startup cell')
        else:
            prior=first.get(cell['prior'])
            if prior is None:continue
            if prior[0]>=now[0]:raise ValueError('Future-conditioned startup cell')
            condition=prior[1]
        if condition==cell['value']:chosen[cell['id']]=int(now[1]==0)
    return {'id':game['id'],'complete':game['complete'],'boundaries':len(game['boundaries']),'selected':chosen,'terrain_present':terrain,'first':first}

def evaluate(samples,design):
    expected=[f'{r}-given-{p}-{v}' for r,p in [('entry-insertion','team-tie'),('entry-order','entry-insertion'),('entry-terrain','entry-order')] for v in (0,1)]+[f'entry-update-given-terrain-{v}' for v in (0,1)]
    if design['schema']!='conditional-startup-design-v1' or [c['id'] for c in design['cells']]!=expected or design['admission'] is not False or design['complete_supported_domain_contract'] is not False:raise ValueError('Fixed conditional family required')
    if len({s['id'] for s in samples})!=len(samples):raise ValueError('Duplicate game')
    tests=[];p=probability(2,1);m=len(expected)
    for name in expected:
        values=[s['selected'][name] for s in samples if name in s['selected']]
        if any(type(v) is not int or v not in (0,1) for v in values):raise ValueError('Invalid consumer result')
        n=len(values);k=sum(values);test=binomtest(k,n,float(p)) if n else None
        ci=list(test.proportion_ci(confidence_level=1-(1-design['confidence'])/m,method='exact')) if test else [0.,1.]
        tests.append({'id':name,'eligible_games':n,'successes':k,'exact_probability':[p.numerator,p.denominator],'interval':ci,'width_limit':design['maximum_interval_width'],'pvalue':float(test.pvalue) if test else None,'coverage_pass':n>=design['minimum_eligible_games'],'precision_pass':ci[1]-ci[0]<=design['maximum_interval_width'],'distribution_rejected':bool(test and test.pvalue<design['familywise_alpha']/m)})
    coverage=[t['id'] for t in tests if not t['coverage_pass']];precision=[t['id'] for t in tests if not t['precision_pass']];rejections=[t['id'] for t in tests if t['distribution_rejected']]
    return {'games':len(samples),'complete_games':sum(s['complete'] for s in samples),'boundaries':sum(s['boundaries'] for s in samples),'tests':tests,'test_count':m,'coverage_missing':coverage,'precision_missing':precision,'distribution_rejections':rejections,'conditional_family_pass':not coverage and not precision and not rejections,'prior_families_pooled':False,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured'}
