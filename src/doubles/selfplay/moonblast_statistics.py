"""One prospective applied Moonblast cell; no pooling or admission."""
from scipy.stats import binomtest
from .mechanics_statistics import probability

def evaluate(samples,design):
    if design['schema']!='moonblast-effect-design-v1' or design['test_count']!=1 or design['cell']!='secondary-spa-10' or design['admission'] is not False or design['complete_supported_domain_contract'] is not False:raise ValueError('Moonblast design drift')
    if len({s['id'] for s in samples})!=len(samples):raise ValueError('Duplicate game')
    values=[s['selected'][design['cell']] for s in samples if design['cell'] in s['selected']]
    if any(type(v) is not int or v not in (0,1) for v in values):raise ValueError('Invalid applied outcome')
    n=len(values);k=sum(values);p=probability(100,10)
    test=binomtest(k,n,float(p)) if n else None
    ci=test.proportion_ci(confidence_level=design['confidence'],method='exact') if test else (0.,1.)
    interval=list(ci);coverage=n>=design['minimum_eligible_games'];precision=interval[1]-interval[0]<=design['maximum_interval_width'];rejected=bool(test and test.pvalue<design['familywise_alpha'])
    cell={'id':design['cell'],'eligible_games':n,'successes':k,'exact_probability':[p.numerator,p.denominator],'interval':interval,'width_limit':design['maximum_interval_width'],'pvalue':test.pvalue if test else None,'coverage_pass':coverage,'precision_pass':precision,'distribution_rejected':rejected}
    return {'games':len(samples),'complete_games':sum(s['complete'] for s in samples),'boundaries':sum(s['boundaries'] for s in samples),'unique_words':sum(s['unique_words'] for s in samples),'tests':[cell],'test_count':1,'cell_pass':coverage and precision and not rejected,'prior_families_pooled':False,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured'}
