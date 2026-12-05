"""Selected static dependencies and a compositional raw logging bound."""
from pathlib import Path
from .omissions import core_read_sites
from .provenance import digest

def validate_dependencies_arguments(domain,contract,sites,base,overlay):
    if contract['schema']!='dependencies-logging-contract-v1' or domain['queue']!=base:raise ValueError('Dependency foundation changed')
    fields=[f for p in contract['proofs'] for f in p['fields']]
    if fields!=['battle.dex','battle.format','battle.ruleTable','battle.log','battle.sentLogPos'] or not all(p['argument'] and p['paths'] and p['excluded'] for p in contract['proofs']):raise ValueError('Incomplete dependency/logging argument')
    if any('unresolved' not in overlay['keys'][g][k] for g,k in (f.split('.') for f in fields)):raise ValueError('Dependency already resolved')
    if domain['static']['fingerprint']!=digest(domain['graph']) or domain['static']['graph_nodes']!=len(domain['graph']['nodes']):raise ValueError('Static graph fingerprint changed')
    if set(domain['lookup_ids'])!={'moves','species','items','abilities','conditions','types','natures','formats'} or any(len(v)!=domain['static']['definition_counts'][k] for k,v in domain['lookup_ids'].items()):raise ValueError('Incomplete lookup closure')
    bound=contract['logging_bound'];terms=bound['submission_terms']
    total=sum(row['multiplicity']*row['lines_each'] for row in terms)
    if total!=448 or bound['atomic_line_budget']!=450 or bound['post_submission_backlog']!=500 or bound['maximum_backlog']!=950 or bound['exception_threshold']!=1000 or 500+450>=1000:raise ValueError('Invalid compositional logging bound')
    if any(not row['argument'] or not row['paths'] for row in terms):raise ValueError('Unjustified logging term')
    keys=contract['reviewed_core_methods'];actual={k:set() for k in keys}
    for row in sites:
        for k in row['fields']:actual[k].add(Path(row['file']).name+':'+row['method'])
    if {k:sorted(v) for k,v in actual.items()}!=keys:raise ValueError('Unreviewed dependency/logging reader')
    if contract['complete_supported_domain_contract'] is not False or contract['admission'] is not False:raise ValueError('Admission remains closed')
    return {'reference_decisions':5,'proofs':len(contract['proofs']),'fields':fields,'static_nodes':domain['static']['graph_nodes'],
        'atomic_line_budget':450,'maximum_backlog':950,'complete_supported_domain_contract':False,'admission':False}
