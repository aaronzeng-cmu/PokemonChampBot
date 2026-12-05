"""Forward owner/implementation arguments with source and child-decision binding."""
from pathlib import Path
from .omissions import core_read_sites

def validate_forward_arguments(domain,contract,sites,base,overlay):
    if contract['schema']!='forward-contract-v1' or domain['payload']!=base:raise ValueError('Forward source closure changed')
    fields=[f for p in contract['proofs'] for f in p['fields']]
    if len(fields)!=len(set(fields)) or not all(p['argument'] and p['paths'] and p['excluded'] for p in contract['proofs']):raise ValueError('Incomplete forward argument')
    for f in fields:
        group,key=f.split('.')
        if 'unresolved' not in overlay['keys'][group][key]:raise ValueError('Forward decision already resolved: '+f)
    for group in ('field','side'):
        if any('unresolved' in v for v in overlay['keys'][group].values()):raise ValueError('Unresolved forward container child')
    if len(domain['sides'])!=2 or domain['sides'][0]!=domain['sides'][1]:raise ValueError('Asymmetric side implementations')
    for d in [domain['field'],domain['actions'],*domain['sides']]:
        if not d['own'] or not d['prototypes'] or not d['methods'] or any(not r['body'] for r in d['methods']):raise ValueError('Incomplete effective method domain')
    if set(domain['dispatchers'])!={'fieldEvent','speedSort','runAction'} or set(domain['wrapper_factories'])!={'ordering','residual'} or not all(domain['wrapper_factories'].values()):raise ValueError('Incomplete dispatcher source binding')
    if set(domain['action_tables'])!={'MAX_MOVES','Z_MOVES'} or any(not isinstance(v,str) for t in domain['action_tables'].values() for v in t.values()):raise ValueError('Malformed action tables')
    keys=contract['reviewed_core_methods'];actual={k:set() for k in keys}
    for row in sites:
        for k in row['fields']:actual[k].add(Path(row['file']).name+':'+row['method'])
    if {k:sorted(v) for k,v in actual.items()}!=keys:raise ValueError('Unreviewed forward core path')
    if contract['complete_supported_domain_contract'] is not False or contract['admission'] is not False:raise ValueError('Forward admission must remain closed')
    return {'reference_decisions':len(fields),'proofs':len(contract['proofs']),'fields':fields,'complete_supported_domain_contract':False,'admission':False}
