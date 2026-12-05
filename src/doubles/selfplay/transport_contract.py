"""Source-bound arguments for exact raw requests and output-only histories."""
from pathlib import Path
from .omissions import core_read_sites

def validate_transport_arguments(domain,contract,sites,base,overlay):
    if domain['control']!=base or domain['noop_send']!=contract['noop_send_source']:raise ValueError('Transport source closure changed')
    fields=[f for p in contract['proofs'] for f in p['fields']]
    if len(fields)!=len(set(fields)) or not all(p['argument'] and p['paths'] and p['excluded'] for p in contract['proofs']):raise ValueError('Incomplete transport argument')
    if 'battle.sentLogPos' in fields or 'battle.log' in fields:raise ValueError('Logging guard/journal argument still unresolved')
    for f in fields:
        group,key=f.split('.')
        if 'unresolved' not in overlay['keys'][group][key]:raise ValueError('Transport decision already resolved: '+f)
    keys=contract['reviewed_core_methods'];actual={k:set() for k in keys}
    for row in sites:
        for k in row['fields']:actual[k].add(Path(row['file']).name+':'+row['method'])
    if {k:sorted(v) for k,v in actual.items()}!=keys:raise ValueError('Unreviewed core transport path')
    if contract['complete_supported_domain_contract'] is not False or contract['admission'] is not False:raise ValueError('Transport admission must remain closed')
    return {'reference_decisions':len(fields),'proofs':len(contract['proofs']),'fields':fields,'complete_supported_domain_contract':False,'admission':False}
