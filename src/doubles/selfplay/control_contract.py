"""Concrete switch/request control arguments and source binding validation."""
from pathlib import Path
import re
from .omissions import core_read_sites

def validate_control_arguments(domain,contract,sites,history,overlay):
    if domain['closure']!=history['closure'] or domain['closure_sha256']!=history['closure_sha256']:raise ValueError('Supported callback closure changed')
    if any(p['callback'] is not None for p in domain['trap_probes']) or not domain['trap_probes']:raise ValueError('Alternative ability trapping probe unsupported')
    fields=[f for p in contract['proofs'] for f in p['fields']]
    if len(fields)!=len(set(fields)) or not all(p['argument'] and p['paths'] for p in contract['proofs']):raise ValueError('Incomplete control argument')
    for f in fields:
        group,key=f.split('.')
        if 'unresolved' not in overlay['keys'][group][key]:raise ValueError('Control decision already resolved: '+f)
    keys=contract['reviewed_core_methods'];actual={k:set() for k in keys}
    for row in sites:
        for k in row['fields']:actual[k].add(Path(row['file']).name+':'+row['method'])
    if {k:sorted(v) for k,v in actual.items()}!=keys:raise ValueError('Unreviewed core control path')
    for f in domain['closure']['functions']:
        if re.search(r'on\w*(BeforeSwitchIn|TrapPokemon)$',f['path']):raise ValueError('Unsupported control handler')
        hits=[k for k in contract['omitted_history_dependencies'] if re.search(r'\b'+k+r'\b',f['body'])]
        if hits and not (f['kind']=='scripts' and f['path']=='pokemon.clearVolatile'):raise ValueError('Unreviewed control history reader')
    if contract['complete_supported_domain_contract'] is not False or contract['admission'] is not False:raise ValueError('Control admission must remain closed')
    return {'reference_decisions':len(fields),'proofs':len(contract['proofs']),'fields':fields,'complete_supported_domain_contract':False,'admission':False}
