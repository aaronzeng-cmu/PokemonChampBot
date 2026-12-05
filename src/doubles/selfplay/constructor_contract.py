"""Explicit primitive, intrinsic, back-reference and inactive-cache arguments."""
from pathlib import Path
import re
from .omissions import core_read_sites

def validate_constructor_arguments(domain,contract,sites,base,overlay):
    if contract['schema']!='constructor-contract-v1' or domain['transport']!=base:raise ValueError('Constructor source closure changed')
    if sorted(domain['battle_functions'])!=contract['battle_functions'] or sorted(domain['pokemon_functions'])!=contract['pokemon_functions']:raise ValueError('Constructor intrinsic inventory changed')
    if not all(isinstance(v,str) and v for g in ('battle_functions','pokemon_functions') for v in domain[g].values()):raise ValueError('Missing intrinsic body')
    fields=[f for p in contract['proofs'] for f in p['fields']]
    if len(fields)!=len(set(fields)) or not all(p['argument'] and p['paths'] and p['excluded'] for p in contract['proofs']):raise ValueError('Incomplete constructor argument')
    for f in fields:
        group,key=f.split('.')
        if 'unresolved' not in overlay['keys'][group][key]:raise ValueError('Constructor decision already resolved: '+f)
    keys=contract['reviewed_core_methods'];actual={k:set() for k in keys}
    for row in sites:
        for k in row['fields']:actual[k].add(Path(row['file']).name+':'+row['method'])
    if {k:sorted(v) for k,v in actual.items()}!=keys:raise ValueError('Unreviewed core constructor path')
    for fn in domain['transport']['control']['closure']['functions']:
        if re.search(r'on\w*ModifySpecies$',fn['path']):raise ValueError('Unsupported species mutation handler')
        hits=[k for k in contract['omitted_dependencies'] if re.search(r'\b'+re.escape(k)+r'\b',fn['body'])]
        if hits and [fn['kind'],fn['effect'],fn['path']] not in contract['reviewed_cache_readers']:raise ValueError('Unreviewed constructor cache reader')
    if contract['complete_supported_domain_contract'] is not False or contract['admission'] is not False:raise ValueError('Constructor admission must remain closed')
    return {'reference_decisions':len(fields),'proofs':len(contract['proofs']),'fields':fields,'complete_supported_domain_contract':False,'admission':False}
