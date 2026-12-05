"""Concrete supported payload and conditional canonicalization arguments."""
from pathlib import Path
import re
from .omissions import core_read_sites

def validate_payload_arguments(domain,contract,sites,base,overlay):
    if contract['schema']!='payload-contract-v1' or domain['constructor']!=base:raise ValueError('Payload source closure changed')
    functions=base['transport']['control']['closure']['functions']
    readers=[f for f in functions if re.search(r'effectState|sourceEffect|faintedLastTurn|faintedThisTurn',f['body'])]
    if domain['effect_readers']!=readers:raise ValueError('Payload callback reader inventory changed')
    fields=[f for p in contract['proofs'] for f in p['fields']]
    if len(fields)!=len(set(fields)) or not all(p['argument'] and p['paths'] and p['excluded'] for p in contract['proofs']):raise ValueError('Incomplete payload argument')
    for f in fields:
        group,key=f.split('.')
        if 'unresolved' not in overlay['keys'][group][key]:raise ValueError('Payload decision already resolved: '+f)
    for f in functions:
        if re.search(r'\b(faintedLastTurn|faintedThisTurn)\b',f['body']):raise ValueError('Unsupported faint-history callback reader')
        if re.search(r'effectState\s*(?:\?\.|\.)\s*sourceEffect|effectState\s*\[\s*[\"\']sourceEffect',f['body']):raise ValueError('Unsupported stored source-effect callback reader')
    keys=contract['reviewed_core_methods'];actual={k:set() for k in keys}
    for row in sites:
        for k in row['fields']:actual[k].add(Path(row['file']).name+':'+row['method'])
    if {k:sorted(v) for k,v in actual.items()}!=keys:raise ValueError('Unreviewed core payload path')
    if contract['complete_supported_domain_contract'] is not False or contract['admission'] is not False:raise ValueError('Payload admission must remain closed')
    return {'reference_decisions':len(fields),'proofs':len(contract['proofs']),'fields':fields,'complete_supported_domain_contract':False,'admission':False}
