"""Complete pending action/Move contract with source and implementation binding."""
from pathlib import Path
from .omissions import core_read_sites

def validate_queue_arguments(domain,contract,sites,base,overlay):
    if contract['schema']!='queue-contract-v1' or domain['forward']!=base:raise ValueError('Queue source closure changed')
    fields=[f for p in contract['proofs'] for f in p['fields']]
    if fields!=['battle.queue'] or not all(p['argument'] and p['paths'] and p['excluded'] for p in contract['proofs']):raise ValueError('Incomplete queue argument')
    if 'unresolved' not in overlay['keys']['battle']['queue']:raise ValueError('Queue decision already resolved')
    if base['payload']['constructor']['transport']['control']['closure']['gen']!=9:raise ValueError('Exact queue generation required')
    expected=set(base['payload']['constructor']['transport']['control']['closure']['ids']['moves'])
    if set(domain['moves'])!=expected or not expected:raise ValueError('Incomplete queued Move domain')
    for d in (domain['queue']['prototype'],domain['move_prototype'],domain['array_prototype']):
        if not d['shapes'] or not d['methods'] or any(not f['body'] for f in d['methods']):raise ValueError('Incomplete queue prototype binding')
    if not any(f['key']=='@@iterator' for f in domain['queue']['prototype']['methods']):raise ValueError('Queue iterator unbound')
    for move in domain['moves'].values():
        if move.get('t')!='object' or move.get('p')!='DataMove' or move['v']['hit']!={'t':'number','v':'0'}:raise ValueError('Invalid queued Move template')
    keys=contract['reviewed_core_methods'];actual={k:set() for k in keys}
    for row in sites:
        for k in row['fields']:actual[k].add(Path(row['file']).name+':'+row['method'])
    if {k:sorted(v) for k,v in actual.items()}!=keys:raise ValueError('Unreviewed queue core reader')
    if contract['complete_supported_domain_contract'] is not False or contract['admission'] is not False:raise ValueError('Queue admission must remain closed')
    return {'reference_decisions':1,'proofs':len(contract['proofs']),'fields':fields,'complete_supported_domain_contract':False,'admission':False}
