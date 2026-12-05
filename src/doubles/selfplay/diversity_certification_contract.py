"""Additional three-team arguments; never promote historical two-team proofs."""
from pathlib import Path
import json
from .provenance import digest

SIDE_FIELDS=('duration','effectOrder','id','source','sourceSlot','target')

def validate_additional_arguments(domain,retained,contract,core_sites):
    if contract['schema']!='diversity-certification-arguments-v1' or contract['admission'] is not False or contract['complete_supported_domain_contract'] is not False:
        raise ValueError('Diagnostic argument scope changed')
    if contract['side_fields']!=list(SIDE_FIELDS) or not all(contract['side_arguments'].get(k) for k in SIDE_FIELDS):
        raise ValueError('Unclassified side effect fields')
    if retained['types']['CallbackState']['fields']['sides']['comparison']!='independent_typed_side_effect_state_and_owned_restored_continuations':
        raise ValueError('Missing owned side-state classification')
    if domain['static']['fingerprint']!=digest(domain['graph']) or domain['static']['graph_nodes']!=len(domain['graph']['nodes']):
        raise ValueError('Static graph changed')
    for kind,values in {'conditions':['tailwind'],'abilities':['aerilate'],'species':['salamence','salamencemega'],
        'items':['salamencite'],'moves':['tailwind','highhorsepower']}.items():
        if not set(values)<=set(domain['lookup_ids'][kind]):raise ValueError('New dependency omitted: '+kind)
    if len(domain['logging_metadata']['sheet_fields'])!=18:raise ValueError('Incomplete three-team sheets')
    bound=contract['logging_bound'];old=sum(r['multiplicity']*r['lines_each'] for r in bound['historical_terms'])
    historical=json.loads((Path(__file__).resolve().parents[3]/'config/selfplay/dependencies_contract.json').read_text())['logging_bound']['submission_terms']
    if bound['historical_terms']!=historical:raise ValueError('Historical logging term source changed')
    new=sum(r['multiplicity']*r['lines_each'] for r in bound['additional_terms'])
    if old!=448 or new!=2 or old+new!=bound['atomic_line_budget'] or bound['atomic_line_budget']!=450 or bound['maximum_backlog']!=950 or bound['post_submission_backlog']!=500 or bound['exception_threshold']!=1000:
        raise ValueError('Additional logging bound changed')
    if not all(r['argument'] and r['paths'] for r in bound['additional_terms']):raise ValueError('Missing logging term argument')
    actual={k:sorted({Path(r['file']).name+':'+r['method'] for r in core_sites if k in r['fields']}) for k in contract['reviewed_core_methods']}
    if actual!=contract['reviewed_core_methods']:raise ValueError('Unreviewed additional core reader')
    if not contract['unresolved_connections'] or not contract['chance_requirements']:raise ValueError('Open admission gates erased')
    return {'schema':'additional-diversity-argument-check-v1','side_fields':6,'static_nodes':domain['static']['graph_nodes'],
        'logging_line_budget':450,'maximum_backlog':950,'complete_supported_domain_contract':False,'admission':False,
        'remaining':contract['unresolved_connections']}
