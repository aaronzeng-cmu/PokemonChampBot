"""Validate the finite facade premises of the source-reviewed Gen5 argument."""
from __future__ import annotations
import re
from pathlib import Path
from .provenance import file_hash,digest

def validate_row(row,contract):
    if set(row)!=set(contract['row_keys']) or row['chance_mode']!='gen5' or row['mode'] not in ('cts','ots'):raise ValueError('Closed Gen5 diagnostic row required')
    integer=lambda x,lo,hi:type(x) is int and lo<=x<=hi
    if not isinstance(row['id'],str) or not row['id'] or not integer(row['seed'],0,2**32-1) or not integer(row['cap'],1,1000):raise ValueError('Invalid diagnostic identity/seed/cap')
    if not isinstance(row['construction_seed'],list) or len(row['construction_seed'])!=4 or not all(integer(x,0,65535) for x in row['construction_seed']):raise ValueError('Four uint16 constructor words required')
    if not isinstance(row['teams'],list) or len(row['teams'])!=2 or not all(integer(x,0,1) for x in row['teams']):raise ValueError('Exact two-team pool required')
    if len(row['permutations'])!=2 or any(len(p)!=6 or any(type(x) is not int for x in p) or sorted(p)!=list(range(6)) for p in row['permutations']):raise ValueError('Full roster permutations required')
    if len(row['bring'])!=8 or any(not integer(x,0,5) for x in row['bring']) or any(len(set(row['bring'][s*4:s*4+4]))!=4 for s in range(2)):raise ValueError('Distinct ordered bring-four required')
    if row['mechanics_policy'] not in ('uniform','ice','protect','focus'):raise ValueError('Closed legal-menu policy required')

def reader_inventory(engine):
    # This inventory locates the reviewed argument; it does not infer reachability.
    rows=[]
    for path in sorted((engine/'dist/sim').rglob('*.js')):
        method='module'
        for n,line in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
            if match:=re.match(r'^  (?:static )?(\w+)\(',line):method=match[1]
            if re.search(r'\b(?:prng(?:Seed)?|PRNG|Gen5RNG|SodiumRNG)\b|\.(?:rng|startingSeed)\b|\b(?:resetRNG|setSeed|nextFrame|multiplyAdd)\(',line) and not line.startswith('//#'):
                rows.append({'file':path.relative_to(engine).as_posix(),'sha256':file_hash(path),'method':method,'line':n,'text':line.strip()})
    return rows

def selected_rng_callers(domain):
    functions=domain['payload']['constructor']['transport']['control']['closure']['functions']
    callers=[f for f in functions if re.search(r'\.(?:prng|random|randomChance|sample)\b',f['body'])]
    expected={('abilities','static','onDamagingHit'),('conditions','frz','onBeforeMove'),('conditions','par','onBeforeMove'),('conditions','stall','onStallMove'),('scripts','current','actions.hitStepMoveHitLoop')}
    if {(f['kind'],f['effect'],f['path']) for f in callers}!=expected:raise ValueError('Unreviewed selected RNG consumer')
    for f in functions:
        if re.search(r'\b(?:prng|prngSeed|resetRNG|setSeed|nextFrame|multiplyAdd|generateSeed)\b',f['body']):raise ValueError('Unreviewed selected PRNG owner/mutator')
    return [{'kind':f['kind'],'effect':f['effect'],'path':f['path'],'body_sha256':digest(f['body'])} for f in callers]

def validate_argument(contract):
    ids=['constructor','runtime-consumers','initial-and-retained-state','continuations','source-snapshot-and-errors','mutators-and-alternate-drivers','starting-seed-readers']
    if contract['schema']!='gen5-direct-driver-argument-v1' or contract['mode']!='gen5' or contract['fields']!=['battle.prng','battle.prngSeed'] or [p['id'] for p in contract['proofs']]!=ids:raise ValueError('Incomplete reviewed argument')
    if any(not p['argument'] or not p['paths'] for p in contract['proofs']) or contract['complete_supported_domain_contract'] is not False or contract['admission'] is not False:raise ValueError('Admission must remain closed')
    return {'argument_sections':len(ids),'retained_equivalence_fields':contract['fields'],'complete_supported_domain_contract':False,'admission':False}
