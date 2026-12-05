"""Source-bound history omission arguments for the unchanged unadmitted cohort."""
from __future__ import annotations
import json
import re
from pathlib import Path
from .admission import read_envelope
from .provenance import digest,file_hash

def core_read_sites(engine:Path,keys):
    """Locate the bound arguments; this bounded scanner does not infer semantics."""
    rows=[]
    for p in sorted((engine/'dist/sim').glob('*.js')):
        method='module'
        for line_no,line in enumerate(p.read_text(encoding='utf-8').splitlines(),1):
            if m:=re.match(r'^  (?:static )?(\w+)\(',line):method=m[1]
            hits=[key for key in keys if re.search(r'\.\s*'+re.escape(key)+r'\b',line)]
            if hits:rows.append({'file':p.relative_to(engine).as_posix(),'method':method,'line':line_no,'fields':hits,'text':line.strip()})
    return rows

def validate_arguments(closure,contract,sites):
    if contract['status']!='partial_future_contract_not_admission':raise ValueError('Admission must remain closed')
    fields=[f for row in contract['proofs'] for f in row['fields']]
    if len(fields)!=len(set(fields)) or not all(p['argument'] and p['paths'] and p['excluded_consumers'] for p in contract['proofs']):raise ValueError('Incomplete omission argument')
    keys=contract['reviewed_core_methods'];actual={key:set() for key in keys}
    for row in sites:
        for key in row['fields']:actual[key].add(Path(row['file']).name+':'+row['method'])
    if {k:sorted(v) for k,v in actual.items()}!=keys:raise ValueError('Unreviewed core history path')
    history=[f.split('.')[1] for f in fields if f not in ('move_slot.disabled','move_slot.disabledSource','pokemon.knownType')]
    dependencies=history+['getLastAttackedBy','getLastDamagedBy']
    for fn in closure['functions']:
        hits=[k for k in dependencies if re.search(r'\b'+re.escape(k)+r'\b',fn['body'])]
        if hits and not (fn['kind']=='scripts' and fn['path'] in contract['reviewed_script_history_paths']):
            raise ValueError('Unreviewed effect history dependency: '+str((fn['kind'],fn['effect'],fn['path'],hits)))
        if any(re.search(r'on\w*'+re.escape(event)+r'$',fn['path']) for event in contract['forbidden_handlers']):raise ValueError('Unsupported omission handler')
    disabled=[(f['kind'],f['effect'],f['path']) for f in closure['functions'] if re.search(r'on\w*DisableMove$',f['path'])]
    if disabled!=[tuple(contract['disable_handler'])]:raise ValueError('Unreviewed DisableMove dependency')
    return {'resolved_reference_decisions':len(fields),'proofs':len(contract['proofs']),'fields':fields,
            'status':'partial_future_contract_not_admission','complete_supported_domain_contract':False,'admission':False}

def read_certificate(path:Path,build_path:Path,contract_path:Path):
    c=read_envelope(path,'history-omission-certificate-v1')
    if c['admission'] is not False or c['native_training_teams_admitted']!=0 or c['complete_supported_domain_contract'] is not False:raise ValueError('Unadmitted omission certificate required')
    for row in c['artifacts'].values():
        if file_hash(Path(row['path']))!=row['sha256']:raise ValueError('Omission evidence changed')
    if c['build']['sha256']!=file_hash(build_path) or c['contract']['sha256']!=file_hash(contract_path):raise ValueError('Omission source binding changed')
    return c
