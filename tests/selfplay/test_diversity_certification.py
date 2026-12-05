"""Typed three-team state, bound arguments and isolation of old admission."""
import copy,json
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_diversity_certification import edits,replace_once
from scripts.check_selfplay_diversity_accuracy import cases
from src.doubles.selfplay.diversity_certification import NativeDiversityCertificationPool
from src.doubles.selfplay.diversity_certification_contract import validate_additional_arguments,SIDE_FIELDS
from src.doubles.selfplay.provenance import file_hash
from src.doubles.selfplay.retention import audit_contract

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'tmp/selfplay-p3au-build-03/build-manifest.json'

@pytest.fixture(scope='module')
def pool():
    with NativeDiversityCertificationPool(BUILD,2) as p:yield p

def args():
    b=verify_manifest(BUILD)
    def read(n):return json.loads(Path(b['artifacts'][n]['path']).read_text(encoding='utf-8'))
    return read('dependencies-domain.json'),read('diversity-retention-contract.json'),json.loads((ROOT/'config/selfplay/diversity_certification_contract.json').read_text()),read('additional-read-sites.json')

@pytest.mark.parametrize('name',list(edits()))
def test_new_overlay_anchors_are_exact_and_do_not_edit_foundation(name):
    p=ROOT/'tmp/selfplay-p3at-build-08'/name;old=p.read_bytes();s=p.read_text(encoding='utf-8-sig')
    for a,z in edits()[name]:
        with pytest.raises(ValueError):replace_once(s.replace(a,''),a,z)
        with pytest.raises(ValueError):replace_once(s+'\n'+a,a,z)
        s=replace_once(s,a,z)
    assert p.read_bytes()==old

def test_typed_retention_inventory_includes_all_owned_types(pool):
    d,r,c,sites=args();inv=audit_contract(pool.build,r)
    assert inv['types']==18 and inv['fields']==142
    assert any(row['type']=='CallbackState' and row['field']=='sides' for row in inv['rows'])
    assert validate_additional_arguments(d,r,c,sites)['logging_line_budget']==450

@pytest.mark.parametrize('key',SIDE_FIELDS)
def test_no_side_field_argument_can_disappear(key):
    d,r,c,sites=args();c['side_arguments'].pop(key)
    with pytest.raises(ValueError):validate_additional_arguments(d,r,c,sites)

@pytest.mark.parametrize('key',('admission','complete_supported_domain_contract'))
def test_argument_file_cannot_promote_admission(key):
    d,r,c,sites=args();c[key]=True
    with pytest.raises(ValueError):validate_additional_arguments(d,r,c,sites)

@pytest.mark.parametrize('key',('atomic_line_budget','maximum_backlog','post_submission_backlog','exception_threshold'))
def test_old_budget_plus_two_expirations_is_exact(key):
    d,r,c,sites=args();c['logging_bound'][key]+=1
    with pytest.raises(ValueError):validate_additional_arguments(d,r,c,sites)

@pytest.mark.parametrize('kind,value',(('conditions','tailwind'),('abilities','aerilate'),('species','salamencemega'),('items','salamencite'),('moves','highhorsepower')))
def test_new_static_effects_must_be_explicit(kind,value):
    d,r,c,sites=args();d['lookup_ids'][kind].remove(value)
    with pytest.raises(ValueError):validate_additional_arguments(d,r,c,sites)

@pytest.mark.parametrize('mutation',('graph','reader','sheets','remaining','chance'))
def test_incomplete_or_changed_argument_inputs_reject(mutation):
    d,r,c,sites=args()
    if mutation=='graph':d['graph']['nodes'].pop()
    elif mutation=='reader':sites.append({'file':'new.js','method':'reader','fields':['sideConditions']})
    elif mutation=='sheets':d['logging_metadata']['sheet_fields'].pop()
    elif mutation=='remaining':c['unresolved_connections']=[]
    else:c['chance_requirements']=[]
    with pytest.raises(ValueError):validate_additional_arguments(d,r,c,sites)

@pytest.mark.parametrize('teams',([0,2],[2,0],[2,2],[0,1]))
@pytest.mark.parametrize('mode',('cts','ots'))
def test_new_protocol_has_all_sheets_and_snapshot_state_is_owned(pool,teams,mode):
    pool.reset_preview_diagnostic(0,[10,21,30,40],42,teams,mode=mode);pool.enable_gen5_diagnostic(0)
    before=pool.future_trusted(0,1);a=pool.certification_protocol_trusted(0)
    assert pool.future_trusted(0,1)==before
    lines=a['logging']['lines'];assert sum(line.startswith('|showteam|') for line in lines)==2*int(mode=='ots')
    pool.submit_preview_diagnostic(0,[[0,3,1,4],[0,3,1,4]],0)
    snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
    assert pool.certification_state_trusted(0)==pool.certification_state_trusted(1)
    assert pool.certification_protocol_trusted(0)==pool.certification_protocol_trusted(1)
    assert pool.certification_semantic_trusted(0)==[]

@pytest.mark.parametrize('method',('reset_training','dependencies_trusted','logging_trusted','retention_trusted','control_trusted','queue_trusted'))
def test_diagnostic_exports_do_not_enable_old_certificates(pool,method):
    with pytest.raises(ValueError):getattr(pool,method)(0)

def test_old_build_cannot_masquerade_as_new_certification():
    with pytest.raises(ValueError):NativeDiversityCertificationPool(ROOT/'tmp/selfplay-p3at-build-08/build-manifest.json')

def test_threshold_cases_cover_stage_pairs_forced_hits_and_both_edges():
    rows=cases(1);assert len(rows)==1222
    assert len({(r['accuracy_stage'],r['evasion_stage'],r['force_hit']) for r in rows})==338
    for r in rows:
        assert 0<=r['draw']<1<<32
        if r['force_hit']:assert r['expected']=={'accuracy':0,'hit':1,'draws_used':0}

def test_entire_prior_232_source_snapshot_stays_exact():
    f=verify_manifest(ROOT/'tmp/selfplay-p3at-freeze-03/run-manifest.json')
    assert len(f['sources'])==232
    assert all(file_hash(ROOT/name)==sha for name,sha in f['sources'].items())
