"""Expanded diagnostic guards, source-ledger drift and non-promotion checks."""
import copy,json
from pathlib import Path
import pytest
from scripts.audit_selfplay_admission import verify_manifest
from scripts.prepare_selfplay_diversity_connected import driver_sources
from src.doubles.selfplay.diversity_connected import NativeDiversityConnectedPool
from src.doubles.selfplay.diversity_connected_contract import LAYERS,MARKER_LIFETIMES,validate
from src.doubles.selfplay.provenance import file_hash

ROOT=Path(__file__).resolve().parents[2]
BUILD=ROOT/'tmp/selfplay-p3av-build-06/build-manifest.json'

@pytest.fixture(scope='module')
def inputs():
 b=verify_manifest(BUILD)
 def read(n):return json.loads(Path(b['artifacts'][n]['path']).read_text())
 return read('source-capture.json'),read('source-ledger.json'),json.loads((ROOT/'config/selfplay/diversity_connected_contract.json').read_text()),b

@pytest.mark.parametrize('layer',LAYERS)
def test_every_expanded_layer_requires_an_argument(inputs,layer):
 a,l,c,b=copy.deepcopy(inputs);c['layers'].pop(layer)
 with pytest.raises(ValueError):validate(a,l,c,b)

@pytest.mark.parametrize('lifetime',MARKER_LIFETIMES)
def test_live_and_historical_move_cases_cannot_be_collapsed(inputs,lifetime):
 a,l,c,b=copy.deepcopy(inputs);c['aerilate_lifetimes'].pop(lifetime)
 with pytest.raises(ValueError):validate(a,l,c,b)

@pytest.mark.parametrize('flag',('admission','complete_supported_domain_contract','conditional_iid_claim'))
def test_candidate_cannot_self_approve(inputs,flag):
 a,l,c,b=copy.deepcopy(inputs);c[flag]=True
 with pytest.raises(ValueError):validate(a,l,c,b)

def test_actual_source_inventory_and_candidate_status(inputs):
 a,l,c,b=inputs;r=validate(a,l,c,b)
 assert r['layers']==8 and r['proof_cases']==52 and r['core_read_sites']==4787
 assert r['selected_callbacks']==89 and r['lexical_inventory_is_proof'] is False
 assert r['admission'] is False

def test_missing_reader_and_callback_ledger_reject(inputs):
 a,l,c,b=copy.deepcopy(inputs);l[0]['core_sites'].pop()
 with pytest.raises(ValueError,match='ledger'):validate(a,l,c,b)

def test_marker_callback_source_drift_rejects(inputs):
 a,l,c,b=copy.deepcopy(inputs)
 next(f for f in a['closure']['functions'] if f['effect']=='aerilate' and f['path']=='onBasePower')['body']+=' /* changed */'
 with pytest.raises(ValueError,match='ledger'):validate(a,l,c,b)

@pytest.mark.parametrize('name',tuple(driver_sources()))
def test_derived_drivers_match_exact_bound_transform(name):
 assert (ROOT/name).read_text()==driver_sources()[name]

@pytest.mark.parametrize('teams',([0,2],[2,0],[2,2],[0,1]))
@pytest.mark.parametrize('mode',('cts','ots'))
def test_complete_connected_inspectors_are_readonly_and_snapshot_owned(teams,mode):
 with NativeDiversityConnectedPool(BUILD,2) as p:
  p.reset_preview_diagnostic(0,[10,21,30,40],42,teams,mode=mode);p.enable_gen5_diagnostic(0)
  p.submit_preview_diagnostic(0,[[0,3,1,4],[0,3,1,4]],0)
  before=p.future_trusted(0,1);a=p.connected_state_trusted(0)
  assert set(a)=={'future','control','transport','payload','forward','queue'}
  assert p.future_trusted(0,1)==before
  snap=p.snapshot_trusted(0);p.restore_trusted(1,snap);p.free_snapshot(snap)
  assert p.connected_state_trusted(1)==a
  for method in ('reset_training','control_trusted','transport_trusted','queue_trusted','payload_trusted'):
   with pytest.raises(ValueError):getattr(p,method)(0)

def test_old_build_has_no_expanded_diagnostic_binding():
 with pytest.raises(ValueError):NativeDiversityConnectedPool(ROOT/'tmp/selfplay-p3au-build-03/build-manifest.json')

def test_regenerated_queue_table_contains_both_added_moves(inputs):
 *_,b=inputs;d=json.loads(Path(b['artifacts']['queue-domain.json']['path']).read_text())
 assert {'tailwind','highhorsepower'}<=set(d['moves'])
 delta=json.loads(Path(b['artifacts']['native-source-delta.json']['path']).read_text())
 assert delta['mechanics_unchanged'] is True
 assert delta['changed']==['combined.rs','queue_dex.rs']

def test_prior_245_sources_remain_exact():
 f=verify_manifest(ROOT/'tmp/selfplay-p3au-freeze-01/run-manifest.json')
 assert len(f['sources'])==245 and all(file_hash(ROOT/n)==h for n,h in f['sources'].items())

@pytest.mark.parametrize('floor',('minimum_complete_games','minimum_boundaries','no_pooling'))
def test_statistical_proposal_cannot_relax_unchanged_floors(inputs,floor):
 a,l,c,b=copy.deepcopy(inputs);c['statistical_proposal'][floor]=0
 with pytest.raises(ValueError):validate(a,l,c,b)

def test_new_interaction_floors_are_exact(inputs):
 a,l,c,b=copy.deepcopy(inputs);c['statistical_proposal']['interaction_minimum_contexts']['aerilate_hypervoice_damage']=1
 with pytest.raises(ValueError):validate(a,l,c,b)
