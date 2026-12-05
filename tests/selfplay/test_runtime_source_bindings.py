"""Current gates reject drift in dependencies omitted by the earlier basis."""
import json
from pathlib import Path
import pytest
from src.doubles.selfplay import reviewed_validation as v,production_campaign as p,campaign_execution as e
from src.doubles.selfplay.validation_sources import import_closure
from src.doubles.selfplay.engine_validation import verify_engine_manifest
from src.doubles.selfplay.provenance import digest,file_hash,write_json,engine_inventory

GAPS=('src/doubles/selfplay/admission_campaign.py','src/doubles/selfplay/corpus.py',
      'scripts/audit_selfplay_transitions.py','scripts/audit_selfplay_flinch_audit.py')

def test_import_closure_follows_relative_function_imports_and_initializers(tmp_path):
    for n,text in {'pkg/__init__.py':'from . import boot','pkg/boot.py':'',
                   'pkg/main.py':'def run():\n from .sub import leaf\n',
                   'pkg/sub/__init__.py':'','pkg/sub/leaf.py':'import pkg.boot'}.items():
        q=tmp_path/n;q.parent.mkdir(parents=True,exist_ok=True);q.write_text(text)
    assert import_closure(tmp_path,{'pkg/main.py'})=={'pkg/main.py','pkg/__init__.py','pkg/boot.py','pkg/sub/__init__.py','pkg/sub/leaf.py'}

def test_current_inventory_is_closed_and_contains_every_reported_runtime_gap():
    names=v.source_names()
    assert names==import_closure(v.ROOT,names) and set(GAPS)<=names
    assert {'config/settings.py','config/helper_paths.py','src/doubles/selfplay/seals.py','src/__init__.py'}<=names

def test_import_lookup_reuse_never_hides_a_file_added_between_calls(tmp_path):
    (tmp_path/'pkg').mkdir();(tmp_path/'pkg/__init__.py').write_text('')
    (tmp_path/'pkg/main.py').write_text('import pkg.later\nimport pkg.later')
    assert 'pkg/later.py' not in import_closure(tmp_path,{'pkg/main.py'})
    (tmp_path/'pkg/later.py').write_text('value=1')
    assert 'pkg/later.py' in import_closure(tmp_path,{'pkg/main.py'})

@pytest.fixture(scope='module')
def campaign(tmp_path_factory):
    return p.freeze(tmp_path_factory.mktemp('bound-dependencies')/'campaign',diagnostic=True)

@pytest.mark.parametrize('name',GAPS)
@pytest.mark.parametrize('route',('basis','readiness','preflight','freeze','header','run','assess'))
def test_runtime_drift_rejects_before_new_execution_or_assessment(name,route,campaign,tmp_path,monkeypatch):
    original=v.file_hash;target=(v.ROOT/name).resolve();seen=[]
    def changed(path):
        if Path(path).resolve()==target:seen.append(str(path));return '0'*64
        return original(path)
    monkeypatch.setattr(v,'file_hash',changed)
    out=tmp_path/'never-created'
    basis=json.loads(v.SPEC.read_text());build=v.ROOT/basis['inputs']['build']['path']
    schedule=campaign.parent/'schedule.json'
    calls={'basis':lambda:v.read_basis(),'preflight':lambda:v.preflight(build,schedule),
           'freeze':lambda:p.freeze(out,diagnostic=True),
           'header':lambda:e.read_header(campaign.parent/'lane-0-session/run-manifest.json'),
           'run':lambda:p.run(campaign),'assess':lambda:p.assess(campaign,out)}
    if route=='readiness':
        status=v.readiness()
        assert not status['ready_for_diagnostic_freeze'] and not status['ready_to_freeze_new_campaign']
        assert any(name in why for why in status['blockers'])
    else:
        with pytest.raises(ValueError,match='Current production source changed: '+name):calls[route]()
    assert seen and not out.exists()
    for q in campaign.parent.glob('lane-*-session/events.jsonl'):assert not q.read_bytes()

@pytest.fixture
def engine(tmp_path):
    q=tmp_path/'dist/main.js';q.parent.mkdir();q.write_text('one')
    inv=engine_inventory(tmp_path,[]);path=tmp_path/'manifest.json'
    write_json(path,{'runtime_tree':inv,'pin_discrepancies':[],'rebuild':{'mismatches':[]},'actual':{}})
    return tmp_path,path,q

def test_engine_verification_hashes_fresh_inventory_once_per_call(engine,monkeypatch):
    root,path,q=engine
    from src.doubles.selfplay import provenance as provenance
    original=provenance.file_hash;seen=[]
    def tracked(p):seen.append(Path(p).resolve());return original(p)
    monkeypatch.setattr(provenance,'file_hash',tracked)
    from src.doubles.selfplay import engine_validation as validator
    monkeypatch.setattr(validator,'file_hash',tracked)
    verify_engine_manifest(path,root);verify_engine_manifest(path,root)
    assert seen.count(q.resolve())==2
    q.write_text('two')  # same length; no timestamp/size shortcut can admit this
    with pytest.raises(ValueError,match='content changed'):verify_engine_manifest(path,root)

@pytest.mark.parametrize('mutation',('add','remove','escape','duplicate','loaded-external'))
def test_engine_membership_containment_and_duplicate_guards_survive(engine,mutation):
    root,path,q=engine;d=json.loads(path.read_text())
    if mutation=='add':(root/'dist/extra.js').write_text('new')
    elif mutation=='remove':q.unlink()
    elif mutation=='escape':d['runtime_tree']['files'][0]['path']='../outside.js'
    elif mutation=='duplicate':d['runtime_tree']['files']*=2
    else:d['loaded_modules']=[str(root.parent/'outside.js')]
    d['runtime_tree']['tree_sha256']=digest(d['runtime_tree']['files']);write_json(path,d)
    with pytest.raises(ValueError):verify_engine_manifest(path,root)
