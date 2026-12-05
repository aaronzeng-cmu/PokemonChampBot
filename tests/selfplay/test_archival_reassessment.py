"""Separate historical replay: ownership parity, integrity and review barriers."""
import copy
import io
import json
from pathlib import Path
import subprocess

import pytest

from src.doubles.selfplay import archival_contract as c
from src.doubles.selfplay import archival_reassessment as a
from src.doubles.selfplay.effects_statistics import application
from src.doubles.selfplay.provenance import canonical_bytes, digest, file_hash, write_json
from src.doubles.selfplay.campaign_preparation import binding, seal

ROOT = c.ROOT


@pytest.fixture
def event():
    return json.loads((ROOT/'tests/fixtures/selfplay_effects/parting_shot_overlap.json').read_text())['event']


def game_with(event, lines=None):
    event = copy.deepcopy(event)
    lines = event['application']['lines'] if lines is None else lines
    event['application']['lines'] = lines
    offset = event['log_position'] - 2
    log = ['prior', 'prior', *lines]
    return {'id':'synthetic-ownership', 'complete':True,'initial':{'mechanics':[]},
            'boundaries':[{'log':log,'logging':{'state':{'lines':['prefix']*offset+log}},'mechanics':[event]}]}


def applied(e):
    return application(e,json.loads((ROOT/'config/selfplay/effects_statistics.json').read_text()))


@pytest.mark.parametrize('tag',sorted(a.TAGS)+['split','faint','-unboost','-status','cant','-singleturn',''])
def test_port_matches_accepted_js_and_preserves_input(tag):
    log = ['outside','|-unboost|p2b: r2|spa|0',f'|{tag}|p1a: r0','|-unboost|p2b: r2|spa|1','outside']
    original = copy.deepcopy(log)
    script = "const p=JSON.parse(require('fs').readFileSync(0,'utf8'));process.stdout.write(JSON.stringify(require('./scripts/selfplay_effects_state').applicationWindow(p,1,4)));"
    run = subprocess.run(['node','-e',script],input=json.dumps(log),text=True,capture_output=True,cwd=ROOT,timeout=20)
    assert run.returncode == 0, run.stderr
    assert a.application_window(log,1,4) == json.loads(run.stdout)
    assert log == original


@pytest.mark.parametrize('start,end',[(-1,1),(1,0),(0,2),(False,1),(0.1,1),(0,True)])
def test_invalid_offsets_reject(start,end):
    with pytest.raises(ValueError):a.application_window(['x'],start,end)


def test_original_failure_and_lineage(event):
    with pytest.raises(ValueError,match='actual=1 expected=0'):applied(event)
    game = game_with(event); original = copy.deepcopy(game); receipts = io.BytesIO()
    result = a.transform_game(game,receipts)
    fixed = game['boundaries'][0]['mechanics'][0]
    assert applied(fixed)['success'] == 0
    assert fixed['application']['lines'] == []
    assert fixed['application']['raw_lines'] == event['application']['lines']
    assert fixed['application']['before'] == event['application']['before']
    receipt = json.loads(receipts.getvalue())
    assert receipt['scope']['start'] == event['log_position']
    assert receipt['original_application_sha256'] == digest(event['application'])
    assert receipt['derived_application_sha256'] == digest(fixed['application'])
    assert receipt['ordinal'] == event['ordinal'] and result['cropped'] == result['windows'] == 1
    fixed['application'] = event['application']
    assert game == original  # No other state/action/log/context/word changed.


@pytest.mark.parametrize('roll,markers,ok',[(1,0,False),(1,1,True),(1,2,False),(18,0,True),(18,1,False)])
def test_transform_keeps_false_missing_and_duplicate_checks(event,roll,markers,ok):
    event['result'] = roll
    game = game_with(event,['|-unboost|p2b: r2|spa|1']*markers+event['application']['lines'])
    a.transform_game(game,io.BytesIO());fixed=game['boundaries'][0]['mechanics'][0]
    if ok:assert applied(fixed)['success'] == int(roll == 1)
    else:
        with pytest.raises(ValueError,match='Applied mechanic mismatch'):applied(fixed)


def test_unaffected_application_preserves_outcome_and_raw_receipt(event):
    event['result']=1;game=game_with(event,['|-unboost|p2b: r2|spa|1','|faint|p1a: r0'])
    before=applied(game['boundaries'][0]['mechanics'][0]);a.transform_game(game,io.BytesIO())
    fixed=game['boundaries'][0]['mechanics'][0]
    assert applied(fixed)==before and fixed['application']['lines']==fixed['application']['raw_lines']


@pytest.mark.parametrize('change', ['word','raw','position','complete','initial'])
def test_transform_rejects_corrupt_original_context(event,change):
    game=game_with(event);e=game['boundaries'][0]['mechanics'][0]
    if change=='word':e['application']['before']['word']+=1
    elif change=='raw':e['application']['lines']=['changed']
    elif change=='position':e['log_position']=-1
    elif change=='complete':game['complete']=False
    else:game['initial']['mechanics']=[e]
    with pytest.raises(ValueError):a.transform_game(game,io.BytesIO())


def test_next_channel_seven_limits_raw_window(event):
    game=game_with(event,[]);f=game['boundaries'][0];first=f['mechanics'][0];second=copy.deepcopy(first)
    second['log_position']+=1;second['ordinal']+=1
    first['application']['lines']=['|-unboost|p2b: r2|spa|0'];second['application']['lines']=[]
    f['log'].append('|-unboost|p2b: r2|spa|0');f['logging']['state']['lines'].append(f['log'][-1]);f['mechanics'].append(second)
    assert a.transform_game(game,io.BytesIO())['windows']==2
    assert first['application']['scope']['raw_end']==second['log_position']


@pytest.mark.parametrize('raw',[b'{"id":1,"id":2}',b'{"x":NaN}',b'{"x":Infinity}'])
def test_reference_json_is_strict(raw):
    with pytest.raises(ValueError):a.strict_line(raw)


def test_stream_hashes_exact_original_lines_at_eof(tmp_path):
    path=tmp_path/'ref.jsonl';raw=b'{"id":"a"}\n{"id":"b"}\n';path.write_bytes(raw)
    games=list(a.reference_games(path,file_hash(path),100))
    assert [g['id'] for g,h in games]==['a','b']
    path.write_bytes(raw.replace(b'"a"',b'"z"'))
    with pytest.raises(ValueError,match='bytes changed'):list(a.reference_games(path,__import__('hashlib').sha256(raw).hexdigest(),100))


@pytest.mark.parametrize('raw,maximum',[(b'{"id":1}',100),(b'{"id":1}\n',5)])
def test_stream_rejects_torn_or_oversized_game(tmp_path,raw,maximum):
    path=tmp_path/'ref.jsonl';path.write_bytes(raw)
    with pytest.raises(ValueError,match='Oversized/torn'):list(a.reference_games(path,file_hash(path),maximum))


@pytest.fixture
def original():
    failure=json.loads((ROOT/'tmp/selfplay-p3al-final-release-01/run-manifest.json').read_text())
    path=Path(failure['artifacts']['shard-000-result']['path'])
    m=c.manifest(path,deep=False)
    rows=json.loads((path.parent/'schedule.json').read_text())['games']
    sources={n[7:]:r['sha256'] for n,r in m['artifacts'].items() if n.startswith('source/')}
    return path,m,rows,sources


def test_original_comparison_metadata_and_membership(original):
    path,m,rows,sources=original
    a.validate_comparisons(m,rows,m['build'],sources);a.result_members(path,m)


@pytest.mark.parametrize('field',[*a.FIELDS,'full_actor_sides','journal_sides','flinch_entry',
    'chance_entries','gen5_previews','callback_metadata_rejections','errors','native_sequence_sha256'])
def test_original_comparison_corruption_rejects(original,field):
    _,m,rows,sources=original;m=copy.deepcopy(m)
    m[field]=1 if m[field]==0 else 0
    with pytest.raises(ValueError):a.validate_comparisons(m,rows,m['build'],sources)


def test_missing_original_source_rejects(original):
    _,m,rows,sources=original;m=copy.deepcopy(m);m['artifacts'].pop('source/'+next(iter(sources)))
    with pytest.raises(ValueError,match='capsule'):a.validate_comparisons(m,rows,m['build'],sources)


def test_added_missing_or_substituted_artifacts_reject(tmp_path):
    (tmp_path/'run-manifest.json').write_text('{}');p=tmp_path/'x';p.write_text('x')
    m={'artifacts':{'x':binding(p)}};a.result_members(tmp_path/'run-manifest.json',m)
    (tmp_path/'new').write_text('new')
    with pytest.raises(ValueError,match='membership'):a.result_members(tmp_path/'run-manifest.json',m)
    (tmp_path/'new').unlink();m['artifacts']['x']['path']=str(tmp_path/'other')
    with pytest.raises(ValueError,match='substituted'):a.result_members(tmp_path/'run-manifest.json',m)
    p.unlink()
    with pytest.raises(ValueError,match='membership'):a.result_members(tmp_path/'run-manifest.json',m)


def test_manifest_and_binding_corruption_reject(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);p=tmp_path/'input';p.write_text('a');row=binding(p)
    p.write_text('b')
    with pytest.raises(ValueError,match='bytes changed'):c.checked(row)
    out=tmp_path/'seal';out.mkdir();write_json(out/'x.json',{})
    sealed=seal(out,{'schema':'test'});m=json.loads(sealed.read_text());m['schema']='changed';write_json(sealed,m)
    with pytest.raises(ValueError,match='envelope'):c.manifest(sealed)


def test_new_source_inventory_binds_all_archival_dependencies():
    names=c.source_names()
    assert c.EXTRA <= names
    assert {'src/doubles/selfplay/admission_campaign.py','src/doubles/selfplay/engine_validation.py',
            'src/doubles/selfplay/campaign_statistics.py','src/doubles/selfplay/campaign_execution.py',
            'src/doubles/selfplay/archive_statistics_contract.py'} <= names
    assert len(names)>170


@pytest.mark.parametrize('name',sorted(c.EXTRA))
def test_drift_in_each_new_bound_source_rejects_before_replay(tmp_path,monkeypatch,name):
    p=tmp_path/'run-manifest.json';p.write_text('{}');policy=c.policy()
    m={'schema':'frozen-archival-reassessment-contract-v1','policy':policy,'requirements':c.REQUIREMENTS,
       'format_id':c.REGULATION.doubles_format,'expected_games':6144,'expected_shards':384,
       'original_verdict_preserved':True,'historical_execution_reused':True,'new_battle_games':0,
       'archival_implementation_accepted':False,'training_admitted':False,'sources':{name:'expected'}}
    monkeypatch.setattr(c,'local',lambda x:Path(x));monkeypatch.setattr(c,'manifest',lambda x:m)
    monkeypatch.setattr(c,'source_names',lambda:{name});monkeypatch.setattr(c,'file_hash',lambda x:'changed')
    with pytest.raises(ValueError,match='runtime source changed'):c.read_contract(p)


@pytest.mark.parametrize('field', ['schema','accepted','contract','source_digest','required_gates',
    'repair_acceptance','expected_games','expected_shards','original_verdict_preserved',
    'new_battle_execution_allowed','training_admission_allowed','assessment_output','maximum_attempts','workers'])
def test_separate_review_cannot_be_bypassed(tmp_path,monkeypatch,field):
    path=tmp_path/'contract';path.write_text('{}')
    m={'sources':{'a':'hash'},'inputs':{'repair_acceptance':{'path':'repair','sha256':'sha'}},
       'policy':{'benchmark_workers':[1,2]}}
    approval={'schema':'independent-archival-reassessment-acceptance-v1','accepted':True,
        'contract':binding(path),'source_digest':digest(m['sources']),
        'repair_acceptance':m['inputs']['repair_acceptance'],'required_gates':c.REQUIREMENTS,
        'expected_games':6144,'expected_shards':384,'original_verdict_preserved':True,
        'new_battle_execution_allowed':False,'training_admission_allowed':False,
        'assessment_output':str(ROOT/'tmp/test-single-assessment'),'maximum_attempts':1,'workers':1}
    monkeypatch.setattr(c,'manifest',lambda _:approval)
    assert c.acceptance(tmp_path/'acceptance',path,m)==approval
    approval[field]=None
    with pytest.raises((ValueError,TypeError)):c.acceptance(tmp_path/'acceptance',path,m)


def test_full_run_rejects_production_acceptance_before_any_reference_or_output(tmp_path,monkeypatch):
    out=ROOT/'tmp/archival-test-must-not-exist'
    assert not out.exists()
    monkeypatch.setattr(c,'read_contract',lambda _:({'sources':{},'inputs':{}},[],{}))
    monkeypatch.setattr(a,'engine_guard',lambda _:pytest.fail('engine guard reached before acceptance'))
    monkeypatch.setattr(a,'run_shards',lambda *args:pytest.fail('reference parse reached before acceptance'))
    acceptance=ROOT/'tmp/p3am-independent-review-01/acceptance/run-manifest.json'
    with pytest.raises(ValueError,match='Separate independent'):a.assess(tmp_path/'contract',out,acceptance)
    assert not out.exists()


def test_existing_attempt_cannot_be_retried_or_changed(tmp_path):
    (tmp_path/'evidence').write_text('preserve')
    with pytest.raises(ValueError,match='already started'):a.process_shard({}, {}, tmp_path)
    assert {p.name for p in tmp_path.iterdir()}=={'evidence'}


@pytest.mark.parametrize('extra',[None,{'unicode':'ポケモン'},[1e-27,-0.0,1.0,True],{'deep':[{'x':i} for i in range(100)]}])
def test_canonical_derivative_hash_matches_streaming_encoder(event,extra):
    import hashlib
    game=game_with(event);game['test_extra']=extra;sha=hashlib.sha256()
    for part in json.JSONEncoder(sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).iterencode(game):
        sha.update(part.encode('utf-8'))
    assert a.canonical_game_digest(game) == sha.hexdigest()


@pytest.mark.parametrize('value',[float('nan'),float('inf'),float('-inf')])
def test_canonical_derivative_hash_rejects_nonfinite_values(value):
    with pytest.raises(ValueError):a.canonical_game_digest({'x':value})


@pytest.mark.parametrize('change',['missing','duplicate','reordered','substituted','repeated-game','extra'])
def test_catalog_rejects_missing_duplicate_or_substituted_partitions(change):
    entries=[{'index':i,'ids':[str(i)],**{k:{'path':k+str(i)} for k in ('result','command','reference','schedule')}} for i in range(2)]
    schedule={'games':[{'id':'0'},{'id':'1'}]}
    c.validate_catalog(entries,schedule,2,1)
    if change=='missing':entries.pop()
    elif change=='duplicate':entries[1]['result']=entries[0]['result']
    elif change=='reordered':entries.reverse()
    elif change=='substituted':entries[1]['ids']=['foreign']
    elif change=='repeated-game':entries[1]['ids']=['0']
    else:entries.append(copy.deepcopy(entries[-1]))
    with pytest.raises(ValueError):c.validate_catalog(entries,schedule,2,1)


def test_failure_is_durable_and_not_promotable(tmp_path,monkeypatch):
    def broken(m,entry,out):out.mkdir();raise ValueError('corrupt input')
    monkeypatch.setattr(a,'_process_shard',broken);out=tmp_path/'failed'
    with pytest.raises(ValueError):a.process_shard({}, {'index':1,'result':{}},out)
    record=json.loads((out/'failure.json').read_text())
    assert record['message']=='corrupt input' and record['partial_result_promotable'] is False
