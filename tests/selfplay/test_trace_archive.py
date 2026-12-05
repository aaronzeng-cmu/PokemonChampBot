"""Byte identity, relocation, truncation/size guards and zero-credit regressions."""
import copy,gzip,hashlib,json,shutil
from pathlib import Path
import pytest

from src.doubles.selfplay import trace_archive as a
from src.doubles.selfplay.provenance import digest,file_hash,write_json

def seal(path,payload):
    write_json(path,{**payload,'manifest_sha256':digest(payload)})

def resign(path):
    m=json.loads(path.read_text());m.pop('manifest_sha256',None)
    for name,row in m['artifacts'].items():row['sha256']=file_hash(path.parent/name)
    seal(path,m)

def game(i=0):
    return {'id':f'g-{i}','complete':True,'boundaries':[{'gen5':{'post_entry_words':[10,20]}}]}

def fixture(folder,records=None,expected_ids=None,raw=None):
    folder.mkdir();(folder/'metadata').mkdir();(folder/'traces').mkdir()
    records=[game()] if records is None else records
    expected_ids=[r['id'] for r in records] if expected_ids is None else expected_ids
    raw=b''.join((json.dumps(g)+'\n').encode() for g in records) if raw is None else raw
    original=folder/'temporary-raw';original.write_bytes(raw)
    encoded=a.encode_file(original,folder/'traces/shard-0000.jsonl.gz',file_hash(original))
    # This fixture intentionally gives all provenance aliases nonexistent paths.
    # The verifier must open only the relative keys, never those aliases.
    original.unlink()
    build={'path':'Z:/missing-build.json','sha256':'b'*64};session={'path':'Z:/missing-session.json','sha256':'a'*64}
    schedule={'games':[{'id':i} for i in expected_ids]};write_json(folder/'metadata/schedule-0000.json',schedule)
    count=len(expected_ids)
    run={'schema':'native-continuous-gen5-run-v1','build':build,'errors':0,'native_training_teams_admitted':0,
         'complete_diagnostic_games':count,'projected_boundaries':count,'unique_post_entry_words':2*count,
         'artifacts':{'reference.jsonl':{'path':'Z:/missing-original.jsonl','sha256':encoded['plain_sha256']},
                      'schedule.json':{'path':'Z:/missing-schedule.json','sha256':file_hash(folder/'metadata/schedule-0000.json')}}}
    seal(folder/'metadata/run-0000.json',run)
    source_run={'path':'Z:/missing-run-manifest.json','sha256':file_hash(folder/'metadata/run-0000.json')}
    snapshot={'schema':'diagnostic-campaign-execution-status-v1','session':session,'all_shards_complete':True,
        'clean_execution':True,'failed_attempts':[],'recovered_attempts':[],'unfinished_attempt':None,
        'completed_shards':[{'shard':0,'result':source_run}],'diagnostic_games':count,'diagnostic_boundaries':count,'unique_words':2*count}
    write_json(folder/'metadata/deep-status.json',snapshot)
    for name in a.SOURCES:
        p=folder/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(a.ROOT/name,p)
    row={'index':0,'member':'traces/shard-0000.jsonl.gz','run_metadata':'metadata/run-0000.json',
         'schedule_metadata':'metadata/schedule-0000.json','source_run':source_run,
         'games':count,'boundaries':count,'unique_words':2*count,**encoded}
    payload={'schema':'diagnostic-trace-archive-v1','format_id':a.REGULATION.doubles_format,'codec':a.specification()['codec'],
        'session':session,'build':build,'entries':[row],'games':count,'boundaries':count,'unique_words':2*count,
        'plain_bytes':encoded['plain_bytes'],'compressed_bytes':encoded['compressed_bytes'],
        'compressed_fraction':encoded['compressed_bytes']/encoded['plain_bytes'],
        'originals_retained':True,'new_comparison_games':0,'post_review_sample_credit':0,'complete_supported_domain_contract':False,
        'admission_campaign_allowed':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,
        'artifacts':{p.relative_to(folder).as_posix():{'path':'Z:/missing-alias/'+p.name,'sha256':file_hash(p)} for p in folder.rglob('*') if p.is_file()}}
    seal(folder/'run-manifest.json',payload)
    return folder/'run-manifest.json'

def test_gzip_header_deterministic_and_decoded_bytes_exact(tmp_path):
    source=tmp_path/'source';raw=b'actual protocol bytes\r\n'+b'Pokemon'*900;source.write_bytes(raw)
    p,q=tmp_path/'one.gz',tmp_path/'two.gz'
    x=a.encode_file(source,p,file_hash(source));y=a.encode_file(source,q,file_hash(source))
    assert p.read_bytes()==q.read_bytes() and gzip.decompress(p.read_bytes())==raw
    assert p.read_bytes()[4:8]==b'\0'*4 and not p.read_bytes()[3]&8
    assert a.verify_member(p,x)==len(raw) and x['plain_sha256']==y['plain_sha256']

def test_source_drift_rejects_without_overwriting_archive_file(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'reference');out=tmp_path/'member.gz'
    with pytest.raises(ValueError,match='Source trace changed'):a.encode_file(source,out,'0'*64)
    before=out.read_bytes()
    with pytest.raises(FileExistsError):a.encode_file(source,out,file_hash(source))
    assert out.read_bytes()==before

@pytest.mark.parametrize('declared',[0,-1,True,17179869185])
def test_invalid_expansion_declarations_reject_before_decode(declared,tmp_path):
    p=tmp_path/'trace.gz';p.write_bytes(b'not-gzip')
    with pytest.raises(ValueError,match='declared trace length'):a.verify_member(p,{'plain_bytes':declared})

def test_expansion_exceeding_declaration_is_bounded(tmp_path):
    source=tmp_path/'source';source.write_bytes(b'x'*100000);p=tmp_path/'trace.gz'
    row=a.encode_file(source,p,file_hash(source));row['plain_bytes']=100
    with pytest.raises(ValueError,match='exceeds declared'):a.verify_member(p,row)

@pytest.mark.parametrize('kind',['encoded-hash','decoded-hash','truncated','crc'])
def test_corruption_rejects_even_with_fresh_compressed_metadata(kind,tmp_path):
    source=tmp_path/'source';source.write_bytes(b'reference'*1000);p=tmp_path/'trace.gz'
    row=a.encode_file(source,p,file_hash(source))
    if kind=='encoded-hash':row['compressed_sha256']='0'*64
    elif kind=='decoded-hash':row['plain_sha256']='0'*64
    else:
        data=p.read_bytes()
        p.write_bytes(data[:-5] if kind=='truncated' else data[:-8]+bytes([data[-8]^1])+data[-7:])
        row.update(compressed_bytes=p.stat().st_size,compressed_sha256=file_hash(p))
    with pytest.raises(ValueError):a.verify_member(p,row)

def test_archive_verification_never_needs_original_paths(tmp_path):
    p=fixture(tmp_path/'archive');m=a.verify_archive(p,file_hash(p))
    assert m['games']==1 and list(a.games(p))==[game()]
    assert m['new_comparison_games']==m['admission_games']==0
    with pytest.raises(ValueError,match='expected seal'):a.verify_archive(p,'0'*64)

def test_relocated_archive_uses_new_owned_paths_and_detects_local_corruption(tmp_path):
    p=fixture(tmp_path/'archive');copy=tmp_path/'relocated';shutil.copytree(p.parent,copy)
    assert list(a.games(copy/'run-manifest.json'))==[game()]
    (copy/'traces/shard-0000.jsonl.gz').write_bytes(b'changed')
    with pytest.raises(ValueError):a.verify_archive(copy/'run-manifest.json')
    assert a.verify_archive(p)['games']==1

@pytest.mark.parametrize('name',['../outside','/absolute','C:/outside','nested\\outside','./metadata','a//b'])
def test_external_archive_keys_reject(name,tmp_path):
    with pytest.raises(ValueError,match='relative archive key'):a.relative_file(tmp_path,name)

@pytest.mark.parametrize('kind',['extra','missing','source-code','run-metadata','schedule-metadata','header'])
def test_owned_inventory_and_metadata_hashes_are_complete(kind,tmp_path):
    p=fixture(tmp_path/'archive')
    if kind=='extra':(p.parent/'unexpected').write_bytes(b'x')
    elif kind=='missing':(p.parent/'traces/shard-0000.jsonl.gz').unlink()
    elif kind=='source-code':(p.parent/'source'/a.SOURCES[0]).write_bytes(b'changed')
    elif kind=='run-metadata':(p.parent/'metadata/run-0000.json').write_bytes(b'changed')
    elif kind=='schedule-metadata':(p.parent/'metadata/schedule-0000.json').write_bytes(b'changed')
    else:
        m=json.loads(p.read_text());m['games']+=1;p.write_text(json.dumps(m))
    with pytest.raises(ValueError):a.verify_archive(p)

@pytest.mark.parametrize('key,value',[('new_comparison_games',1),('post_review_sample_credit',1),
    ('admission_campaign_allowed',True),('complete_supported_domain_contract',True),('admission_games',1),
    ('native_training_teams_admitted',1),('codec',{'name':'pickle'}),('compressed_fraction',1.)])
def test_resealed_header_cannot_change_credit_or_storage_contract(key,value,tmp_path):
    p=fixture(tmp_path/'archive');m=json.loads(p.read_text());m.pop('manifest_sha256');m[key]=value;seal(p,m)
    with pytest.raises(ValueError):a.verify_archive(p)

def test_resealed_source_run_still_must_match_copied_execution_snapshot(tmp_path):
    p=fixture(tmp_path/'archive');q=p.parent/'metadata/run-0000.json';run=json.loads(q.read_text());run.pop('manifest_sha256');run['note']='changed';seal(q,run)
    m=json.loads(p.read_text());m.pop('manifest_sha256');m['entries'][0]['source_run']['sha256']=file_hash(q)
    m['artifacts']['metadata/run-0000.json']['sha256']=file_hash(q);seal(p,m)
    with pytest.raises(ValueError,match='completed-shard identity'):a.verify_archive(p)

@pytest.mark.parametrize('kind',['wrong-id','incomplete','missing','extra','truncated-line','boundary-total','word-total'])
def test_record_stream_checks_survive_byte_valid_but_inconsistent_source_fixture(kind,tmp_path):
    records=[game()];expected=['g-0'];raw=None
    if kind=='wrong-id':records[0]['id']='other'
    elif kind=='incomplete':records[0]['complete']=False
    elif kind=='missing':expected=['g-0','g-1']
    elif kind=='extra':records.append(game(1))
    elif kind=='truncated-line':raw=json.dumps(records[0]).encode()
    elif kind=='boundary-total':records[0]['boundaries'].append(copy.deepcopy(records[0]['boundaries'][0]))
    else:records[0]['boundaries'][0]['gen5']['post_entry_words'].append(30)
    p=fixture(tmp_path/'archive',records,expected,raw)
    a.verify_archive(p)  # byte integrity alone is explicitly not record validation
    with pytest.raises(ValueError):list(a.games(p))

def test_game_size_limit_is_checked_without_allocating_unbounded_line(tmp_path,monkeypatch):
    p=fixture(tmp_path/'archive');old=a.specification();monkeypatch.setattr(a,'specification',lambda:{**old,'maximum_game_bytes':32})
    with pytest.raises(ValueError,match='Oversized'):list(a.games(p))

def test_partial_consumer_does_not_skip_upfront_integrity_check_of_tail(tmp_path):
    p=fixture(tmp_path/'archive',records=[game(0),game(1)])
    member=p.parent/'traces/shard-0000.jsonl.gz';member.write_bytes(member.read_bytes()[:-4])
    iterator=a.games(p)
    with pytest.raises(ValueError):next(iterator)

def test_storage_integrity_never_admits_training(tmp_path):
    p=fixture(tmp_path/'archive')
    with pytest.raises(ValueError,match='never authorizes'):a.admission_preflight(p)

def test_native_archive_rejects_unknown_build_before_following_its_path(monkeypatch):
    from scripts import benchmark_selfplay_trace_archive as native
    monkeypatch.setattr(native,'file_hash',lambda path:pytest.fail('Unapproved build path must not be opened'))
    with pytest.raises(ValueError,match='pinned diagnostic native build'):
        native.preflight_native_archive({'build':{'path':'Z:/unapproved-native.json','sha256':'0'*64}})

def test_native_archive_rejects_wrong_bytes_before_manifest_or_library_loading(tmp_path,monkeypatch):
    from scripts import benchmark_selfplay_trace_archive as native
    expected=native.driver_specification()['foundation_build_sha256'];p=tmp_path/'wrong-build';p.write_bytes(b'other build')
    monkeypatch.setattr(native,'verify_manifest',lambda p:pytest.fail('Wrong build must not be interpreted or loaded'))
    with pytest.raises(ValueError,match='differ from approved'):
        native.preflight_native_archive({'build':{'path':str(p),'sha256':expected}})

def test_native_archive_ignores_extraneous_untrusted_source_paths(tmp_path,monkeypatch):
    from scripts import benchmark_selfplay_trace_archive as native
    monkeypatch.setattr(native,'ROOT',tmp_path)
    p=tmp_path/'known.py';p.write_bytes(b'known source');sha=file_hash(p)
    original={'artifacts':{'source/known.py':{'sha256':sha},'source/../../outside-secret':{'sha256':'0'*64}}}
    observed=[];actual_hash=native.file_hash
    def checked(path):
        observed.append(path);assert path==p;return actual_hash(path)
    monkeypatch.setattr(native,'file_hash',checked)
    result=native.pinned_sources(original,{'known.py'})
    assert set(result)=={'source/known.py'} and observed==[p]

def test_native_archive_input_seal_retains_explicit_external_archive_binding(tmp_path):
    from scripts import benchmark_selfplay_trace_archive as native
    inputs=tmp_path/'input';inputs.mkdir();external=tmp_path/'external-archive.json';external.write_text('{}')
    schedule=inputs/'schedule.json';schedule.write_text('{"games": []}')
    artifacts={'reference_archive.json':native.binding(external),'schedule.json':native.binding(schedule)}
    path=native.write_benchmark_input(inputs,{'schema':'archived-native-benchmark-input-v1','artifacts':artifacts})
    assert json.loads(path.read_text())['artifacts']==artifacts
