"""Lossless diagnostic trace archives, independent of original trace locations.

Only relative archive keys are opened by the verifier. Copied source manifests
retain original paths as provenance; those paths are never followed here.
Native execution still requires the original pinned build and runtime sources.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path,PurePosixPath
import platform
import shutil
import statistics
import sys
import time
import zlib

from config.regulation import REGULATION
from .campaign_preparation import binding,fresh_output
from .closed_driver import strict_json
from .provenance import digest,file_hash,write_json

ROOT=Path(__file__).resolve().parents[3]
SOURCES=('src/doubles/selfplay/trace_archive.py','config/selfplay/trace_archive.json',
         'scripts/archive_selfplay_campaign.py','scripts/check_selfplay_archive_statistics.py',
         'scripts/benchmark_selfplay_trace_archive.py')


def specification():
    d=strict_json(ROOT/'config/selfplay/trace_archive.json')
    if (d['schema']!='diagnostic-trace-archive-policy-v1'
            or d['codec']!={'name':'gzip','level':6,'mtime':0,'filename':''}
            or d['chunk_bytes']!=1048576 or d['maximum_member_plain_bytes']!=17179869184
            or d['maximum_game_bytes']!=536870912 or d['maximum_members']!=10000
            or d['originals_retained'] is not True or d['new_comparison_games']!=0
            or d['admission_campaign_allowed'] is not False or d['admission'] is not False):
        raise ValueError('Diagnostic archive policy drift')
    return d


def relative_file(folder,name):
    if (type(name) is not str or not name or '\\' in name or ':' in name
            or PurePosixPath(name).is_absolute() or any(p in ('.','..','') for p in name.split('/'))):
        raise ValueError('Safe relative archive key required')
    p=(folder/name).resolve()
    if not p.is_relative_to(folder.resolve()) or not p.is_file():
        raise ValueError('Archive member missing or outside archive')
    return p


def envelope(path):
    m=strict_json(path)
    if digest({k:v for k,v in m.items() if k!='manifest_sha256'})!=m.get('manifest_sha256'):
        raise ValueError('Archive/source envelope changed')
    return m


def encode_file(source,target,expected_sha256,policy=None):
    d=specification() if policy is None else policy
    plain_hash=hashlib.sha256();size=0;start=time.perf_counter()
    with source.open('rb') as reader,target.open('xb') as writer:
        with gzip.GzipFile(filename='',fileobj=writer,mode='wb',compresslevel=6,mtime=0) as encoded:
            for chunk in iter(lambda:reader.read(d['chunk_bytes']),b''):
                size+=len(chunk)
                if size>d['maximum_member_plain_bytes']:raise ValueError('Trace exceeds archive member limit')
                plain_hash.update(chunk);encoded.write(chunk)
    if not size or plain_hash.hexdigest()!=expected_sha256:
        raise ValueError('Source trace changed during archive creation')
    return {'plain_bytes':size,'plain_sha256':plain_hash.hexdigest(),
            'compressed_bytes':target.stat().st_size,'compressed_sha256':file_hash(target),
            'encode_seconds':time.perf_counter()-start}


def verify_member(path,row,policy=None):
    d=specification() if policy is None else policy
    n=row['plain_bytes']
    if type(n) is not int or not 0<n<=d['maximum_member_plain_bytes']:
        raise ValueError('Invalid/oversized declared trace length')
    if type(row['compressed_bytes']) is not int or row['compressed_bytes']<=0:
        raise ValueError('Invalid compressed trace length')
    if path.stat().st_size!=row['compressed_bytes'] or file_hash(path)!=row['compressed_sha256']:
        raise ValueError('Compressed trace changed')
    actual=0;h=hashlib.sha256()
    try:
        with gzip.open(path,'rb') as stream:
            while True:
                # At most one byte beyond the declaration is needed to reject it.
                chunk=stream.read(min(d['chunk_bytes'],n-actual+1))
                if not chunk:break
                actual+=len(chunk)
                if actual>n:raise ValueError('Expanded trace exceeds declared length')
                h.update(chunk)
    except (OSError,EOFError,zlib.error) as exc:
        raise ValueError('Truncated/corrupt gzip member') from exc
    if actual!=n or h.hexdigest()!=row['plain_sha256']:
        raise ValueError('Decoded trace is not byte-identical to the sealed source')
    return actual


def create(session,out):
    from .campaign_execution import status,read_header
    from scripts.audit_selfplay_admission import verify_manifest
    out=fresh_output(out);s=status(session);header,catalog=read_header(session);d=specification()
    if not s['all_shards_complete'] or not s['clean_execution']:
        raise ValueError('Clean complete diagnostic execution required')
    if not 1<=len(catalog)<=d['maximum_members']:raise ValueError('Bounded archive member count required')
    hashes={n:file_hash(ROOT/n) for n in SOURCES};out.mkdir();(out/'traces').mkdir();(out/'metadata').mkdir()
    rows=[]
    for index,item in enumerate(s['completed_shards']):
        source_manifest=Path(item['result']['path']);m=verify_manifest(source_manifest)
        if m['build']!=header['build']:raise ValueError('Archive mixed native builds')
        schedule=Path(m['artifacts']['schedule.json']['path'])
        if strict_json(schedule)['games']!=strict_json(Path(catalog[index]['schedule']['path']))['games']:
            raise ValueError('Archive shard order/rows changed')
        ref=Path(m['artifacts']['reference.jsonl']['path'])
        if ref.stat().st_size>d['maximum_member_plain_bytes']:raise ValueError('Source trace exceeds archive limit')
        run_name=f'metadata/run-{index:04d}.json';schedule_name=f'metadata/schedule-{index:04d}.json';member=f'traces/shard-{index:04d}.jsonl.gz'
        shutil.copyfile(source_manifest,out/run_name);shutil.copyfile(schedule,out/schedule_name)
        encoded=encode_file(ref,out/member,m['artifacts']['reference.jsonl']['sha256'],d)
        rows.append({'index':index,'member':member,'run_metadata':run_name,'schedule_metadata':schedule_name,
                     'source_run':binding(source_manifest),'games':m['complete_diagnostic_games'],
                     'boundaries':m['projected_boundaries'],'unique_words':m['unique_post_entry_words'],**encoded})
    write_json(out/'metadata/deep-status.json',s)
    for n in SOURCES:
        if file_hash(ROOT/n)!=hashes[n]:raise ValueError('Archive implementation changed during encoding')
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    total=sum(r['plain_bytes'] for r in rows);compressed=sum(r['compressed_bytes'] for r in rows)
    payload={'schema':'diagnostic-trace-archive-v1','format_id':REGULATION.doubles_format,
        'origin':'Lossless storage of previously validated diagnostic traces; no new simulator observations',
        'session':binding(session),'build':header['build'],'codec':d['codec'],'entries':rows,
        'games':s['diagnostic_games'],'boundaries':s['diagnostic_boundaries'],'unique_words':s['unique_words'],
        'plain_bytes':total,'compressed_bytes':compressed,'compressed_fraction':compressed/total,
        'runtime':{'python':sys.version,'zlib':zlib.ZLIB_RUNTIME_VERSION,'os':platform.platform()},
        'originals_retained':True,'new_comparison_games':0,'post_review_sample_credit':0,
        'complete_supported_domain_contract':False,'admission_campaign_allowed':False,
        'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured',
        'artifacts':{p.relative_to(out).as_posix():binding(p) for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)})
    verify_archive(out/'run-manifest.json')
    return out/'run-manifest.json'


def metadata(path,expected_sha256=None):
    """Verify only archive-owned files and copied source metadata, at any location."""
    path=path.resolve();folder=path.parent;d=specification()
    if expected_sha256 is not None and file_hash(path)!=expected_sha256:raise ValueError('Archive file hash differs from expected seal')
    m=envelope(path)
    if (m['schema']!='diagnostic-trace-archive-v1' or m['format_id']!=REGULATION.doubles_format
            or m['codec']!=d['codec'] or m['originals_retained'] is not True
            or any(m[k]!=0 for k in ('new_comparison_games','post_review_sample_credit',
                'native_training_teams_admitted','admission_games','admission_boundaries'))
            or m['complete_supported_domain_contract'] is not False or m['admission_campaign_allowed'] is not False
            or type(m['entries']) is not list or not 1<=len(m['entries'])<=d['maximum_members']):
        raise ValueError('Unsupported/promoted diagnostic archive')
    actual={p.relative_to(folder).as_posix() for p in folder.rglob('*') if p.is_file()}
    if actual!=set(m['artifacts'])|{'run-manifest.json'}:raise ValueError('Added/missing archive files')
    if any('source/'+name not in m['artifacts'] for name in SOURCES):raise ValueError('Archive implementation provenance missing')
    for name,row in m['artifacts'].items():
        # Ignore the historical absolute path; the relative key owns the location.
        if file_hash(relative_file(folder,name))!=row['sha256']:raise ValueError('Archive artifact changed')
    snapshot=strict_json(relative_file(folder,'metadata/deep-status.json'))
    if (snapshot['schema']!='diagnostic-campaign-execution-status-v1'
            or snapshot['session']!=m['session'] or not snapshot['all_shards_complete']
            or not snapshot['clean_execution'] or snapshot['failed_attempts'] or snapshot['recovered_attempts']
            or snapshot['unfinished_attempt'] is not None or len(snapshot['completed_shards'])!=len(m['entries'])):
        raise ValueError('Archive execution-status binding changed')
    ids=[];totals={'games':0,'boundaries':0,'unique_words':0,'plain_bytes':0,'compressed_bytes':0}
    for index,row in enumerate(m['entries']):
        if (type(row['index']) is not int or row['index']!=index
                or row['member']!=f'traces/shard-{index:04d}.jsonl.gz'
                or row['run_metadata']!=f'metadata/run-{index:04d}.json'
                or row['schedule_metadata']!=f'metadata/schedule-{index:04d}.json'):
            raise ValueError('Archive member order/identity changed')
        completed=snapshot['completed_shards'][index]
        if completed['shard']!=index or completed['result']!=row['source_run']:
            raise ValueError('Archive lost its exact completed-shard identity')
        original=relative_file(folder,row['run_metadata']);run=envelope(original)
        schedule_path=relative_file(folder,row['schedule_metadata']);schedule=strict_json(schedule_path)
        if (file_hash(original)!=row['source_run']['sha256'] or run['schema']!='native-continuous-gen5-run-v1'
                or run['errors'] or run['build']!=m['build'] or run['native_training_teams_admitted']
                or row['plain_sha256']!=run['artifacts']['reference.jsonl']['sha256']
                or file_hash(schedule_path)!=run['artifacts']['schedule.json']['sha256']
                or row['games']!=run['complete_diagnostic_games'] or row['games']!=len(schedule['games'])
                or row['boundaries']!=run['projected_boundaries'] or row['unique_words']!=run['unique_post_entry_words']):
            raise ValueError('Archive/source run binding changed')
        if m['artifacts'][row['member']]['sha256']!=row['compressed_sha256']:raise ValueError('Archive member binding changed')
        ids.extend(r['id'] for r in schedule['games'])
        for key in totals:
            if type(row[key]) is not int or row[key]<=0:raise ValueError('Invalid archive count')
            totals[key]+=row[key]
    if len(ids)!=len(set(ids)) or any(m[k]!=v for k,v in totals.items()):raise ValueError('Duplicated games or archive totals drift')
    if (snapshot['diagnostic_games'],snapshot['diagnostic_boundaries'],snapshot['unique_words'])!=(m['games'],m['boundaries'],m['unique_words']):
        raise ValueError('Archive execution totals changed')
    if m['compressed_fraction']!=m['compressed_bytes']/m['plain_bytes']:raise ValueError('Compression accounting changed')
    return m


def verify_archive(path,expected_sha256=None):
    m=metadata(path,expected_sha256);d=specification()
    for row in m['entries']:verify_member(relative_file(path.parent,row['member']),row,d)
    return m


def games(path,expected_sha256=None):
    """Verify all byte streams before decoding; retain at most one JSON game.

    Consumers must exhaust the iterator for record/count checks. No imports or
    executable code are loaded from the archive. A later filesystem change also
    fails its member checksum; these files are intended to stay immutable.
    """
    m=verify_archive(path,expected_sha256);d=specification()
    for row in m['entries']:
        schedule=strict_json(relative_file(path.parent,row['schedule_metadata']))['games']
        path_member=relative_file(path.parent,row['member']);index=boundaries=words=size=0;h=hashlib.sha256()
        if file_hash(path_member)!=row['compressed_sha256']:raise ValueError('Archive changed before decoding')
        try:
            with gzip.open(path_member,'rb') as stream:
                while True:
                    line=stream.readline(d['maximum_game_bytes']+1)
                    if not line:break
                    if len(line)>d['maximum_game_bytes'] or not line.endswith(b'\n'):raise ValueError('Oversized/truncated JSONL game')
                    size+=len(line)
                    if size>row['plain_bytes']:raise ValueError('Expanded trace changed while decoding')
                    h.update(line);game=json.loads(line)
                    if index>=len(schedule) or game['id']!=schedule[index]['id'] or game['complete'] is not True:
                        raise ValueError('Missing, reordered, duplicated or incomplete archived game')
                    boundaries+=len(game['boundaries'])
                    words+=len(game['boundaries'][-1]['gen5']['post_entry_words']) if game['boundaries'] else 0
                    index+=1;yield game
        except (OSError,EOFError,zlib.error) as exc:raise ValueError('Archive decode failed') from exc
        if (index!=row['games'] or boundaries!=row['boundaries'] or words!=row['unique_words']
                or size!=row['plain_bytes'] or h.hexdigest()!=row['plain_sha256']):
            raise ValueError('Archived record/byte totals changed')


def admission_preflight(path):
    verify_archive(path)
    raise ValueError('Diagnostic storage integrity never authorizes admission; independent source/gate review remains pending')


def measure(path,out):
    out=fresh_output(out);m=verify_archive(path);results=[]
    for repetition in range(4):
        start=time.perf_counter();observed=verify_archive(path);seconds=time.perf_counter()-start
        if observed!=m:raise ValueError('Archive changed during measurement')
        if repetition:results.append({'repetition':repetition-1,'seconds':seconds,
            'decoded_mib_per_second':m['plain_bytes']/2**20/seconds})
    out.mkdir()
    payload={'schema':'diagnostic-trace-archive-measurement-v1','archive':binding(path),
        'plain_bytes':m['plain_bytes'],'compressed_bytes':m['compressed_bytes'],
        'compressed_fraction':m['compressed_fraction'],'warmup_repetitions':1,'results':results,
        'median_decoded_mib_per_second':statistics.median(r['decoded_mib_per_second'] for r in results),
        'scope':'Cache-warm complete archive-owned file/hash/inventory checks plus gzip decode and original-byte SHA256; not JSON parsing, cold disk, simulator, collection or inference throughput',
        'runtime':{'python':sys.version,'zlib':zlib.ZLIB_RUNTIME_VERSION,'os':platform.platform()},
        'new_comparison_games':0,'native_training_teams_admitted':0,'admission_games':0,'strength':'unmeasured'}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)})
    return payload
