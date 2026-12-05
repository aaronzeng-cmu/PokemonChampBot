"""Measure native callback metadata, future-state extension, chance and actors."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import compare_state,projection
from src.doubles.selfplay.gen5 import reset
from src.doubles.selfplay.gen5 import NativeGen5Pool
from scripts.check_selfplay_gen5 import reference_actor,references
from src.doubles.selfplay.provenance import digest,file_hash,write_json


def benchmark(run_path,out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    run=verify_manifest(run_path);build_path=Path(run['build']['path'])
    if run['schema']!='native-continuous-gen5-run-v1' or run['errors'] or run['complete_diagnostic_games']<8 or file_hash(build_path)!=run['build']['sha256']:
        raise ValueError('Clean boundary campaign required')
    for name,row in run['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Campaign source changed')
    rows=json.loads(Path(run['artifacts']['schedule.json']['path']).read_text())['games']
    refs=references(Path(run['artifacts']['reference.jsonl']['path']))
    cases=[(r,ref) for r,ref in zip(rows,refs,strict=True) if r['cap'] and not r.get('patches')]
    if len(cases)!=run['complete_diagnostic_games']:raise ValueError('Unpatched complete games required')
    cases=cases[:64]
    boundaries=sum(len(ref['boundaries']) for _,ref in cases);results=[]
    with NativeGen5Pool(build_path) as pool:
        for repetition in range(4):
            hashes=[];start=time.perf_counter()
            for row,ref in cases:
                reset(pool,row)
                dependencies=pool.dependencies_trusted(0);logging=pool.logging_trusted(0)
                if dependencies!=ref['preview']['dependencies']['state'] or logging!=ref['preview']['logging']['state']:raise ValueError('Preview dependency/logging mismatch')
                hashes.append(digest({'dependencies':dependencies,'logging':logging}))
                stream=pool.stream_trusted(0)
                if stream!=ref['preview']['gen5']:raise ValueError('Preview Gen5 mismatch')
                hashes.append(digest(stream))
                chance={'startup':pool.startup_chance_trusted(0),'semantic':None}
                if chance!=ref['preview']['chance']['state']:raise ValueError('Preview chance mismatch')
                hashes.append(digest(chance))
                queue=pool.queue_trusted(0)
                if queue!=ref['preview']['queue']['state']:raise ValueError('Preview complete queue mismatch')
                hashes.append(digest({'queue_preview':queue}))
                forward=pool.forward_trusted(0)
                if forward!=ref['preview']['forward']['state']:raise ValueError('Preview forward mismatch')
                hashes.append(digest({'forward_preview':forward}))
                payload=pool.payload_trusted(0)
                if payload!=ref['preview']['payload']['state']:raise ValueError('Preview payload mismatch')
                hashes.append(digest({'payload_preview':payload}))
                constructor=pool.constructor_trusted(0)
                if constructor!=ref['preview']['constructor']['state']:raise ValueError('Preview constructor mismatch')
                hashes.append(digest({'constructor_preview':constructor}))
                preview=pool.transport_trusted(0)
                if preview!=ref['preview']['transport']['state']:raise ValueError('Preview raw request mismatch')
                hashes.append(digest({'transport_preview':preview}))
                state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
                dependencies=pool.dependencies_trusted(0);logging=pool.logging_trusted(0)
                if dependencies!=ref['initial']['dependencies']['state'] or logging!=ref['initial']['logging']['state']:raise ValueError('Entry dependency/logging mismatch')
                hashes.append(digest({'dependencies':dependencies,'logging':logging}))
                stream=pool.stream_trusted(0)
                if stream!=ref['initial']['gen5']:raise ValueError('Entry Gen5 mismatch')
                hashes.append(digest(stream))
                chance={'startup':pool.startup_chance_trusted(0),'semantic':pool.semantic_chance_trusted(0)}
                if chance!=ref['initial']['chance']['state']:raise ValueError('Entry chance mismatch')
                hashes.append(digest(chance))
                queue=pool.queue_trusted(0)
                if queue!=ref['initial']['queue']['state']:raise ValueError('Entry complete queue mismatch')
                hashes.append(digest({'queue':queue}))
                forward=pool.forward_trusted(0)
                if forward!=ref['initial']['forward']['state']:raise ValueError('Entry forward mismatch')
                hashes.append(digest({'forward':forward}))
                payload=pool.payload_trusted(0)
                if payload!=ref['initial']['payload']['state']:raise ValueError('Entry payload mismatch')
                hashes.append(digest({'payload':payload}))
                constructor=pool.constructor_trusted(0)
                if constructor!=ref['initial']['constructor']['state']:raise ValueError('Entry constructor mismatch')
                hashes.append(digest({'constructor':constructor}))
                transport=pool.transport_trusted(0)
                if transport!=ref['initial']['transport']['state']:raise ValueError('Entry raw request mismatch')
                hashes.append(digest({'transport':transport}))
                control=pool.control_trusted(0)
                if control!=ref['initial']['control']['state']:raise ValueError('Entry control mismatch')
                hashes.append(digest({'control':control}))
                retention=pool.retention_trusted(0)
                if retention!=ref['initial']['retention']:raise ValueError('Entry retention mismatch')
                callbacks=pool.callbacks_trusted(0);future=pool.future_trusted(0)
                if callbacks!=ref['initial']['callbacks'] or future!=ref['initial']['future']:raise ValueError('Entry metadata benchmark mismatch')
                hashes.append(digest({'callbacks':callbacks,'future':future}))
                for side in range(2):
                    view=pool.preview_view(0,side);actor=pool.preview_actor(0,side).as_json()
                    if view!=ref['initial']['views'][side] or actor!=reference_actor(ref['initial']['actors'][side]):raise ValueError('Entry benchmark mismatch')
                    hashes.append(digest({'view':view,'actor':actor}))
                for step in ref['boundaries']:
                    state=pool.step_diagnostic(0,step['choices'],state['core']['roster']['revision'])
                    if compare_state(projection(state,pool.ids['moves']['struggle']),step['state']) is not None:raise ValueError('Trusted projection mismatch')
                    components=[pool.side_components(0,side) for side in range(2)]
                    if components!=step['components'] or pool.rewards_diagnostic(0)!=step['rewards']:raise ValueError('Component benchmark mismatch')
                    dependencies=pool.dependencies_trusted(0);logging=pool.logging_trusted(0)
                    if dependencies!=step['dependencies']['state'] or logging!=step['logging']['state']:raise ValueError('Boundary dependency/logging mismatch')
                    hashes.append(digest({'dependencies':dependencies,'logging':logging}))
                    stream=pool.stream_trusted(0)
                    if stream!=step['gen5']:raise ValueError('Boundary Gen5 mismatch')
                    hashes.append(digest(stream))
                    chance={'startup':pool.startup_chance_trusted(0),'semantic':pool.semantic_chance_trusted(0)}
                    if chance!=step['chance']['state']:raise ValueError('Boundary chance mismatch')
                    hashes.append(digest(chance))
                    queue=pool.queue_trusted(0)
                    if queue!=step['queue']['state']:raise ValueError('Boundary complete queue mismatch')
                    hashes.append(digest({'queue':queue}))
                    forward=pool.forward_trusted(0)
                    if forward!=step['forward']['state']:raise ValueError('Boundary forward mismatch')
                    hashes.append(digest({'forward':forward}))
                    payload=pool.payload_trusted(0)
                    if payload!=step['payload']['state']:raise ValueError('Boundary payload mismatch')
                    hashes.append(digest({'payload':payload}))
                    constructor=pool.constructor_trusted(0)
                    if constructor!=step['constructor']['state']:raise ValueError('Boundary constructor mismatch')
                    hashes.append(digest({'constructor':constructor}))
                    transport=pool.transport_trusted(0)
                    if transport!=step['transport']['state']:raise ValueError('Boundary raw request mismatch')
                    hashes.append(digest({'transport':transport}))
                    control=pool.control_trusted(0)
                    if control!=step['control']['state']:raise ValueError('Boundary control mismatch')
                    hashes.append(digest({'control':control}))
                    retention=pool.retention_trusted(0)
                    if retention!=step['retention']:raise ValueError('Retention mismatch')
                    callbacks=pool.callbacks_trusted(0)
                    if callbacks!=step['callbacks']:raise ValueError('Callback metadata benchmark mismatch')
                    future=pool.future_trusted(0);trace=pool.future_trusted(0,2)
                    if future!=step['future'] or trace!=[{k:t[k] for k in ('channel','occurrence','word')} for t in step['trace'] if 'channel' in t]:raise ValueError('Future/chance benchmark mismatch')
                    journals=[pool.public_journal(0,side) for side in range(2)]
                    if journals!=step['journals']:raise ValueError('Journal benchmark mismatch')
                    views=[pool.preview_view(0,side) for side in range(2)]
                    actors=[pool.preview_actor(0,side).as_json() for side in range(2)]
                    if views!=step['views'] or actors!=[reference_actor(a) for a in step['actors']]:raise ValueError('Full actor benchmark mismatch')
                    hashes.append(digest({'views':views,'actors':actors,'components':components,'journals':journals,'future':future,'trace':trace,'callbacks':callbacks,'retention':retention}))
            sequence=digest(hashes);seconds=time.perf_counter()-start
            if results and sequence!=results[0]['sequence_sha256']:raise ValueError('Benchmark sequence changed')
            if repetition:results.append({'repetition':repetition-1,'seconds':seconds,'diagnostic_games_per_second':len(cases)/seconds,
                'boundaries_per_second':boundaries/seconds,'sequence_sha256':sequence})
    out.mkdir(parents=True);source=out/'benchmark_selfplay_gen5.py';shutil.copyfile(Path(__file__),source)
    payload={'schema':'native-continuous-gen5-benchmark-v1','campaign':{'path':str(run_path.resolve()),'sha256':file_hash(run_path)},
        'games_per_repetition':len(cases),'boundaries_per_repetition':boundaries,'warmup_repetitions':1,'results':results,
        'median_diagnostic_games_per_second':statistics.median(r['diagnostic_games_per_second'] for r in results),
        'median_boundaries_per_second':statistics.median(r['boundaries_per_second'] for r in results),
        'included':'Original set encoding and constructor RNG, native ordered preview selection/entry, complete DTO and native actors for both sides at entry and every later boundary, one native execution per boundary, continuous Gen5 full word-prefix/cursor/position export and equality/hashing, complete startup transitions and semantic chance roles/ranges/results with equality/hashing, complete selected static fingerprint and full raw protocol/cursor equality/hashing, complete typed pending queue/full Move equality/hashing, forward owner/static table/stage projection and equality/hashing, supported set/move/effect payload projection and equality/hashing, constructor/dynamic primitive projection and equality/hashing, complete raw requests/static identities and equality/hashing, native control projection and equality/hashing, retention projection and native invariants, callback/effect/queue metadata, canonical extension and ordered post-entry chance, trusted projection, both side components and complete public journal prefixes, JSON/NumPy transfer, reference equality, rewards and sequence hashing',
        'excluded':'Source-argument certification and reference-side dependency/cache/descriptor guards, raw logging/bound audits and full queue/Move ownership/descriptor/prototype/callback guards and forward/dispatcher/descriptor guards and payload/constructor/transport/control/omission guards and move-cursor audit, build/load/reference generation/file I/O, complete raw debug state, snapshots, independent Python encoder, policy inference; no matched complete-actor speedup or playing-strength claim',
        'hardware':{'python':sys.version,'interpreter':sys.executable,'os':platform.platform(),'logical_cpus':os.cpu_count(),
            'execution':'Sequential CPU, no inference/GPU or affinity pinning; detailed hardware not freshly queried'},
        'native_training_teams_admitted':0,'strength':'unmeasured','artifacts':{'source':{'path':str(source),'sha256':file_hash(source)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();benchmark(a.run,a.out)
