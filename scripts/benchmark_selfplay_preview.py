"""Measure full preview encoding/selection verification; no game speed claim."""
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
from scripts.check_selfplay_preview import entry,reset
from src.doubles.selfplay.preview import NativePreviewPool
from src.doubles.selfplay.provenance import digest,file_hash,write_json


def benchmark(run_path,out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    run=verify_manifest(run_path);build_path=Path(run['build']['path'])
    if run['schema']!='native-preview-run-v1' or run['errors'] or run['complete_diagnostic_games']<8 or file_hash(build_path)!=run['build']['sha256']:raise ValueError('Clean preview campaign required')
    for name,row in run['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Current campaign source changed')
    rows=json.loads(Path(run['artifacts']['schedule.json']['path']).read_text())['previews']
    refs=json.loads(Path(run['artifacts']['preview-reference.json']['path']).read_text())
    expected=digest([{'views':r['views'],'actors':r['actors'],'entry':r['selections'][0]['entry']} for r in refs])
    results=[]
    with NativePreviewPool(build_path) as pool:
        for rep in range(4):
            outputs=[];start=time.perf_counter()
            for row,ref in zip(rows,refs,strict=True):
                reset(pool,row)
                views=[pool.preview_view(0,s) for s in range(2)];actors=[pool.preview_actor(0,s).as_json() for s in range(2)]
                state=pool.submit_preview_diagnostic(0,row['selections'][0],0)
                output={'views':views,'actors':actors,'entry':entry(state)}
                if output!={'views':ref['views'],'actors':ref['actors'],'entry':ref['selections'][0]['entry']}:raise ValueError('Preview benchmark mismatch')
                outputs.append(output)
            sequence=digest(outputs);seconds=time.perf_counter()-start
            if sequence!=expected:raise ValueError('Preview sequence differs')
            if rep:results.append({'repetition':rep-1,'seconds':seconds,'previews_per_second':len(rows)/seconds,
                'side_preview_decisions_per_second':2*len(rows)/seconds,'sequence_sha256':sequence})
    out.mkdir(parents=True);source=out/'benchmark_selfplay_preview.py';shutil.copyfile(Path(__file__),source)
    payload={'schema':'native-preview-benchmark-v1','campaign':{'path':str(run_path.resolve()),'sha256':file_hash(run_path)},
        'previews_per_repetition':len(rows),'warmup_repetitions':1,'results':results,
        'median_previews_per_second':statistics.median(r['previews_per_second'] for r in results),
        'median_side_preview_decisions_per_second':statistics.median(r['side_preview_decisions_per_second'] for r in results),
        'included':'Original set encoding, native reset + constructor RNG, full P2 preview DTO and independent native general-doubles-v2 actors for both sides, JSON/NumPy/list transfer, all 360 orders, atomic preview selection + entry, trusted state transfer/projection, reference comparison, sequence hashing',
        'excluded':'Build/DLL load, reference generation, file I/O, snapshots, complete battle actors/journals, policy inference, post-preview play; no matched general-game speedup ratio',
        'hardware':{'python':sys.version,'interpreter':sys.executable,'os':platform.platform(),'logical_cpus':os.cpu_count(),
                    'execution':'Sequential CPU calls, no inference/GPU, no affinity pinning; detailed hardware is not freshly queried'},
        'native_training_teams_admitted':0,'strength':'unmeasured',
        'artifacts':{'source':{'path':str(source),'sha256':file_hash(source)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();benchmark(a.run,a.out)
