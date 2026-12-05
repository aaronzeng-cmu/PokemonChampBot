"""Repeated complete diagnostic-game throughput; no actor/inference speed claim."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import projection,compare_state,sorted_menus,difference
from src.doubles.selfplay.battle import NativeBattlePool
from src.doubles.selfplay.provenance import digest,file_hash,write_json


def benchmark(run_path,out):
    run=verify_manifest(run_path);build_path=Path(run['build']['path'])
    if file_hash(build_path)!=run['build']['sha256'] or run['mismatches'] or run['domain_exits'] or run['native_compared_complete_games']!=run['games_scheduled']: raise ValueError('Clean complete campaign required')
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'): raise ValueError('Fresh workspace tmp output required')
    out.mkdir(parents=True)
    rows=json.loads(Path(run['artifacts']['schedule.json']['path']).read_text())['games']
    refs=json.loads(Path(run['artifacts']['reference.json']['path']).read_text());results=[]
    with NativeBattlePool(build_path,width=2) as pool:
        for rep in range(3):
            hashes=[];start=time.perf_counter()
            for row,ref in zip(rows,refs):
                state=pool.reset_diagnostic(0,row['bring'],row['seed'],row['teams'],row['permutations'])
                for patch in row.get('patches',[]): pool.patch_diagnostic(0,**patch)
                state=pool.state_trusted(0)
                if compare_state(projection(state,pool.ids['moves']['struggle']),ref['initial']['state']): raise ValueError('Initial mismatch')
                for boundary in ref['boundaries']:
                    menus=pool.menus_diagnostic(0)
                    snap=pool.snapshot_trusted(0)
                    state=pool.step_diagnostic(0,boundary['choices'],state['core']['roster']['revision'])
                    pool.restore_trusted(1,snap);pool.free_snapshot(snap)
                    twin=pool.step_diagnostic(1,boundary['choices'],state['core']['roster']['revision']-1)
                    if twin!=state or compare_state(projection(state,pool.ids['moves']['struggle']),boundary['state']): raise ValueError('Continuation mismatch')
                    if difference(sorted_menus(pool.menus_diagnostic(0)),sorted_menus(boundary['menus'])): raise ValueError('Menu mismatch')
                    if pool.rewards_diagnostic(0)!=boundary['rewards'] or pool.rewards_diagnostic(1)!=boundary['rewards']: raise ValueError('Reward mismatch')
                    if pool.rewards_diagnostic(0)!=[0,0]: raise ValueError('Reward redelivered')
                hashes.append(digest({'state':pool.state_trusted(0),'history':pool.history_trusted(0)}))
            seconds=time.perf_counter()-start;sequence=digest(hashes)
            if sequence!=run['native_sequence_sha256']: raise ValueError('Campaign sequence mismatch')
            results.append({'repetition':rep,'seconds':seconds,'games_per_second':len(rows)/seconds,'boundaries_per_second':run['checked_boundaries']/seconds,'sequence_sha256':sequence})
    source=out/'benchmark_selfplay_battle.py';shutil.copyfile(Path(__file__),source)
    payload={'schema':'native-lifecycle-benchmark-v1','campaign':{'path':str(run_path.resolve()),'sha256':file_hash(run_path)},
             'results':results,'median_games_per_second':statistics.median(r['games_per_second'] for r in results),
             'median_boundaries_per_second':statistics.median(r['boundaries_per_second'] for r in results),
             'included':'Reset, original-set encoding, trusted state encoding, semantic menus, two native executions per boundary, clone/restore/free, exact diagnostic comparison, reward checks, terminal history hashing',
             'excluded':'Build/DLL load, reference generation, file I/O, full public actor/journal encoding, policy inference; no matched general-actor speedup ratio',
             'native_training_teams_admitted':0,'strength':'unmeasured',
             'artifacts':{'source':{'path':str(source),'sha256':file_hash(source)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});print(json.dumps(payload))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();benchmark(a.run,a.out)
