"""Matched complete-game timings, including actor tensors, transfer and inference.

Each backend runs in a fresh worker process. Frozen passing differential traces
provide identical seeds, decisions and game lengths; both real diagnostic actors
recompute and verify their choices on every boundary. No learned policy exists.
"""
from __future__ import annotations
import argparse
import gzip
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import numpy as np
import psutil

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.run_selfplay_fast import choose
from src.doubles.selfplay.fast_env import FastPool,CompactActorView
from src.doubles.selfplay.fast_oracle import FastOracle
from src.doubles.selfplay.provenance import write_json,file_hash,digest,hardware_report


def percentile(values,p):return float(np.percentile(values,p))


def actor(dto):
    return CompactActorView({k:np.asarray(v,dtype=np.int32) for k,v in dto["observation"].items()},
        dto["phase"],dto["revision"],np.asarray(dto["pairs"],dtype=np.int32).reshape((-1,2)))


def worker(build,traces,backend,policy,out):
    recipe=json.loads((ROOT/"config/selfplay/p3.json").read_text());bench=recipe["benchmark"];width=recipe["limits"]["batch_width"]
    with gzip.open(traces,"rt",encoding="utf-8") as f:
        schedule=[json.loads(line) for line in f]
    schedule=[g for g in schedule if g["reason"]=="all_brought_fainted" and g["policy"]==policy][:bench["games_per_policy"]]
    if len(schedule)!=bench["games_per_policy"]:raise ValueError("Insufficient passing terminal traces for benchmark")
    manifest=json.loads(build.read_text());dex=json.loads(Path(manifest["artifacts"]["dex.json"]["path"]).read_text())
    teams=[[s["set"] for s in dex["species"]]]*2
    rss=lambda:psutil.Process().memory_info().rss
    baseline=rss();cold_start=time.perf_counter();native=None;oracle=None
    if backend=="rust":
        native=FastPool(build,width);native.reset(0,teams,37)
    else:
        oracle=FastOracle(SimpleNamespace(build=manifest,dex=dex));oracle.batch([oracle.reset_op(0,teams,37,audit=False)])
    cold_s=time.perf_counter()-cold_start
    def memory():
        parent=psutil.Process().memory_info();child=psutil.Process(oracle.process.pid).memory_info() if oracle else None
        return {"driver_rss":parent.rss,"driver_peak_wset":getattr(parent,"peak_wset",None),
                "oracle_rss":child.rss if child else 0,"oracle_peak_wset":getattr(child,"peak_wset",None) if child else 0}
    measurements=[]
    try:
        for rep in range(bench["repetitions"]):
            start=time.perf_counter();latencies=[];inference_s=0;reset_s=0;clone_s=0;decisions=0;turns=0;boundaries=0;clones=0;view_bytes=0;mem=[]
            for offset in range(0,len(schedule),width):
                group=schedule[offset:offset+width];views={};rngs={i:random.Random(g["seed"]) for i,g in enumerate(group)}
                t=time.perf_counter()
                if native:
                    for i,g in enumerate(group):views[i]=native.reset(i,teams,g["seed"],information_mode=g["mode"])
                else:
                    results=oracle.batch([oracle.reset_op(i,teams,g["seed"],g["mode"],audit=False) for i,g in enumerate(group)])
                    views={i:[actor(v) for v in r["views"]] for i,r in enumerate(results)}
                reset_s+=time.perf_counter()-t
                for boundary in range(max(len(g["choices"]) for g in group)):
                    active=[i for i,g in enumerate(group) if boundary<len(g["choices"])];ops=[]
                    t=time.perf_counter()
                    for i in active:
                        selected=[choose(v,rngs[i],policy) for v in views[i]]
                        if selected!=group[i]["choices"][boundary]:raise AssertionError(f"Actor trajectory mismatch: {backend}, {i}, {boundary}")
                        ops.append((i,selected));decisions+=sum(c is not None for c in selected)
                    inference_s+=time.perf_counter()-t
                    if boundary==3:
                        t=time.perf_counter()
                        if native:
                            for i in active:
                                token=native.snapshot_trusted(i);native.restore_trusted(i,token);native.release_snapshot(token)
                        else:
                            tokens=oracle.batch([{"op":"snapshot_trusted","id":str(i)} for i in active])
                            oracle.batch([{"op":"restore_trusted","id":str(i),"snapshot":token,"audit":False} for i,token in zip(active,tokens)])
                        clone_s+=time.perf_counter()-t;clones+=len(active)
                    t=time.perf_counter()
                    if native:
                        results=native.step_batch(ops)
                        for (i,_),r in zip(ops,results):
                            if not r["ok"]:raise AssertionError(r)
                            views[i]=r["views"];turns+=r["completed_turns"]
                    else:
                        results=oracle.batch([{"op":"step","id":str(i),"choices":c,"audit":False} for i,c in ops])
                        for (i,_),r in zip(ops,results):views[i]=[actor(v) for v in r["views"]];turns+=r["completed_turns"]
                    latencies.append(time.perf_counter()-t);boundaries+=len(active)
                    for i in active:
                        view_bytes=max(view_bytes,sum(a.nbytes for v in views[i] for a in (*v.observation.values(),v.pairs)))
                if any(v.phase!="terminal" for vv in views.values() for v in vv):raise AssertionError("Benchmark game failed to terminate")
                mem.append(memory())
            elapsed=time.perf_counter()-start
            measurements.append({"repetition":rep,"games":len(schedule),"boundaries":boundaries,"actor_decisions":decisions,"completed_turns":turns,
                "elapsed_s":elapsed,"games_per_s":len(schedule)/elapsed,"actor_decisions_per_s":decisions/elapsed,"completed_turns_per_s":turns/elapsed,
                "step_batch_p50_ms":percentile(latencies,50)*1000,"step_batch_p95_ms":percentile(latencies,95)*1000,
                "reset_s":reset_s,"inference_s":inference_s,"clone_restore_s":clone_s,"clone_restores":clones,
                "max_two_actor_tensor_bytes":view_bytes,"memory_samples":mem})
            print(json.dumps({"backend":backend,"policy":policy,"repetition":rep,"elapsed_s":elapsed}),flush=True)
        payload={"schema":"p3-benchmark-worker-v1","backend":backend,"policy":policy,"cold_init_first_reset_s":cold_s,
            "baseline_driver_rss":baseline,"measurements":measurements,"threads":1,"batch_width":width,"schedule_sha256":digest(schedule),
            "traces_sha256":file_hash(traces),"build_sha256":file_hash(build),"argv":sys.argv,
            "notes":"Full terminal games; persistent complete numeric history; legal masks; NumPy projection and transfer; live diagnostic actor inference; resets; one clone/restore per game. No audit canonical-state serialization in timed steps. No learned-policy estimate."}
        write_json(out,payload|{"manifest_sha256":digest(payload)})
    finally:
        if native:native.close()
        if oracle:oracle.close()


def benchmark(build,traces,out):
    if out.exists() or not out.resolve().is_relative_to(ROOT/"tmp"):raise ValueError("Fresh workspace tmp output required")
    out.mkdir(parents=True);recipe=json.loads((ROOT/"config/selfplay/p3.json").read_text());rows=[]
    for policy in recipe["benchmark"]["policies"]:
        results={}
        for backend in ("rust","reference"):
            target=out/f"{policy}-{backend}.json"
            args=[sys.executable,str(Path(__file__).resolve()),"--worker",backend,"--policy",policy,"--build",str(build),"--traces",str(traces),"--out",str(target)]
            run=subprocess.run(args,capture_output=True,text=True,timeout=600)
            write_json(out/f"{policy}-{backend}-command.json",{"args":args,"exit_code":run.returncode,"stdout":run.stdout,"stderr":run.stderr})
            if run.returncode:raise RuntimeError(run.stderr)
            results[backend]=json.loads(target.read_text())
        if results["rust"]["schedule_sha256"]!=results["reference"]["schedule_sha256"]:raise AssertionError("Unmatched benchmark schedules")
        medians={k:statistics.median(r["elapsed_s"] for r in v["measurements"]) for k,v in results.items()}
        rows.append({"policy":policy,"median_elapsed_s":medians,"speedup":medians["reference"]/medians["rust"],
            "target_10x_passed":medians["reference"]/medians["rust"]>=10,"schedule_sha256":results["rust"]["schedule_sha256"]})
        print(json.dumps(rows[-1]),flush=True)
    payload={"schema":"p3-benchmark-v1","rows":rows,"build_sha256":file_hash(build),"traces_sha256":file_hash(traces),
        "hardware":hardware_report(ROOT),"argv":sys.argv,"config":recipe["benchmark"],"source_sha256":file_hash(Path(__file__)),
        "artifacts":{p.name:file_hash(p) for p in out.iterdir() if p.is_file()},"strength":"not measured","learned_policy":"not available"}
    write_json(out/"run-manifest.json",payload|{"manifest_sha256":digest(payload)});return out/"run-manifest.json"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--build",type=Path,required=True);p.add_argument("--traces",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--worker",choices=["rust","reference"]);p.add_argument("--policy")
    a=p.parse_args()
    if a.worker:worker(a.build.resolve(),a.traces.resolve(),a.worker,a.policy,a.out.resolve())
    else:print(benchmark(a.build.resolve(),a.traces.resolve(),a.out.resolve()))
