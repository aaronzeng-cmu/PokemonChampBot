"""Differential stress and exact action-trace replay for the restricted Rust slice."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.fast_env import FastPool
from src.doubles.selfplay.fast_oracle import FastOracle, compare, native_core
from src.doubles.selfplay.provenance import write_json, file_hash, digest


def choose(view,rng,policy="uniform_legal_v1"):
    if policy=="uniform_legal_v1" or view.phase!="move":return view.choose(rng)
    # Legal focus fire, preferring a live opponent and preserving move PP.
    targets=[i for i in range(2) if any(row[6]==i and not row[4] for row in view.observation["foe"])]
    target=10+(targets[0] if targets else 0)
    ranked=[]
    for pair in view.pairs:
        score=sum(10 if int(c)==target else 2 if int(c) in (10,11) else 0 for c in pair)
        ranked.append((score,[int(c) for c in pair]))
    best=max(x[0] for x in ranked)
    return {"decision_id":str(view.revision),"codes":rng.choice([p for s,p in ranked if s==best])}


def campaign(build,out,*,games=None,boundaries=None):
    if out.exists() or not out.resolve().is_relative_to(ROOT/"tmp"):raise ValueError("Fresh workspace tmp output required")
    out.mkdir(parents=True)
    recipe=json.loads((ROOT/"config/selfplay/p3.json").read_text())
    limits=recipe["limits"];width=limits["batch_width"]
    minimum_games=games if games is not None else limits["minimum_games"]
    minimum_boundaries=boundaries if boundaries is not None else limits["minimum_boundaries"]
    counts={"checked_resets":0,"checked_boundaries":0,"terminal_games":0,"domain_exits":0,"decision_cap_exits":0,
            "actor_decisions":0,"completed_turns":0,"clones_checked":0,"mismatches":0}
    modes={"cts":0,"ots":0};policies={p:0 for p in recipe["benchmark"]["policies"]}
    running={};next_game=0;hashed=hashlib.sha256();start=time.perf_counter();last=start
    with FastPool(build,width) as pool,FastOracle(pool) as oracle,gzip.open(out/"traces.jsonl.gz","wt",encoding="utf-8") as tracefile:
        teams=[[s["set"] for s in pool.dex["species"]]]*2
        def check(i,result,choices=None):
            error=compare(pool,i,result)
            if error:
                counts["mismatches"]+=1
                write_json(out/"discrepancy.json",{"difference":error,"environment":i,"game":{k:v for k,v in running.get(i,{}).items() if k!="rng"},"choices":choices,
                    "native_core":native_core(pool,i),"native_views":[v.as_json() for v in pool.views(i)],"oracle":result,
                    "oracle_snapshot":oracle.batch([{"op":"snapshot_trusted","id":str(i)}])[0]})
                raise AssertionError(error)
            hashed.update(json.dumps(result,sort_keys=True,separators=(",",":")).encode())
        while counts["terminal_games"]<minimum_games or counts["checked_boundaries"]<minimum_boundaries:
            resets=[]
            for i in range(width):
                if i in running:continue
                if next_game>=limits["maximum_games"]:raise RuntimeError("Maximum games reached before evidence gates")
                game=next_game;next_game+=1;seed=(recipe["seeds"][game%4]+game*2654435761)&0xffffffff
                mode=("cts","ots")[game%2];policy=recipe["benchmark"]["policies"][(game//2)%2]
                running[i]={"game":game,"seed":seed,"mode":mode,"policy":policy,"choices":[],"rng":random.Random(seed)}
                pool.reset(i,teams,seed,information_mode=mode);resets.append(oracle.reset_op(i,teams,seed,mode))
            for op,result in zip(resets,oracle.batch(resets) if resets else []):
                check(int(op["id"]),result);counts["checked_resets"]+=1
            operations=[];oracle_ops=[];clones={}
            for i,g in running.items():
                choices=[choose(v,g["rng"],g["policy"]) for v in pool.views(i)]
                operations.append((i,choices));oracle_ops.append({"op":"step","id":str(i),"choices":choices})
                if len(g["choices"])==3:
                    clones[i]=(pool.snapshot_trusted(i),oracle.batch([{"op":"snapshot_trusted","id":str(i)}])[0])
            native=pool.step_batch(operations);reference=oracle.batch(oracle_ops)
            for (i,choices),fast,ref in zip(operations,native,reference):
                g=running[i];g["choices"].append(choices)
                reason=None
                if fast["error_code"]==3:
                    # An explicit, transactional domain exit must correspond to
                    # a reference Struggle request. Do not count it as parity.
                    snap=oracle.batch([{"op":"snapshot_trusted","id":str(i)}])[0]
                    if '"struggle"' not in json.dumps(snap).lower():raise AssertionError("Unexplained unsupported native state")
                    counts["domain_exits"]+=1;reason="unsupported_struggle_state"
                elif not fast["ok"]:raise AssertionError(fast)
                else:
                    check(i,ref,choices)
                    if fast["rewards"]!=ref["rewards"] or fast["completed_turns"]!=ref["completed_turns"]:raise AssertionError("Reward/turn mismatch")
                    counts["checked_boundaries"]+=1;counts["completed_turns"]+=fast["completed_turns"]
                    counts["actor_decisions"]=counts["actor_decisions"]+sum(c is not None for c in choices)
                    if i in clones:
                        token,snapshot=clones[i];expected=native_core(pool,i)
                        pool.restore_trusted(i,token)
                        oracle.batch([{"op":"restore_trusted","id":str(i),"snapshot":snapshot}])
                        again=pool.step_batch([(i,choices)])[0]
                        replay=oracle.batch([{"op":"step","id":str(i),"choices":choices}])[0]
                        check(i,replay,choices)
                        if native_core(pool,i)!=expected or not again["ok"]:raise AssertionError("Clone/restore divergence")
                        counts["clones_checked"]+=1
                    if pool.core_trusted(i).phase==3:
                        counts["terminal_games"]+=1;modes[g["mode"]]+=1;policies[g["policy"]]+=1;reason="all_brought_fainted"
                    elif len(g["choices"])>=limits["game_decision_cap"]:
                        counts["decision_cap_exits"]+=1;reason="decision_cap"
                if i in clones:pool.release_snapshot(clones[i][0])
                if reason:
                    tracefile.write(json.dumps({k:v for k,v in g.items() if k!="rng"}|{"reason":reason},separators=(",",":"))+"\n")
                    del running[i]
            now=time.perf_counter()
            if now-last>=20:
                print(json.dumps(counts|{"elapsed_s":round(now-start,2)}),flush=True);last=now
        # Record in-flight prefixes explicitly; full-game counts exclude them.
        for g in running.values():tracefile.write(json.dumps({k:v for k,v in g.items() if k!="rng"}|{"reason":"campaign_gate_prefix"},separators=(",",":"))+"\n")
        payload={"schema":"p3-differential-v1","build_manifest":str(build.resolve()),"build_sha256":file_hash(build),
            "format_id":pool.build["format_id"],"config":recipe,"counts":counts,"terminal_modes":modes,"terminal_policies":policies,
            "elapsed_s":time.perf_counter()-start,"comparison_sha256":hashed.hexdigest(),
            "minimum_games":minimum_games,"minimum_boundaries":minimum_boundaries,"argv":sys.argv,
            "source":{str(p.relative_to(ROOT)):file_hash(p) for p in [ROOT/"scripts/run_selfplay_fast.py",ROOT/"scripts/selfplay_fast_oracle.js",ROOT/"src/doubles/selfplay/fast_env.py",ROOT/"src/doubles/selfplay/fast_oracle.py"]},
            "exclusions":"Restricted six-set domain; Struggle exits are censored; no learned policy or strength measurement."}
    payload["traces"]={"path":str(out/"traces.jsonl.gz"),"sha256":file_hash(out/"traces.jsonl.gz")}
    write_json(out/"run-manifest.json",payload|{"manifest_sha256":digest(payload)})
    print(json.dumps(counts),flush=True)
    return out/"run-manifest.json"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--build",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--games",type=int);p.add_argument("--boundaries",type=int)
    a=p.parse_args();print(campaign(a.build.resolve(),a.out.resolve(),games=a.games,boundaries=a.boundaries))
