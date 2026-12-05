"""Replay every P3 action tape twice on its immutable native build.

This validates native determinism and exact run counts. The separately sealed
differential campaign is the evidence for reference parity; this fast replay
does not invoke Showdown or claim to repeat the differential comparisons.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.fast_env import FastPool
from src.doubles.selfplay.fast_oracle import native_core
from src.doubles.selfplay.provenance import write_json,file_hash,digest,canonical_bytes


def replay(run,out):
    if out.exists() or not out.resolve().is_relative_to(ROOT/"tmp"):raise ValueError("Fresh workspace tmp output required")
    manifest=json.loads(run.read_text(encoding="utf-8"))
    if digest({k:v for k,v in manifest.items() if k!="manifest_sha256"})!=manifest["manifest_sha256"]:raise ValueError("Differential envelope changed")
    build=Path(manifest["build_manifest"])
    if file_hash(build)!=manifest["build_sha256"] or file_hash(Path(manifest["traces"]["path"]))!=manifest["traces"]["sha256"]:raise ValueError("Replay input changed")
    for name,sha in manifest["source"].items():
        if file_hash(ROOT/name)!=sha:raise ValueError("Original differential runtime changed: "+name)
    with gzip.open(manifest["traces"]["path"],"rt",encoding="utf-8") as f:games=[json.loads(line) for line in f]
    out.mkdir(parents=True);results=[]
    with FastPool(build,32) as pool:
        teams=[[s["set"] for s in pool.dex["species"]]]*2
        for repetition in range(2):
            start=time.perf_counter();hashes={};counts={"checked_resets":0,"checked_boundaries":0,"terminal_games":0,"actor_decisions":0,"completed_turns":0}
            for offset in range(0,len(games),32):
                group=games[offset:offset+32];states={i:hashlib.sha256() for i in range(len(group))}
                for i,g in enumerate(group):pool.reset(i,teams,g["seed"],information_mode=g["mode"]);counts["checked_resets"]+=1
                for boundary in range(max(len(g["choices"]) for g in group)):
                    ops=[(i,g["choices"][boundary]) for i,g in enumerate(group) if boundary<len(g["choices"])]
                    steps=pool.step_batch(ops)
                    for (i,choices),step in zip(ops,steps):
                        if not step["ok"]:raise AssertionError(step)
                        states[i].update(canonical_bytes({"core":native_core(pool,i),"views":[v.as_json() for v in step["views"]],"rewards":step["rewards"]}))
                        counts["checked_boundaries"]+=1;counts["actor_decisions"]+=sum(c is not None for c in choices);counts["completed_turns"]+=step["completed_turns"]
                for i,g in enumerate(group):
                    terminal=pool.core_trusted(i).phase==3
                    if terminal!=(g["reason"]=="all_brought_fainted"):raise AssertionError("Terminal action tape differs")
                    if g["reason"] not in ("all_brought_fainted","campaign_gate_prefix"):raise ValueError("This release replay rejects censored tapes")
                    counts["terminal_games"]+=terminal;hashes[g["game"]]=states[i].hexdigest()
            if any(v!=manifest["counts"][k] for k,v in counts.items()):raise AssertionError("Native replay counts differ from original campaign")
            results.append({"repetition":repetition,"counts":counts,"elapsed_s":time.perf_counter()-start,"state_sequence_sha256":digest(hashes)})
            print(json.dumps(results[-1]),flush=True)
        if results[0]["state_sequence_sha256"]!=results[1]["state_sequence_sha256"]:raise AssertionError("Native replay nondeterminism")
    payload={"schema":"p3-native-replay-v1","run_path":str(run),"run_sha256":file_hash(run),"differential_envelope":manifest["manifest_sha256"],
        "build_sha256":file_hash(build),"results":results,"argv":sys.argv,"source_sha256":file_hash(Path(__file__)),
        "scope":"Two native deterministic replays; original 100k reference comparisons are not re-executed by this command."}
    write_json(out/"run-manifest.json",payload|{"manifest_sha256":digest(payload)});return out/"run-manifest.json"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--run",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();print(replay(a.run.resolve(),a.out.resolve()))
