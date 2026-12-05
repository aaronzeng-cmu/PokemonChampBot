"""Legality-aware deletion minimizer for saved P3 differential discrepancies."""
import argparse
import copy
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.fast_env import FastPool
from src.doubles.selfplay.fast_oracle import FastOracle,compare
from src.doubles.selfplay.provenance import write_json,file_hash


def minimize(build,discrepancy,out):
    if out.exists():raise ValueError("Preserve existing fixture")
    evidence=json.loads(discrepancy.read_text());game=evidence["game"];attempts=[]
    with FastPool(build,1) as pool,FastOracle(pool) as oracle:
        teams=[[s["set"] for s in pool.dex["species"]]]*2
        def replay(trace):
            views=pool.reset(0,teams,game["seed"],information_mode=game["mode"])
            oracle.batch([oracle.reset_op(0,teams,game["seed"],game["mode"])])
            normalized=[]
            for pair in trace:
                choices=copy.deepcopy(pair)
                for side in range(2):
                    if choices[side] is not None:choices[side]["decision_id"]=str(views[side].revision)
                try:
                    result=pool.step_batch([(0,choices)])[0]
                    if not result["ok"]:return None,normalized
                    ref=oracle.batch([{"op":"step","id":"0","choices":choices}])[0]
                    normalized.append(choices);error=compare(pool,0,ref)
                    if error:return error,normalized
                    views=result["views"]
                except (ValueError,RuntimeError):return None,normalized
            return None,normalized
        trace=game["choices"];error,trace=replay(trace)
        if not error:raise ValueError("Discrepancy not reproduced with the supplied historical build")
        changed=True
        while changed:
            changed=False
            for i in range(1,len(trace)):
                candidate=trace[:i]+trace[i+1:];found,normalized=replay(candidate)
                attempts.append({"delete_index":i,"boundaries":len(candidate),"reproduces":bool(found)})
                if found:
                    trace=normalized;error=found;changed=True;break
        write_json(out,{"schema":"p3-discrepancy-fixture-v1","seed":game["seed"],"mode":game["mode"],"choices":trace,
            "historical_build":str(build),"historical_build_sha256":file_hash(build),"source_discrepancy_sha256":file_hash(discrepancy),
            "historical_difference":error,"minimization":"single-deletion minimal among legal replay sequences; fixed preview and named seed","attempts":attempts})
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--build",type=Path,required=True);p.add_argument("--discrepancy",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();print(minimize(a.build,a.discrepancy,a.out))
