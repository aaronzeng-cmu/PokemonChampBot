"""Predeclared named-chance parity and independent reference distribution checks."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.fast_env import FastPool
from src.doubles.selfplay.fast_oracle import FastOracle
from src.doubles.selfplay.provenance import write_json,file_hash,digest


def check(build,out):
    if out.exists() or not out.resolve().is_relative_to(ROOT/"tmp"):raise ValueError("Fresh workspace tmp output required")
    out.mkdir(parents=True);recipe=json.loads((ROOT/"config/selfplay/p3.json").read_text());c=recipe["chance_validation"]
    n=c["samples"];sigma=c["sigma_limit"];slack=c["absolute_count_slack"]
    with FastPool(build,1) as pool,FastOracle(pool) as oracle:
        inputs=[[i,2,0,2] for i in range(n)]
        named=[pool.lib.pcb_chance(*v) for v in inputs]
        js=oracle.batch([{"op":"chance","inputs":inputs}])[0]
        if named!=js:raise AssertionError("Cross-language named chance differs")
        command=["node",str(ROOT/"scripts/selfplay_fast_chance.js"),str(ROOT/recipe["engine_root"]),pool.build["artifacts"]["dex.json"]["path"],str(ROOT/"config/selfplay/p3.json")]
        run=subprocess.run(command,capture_output=True,text=True,timeout=60)
        write_json(out/"reference-command.json",{"args":command,"exit_code":run.returncode,"stdout":run.stdout,"stderr":run.stderr})
        if run.returncode:raise RuntimeError(run.stderr)
        reference=json.loads(run.stdout);rows=[]
        native_counts={str(d):sum((x*d)>>32==0 for x in named) for d in c["protect_denominators"]}
        native_tie=sum(pool.lib.pcb_chance(i,1,0,1)<pool.lib.pcb_chance(i,1,6,1) for i in range(n))
        for key,p in [(str(d),1/d) for d in c["protect_denominators"]]+[("tie",0.5)]:
            a=native_tie if key=="tie" else native_counts[key]
            b=reference["tie_first_count"] if key=="tie" else reference["protect_counts"][key]
            bound=sigma*math.sqrt(n*p*(1-p))+slack
            paired_bound=sigma*math.sqrt(2*n*p*(1-p))+slack
            ok=abs(a-n*p)<=bound and abs(b-n*p)<=bound and abs(a-b)<=paired_bound
            rows.append({"outcome":key,"p":p,"named_successes":a,"reference_successes":b,"count_tolerance":bound,"difference_tolerance":paired_bound,"passed":ok})
        if not all(r["passed"] for r in rows):raise AssertionError(rows)
        payload={"schema":"p3-chance-validation-v1","argv":sys.argv,"build_sha256":file_hash(build),"format_id":pool.build["format_id"],
            "predeclared_config_sha256":file_hash(ROOT/"config/selfplay/p3.json"),"samples_per_case":n,"matched_named_values":n,
            "named_vectors_sha256":digest(named),"rows":rows,"scope":"Isolated stochastic primitives; full games validated separately. No strength inference.",
            "source":{str(p.relative_to(ROOT)):file_hash(p) for p in [ROOT/"scripts/selfplay_fast_chance.js",ROOT/"scripts/check_selfplay_fast_chance.py"]}}
    write_json(out/"run-manifest.json",payload|{"manifest_sha256":digest(payload)});return out/"run-manifest.json"


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--build",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    a=p.parse_args();print(check(a.build.resolve(),a.out.resolve()))
