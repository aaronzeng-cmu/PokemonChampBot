"""Prospective diagnostic native-turn differential and throughput campaign."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import random
import shutil
import statistics
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
import ctypes as C
from src.doubles.selfplay.dispatch import DiagnosticDispatchPool,DiagnosticPatch,DispatchState,TurnChoice,U
from src.doubles.selfplay.general_state import SetInput
from src.doubles.selfplay.provenance import digest,file_hash,write_json

SOURCES=("scripts/check_selfplay_dispatch.py","scripts/selfplay_dispatch_oracle.js")


def projection(state):
    r=state["roster"]
    return {"turn":r["turn"],"phase":r["phase"],"terrain":r["terrain"],"terrain_turns":r["terrain_turns"],
        "active":r["active"],"action_order":state["action_order"][:state["action_count"]],"draws":state["draw_counter"],
        "mons":[{**{k:m[k] for k in ("species","item","ability","hp","max_hp","stats","types","stages","status","pp","max_pp","active_turns","protect","stall_counter")},
            "stall_duration":m["stall_turn"],"status_time":m["status_turns"] if m["status"]==6 else 0,
            "active_move_actions":state["active_move_actions"][n],"flinch":state["flinch"][n]}
            for n,m in enumerate(r["mons"])]}


def schedule_for(pool,scale=1):
    rng=random.Random(731113)
    sets=[s for t in pool.cohort["teams"] for s in t["runtime"]]
    mdata=json.loads(Path(pool.build["artifacts"]["dispatch-data.json"]["path"]).read_text())
    md={m["id"]:m for m in mdata["moves"]}
    # Exact Champions stats are independently checked in the prior roster gate.
    dex={p["id"]:p for p in pool.dex["species"]};nature={p["id"]:p for p in pool.dex["natures"]}
    def speed(u):
        s=sets[u];v=dex[s["species"]]["base_stats"]["spe"]+s["points"]["spe"]+20;n=nature[s["nature"]]
        return v*110//100 if n.get("plus")=="spe" else v*90//100 if n.get("minus")=="spe" else v
    valid=[]
    for a,b in itertools.permutations(range(6),2):
        for c,d in itertools.permutations(range(6,12),2):
            if len({speed(u) for u in (a,b,c,d)})==4: valid.append((a,b,c,d))
    def bring(active):
        a,b,c,d=active;return [a,b]+[u for u in range(6) if u not in (a,b)][:2]+[c-6,d-6]+[u-6 for u in range(6,12) if u not in (c,d)][:2]
    def choice(u,slot):
        return {"slot":slot,"target":0 if md[sets[u]["moves"][slot]]["target"] in ("self","allAdjacentFoes") else 1,"flags":0}
    def defaults(active):
        out=[]
        for u in active:
            ms=sets[u]["moves"];slot=ms.index("protect") if "protect" in ms else ms.index("calmmind") if "calmmind" in ms else 0
            out.append(choice(u,slot))
        return out
    fixtures=[]
    def add(active,cs,seed,patches=None,turns=None,label=""):
        fixtures.append({"id":len(fixtures),"label":label,"bring":bring(active),"seed":seed,"patches":patches or [],"turns":turns or [cs]})
    # Every original non-pivot move slot gets eight independent turn tapes.
    for u,s in enumerate(sets):
        active=next(xs for xs in valid if u in xs)
        for slot,m in enumerate(s["moves"]):
            if m=="partingshot": continue
            for seed in range(8*scale):
                cs=defaults(active);cs[active.index(u)]=choice(u,slot)
                add(active,cs,seed,label="original-slot:"+str(u)+":"+m)
    for n in range(240*scale):
        active=rng.choice(valid);cs=[choice(u,rng.choice([i for i,m in enumerate(sets[u]["moves"]) if m!="partingshot"])) for u in active]
        # Selected ally-target fixtures include type immunity and friendly fire.
        if n%5==0:
            slot=n%4
            if cs[slot]["target"]: cs[slot]["target"]= -2 if slot%2==0 else -1
        add(active,cs,rng.randrange(1<<32),label="mixed-original-turn")
    # Lifecycle patches are explicit diagnostic inputs, never substituted teams.
    for u,s in enumerate(sets):
        active=next(xs for xs in valid if u in xs);pool.reset_diagnostic(0,bring(active),1)
        state=pool.state_trusted(0);p=state["roster"]["mons"][u]
        def patch(**kw):
            return {"uid":u,"hp":p["hp"],"status":0,"status_time":3 if kw.get("status")==6 else 0,"stages":[0]*7,"pp":p["pp"],"active_move_actions":0,"stall_counter":0,"stall_duration":0,**kw}
        for status in (1,2,6):
            for seed in range(12*scale):
                cs=defaults(active);slot=next((i for i,m in enumerate(s["moves"]) if m not in ("fakeout","partingshot")),0)
                cs[active.index(u)]=choice(u,slot)
                add(active,cs,seed,[patch(hp=max(1,p["hp"]//3),status=status)],label="status:"+str(u)+":"+str(status))
        for stages in ([3,-2,2,-1,0,0,0],[-6,6,-6,6,0,0,0],[0,0,0,0,0,6,-6]):
            cs=defaults(active);cs[active.index(u)]=choice(u,0)
            add(active,cs,131,[patch(stages=stages)],label="stages:"+str(u))
        if "protect" in s["moves"]:
            for counter in (3,9,27,81,243,729):
                for seed in range(6*scale):
                    cs=defaults(active);cs[active.index(u)]=choice(u,s["moves"].index("protect"))
                    add(active,cs,seed,[patch(stall_counter=counter,stall_duration=1)],label="stall:"+str(u)+":"+str(counter))
        for remaining in (1,2,3):
            for seed in range(4*scale):
                cs=defaults(active)
                for pos,v in enumerate(active):
                    if sets[v]["moves"][cs[pos]["slot"]]=="fakeout":
                        cs[pos]=choice(v,next(i for i,m in enumerate(sets[v]["moves"]) if m not in ("fakeout","partingshot")))
                slot=next(i for i,m in enumerate(s["moves"]) if m not in ("fakeout","partingshot","scald","flareblitz"))
                cs[active.index(u)]=choice(u,slot)
                add(active,cs,seed,[patch(status=6,status_time=remaining)],turns=[cs,cs,cs],label="freeze-prefix:"+str(u)+":"+str(remaining))
        # Force exact low-HP residual/item thresholds and high-damage survivor
        # interactions while leaving species, item, ability and moves intact.
        for hp in (1,p["max_hp"]//2,p["max_hp"]//2+1,p["max_hp"]-1):
            cs=defaults(active)
            add(active,cs,41,[patch(hp=hp)],label="hp-threshold:"+str(u)+":"+str(hp))
    # Unconditional predeclared multi-turn prefixes. Replacement stops are
    # counted, not silently replaced with a different action or opponent.
    for n in range(32*scale):
        active=rng.choice(valid);turns=[]
        for _ in range(3):
            cs=[choice(u,rng.choice([i for i,m in enumerate(sets[u]["moves"]) if m not in ("fakeout","partingshot")])) for u in active]
            turns.append(cs)
        add(active,turns[0],rng.randrange(1<<32),turns=turns,label="three-turn-prefix")
    return {"schema":"diagnostic-dispatch-schedule-v1","origin":"Project prospective fixture schedule; not author settings",
        "fixture_seed":731113,"scale":scale,"fixtures":fixtures,"scheduled_turns":sum(len(r["turns"]) for r in fixtures),
        "status_probes":{"samples_per_gate":100000,"sigma_limit":6,"configs":[
            {"status":2,"time":0,"thaw_probability":None,"can_move_probability":7/8},
            {"status":6,"time":1,"thaw_probability":1,"can_move_probability":1},
            {"status":6,"time":2,"thaw_probability":1/4,"can_move_probability":1/4},
            {"status":6,"time":3,"thaw_probability":1/4,"can_move_probability":1/4}]}}


def status_probes(pool,schedule,expected):
    spec=schedule["status_probes"];bring=[0,1,2,3,0,1,2,3];state=pool.reset_diagnostic(0,bring,0)
    inputs=(SetInput*12)()
    for out,row in zip(inputs,state["roster"]["mons"]):
        for k,t in SetInput._fields_:
            if issubclass(t,C.Array):getattr(out,k)[:]=row[k]
            else:setattr(out,k,row[k])
    bs=(U*8)(*bring);cs=(TurnChoice*4)(TurnChoice(3,0,0),TurnChoice(0,1,0),TurnChoice(3,0,0),TurnChoice(3,0,0))
    patch=DiagnosticPatch();patch.uid=1;patch.hp=state["roster"]["mons"][1]["hp"];patch.pp[:]=state["roster"]["mons"][1]["pp"]
    result=DispatchState();packed=bytearray();gates=[];start=time.perf_counter()
    for config in spec["configs"]:
        successes=0;patch.status=config["status"];patch.status_time=config["time"]
        for seed in range(spec["samples_per_gate"]):
            pool._error(pool.lib.pd_reset(pool.handle,0,inputs,bs,seed))
            pool._error(pool.lib.pd_patch(pool.handle,0,C.byref(patch)))
            pool._error(pool.lib.pd_turn(pool.handle,0,cs,0))
            pool._error(pool.lib.pd_read(pool.handle,0,C.byref(result)))
            p=result.roster.mons[1];can_move=int(p.pp[0]==patch.pp[0]-1);successes+=can_move
            packed.extend((can_move,p.status,p.status_turns if p.status==6 else 0,result.draw_counter-3))
        n=spec["samples_per_gate"];prob=config["can_move_probability"];sigma=(n*prob*(1-prob))**.5
        z=abs(successes-n*prob)/sigma if sigma else 0 if successes==n*prob else float("inf")
        gates.append({**config,"samples":n,"can_move":successes,"z_score":z,"passed":z<=spec["sigma_limit"]})
    raw=bytes(packed)
    return raw,{"samples":len(raw)//4,"compared_outcome_bytes":len(raw),
        "mismatches":sum(raw[n:n+4]!=expected[n:n+4] for n in range(0,max(len(raw),len(expected)),4)),
        "gates":gates,"elapsed_seconds":time.perf_counter()-start,"scope":"Full native turns versus actual pinned BeforeMove condition callbacks; only the four-byte status outcome is compared"}


def differences(a,b,path=""):
    if type(a)!=type(b):return [{"path":path,"native":a,"reference":b}]
    if isinstance(a,dict):
        if set(a)!=set(b):return [{"path":path,"native_keys":sorted(a),"reference_keys":sorted(b)}]
        return [d for k in a for d in differences(a[k],b[k],path+"/"+k)]
    if isinstance(a,list):
        if len(a)!=len(b):return [{"path":path,"native":a,"reference":b}]
        return [d for n,(x,y) in enumerate(zip(a,b)) for d in differences(x,y,path+"/"+str(n))]
    return [] if a==b else [{"path":path,"native":a,"reference":b}]


def run(out,build_path,scale):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/"tmp"):raise ValueError("Fresh workspace tmp output required")
    build=verify_manifest(build_path);out.mkdir(parents=True)
    with DiagnosticDispatchPool(build_path) as pool:
        schedule=schedule_for(pool,scale)
    write_json(out/"schedule.json",schedule) # Freeze before any turn outcomes.
    command=["node",str(ROOT/"scripts/selfplay_dispatch_oracle.js"),build["engine_root"],build["artifacts"]["cohort.json"]["path"],
        build["artifacts"]["dex.json"]["path"],str(out/"schedule.json"),str(out/"reference.json")]
    start=time.perf_counter();p=subprocess.run(command,capture_output=True,text=True,timeout=300);reference_seconds=time.perf_counter()-start
    write_json(out/"oracle-command.json",{"args":command,"exit_code":p.returncode,"stdout":p.stdout,"stderr":p.stderr,"elapsed_seconds":reference_seconds})
    if p.returncode:raise RuntimeError(p.stderr)
    expected=json.loads((out/"reference.json").read_text());mismatches=[];exits=[];counts=[];times=[];hashes=[]
    coverage={"selected_moves":{},"pp_consuming_attempts":{},"successful_move_effects":{},"history_events":{},
        "consumed_items":{},"blocked_recoil":0,"modified_move_types":0}
    move_ids={r["numeric_id"] for r in json.loads(Path(build["artifacts"]["dispatch-data.json"]["path"]).read_text())["moves"] if r["id"]!="partingshot"}
    with DiagnosticDispatchPool(build_path) as pool:
        for rep in range(3):
            outputs=[];turn_count=0;stops=0;start=time.perf_counter()
            for row,ref in zip(schedule["fixtures"],expected):
                state=pool.reset_diagnostic(0,row["bring"],row["seed"])
                for patch in row["patches"]:pool.patch_diagnostic(0,**patch)
                state=pool.state_trusted(0)
                initial=projection(state);diff=differences(initial,ref["initial"])
                if diff and rep==0:mismatches.append({"id":row["id"],"label":row["label"],"turn":"initial","differences":diff})
                results=[]
                for n,cs in enumerate(row["turns"]):
                    if n>=len(ref["results"]):
                        if rep==0:mismatches.append({"id":row["id"],"turn":n,"differences":[{"path":"/boundary","native":"continues","reference":"stopped"}]})
                        break
                    if rep==0:
                        for slot,c in enumerate(cs):
                            mid=state["roster"]["mons"][state["roster"]["active"][slot]]["moves"][c["slot"]]
                            coverage["selected_moves"][str(mid)]=coverage["selected_moves"].get(str(mid),0)+1
                    try:state=pool.turn_diagnostic(0,cs,state["roster"]["revision"])
                    except ValueError as error:
                        if rep==0:exits.append({"id":row["id"],"turn":n,"error":str(error)})
                        break
                    actual=projection(state);turn_count+=1;diff=differences(actual,ref["results"][n]["state"])
                    if diff and rep==0:mismatches.append({"id":row["id"],"label":row["label"],"turn":n,"differences":diff})
                    results.append(actual)
                    if state["roster"]["phase"]==2:stops+=1;break
                history=pool.history_trusted(0)
                if rep==0:
                    for event in history:
                        key=str(event["kind"]);coverage["history_events"][key]=coverage["history_events"].get(key,0)+1
                        if event["kind"]==2:
                            key=str(event["detail"]);coverage["pp_consuming_attempts"][key]=coverage["pp_consuming_attempts"].get(key,0)+1
                        mid=event["detail"]&0xFFFFFF
                        if mid in move_ids and ((event["kind"]==3 and event["source"]!=event["target"] and event["value"]>0)
                                or (event["kind"]==4 and mid==pool.ids["moves"]["recover"])
                                or event["kind"] in (6,11)):
                            key=str(mid);coverage["successful_move_effects"][key]=coverage["successful_move_effects"].get(key,0)+1
                        if event["kind"]==7:
                            key=str(event["detail"]);coverage["consumed_items"][key]=coverage["consumed_items"].get(key,0)+1
                        if event["kind"]==17:coverage["blocked_recoil"]+=1
                        if event["kind"]==16:coverage["modified_move_types"]+=1
                outputs.append({"id":row["id"],"initial":initial,"turns":results,"history":history})
            times.append(time.perf_counter()-start);counts.append({"turns":turn_count,"replacement_stops":stops});hashes.append(digest(outputs))
            if rep==0:write_json(out/"native.json",outputs)
        raw,status_report=status_probes(pool,schedule,(out/"reference.json.status.bin").read_bytes())
        (out/"native-status-probes.bin").write_bytes(raw);write_json(out/"status-probes.json",status_report)
    if len(set(hashes))!=1 or len({digest(c) for c in counts})!=1:raise ValueError("Native diagnostic replay differs")
    write_json(out/"mismatches.json",mismatches);write_json(out/"domain-exits.json",exits);write_json(out/"coverage.json",coverage)
    report={"schema":"diagnostic-dispatch-report-v1","fixtures":len(schedule["fixtures"]),"scheduled_turns":schedule["scheduled_turns"],
        **counts[0],"mismatches":len(mismatches),"domain_exits":len(exits),"native_training_teams_admitted":0,
        "admission_boundaries":0,"full_native_games":0,"strength":"unmeasured","sequence_sha256":hashes[0],
        "status_probes":status_report,"successful_move_effect_kinds":len(coverage["successful_move_effects"]),
        "measurement":{"unit":"diagnostic reset/patch/committed-turn projection/history comparison per second",
            "repetitions_seconds":times,"median_seconds":statistics.median(times),"diagnostic_turns_per_second":counts[0]["turns"]/statistics.median(times),
            "reference_seconds":reference_seconds,"comparison":"Reference includes fresh legal simulator validation/preview and trace collection; no speedup ratio"},
        "limitations":json.loads(Path(build["artifacts"]["dispatch-contract.json"]["path"]).read_text())["limits"]}
    write_json(out/"report.json",report)
    for name in SOURCES:
        target=out/"source"/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={"schema":"diagnostic-dispatch-run-v1","format_id":build["format_id"],"build":{"path":str(build_path.resolve()),"sha256":file_hash(build_path)},
        "schedule_sha256":file_hash(out/"schedule.json"),"report":report,"source":{name:file_hash(ROOT/name) for name in SOURCES},
        "artifacts":{p.relative_to(out).as_posix():{"path":str(p),"sha256":file_hash(p)} for p in out.rglob("*") if p.is_file()}}
    write_json(out/"run-manifest.json",{**payload,"manifest_sha256":digest(payload)})
    print(json.dumps(report));return 1 if mismatches or exits or status_report["mismatches"] or not all(g["passed"] for g in status_report["gates"]) else 0


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True);p.add_argument("--build",type=Path,required=True)
    p.add_argument("--scale",type=int,default=1);a=p.parse_args()
    if not 1<=a.scale<=5:raise ValueError("Scale must be 1..5")
    raise SystemExit(run(a.out,a.build,a.scale))
