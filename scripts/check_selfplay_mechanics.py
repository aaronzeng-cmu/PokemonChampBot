"""Check native prepared rules against pinned methods; no battle admissions."""
from __future__ import annotations
import argparse
from collections import Counter
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from src.doubles.selfplay.mechanics import PreparedMechanics
from src.doubles.selfplay.provenance import digest, file_hash, write_json

SOURCES=("scripts/check_selfplay_mechanics.py","scripts/selfplay_mechanics_oracle.js",
    "src/doubles/selfplay/mechanics.py")


def word(bucket,n):
    return ((2*bucket+1)*2**32)//(2*n)


def make_schedule(api, data):
    rows=[]
    def add(kind,inputs,fixture=None):
        rows.append({"id":f"{kind}-{len(rows):06d}","kind":kind,"input":inputs,**({"fixture":fixture} if fixture else {})})
    rng=random.Random(731029)  # Project fixture seed; frozen before any outcomes.
    def actions(xs):
        return [{"id":n+1,"order":o,"priority":p,"speed":s,"sub_order":u,"effect_order":e}
            for n,(o,p,s,u,e) in enumerate(xs)]
    base=[(0,0,100,0,0)]*4
    # Exhaust all 2!, 3!, 4! ties, and all initial permutations with mixed keys.
    for size in (2,3,4):
        for draws in itertools.product(*(range(n) for n in range(size,1,-1))):
            a=actions(base); ds=[word(d,n) for d,n in zip(draws,range(size,1,-1))]
            add("order",{"count":size,"actions":a,"draws":ds+[0]*(3-len(ds))})
    keysets=[[(0,0,100,0,0),(0,0,100,0,0),(0,1,20,0,0),(0,0,300,0,0)],
        [(0,0,-100,0,0),(0,0,-10,0,0),(0,0,-100,0,0),(0,0,-200,0,0)],
        [(3,0,100,0,0),(2,-2,20,0,0),(0,4,300,0,0),(2,-2,20,1,0)],
        [(0,0,100,0,0),(0,0,100,0,-2),(0,0,100,-1,0),(0,0,100,0,1)]]
    for keys in keysets:
        for order in itertools.permutations(actions(keys)):
            add("order",{"count":4,"actions":list(order),"draws":[rng.getrandbits(32) for _ in range(3)]})
    for count in (0,1):
        add("order",{"count":count,"actions":actions(base),"draws":[0,0,0]})
    for source in range(4):
        for alive in itertools.product((0,1),repeat=4):
            if not alive[source]:continue
            for kind,loc,draw in itertools.product(range(14),range(-2,3),(0,2**32-1)):
                add("targets",{"source":source,"kind":kind,"target_loc":loc,"alive":list(alive),"draw":draw,
                    "tracks_target":0,"original_target":-1,"redirects":[-1]*4})
    # Prepared redirection, tracking and real handlers, both orientations.
    for source in range(4):
        own=source//2*2;foe=2-own
        for tracked,orig,redirect in itertools.product((0,1),range(-1,4),range(4)):
            add("targets",{"source":source,"kind":0,"target_loc":1,"alive":[1]*4,"draw":0,
                "tracks_target":tracked,"original_target":orig,"redirects":[redirect,-1,-1,-1]})
        for handler in ("followme","lightningrod"):
            add("targets",{"source":source,"kind":0,"target_loc":1,"alive":[1]*4,"draw":0,
                "tracks_target":0,"original_target":-1,"redirects":[foe+1,-1,-1,-1]},
                {"real_redirect":handler,"slot":foe+1})
        for orig,loc,alive in itertools.product(range(4),range(-2,3),itertools.product((0,1),repeat=4)):
            if not alive[source]:continue
            add("targets",{"source":source,"kind":0,"target_loc":loc,"alive":list(alive),"draw":2**32-1,
                "tracks_target":1,"original_target":orig,"redirects":[source^1,-1,-1,-1]})
    mid=api.ids["moves"]; types=api.ids["types"]
    def damage(move,**updates):
        x={"move_id":mid[move],"level":50,"attack":137,"defense":113,"attack_stage":0,"defense_stage":0,
            "attacker_types":[types["normal"],0],"defender_types":[types["normal"],0],"weight_hg":1000,
            "burn":0,"critical":0,"roll":0,"spread":0,"move_type":0,"bp_modifier":0,"attack_modifier":0,
            "defense_modifier":0,"weather_modifier":0,"stab_modifier":0,"final_modifier":0,
            "ignore_type_immunity":0,"ignore_burn":0,"effect_block":0}
        x.update(updates);return x
    pairs=[("fire","grass"),("water","fire"),("ground","flying"),("normal","ghost"),
        ("steel","fairy"),("dragon","steel")]
    for m in data["moves"]:
        if not m["power"] and not m["low_kick"]:continue
        for crit,roll,ab,db in itertools.product((0,1),range(16),(-6,-1,0,1,6),(-6,0,6)):
            a,t=pairs[(roll+ab+db)%len(pairs)]
            add("damage",damage(m["id"],critical=crit,roll=roll,attack_stage=ab,defense_stage=db,
                attacker_types=[types[a],0],defender_types=[types[t],types["rock"] if roll%2 else 0],
                burn=roll%2,spread=int(roll%3==0)))
    real_types=[t for t in types if t not in ("bird","stellar","typeless")]
    for move,a,t,roll in itertools.product(("flamethrower","headsmash"),real_types,real_types,range(16)):
        add("damage",damage(move,attacker_types=[types[a],0],defender_types=[types[t],0],roll=roll))
    for w,crit,roll in itertools.product((1,99,100,249,250,499,500,999,1000,1999,2000,9999),(0,1),range(16)):
        add("damage",damage("lowkick",weight_hg=w,critical=crit,roll=roll))
    # Prepared hook order, intentional fixed-width wrap and zero staged defense.
    for _ in range(512):
        add("damage",damage(rng.choice([m["id"] for m in data["moves"] if m["power"]]),
            level=rng.choice([1,50,100]),attack=rng.choice([1,137,65535]),defense=rng.choice([1,113,65535]),
            attack_stage=rng.randint(-6,6),defense_stage=rng.randint(-6,6),critical=rng.randrange(2),
            roll=rng.randrange(16),spread=rng.randrange(2),burn=rng.randrange(2),ignore_burn=rng.randrange(2),
            bp_modifier=rng.choice([0,4915,6144]),attack_modifier=rng.choice([0,2048,6144]),
            defense_modifier=rng.choice([0,2048,6144]),weather_modifier=rng.choice([0,2048,6144]),
            stab_modifier=rng.choice([0,4096,6144,8192]),final_modifier=rng.choice([0,5324,2732])))
    for crit,roll in itertools.product((0,1),range(16)):
        add("damage",damage("makeitrain",roll=roll,critical=crit,spread=1,final_modifier=5324),{"real_hooks":True,"item":"lifeorb"})
        add("damage",damage("woodhammer",roll=roll,critical=crit,bp_modifier=4915),{"real_hooks":True,"item":"miracleseed"})
        add("damage",damage("flamethrower",roll=roll,critical=crit,weather_modifier=6144),{"real_hooks":True,"weather":"sunnyday"})
    add("damage",damage("earthpower",effect_block=1),{"real_hooks":True,"defender_ability":"levitate"})
    for m,ab,ev,draw in itertools.product(data["moves"],range(-6,7),range(-6,7),(0,word(69,100),2**32-1)):
        add("accuracy",{"move_id":m["numeric_id"],"accuracy_stage":ab,"evasion_stage":ev,"draw":draw,
            "force_hit":0,"pre_modifier":0,"post_accuracy":0})
    for move,draw in itertools.product(("zapcannon","focusblast","headsmash"),range(100)):
        add("accuracy",{"move_id":mid[move],"accuracy_stage":-6,"evasion_stage":6,"draw":word(draw,100),
            "force_hit":1,"pre_modifier":0,"post_accuracy":0},{"no_guard":True})
        add("accuracy",{"move_id":mid[move],"accuracy_stage":1,"evasion_stage":-1,"draw":word(draw,100),
            "force_hit":0,"pre_modifier":3277,"post_accuracy":0})
    for p,draw in itertools.product((0,1,33,100,101),(0,2**32-1)):
        add("accuracy",{"move_id":mid["focusblast"],"accuracy_stage":6,"evasion_stage":-6,"draw":draw,
            "post_override":1,"post_accuracy":p})
    for ratio,draw in itertools.product(range(5),range(24)):
        add("critical",{"move_id":mid["flamethrower"],"word":word(draw,24),"ratio":ratio})
    for m,secondary,edge in itertools.product(data["moves"],(0,1),(-6,0,6)):
        for draw in range(100) if secondary else (0,99):
            add("effects",{"move_id":m["numeric_id"],"secondary":secondary,"draw":word(draw,100),
                "stages":[edge]*7,"self_stages":[edge]*7,"blocked":0})
    for m in data["moves"]:
        if m["recoil"][1]:
            for d,hp,blocked in itertools.product((0,1,2,3,5,7,99,100,101,297),(1,17,200),(0,1)):
                add("hp",{"move_id":m["numeric_id"],"healing":0,"hp":hp,"max_hp":201,"damage_dealt":d,"blocked":blocked})
        if m["heal"][1]:
            for mh in (1,2,3,149,150,151,201,65535):
                for hp in sorted(set((0,1,mh//2,mh))):
                    add("hp",{"move_id":m["numeric_id"],"healing":1,"hp":hp,"max_hp":mh,"damage_dealt":0,"blocked":0})
    return {"schema":"prepared-mechanics-schedule-v1","format_id":REGULATION.doubles_format,
        "settings_origin":"Project fixtures/seed, not disclosed author settings", "fixture_seed":731029,
        "targets":api.contract["targets"],"rows":rows,"chance_samples":100000,
        "complete_games":0,"admission_boundaries":0}


def evaluate(api,row):
    if row["kind"]=="critical":
        i=row["input"];return {"critical":api.critical(i["word"],i["ratio"]),"draws_used":int(i["ratio"]>0)}
    return api.evaluate(row["kind"],row["input"])


def chance_checks(api,n):
    # Independent Python implementation of the documented chance protocol.
    mask=2**32-1
    def mix(x):
        x^=x>>16;x=x*0x7feb352d&mask;x^=x>>15;x=x*0x846ca68b&mask;return x^(x>>16)
    salts=(0x9e3779b9,0x85ebca6b,0xc2b2ae35,0x27d4eb2f,0x165667b1)
    def chance(seed,*keys):
        x=seed
        for v,s in zip(keys,salts):x^=mix(v^s)
        return mix(x)
    vectors=[]
    for j in range(2048):
        key=[j*1973&mask,j%17,j%12,(j*7)%12,j%6+1,j%31]
        a=api.chance(*key);b=chance(*key)
        if a!=b:raise ValueError("Named chance parity failed")
        vectors.append([key,a])
    # Prospective gates fixed at 6 sigma. Distribution evidence is separate
    # from exact coupling; no claim of cartridge/sequential-PRNG replication.
    reports={}
    def categorical(name,counts,probabilities):
        deviations=[]
        for count,p in zip(counts,probabilities):
            expected=n*p;sigma=math.sqrt(n*p*(1-p));deviations.append(abs(count-expected)/sigma if sigma else 0)
        if max(deviations)>6:raise ValueError(f"Distribution failed: {name}")
        reports[name]={"samples":n,"counts":counts,"probabilities":probabilities,"max_sigma":max(deviations),"limit_sigma":6}
    rolls=[0]*16;ties={size:Counter() for size in (2,3,4)};retarget=[0,0];joint=[0]*4;target_rolls=[0]*256
    accuracy_counts={p:0 for p in (50,70,80,90)};secondary_counts={p:0 for p in (10,20,30,100)}
    crit_counts=[0]*5
    mid=api.ids["moves"];stage=[0]*7
    effect_moves={10:"icebeam",20:"shadowball",30:"scald",100:"zapcannon"}
    accuracy_moves={50:"zapcannon",70:"focusblast",80:"headsmash",90:"dracometeor"}
    actions=[{"id":j+1,"order":0,"priority":0,"speed":100,"sub_order":0,"effect_order":0} for j in range(4)]
    for sample in range(n):
        roll=api.chance(sample,5,0,2,5,0);rolls[roll*16>>32]+=1
        for size in (2,3,4):
            tie=api.evaluate("order",{"count":size,"actions":actions,"draws":[api.chance(sample,5,0,0,1,j) for j in range(3)]})
            ties[size][tuple(tie["ids"][:size])]+=1
        target=api.evaluate("targets",{"source":0,"kind":0,"target_loc":0,"alive":[1,1,1,1],
            "draw":api.chance(sample,5,0,2,2,0),"original_target":-1,"redirects":[-1]*4})
        retarget[target["slots"][0]-2]+=1
        a=int((api.chance(sample,5,0,2,3,0)*100>>32)<70)
        c=api.critical(api.chance(sample,5,0,2,4,0),1)
        joint[a*2+c]+=1
        r1=roll*16>>32;r2=api.chance(sample,5,0,3,5,0)*16>>32;target_rolls[r1*16+r2]+=1
        for ratio in range(1,5):crit_counts[ratio]+=api.critical(api.chance(sample,5,0,2,4,0),ratio)
        for p,move in accuracy_moves.items():
            accuracy_counts[p]+=api.evaluate("accuracy",{"move_id":mid[move],"draw":api.chance(sample,5,0,2,3,0)})["hit"]
        for p,move in effect_moves.items():
            secondary_counts[p]+=api.evaluate("effects",{"move_id":mid[move],"secondary":1,"draw":api.chance(sample,5,0,2,6,0),
                "stages":stage,"self_stages":stage})["triggered"]
    categorical("damage_roll",rolls,[1/16]*16)
    for size in (2,3,4):
        permutations=list(itertools.permutations(range(1,size+1)))
        categorical(f"{size}_way_tie",[ties[size][p] for p in permutations],[1/len(permutations)]*len(permutations))
    categorical("retarget",retarget,[0.5,0.5])
    categorical("accuracy_critical_joint",joint,[0.3*23/24,0.3/24,0.7*23/24,0.7/24])
    categorical("two_target_roll_joint",target_rolls,[1/256]*256)
    for ratio,p in ((1,1/24),(2,1/8),(3,0.5),(4,1)):
        categorical(f"critical_ratio_{ratio}",[crit_counts[ratio],n-crit_counts[ratio]],[p,1-p])
    for p,count in accuracy_counts.items():categorical(f"accuracy_{p}",[count,n-count],[p/100,1-p/100])
    for p,count in secondary_counts.items():categorical(f"secondary_{p}",[count,n-count],[p/100,1-p/100])
    return {"protocol_vectors":vectors,"distributions":reports,"scope":"Prepared chance rules only; game-level consumption/independence remains unverified"}


def check(out,build):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT / "tmp"):raise ValueError("Fresh workspace tmp output required")
    api=PreparedMechanics(build);out.mkdir(parents=True)
    data=json.loads(Path(api.build["artifacts"]["mechanics-data.json"]["path"]).read_text(encoding="utf-8"))
    schedule=make_schedule(api,data);write_json(out / "schedule.json",schedule)
    args=["node",str(ROOT / "scripts/selfplay_mechanics_oracle.js"),api.build["engine_root"],
        api.build["artifacts"]["cohort.json"]["path"],api.build["artifacts"]["dex.json"]["path"],
        str(out / "schedule.json"),str(out / "oracle.json")]
    started=time.perf_counter();run=subprocess.run(args,capture_output=True,text=True,timeout=180)
    oracle_seconds=time.perf_counter()-started
    write_json(out / "oracle-command.json",{"args":args,"exit_code":run.returncode,"stdout":run.stdout,"stderr":run.stderr,"elapsed_seconds":oracle_seconds})
    if run.returncode:raise RuntimeError(run.stderr)
    results=json.loads((out / "oracle.json").read_text(encoding="utf-8"))["results"]
    if len(results)!=len(schedule["rows"]):raise ValueError("Oracle dropped fixtures")
    measured=time.perf_counter();native=[];errors=[]
    for row,reference in zip(schedule["rows"],results):
        if row["id"]!=reference["id"]:raise ValueError("Oracle order differs")
        output=evaluate(api,row);expected=reference["expected"]
        native.append({"id":row["id"],"actual":output})
        if any(output.get(k)!=v for k,v in expected.items()):
            errors.append({"row":row,"expected":expected,"actual":output})
    native_seconds=time.perf_counter()-measured
    write_json(out / "native.json",native);write_json(out / "discrepancies.json",errors)
    if errors:raise ValueError(f"{len(errors)} discrepancies; first: {errors[0]}")
    print(json.dumps({"checked_rule_fixtures":len(native),"mismatches":0}),flush=True)
    sequence_sha=digest(native); timings=[native_seconds]
    for _ in range(2):
        repeated=[];measured=time.perf_counter()
        for row,reference in zip(schedule["rows"],results):
            output=evaluate(api,row)
            if any(output.get(k)!=v for k,v in reference["expected"].items()):
                raise ValueError("Repeated deterministic evaluation differs")
            repeated.append({"id":row["id"],"actual":output})
        timings.append(time.perf_counter()-measured)
        if digest(repeated)!=sequence_sha:raise ValueError("Repeated native sequence hash differs")
    native_seconds=statistics.median(timings)
    chance_started=time.perf_counter();chance=chance_checks(api,schedule["chance_samples"])
    write_json(out / "chance.json",chance)
    report={"schema":"prepared-mechanics-report-v1","fixtures":len(native),"per_kernel":dict(Counter(r["kind"] for r in schedule["rows"])),
        "mismatches":0,"complete_games":0,"admission_boundaries":0,"native_training_teams_admitted":0,
        "primitive_api_measurement":{"seconds":native_seconds,"fixtures_per_second":len(native)/native_seconds,
            "repetitions":3,"seconds_per_repetition":timings,"aggregation":"median", "sequence_sha256":sequence_sha,
            "includes":"Python structure validation/encoding, native FFI, output decoding, exact comparison and result accumulation",
            "excludes":"No complete games, policy inference, actor observations, resets/clones or file serialization"},
        "oracle_process_seconds":oracle_seconds,"chance_seconds":time.perf_counter()-chance_started,
        "chance_gates":len(chance["distributions"]),"chance_samples_per_gate":schedule["chance_samples"],
        "strength":"Unmeasured", "performance_replication":False,
        "limits":"Prepared hooks and effect proposals only; full dispatcher, native actor/canonical state and full-game gates remain pending"}
    write_json(out / "report.json",report)
    for name in SOURCES:
        target=out / "source" / name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT / name,target)
    payload={"schema":"prepared-mechanics-run-v1","format_id":REGULATION.doubles_format,
        "build":{"path":str(build.resolve()),"sha256":file_hash(build)},
        "reference_release":api.build["reference_release"],"corpus_sha256":api.build["corpus_sha256"],
        "source":{name:file_hash(ROOT / name) for name in SOURCES},"completion":report,
        "artifacts":{p.relative_to(out).as_posix():{"path":str(p),"sha256":file_hash(p)} for p in out.rglob("*") if p.is_file()}}
    write_json(out / "run-manifest.json",{**payload,"manifest_sha256":digest(payload)})
    print(json.dumps({"run":str(out / "run-manifest.json"),**report}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--build",type=Path,required=True);a=p.parse_args();check(a.out,a.build)
