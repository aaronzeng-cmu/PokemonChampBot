"""Bounded correction integration, learner/recovery and cached-reference parity."""
from pathlib import Path
import os,sys,json,copy,random,time,argparse,shutil
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from src.doubles.selfplay import archival_contract as a, experiment_checkpoint as checkpoint
from src.doubles.selfplay.campaign_preparation import binding,seal
from src.doubles.selfplay.provenance import digest,write_json
from src.doubles.selfplay import tactical_protocol as p, tactical_learning as l
from src.doubles.selfplay.tactical_corrections import CorrectionSession,audit_corrections,CONTRACT
from src.doubles.selfplay.session_checkpoint import source_guard
from src.doubles.selfplay.rollout_storage import loads
from src.doubles.selfplay.experiment_storage import GameWriter
from src.doubles.selfplay.batched_pilot import semantic_game
from src.doubles.selfplay.learning_experiment import population_rng,target
from src.doubles.selfplay.smoke_model import parameter_hash
from src.doubles.selfplay.smoke_ppo import update
from src.doubles.selfplay.diverse_host import run_owned
from src.doubles.selfplay.restricted_collector import PolicyDecision

OLD=ROOT/"tmp/selfplay-p3bp-proposal-07/run-manifest.json"
FAILED=ROOT/"tmp/selfplay-tactical-runs/8728353a6a9e4e03bc5e226605d7a4c3"

def contexts(seed,count):
    rng=random.Random(seed);rows=[]
    for i in range(count):
        f=(i//4 if count==128 else i//2)%32;side=i%2;mode=("cts","ots")[(i//2)%2]
        teams=[f,(f+1)%32]
        if side:teams.reverse()
        rows.append({"id":i,"context_id":digest(["correction-controls",seed,i]),"teams":teams,
            "mode":mode,"learner_side":side,"phase":"correction-integration-train-only",
            "seed":[rng.randrange(65536) for _ in range(4)],
            "permutations":[rng.sample(list(range(6)),6) for _ in range(2)],
            "policy_seeds":[rng.randrange(2**31) for _ in range(2)],"ensemble_member":0,"opponent":"predecessor"})
    return rows

def cold(basis,saved,out,arm,*,prefix=False):
    m=a.envelope(basis);source_guard(m);seed=m["design"]["training_seeds"][0]
    _,corpora=p.base_assets()
    models,opt,_=l.initialize(m,seed,arm)
    ct=a.envelope(saved)["contract"];dex=a.strict_json(Path(m["dex"]["path"]))
    with p.TacticalPool(m,binding(basis),corpora,purpose='final' if prefix else 'train') as pool:
        batch,_=l.restore(saved,models,opt,pool,ct,dex,config=m["learner"])
        games=batch.finish(time.perf_counter()+450,failure_path=out/"failure")
        rng=population_rng(batch.policy)
        writer=GameWriter(out/"games",batch.rows,parameter_hash(models["learner"]));writer.append(batch.rows,games);records=writer.finish()
        samples,_=l.pack_and_audit(models,batch.policy,games,batch.rows,m["learner"],for_ppo=not prefix)
        audit_corrections(m,'final' if prefix else 'train',batch.rows,games)
        metrics=None if prefix else update(models["learner"],opt,samples,m["learner"])
    return seal(out,{"schema":"correction-cold-recovery-v1","target":target(models,opt,rng),
        "hashes":[r["storage"]["sha256"] for r in records],"learning":metrics,"complete_games":len(games)})

def execute(out):
    assert not out.exists();out.mkdir()
    old=a.manifest(OLD);a.capsule(old,old["sources"])
    base,corpora=p.base_assets()
    names=p.source_names(base)|{"tests/fixtures/selfplay/p3bq_imprison_correction.json.gz"}
    m=copy.deepcopy(old);m["sources"]={n:binding(ROOT/n)["sha256"] for n in sorted(names)}
    assert all(m["sources"].get(n)==h for n,h in base["sources"].items())
    m["source_digest"]=digest(m["sources"]);m["request_correction_contract"]=dict(CONTRACT)
    m["schema"]="tactical-correction-diagnostic-basis-v1"
    m["launch_approved"]=m["training_contract_accepted"]=False
    m["diagnostic_scope"]="Train-only learner updates; exposed P3BQ final prefixes only for failure regression, never learned holdout scoring."
    basis=out/"basis";basis.mkdir()
    for n in m["sources"]:
        q=basis/"source"/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    basis_path=seal(basis,{k:v for k,v in m.items() if k not in ("artifacts","manifest_sha256")})
    source_guard(m)
    seed=m["design"]["training_seeds"][0];dex=a.strict_json(Path(m["dex"]["path"]))
    failures=loads((FAILED/"2026102901/control/final-evaluation/predecessor/failure-96/committed-evidence.json.gz").read_bytes())
    models,opt,_=l.initialize(m,seed)
    ck=torch.load(FAILED/"2026102901/control/round-23/after/state.pt",map_location="cpu",weights_only=True)
    for k,v in models.items():v.load_state_dict(ck["models"][k],strict=True)
    opt.load_state_dict(ck['optimizer'])
    prefix_rows=[];prefix_games=[];prefix_counts=[]
    real_correction_checkpoint=None
    with p.TacticalPool(m,binding(basis_path),corpora,purpose="final") as pool:
        for rec in failures["sessions"]:
            st=rec["state"];row=st["spec"];pop=l.TacticalPopulation(models,[row],12,dex)
            s=CorrectionSession(pool,rec["index"],row,st["team_ids"],st["version"],512,training=False)
            for expected in st["history"]:
                selected=pop.select_many(s.requests());predicted=s.staged_decisions(selected)
                original=[None if d is None else PolicyDecision(**d) for d in expected['decisions']]
                assert [None if d is None else d.candidate for d in predicted]==[None if d is None else d.candidate for d in original]
                assert all(d is None or abs(d.log_probability-o.log_probability)<=5e-4 and abs(d.value-o.value)<=5e-4 for d,o in zip(predicted,original,strict=True))
                actual=s.advance(original)
                assert actual==expected,"Unchanged committed prefix diverged"
            while s.game is None:
                selected=pop.select_many(s.requests());event=s.advance(s.staged_decisions(selected))
                if rec['index']==4 and 'correction_side' in event and real_correction_checkpoint is None:
                    live=l.TacticalCollector.__new__(l.TacticalCollector)
                    live.pool,live.team_ids,live.rows=pool,list(pool.ids),[row]
                    live.maximum_batch,live.maximum_boundaries,live.training=12,512,False
                    live.policy,live.cursor,live.ticks,live.sessions,live.completed=pop,1,0,{rec['index']:s},{}
                    ct=l.contract(m,basis_path,seed,'control',diagnostic=True)
                    real_correction_checkpoint=checkpoint.save(out/'corrected-live',models,opt,live,ct,{'games':1536,'steps':304})
            l.pack_and_audit(models,pop,[s.game],[row],m["learner"],for_ppo=False)
            replay=audit_corrections(m,"final",[row],[s.game])
            if rec['index']==4:
                cold_out=out/'corrected-cold';cold_out.mkdir()
                command=run_owned([sys.executable,'-u',str(Path(__file__).resolve()),'_recover_prefix',
                    '--basis',str(basis_path),'--saved',str(real_correction_checkpoint),'--out',str(cold_out),'--arm','control'],
                    out/'corrected-recovery-command',{'wall_seconds':450,'cpu_seconds':900,'rss_bytes':8*2**30,'output_bytes':2*2**30},[cold_out])
                assert command['normal_completion'] and command['exit_code']==0
                recovered=a.manifest(cold_out/'run-manifest.json')
                assert recovered['target']==target(models,opt,population_rng(pop))
                assert recovered['hashes']==[__import__('hashlib').sha256(__import__('src.doubles.selfplay.rollout_storage',fromlist=['dumps']).dumps(s.game)).hexdigest()]
            prefix_rows.append(row);prefix_games.append(s.game);prefix_counts.append(dict(index=rec["index"],game=row["id"],prefix=len(st["history"]),replay=replay))
    writer=GameWriter(out/"repaired-prefix-games",prefix_rows,"mixed-exact-historical-versions")
    writer.append(prefix_rows,prefix_games);writer.finish()
    assert any(g.get("reference_corrections") for g in prefix_games)
    del models,opt,ck
    cases=[]
    for arm in ("control","typed-teacher-mixed"):
        folder=out/arm;folder.mkdir()
        models,opt,_=l.initialize(m,seed,arm)
        ct=l.contract(m,basis_path,seed,arm,diagnostic=True)
        initial=checkpoint.save(folder/"initial",models,opt,None,ct,{"games":0,"steps":256})
        training=contexts(2026103001,64)
        with p.TacticalPool(m,binding(basis_path),corpora) as pool:
            r=l.rollout(folder/"round",pool,models,opt,training,m,ct,{"games":0,"steps":256},
                time.perf_counter()+450,training=False,pause=True)
        # The passive update audit independently restores both model/Adam
        # boundaries. The cold worker separately replays pending choices.
        check_models,check_opt,_=l.initialize(m,seed,arm)
        l.audit_round(folder/"round",m,check_models,check_opt,ct,training,initial,256,dex)
        del check_models,check_opt
        live=folder/"round/live/run-manifest.json";cold_out=folder/"cold";cold_out.mkdir()
        command=run_owned([sys.executable,"-u",str(Path(__file__).resolve()),"_recover",
            "--basis",str(basis_path),"--saved",str(live),"--out",str(cold_out),"--arm",arm],
            folder/"recovery-command",{"wall_seconds":450,"cpu_seconds":900,"rss_bytes":8*2**30,"output_bytes":2*2**30},[cold_out])
        assert command["normal_completion"] and type(command["exit_code"]) is int and command["exit_code"]==0
        recovered=a.manifest(cold_out/"run-manifest.json")
        assert recovered["target"]==r["target"] and recovered["hashes"]==r["hashes"] and recovered["learning"]==r["learning"]
        controls=contexts(2026103002,128);hashes={};counts={}
        for optimized in (False,True):
            name="cached" if optimized else "original"
            records=[];boundary=0
            writer=GameWriter(folder/name,controls,parameter_hash(models["learner"]))
            with p.TacticalPool(m,binding(basis_path),corpora,optimized=optimized) as pool:
                for start in range(0,len(controls),32):
                    part=controls[start:start+32]
                    batch=l.TacticalCollector(pool,pool.ids,models,part,dex=dex)
                    games=batch.finish(time.perf_counter()+300,failure_path=folder/f"{name}-failure-{start}")
                    l.pack_and_audit(models,batch.policy,games,part,m["learner"],for_ppo=False)
                    audit_corrections(m,"train",part,games)
                    writer.append(part,games)
                    records += [digest(semantic_game(g)) for g in games]
                    boundary += sum(g["boundaries"] for g in games)
            writer.finish();hashes[name]=records;counts[name]={"games":128,"boundaries":boundary}
        assert hashes["original"]==hashes["cached"],"Original/cached learned trajectories differ"
        cases.append({"arm":arm,"training_games":64,"optimizer_steps":r["learning"]["optimizer_steps"],
            "update_audit":r["update_audit"],"recovery":binding(cold_out/"run-manifest.json"),"controls":counts,
            "role_modes":[["cts",0],["cts",1],["ots",0],["ots",1]],"families":32})
        print(json.dumps({"case_complete":arm,"counts":counts}),flush=True)
        del models,opt
    source_guard(m)
    return seal(out,{"schema":"tactical-correction-integration-diagnostic-v1","passed":True,"basis":binding(basis_path),
        "source_digest":m["source_digest"],"prior_proposal":binding(OLD),
        "frozen_failed_attempt":binding(ROOT/"tmp/selfplay-p3bq-failure-release-01/run-manifest.json"),
        "request_correction_contract":CONTRACT,"prefix_regressions":prefix_counts,"cases":cases,
        "primary_training_credit":0,"new_admission":0,"long_launch_approved":False,
        "competitive_strength_claim":False,"unique_producer_games":645,"cold_recovery_replays":129,
        "real_request_correction_checkpoint":binding(real_correction_checkpoint),
        "optimizer_steps":4,"native_teams":3,"reference_teams":32})

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("mode",choices=["run","_recover","_recover_prefix"])
    ap.add_argument("--out",type=Path,required=True);ap.add_argument("--basis",type=Path);ap.add_argument("--saved",type=Path);ap.add_argument("--arm")
    args=ap.parse_args()
    result=execute(args.out.resolve()) if args.mode=="run" else cold(args.basis,args.saved,args.out,args.arm,prefix=args.mode=='_recover_prefix')
    print(json.dumps(binding(result)))

