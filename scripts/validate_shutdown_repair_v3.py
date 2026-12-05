"""Bounded new-basis lifecycle validation; never claims or restarts a campaign."""
from pathlib import Path
import argparse, os, sys, time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['lifecycle','_recover','capture'])
    p.add_argument('--out',required=True);p.add_argument('--root');p.add_argument('--saved')
    a=p.parse_args();os.chdir(ROOT)
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG')!=':4096:8':raise RuntimeError('Exact CUDA workspace required')
    from src.doubles.selfplay import archival_contract as archive
    from src.doubles.selfplay.campaign_preparation import binding,seal
    from src.doubles.selfplay.owned_host_v3 import run_owned
    proposal=ROOT/'tmp/selfplay-p3bt-proposal-01/run-manifest.json'
    sha='fc9e0794b6bc50965e60777eb09a44a18508e01ba3132106750eba378cd3f81f'
    out=Path(a.out).resolve()
    if a.command=='capture':
        assert not out.exists()
        worker=out.parent/(out.name+'-result')
        assert not worker.exists()
        result=run_owned([sys.executable,'-u',str(Path(__file__).resolve()),'lifecycle','--out',str(worker)],
            out,{'wall_seconds':1200,'cpu_seconds':2400,'rss_bytes':8*2**30,'output_bytes':3*2**30},[out,worker])
        print(result,flush=True)
        if not result['normal_completion']:raise RuntimeError('Representative lifecycle failed;preserve evidence')
        return
    if a.command=='_recover':
        from src.doubles.selfplay.competence_campaign import recovery
        print(recovery(proposal,sha,None,None,Path(a.root),Path(a.saved),out,diagnostic=True),flush=True)
        return
    from src.doubles.selfplay.competence_protocol import load,CompetencePool
    from src.doubles.selfplay.competence_learning import initialize,session_contract
    from src.doubles.selfplay import experiment_checkpoint as checkpoint
    from src.doubles.selfplay.tactical_learning import rollout
    from src.doubles.selfplay.tactical_campaign import check_recovery
    from src.doubles.selfplay.three_team_pilot_audit import exact_manifest
    m,parent,historical,corpora=load(proposal,sha)
    assert not out.exists() and out.is_relative_to(ROOT/'tmp')
    out.mkdir();seed=m['design']['training_seeds'][0];arm='continuation'
    case=out/str(seed)/arm;case.mkdir(parents=True)
    models,optimizer,steps=initialize(m,parent,historical,seed)
    ct=session_contract(m,proposal,seed,arm,case,models,diagnostic=True)
    cursor={'games':0,'steps':steps}
    checkpoint.save(case/'initial',models,optimizer,None,ct,cursor)
    schedule=archive.strict_json(archive.checked(m['schedule']))
    deadline=time.perf_counter()+1000;receipts=[]
    with CompetencePool(m,binding(proposal),corpora) as pool:
        for i in range(2):
            rows=schedule[str(seed)][arm][64*i:64*(i+1)]
            r=rollout(case/f'round-{i}',pool,models,optimizer,rows,m,ct,cursor,deadline,pause=i==1)
            cursor=r['cursor'];receipts.append(r)
            if i==1:
                live=case/'round-1/live'
                command=run_owned([sys.executable,'-u',str(Path(__file__).resolve()),'_recover',
                    '--root',str(out),'--saved',str(live/'run-manifest.json'),'--out',str(live/'replay')],
                    case/'round-1/recovery-command',
                    {'wall_seconds':600,'cpu_seconds':1200,'rss_bytes':8*2**30,'output_bytes':2*2**30},[live/'replay'])
                assert command['normal_completion']
                check_recovery(exact_manifest(live/'replay/run-manifest.json'),r)
    assert pool._closed
    assert all(r['primary_training_credit']==0 for r in receipts)
    print(seal(out,{'schema':'shutdown-repair-representative-cuda-lifecycle-v1','passed':True,
        'proposal':binding(proposal),'validation_games':128,'cold_replay_games':64,
        'producer_ppo_steps':cursor['steps']-304,'cold_replayed_ppo_steps':receipts[1]['learning']['optimizer_steps'],
        'primary_training_credit':0,'campaign_launched':False,'original_campaign_finalized':False,
        'pool_explicitly_closed':True,'new_confirmation_evaluation_games':0}),flush=True)

if __name__=='__main__':main()
