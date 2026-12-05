"""Read-only replay of stored three-team learner diagnostic receipts and gates."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from src.doubles.selfplay import archival_contract as archive, rollout_storage as storage
from src.doubles.selfplay.batched_pilot import semantic_game
from src.doubles.selfplay.campaign_preparation import binding, fresh_output, seal
from src.doubles.selfplay.coordinate_policy import CoordinateModel
from src.doubles.selfplay.provenance import digest, file_hash
from src.doubles.selfplay.restricted_capability import require
from src.doubles.selfplay.smoke_model import seed_runtime, parameter_hash
from src.doubles.selfplay.smoke_ppo import load_checkpoint
from src.doubles.selfplay.batched_pilot import optimizer_for
from src.doubles.selfplay.three_team_learner import load_plan
from src.doubles.selfplay.three_team_learner_diagnostic import checked_samples, coordinate_audit


def audit(path,sha,out):
    out=fresh_output(out);path=Path(path).resolve()
    require(file_hash(path)==sha,'Diagnostic manifest hash changed')
    d=archive.manifest(path);m,rows,_,_=load_plan(d['plan']['path'],d['plan']['sha256'])
    require(d['schema']=='three-team-learner-diagnostic-v1' and d['passed'] is True
        and d['optimizer_steps']==0 and d['training_credit']==0,'Complete zero-update diagnostic required')
    root=path.parent;ct=archive.strict_json(root/'contract.json');seed_runtime(m['design']['seed'])
    model=CoordinateModel(m['learner']['model'],m['vocabulary']).eval();optimizer=optimizer_for(model,m['learner'])
    load_checkpoint(root/'initial/run-manifest.json',file_hash(root/'initial/run-manifest.json'),model,optimizer,ct)
    require(parameter_hash(model)==d['initial_parameter_sha256'] and not optimizer.state,'Initial state changed')
    groups={};count=boundaries=decisions=0;probability_audits=[]
    for folder,schedule in [('native',rows['diagnostic']),('reference',rows['diagnostic']),
            ('resumed/games',rows['diagnostic'])]+[(f'benchmark/{r["device"]}-{r["width"]}',rows['benchmark']) for r in d['benchmark']['measurements']]:
        records=archive.strict_json(root/folder/'games.json')
        require([r['id'] for r in records]==[r['id'] for r in schedule],'Stored schedule coverage changed')
        games=[]
        for record in records:
            game=storage.read(root/folder/record['file'],record['storage']['sha256'])
            require(record['complete'] is True and record['boundaries']==game['boundaries']
                and record['semantic_sha256']==digest(semantic_game(game)),'Trajectory receipt mismatch')
            games.append(game);count+=1;boundaries+=game['boundaries'];decisions+=game['actor_decisions']
        groups[folder]=games
        device=folder.split('/')[1].rsplit('-',1)[0] if folder.startswith('benchmark/') else 'cpu'
        model=model.to(device)
        _,recheck=checked_samples(games,model,parameter_hash(model),m['learner'])
        probability_audits.append({'folder':folder,'device':device,'samples':recheck['samples'],
            'maximum_behavior_errors':recheck['maximum_behavior_errors'],'maximum_gae_error':recheck['maximum_gae_error']})
    model=model.cpu()
    native=groups['native'];require(native==groups['reference']==groups['resumed/games'],'Saved recovery/reference trajectories differ')
    require([digest(g) for g in native]==d['full_trajectory_hashes'],'Full canonical trajectory hashes changed')
    _,checks=checked_samples(native,model,parameter_hash(model),m['learner'])
    require(all(checks[k]==d['checks'][k] for k in ('samples','preview_samples','maximum_behavior_errors','maximum_gae_error')),
        'Behavior/GAE audit did not reproduce')
    coords=coordinate_audit(native);require(coords==d['coordinate_checks'],'Coordinate audit changed')
    resume=archive.manifest(archive.checked(d['resume']))
    require(resume['prefix_replay_boundaries']==d['prefix_replay_boundaries'] and resume['games']==18,'Recovery receipt changed')
    command=archive.strict_json(root/'resume-command/command.json')
    require(type(command['actual_exit']) is int and command['actual_exit']==0 and command['timeout'] is False,
        'Durable recovery exit required')
    toy=archive.manifest(archive.checked(d['tasks']))
    require(toy['passed'] and toy['sources']==m['sources'] and toy['fixture_inputs']==m['fixture_inputs'],
        'Toy source/fixture lineage changed')
    # Reload each independently trained toy and recompute its oracle probabilities.
    from src.doubles.selfplay.coordinate_tasks import dataset, encoded_task
    from src.doubles.selfplay.smoke_model import collate
    tasks=dataset(archive.strict_json(archive.checked(m['dex'])))
    for result in toy['results']:
        seed_runtime(m['coordinates']['tasks']['seed']);device=toy['device']
        learned=CoordinateModel(m['learner']['model'],m['vocabulary']).to(device).eval()
        learned.load_state_dict(torch.load(Path(d['tasks']['path']).parent/result['name']/'diagnostic-model.pt',map_location=device,weights_only=True))
        encoded,targets=encoded_task(tasks[result['name']],learned.config)
        with torch.no_grad():
            lp,_,_=learned(collate(encoded,device));prob=lp.gather(1,torch.tensor(targets,device=device)[:,None]).flatten().exp().cpu().tolist()
        require(prob==result['final_probabilities'] and min(prob)>=.8 and bool((lp.argmax(1)==torch.tensor(targets,device=device)).all()),
            'Learnability gate failed to reproduce')
    require(count==d['complete_game_executions'] and boundaries==d['boundary_executions'],'Exact execution accounting changed')
    out.mkdir()
    return seal(out,{'schema':'three-team-learner-artifact-audit-v1','diagnostic':binding(path),'plan':d['plan'],
        'source_digest':m['source_digest'],'complete_games':count,'boundaries':boundaries,'decisions':decisions,
        'behavior_and_gae_checks':checks,'coordinate_checks':coords,'toy_tasks_recomputed':len(tasks),
        'probability_audits':probability_audits,
        'reference_pass':True,'resume_pass':True,'passed':True,'new_battles':0,'optimizer_steps':0,
        'training_teams_admitted':3,'learner_review_required':True,'strength':'unmeasured'})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--diagnostic',type=Path,required=True)
    p.add_argument('--sha256',required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    print(audit(a.diagnostic,a.sha256,a.out))
