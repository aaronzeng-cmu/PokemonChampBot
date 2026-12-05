"""Prospective complete-game native lifecycle differential (no admission)."""
from __future__ import annotations
import argparse
from collections import Counter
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
from src.doubles.selfplay.battle import NativeBattlePool
from src.doubles.selfplay.provenance import digest,file_hash,write_json


def projection(state,struggle_id):
    core=state['core'];r=core['roster']
    def pending(a):
        c=a['choice'];kind=a['kind'];u=a['uid'];p=r['mons'][u]
        return {'kind':kind,'uid':u,'slot':a['slot'],'move':p['moves'][c['slot']] if kind==1 and c['slot']<4 else struggle_id if kind==1 else 0,
                'target':c['target'] if kind==1 else 0,'switch_target':c['slot'] if kind in (2,6) else 0,'speed':a['speed'],'priority':a['priority']}
    return {'turn':r['turn'],'phase':r['phase'],'terrain':r['terrain'],'terrain_turns':r['terrain_turns'],
      'active':r['active'],'brought':[r['brought'][n*6:n*6+4] for n in range(2)],'mega_used':r['mega_used'],
      'force_switch':state['force_switch'],'draws':core['draw_counter'],'queue_draws':state['queue_draws'],'residual_draws':state['residual_draws'],
      'winner':state['winner'],'queue':[pending(a) for a in state['pending'][:state['pending_count']]],
      'mons':[{**{k:m[k] for k in ('species','base_species','item','ability','base_ability','hp','max_hp','stats','types','stages','status','pp','max_pp','active_turns','protect','stall_counter','last_move','mega_evolved')},
              'status_time':m['status_turns'] if m['status']==6 else 0,'stall_duration':m['stall_turn'],
              'active_move_actions':core['active_move_actions'][n],'flinch':core['flinch'][n]} for n,m in enumerate(r['mons'])]}


def difference(a,b,path=''):
    if type(a)!=type(b): return (path,a,b)
    if isinstance(a,dict):
        if a.keys()!=b.keys(): return (path+'.keys',list(a),list(b))
        for k in a:
            if d:=difference(a[k],b[k]): return (path+'.'+str(k)+d[0],d[1],d[2])
    elif isinstance(a,list):
        if len(a)!=len(b): return (path+'.length',len(a),len(b))
        for i,(x,y) in enumerate(zip(a,b)):
            if d:=difference(x,y): return (path+'.'+str(i)+d[0],d[1],d[2])
    elif a!=b: return (path,a,b)


def compare_state(native,reference):
    # Omitted original source sets are retained natively but pruned by Showdown.
    native={**native,'mons':[m if ref is not None else None for m,ref in zip(native['mons'],reference['mons'])]}
    return difference(native,reference)


def sorted_menus(menus):
    return [{'phase':m['phase'],'pairs':sorted([json.dumps(pair,sort_keys=True) for pair in m['pairs']])} for m in menus]


def check(out,build_path,games,cap,curated=False):
    if games<1 or cap<1: raise ValueError('Positive game and boundary caps required')
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'): raise ValueError('Fresh workspace tmp output required')
    build=verify_manifest(build_path);out.mkdir(parents=True);rng=random.Random(731114)
    rows=[]
    for i in range(games):
        teams=([0,1],[1,0],[0,0],[1,1])[i%4];orders=[rng.sample(list(range(6)),6) for _ in range(2)]
        rows.append({'id':i,'seed':rng.randrange(1<<32),'teams':teams,'permutations':orders,'bring':sum([rng.sample(list(range(6)),4) for _ in range(2)],[]),'mode':'cts' if i//4%2==0 else 'ots','cap':cap})
    if curated:
        rows=[]
        with NativeBattlePool(build_path) as pool:
            for i in range(games):
                case=i%5
                row={'id':i,'seed':i,'teams':[0,1],'permutations':[list(range(6))]*2,'bring':[1,2,0,5,0,1,2,5],
                     'mode':'cts' if i%2==0 else 'ots','cap':cap,'label':'PP-exhaustion-Struggle','patches':[]}
                if case==1: row.update(bring=[5,3,0,1,5,1,2,3],label='Parting-Shot-Competitive-cap')
                elif case==2: row.update(bring=[4,3,0,1,5,1,2,3],label='Parting-Shot-Good-as-Gold')
                elif case==3: row.update(bring=[3,0,1,2,1,2,3,4],label='Mega-Levitate')
                elif case==4: row.update(bring=[0,5,1,2,1,4,3,2],label='Mega-No-Guard')
                state=pool.reset_diagnostic(0,row['bring'],row['seed']);r=state['core']['roster']
                for slot,u in enumerate(r['active']):
                    p=r['mons'][u]
                    patch={'uid':u,'hp':p['hp'],'status':0,'status_time':0,'stages':p['stages'],'pp':p['pp'],
                           'active_move_actions':0,'stall_counter':0,'stall_duration':0}
                    if case==0: patch['pp']=[0]*4;row['patches'].append(patch)
                    if case==1 and u==5:
                        patch['stages']=[-6,0,6,0,0,0,0] if i//5%2==0 else [0,0,-6,0,0,0,0]
                        row['patches'].append(patch)
                def c(slot,target=0,mega=0): return {'kind':1,'slot':slot,'target':target,'mega':mega}
                if case==0: row['scripted']=[[c(4) for _ in range(4)]]
                elif case in (1,2): row['scripted']=[[c(1 if case==1 else 2),c(1),c(3,1),c(3)]]
                elif case==3: row['scripted']=[[c(0,2,1),c(0,1,0),c(1,1,1),c(0,1,0)]]
                else: row['scripted']=[[c(0,2,1),c(1),c(3),c(2)]]
                rows.append(row)
    schedule={'schema':'native-lifecycle-schedule-v1','policy':'uniform-complete-reference-joint-menu-v1','games':rows,
              'selection':'Frozen original teams; no moves or choices excluded','diagnostic_patches':curated}
    write_json(out/'schedule.json',schedule)
    args=['node',str(ROOT/'scripts/selfplay_battle_oracle.js'),build['engine_root'],build['artifacts']['cohort.json']['path'],build['artifacts']['dex.json']['path'],str(out/'schedule.json'),str(out/'reference.json')]
    start=time.perf_counter();run=subprocess.run(args,capture_output=True,text=True,timeout=600);reference_seconds=time.perf_counter()-start
    write_json(out/'oracle-command.json',{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
    if run.returncode: raise RuntimeError(run.stderr)
    refs=json.loads((out/'reference.json').read_text());mismatches=[];exits=[];boundaries=0;complete=0;menu_checks=0;durations=[];coverage=Counter();moves=Counter();events=Counter();hashes=[]
    with NativeBattlePool(build_path,width=2) as pool:
        for row,ref in zip(rows,refs):
            try:
                state=pool.reset_diagnostic(0,row['bring'],row['seed'],row['teams'],row['permutations'])
                for patch in row.get('patches',[]): pool.patch_diagnostic(0,**patch)
                state=pool.state_trusted(0)
                if d:=compare_state(projection(state,pool.ids['moves']['struggle']),ref['initial']['state']): mismatches.append({'game':row['id'],'boundary':-1,'difference':d});continue
                if d:=difference(sorted_menus(pool.menus_diagnostic(0)),sorted_menus(ref['initial']['menus'])): mismatches.append({'game':row['id'],'boundary':-1,'menu':d});continue
                menu_checks+=2
                start=time.perf_counter()
                for n,b in enumerate(ref['boundaries']):
                    snap=pool.snapshot_trusted(0)
                    state=pool.step_diagnostic(0,b['choices'],state['core']['roster']['revision'])
                    pool.restore_trusted(1,snap);pool.free_snapshot(snap)
                    clone=pool.step_diagnostic(1,b['choices'],state['core']['roster']['revision']-1)
                    if d:=difference(state,clone): mismatches.append({'game':row['id'],'boundary':n,'snapshot':d});break
                    if d:=compare_state(projection(state,pool.ids['moves']['struggle']),b['state']): mismatches.append({'game':row['id'],'boundary':n,'difference':d});break
                    if d:=difference(sorted_menus(pool.menus_diagnostic(0)),sorted_menus(b['menus'])): mismatches.append({'game':row['id'],'boundary':n,'menu':d});break
                    rewards=pool.rewards_diagnostic(0);clone_rewards=pool.rewards_diagnostic(1)
                    if d:=difference(rewards,b['rewards']): mismatches.append({'game':row['id'],'boundary':n,'rewards':d});break
                    if rewards!=clone_rewards or pool.rewards_diagnostic(0)!=[0,0]: raise ValueError('Reward delivery/snapshot mismatch')
                    boundaries+=1;menu_checks+=2
                else:
                    complete+=int(ref['complete']);durations.append(time.perf_counter()-start)
                    history=pool.history_trusted(0);hashes.append(digest({'state':pool.state_trusted(0),'history':history}))
                    for event in history:
                        events[event['kind']]+=1
                        if event['kind']==2: moves[event['detail']]+=1
                    for b in ref['boundaries']:
                        coverage['queue_tie_boundaries']+=b['state']['queue_draws']>0
                        coverage['residual_tie_boundaries']+=b['state']['residual_draws']>0
                        coverage['pivot_boundaries']+=b['state']['phase']==3
                        coverage['replacement_boundaries']+=b['state']['phase']==2
            except ValueError as exc: exits.append({'game':row['id'],'boundary':n if 'n' in locals() else -1,'error':str(exc)})
    write_json(out/'mismatches.json',mismatches);write_json(out/'domain-exits.json',exits)
    payload={'schema':'native-lifecycle-run-v1','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},
             'games_scheduled':games,'reference_complete_games':sum(r['complete'] for r in refs),'native_compared_complete_games':complete,
             'checked_boundaries':boundaries,'menu_checks':menu_checks,'mismatches':len(mismatches),'domain_exits':len(exits),
             'reference_seconds':reference_seconds,'native_checked_seconds':sum(durations),
             'coverage':dict(coverage),'move_pp_events':{str(k):v for k,v in moves.items()},
             'native_event_counts':{str(k):v for k,v in events.items()},'native_sequence_sha256':digest(hashes),
             'native_training_teams_admitted':0,'strength':'unmeasured','full_actor_and_canonical_gate':'incomplete',
             'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    for name in ('scripts/check_selfplay_battle.py','scripts/selfplay_battle_oracle.js'):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
        payload['artifacts'][target.relative_to(out).as_posix()]={'path':str(target),'sha256':file_hash(target)}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)})
    print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
    if mismatches: print(json.dumps(mismatches[:4]))
    if exits: print(json.dumps(exits[:4]))
    if mismatches or exits or complete!=games: raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True)
    p.add_argument('--games',type=int,default=16);p.add_argument('--cap',type=int,default=200);p.add_argument('--curated',action='store_true')
    a=p.parse_args();check(a.out,a.build,a.games,a.cap,a.curated)
