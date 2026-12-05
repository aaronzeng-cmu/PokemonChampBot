"""Prospective native preview actors/orders plus unchanged lifecycle regression."""
from __future__ import annotations
import argparse
import itertools
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import compare_state, difference, projection, sorted_menus
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.preview import NativePreviewPool
from src.doubles.selfplay.provenance import digest,file_hash,write_json

SOURCES=('scripts/check_selfplay_preview.py','scripts/selfplay_preview_oracle.js',
         'scripts/selfplay_battle_oracle.js','scripts/selfplay_general_observation.js',
         'src/doubles/selfplay/general_observation.py','scripts/check_selfplay_battle.py')


def entry(state):
    r=state['core']['roster'];brought=[r['brought'][s*6:s*6+4] for s in range(2)]
    selected=set(sum(brought,[]))
    return {'turn':r['turn'],'phase':'move','revision':[r['revision']]*2,'active':r['active'],
        'brought':brought,'terrain':r['terrain'],'terrain_turns':r['terrain_turns'],
        'stages':[p['stages'] if u in selected else None for u,p in enumerate(r['mons'])]}


def prospective(games=64):
    if type(games) is not int or games<8:raise ValueError('At least eight games for all orientations/modes')
    rng=random.Random(827113);rows=[]
    for i in range(games):
        seed=rng.randrange(65536)
        rows.append({'id':i,'seed':seed,'construction_seed':[seed,12,13,14],
            'teams':([0,1],[1,0],[0,0],[1,1])[i%4],'permutations':[rng.sample(list(range(6)),6) for _ in range(2)],
            'bring':sum([rng.sample(list(range(6)),4) for _ in range(2)],[]),'mode':'cts' if i//4%2==0 else 'ots','cap':200})
    previews=[{**r,'selections':[ [r['bring'][:4],r['bring'][4:]] ]} for r in rows]
    orders=[list(xs) for xs in itertools.permutations(range(6),4)]
    for i in range(8):
        base=rows[i]
        previews.append({**base,'id':games+i,'exhaustive':True,
            'selections':[[xs,orders[(37*n+11)%360]] for n,xs in enumerate(orders)]})
    return {'schema':'native-preview-schedule-v1','origin':'Project prospective offline diagnostic defaults; no author setting',
        'games':rows,'previews':previews,'policy':'uniform-complete-reference-joint-menu-v1','admission':False}


def run_oracle(out,build,script,schedule,result):
    args=['node',str(ROOT/script),build['engine_root'],build['artifacts']['cohort.json']['path'],build['artifacts']['dex.json']['path'],str(schedule),str(result)]
    start=time.perf_counter();run=subprocess.run(args,capture_output=True,text=True,timeout=600)
    write_json(out/(result.stem+'-command.json'),{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr,'seconds':time.perf_counter()-start})
    if run.returncode:raise RuntimeError(run.stderr)
    return json.loads(result.read_text())


def reset(pool,row,index=0):
    return pool.reset_preview_diagnostic(index,row['construction_seed'],row['seed'],row['teams'],row['permutations'],row['mode'])


def check(out,build_path,games=64):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    build=verify_manifest(build_path);schedule=prospective(games);out.mkdir(parents=True)
    write_json(out/'schedule.json',schedule)
    refs=run_oracle(out,build,'scripts/selfplay_preview_oracle.js',out/'schedule.json',out/'preview-reference.json')
    games_ref=run_oracle(out,build,'scripts/selfplay_battle_oracle.js',out/'schedule.json',out/'battle-reference.json')
    errors=[];counts={'preview_actor_sides':0,'preview_selections':0,'constructor_checks':0,'projected_battle_boundaries':0,'complete_diagnostic_games':0,'menu_checks':0,'snapshot_checks':0}
    hashes=[];start=time.perf_counter()
    with NativePreviewPool(build_path,width=2) as pool:
        def compare(a,b,where):
            if d:=difference(a,b):raise ValueError(json.dumps({'where':where,'difference':d}))
        for row,ref in zip(schedule['previews'],refs,strict=True):
            try:
                state=reset(pool,row)
                compare({k:state[k] for k in ref['construction']},ref['construction'],'construction')
                counts['constructor_checks']+=1
                for side in range(2):
                    view=pool.preview_view(0,side);native=pool.preview_actor(0,side).as_json()
                    compare(view,ref['views'][side],'full-preview-dto')
                    compare(native,ref['actors'][side],'independent-js-adapter')
                    compare(native,project_actor(ref['views'][side],pool.dex).as_json(),'independent-python-adapter')
                    counts['preview_actor_sides']+=1
                root=pool.snapshot_trusted(0)
                try:
                    for orders,chosen in zip(row['selections'],ref['selections'],strict=True):
                        pool.restore_trusted(0,root);pool.restore_trusted(1,root)
                        state=pool.submit_preview_diagnostic(0,orders,0);clone=pool.submit_preview_diagnostic(1,orders,0)
                        compare(state,clone,'preview-clone')
                        compare(pool.preview_state_trusted(0),pool.preview_state_trusted(1),'preview-owned-state')
                        compare(pool.history_trusted(0),pool.history_trusted(1),'preview-entry-native-history')
                        compare(entry(state),chosen['entry'],'selected-entry-projection')
                        compare(pool.rewards_diagnostic(0),chosen['rewards'],'preview-rewards')
                        counts['preview_selections']+=1;counts['snapshot_checks']+=1
                finally:pool.free_snapshot(root)
                hashes.append(digest({'preview':ref['views'],'selected':pool.preview_state_trusted(0),'native_entry':state,'history':pool.history_trusted(0)}))
            except ValueError as exc:errors.append({'kind':'preview','case':row['id'],'error':str(exc)})
        for row,ref in zip(schedule['games'],games_ref,strict=True):
            try:
                reset(pool,row);state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0)
                compare(compare_state(projection(state,pool.ids['moves']['struggle']),ref['initial']['state']),None,'initial-trusted-projection')
                compare(sorted_menus(pool.menus_diagnostic(0)),sorted_menus(ref['initial']['menus']),'initial-menu');counts['menu_checks']+=2
                for n,b in enumerate(ref['boundaries']):
                    root=pool.snapshot_trusted(0);pool.restore_trusted(1,root);pool.free_snapshot(root)
                    revision=state['core']['roster']['revision']
                    state=pool.step_diagnostic(0,b['choices'],revision);clone=pool.step_diagnostic(1,b['choices'],revision)
                    compare(state,clone,'battle-clone');compare(pool.preview_state_trusted(0),pool.preview_state_trusted(1),'owned-metadata')
                    compare(pool.history_trusted(0),pool.history_trusted(1),'owned-history')
                    compare(compare_state(projection(state,pool.ids['moves']['struggle']),b['state']),None,'trusted-projection')
                    compare(sorted_menus(pool.menus_diagnostic(0)),sorted_menus(b['menus']),'menus')
                    compare(pool.rewards_diagnostic(0),b['rewards'],'rewards');compare(pool.rewards_diagnostic(1),b['rewards'],'clone-rewards')
                    compare(pool.rewards_diagnostic(0),[0,0],'duplicate-rewards')
                    counts['projected_battle_boundaries']+=1;counts['menu_checks']+=2;counts['snapshot_checks']+=1
                if not ref['complete'] or state['core']['roster']['phase']!=4:raise ValueError('Incomplete diagnostic game')
                counts['complete_diagnostic_games']+=1
                hashes.append(digest({'state':state,'preview':pool.preview_state_trusted(0),'history':pool.history_trusted(0)}))
            except ValueError as exc:errors.append({'kind':'battle','game':row['id'],'error':str(exc)})
    seconds=time.perf_counter()-start;write_json(out/'errors.json',errors)
    for name in SOURCES:
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'native-preview-run-v1','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},
        **counts,'errors':len(errors),'native_check_seconds':seconds,'native_sequence_sha256':digest(hashes),
        'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured',
        'comparison_scope':'Complete preview DTO + native general-doubles-v2 vs two independent adapters; post-preview trusted projection only',
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
    if errors:print(json.dumps(errors[:3]))
    if errors or counts['complete_diagnostic_games']!=games:raise SystemExit(1)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True,type=Path);p.add_argument('--build',required=True,type=Path);p.add_argument('--games',type=int,default=64)
    a=p.parse_args();check(a.out,a.build,a.games)
