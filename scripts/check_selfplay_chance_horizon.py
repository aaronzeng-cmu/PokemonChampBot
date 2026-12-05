"""Targeted startup/semantic chance and restored continuations through two full ties."""
from __future__ import annotations
import argparse,concurrent.futures,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_preview import reset
from scripts.check_selfplay_logging_horizon import stored_actor,js_digest
from scripts.check_selfplay_battle import difference
from src.doubles.selfplay.chance import NativeChancePool
from src.doubles.selfplay.general_observation import project_actor
from src.doubles.selfplay.provenance import digest,file_hash,write_json

def check(out,build_path,schedule_path):
    out=out.resolve();b=verify_manifest(build_path);rows=json.loads(schedule_path.read_text())['games']
    if out.exists() or not out.is_relative_to(ROOT/'tmp') or len(rows)!=2 or any(r.get('patches') or r['cap']!=1002 for r in rows):raise ValueError('Fresh output and exact two full cases required')
    out.mkdir(parents=True);shutil.copyfile(schedule_path,out/'schedule.json')
    source_names=('scripts/check_selfplay_chance_horizon.py','scripts/selfplay_chance_horizon.js','scripts/selfplay_chance_state.js','scripts/selfplay_reference_env.js','scripts/selfplay_actions.js','scripts/selfplay_knowledge.js','scripts/selfplay_logging_state.js','scripts/selfplay_dependencies_state.js','scripts/selfplay_general_observation.js','scripts/check_selfplay_logging_horizon.py','src/doubles/selfplay/chance.py')
    source_hashes={n:file_hash(ROOT/n) for n in source_names}
    def generate(pair):
        i,row=pair;p=out/str(i);p.mkdir();write_json(p/'schedule.json',{'games':[row]})
        args=['node',str(ROOT/'scripts/selfplay_chance_horizon.js'),str(build_path.resolve()),str(p/'schedule.json'),str(p/'reference.jsonl')]
        r=subprocess.run(args,capture_output=True,text=True,timeout=1800);write_json(p/'reference-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(r.stderr)
        return p/'reference.jsonl'
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:paths=list(ex.map(generate,enumerate(rows)))
    old_path=ROOT/'tmp/selfplay-p3s-horizon-final-04/run-manifest.json';old=verify_manifest(old_path)
    old_frames={}
    with Path(old['artifacts']['reference.jsonl']['path']).open(encoding='utf-8') as f:
        for line in f:
            frame=json.loads(line)
            if frame['stage']=='boundary' and frame['n']==999:old_frames[frame['id']]=frame
    if json.loads(Path(old['artifacts']['schedule.json']['path']).read_text())['games']!=rows:raise ValueError('Unchanged source horizon cases required')
    count=games=restored=0;hashes=[]
    def equal(a,z,label):
        if d:=difference(a,z):raise ValueError(label+' '+str(d)[:1200])
    with NativeChancePool(build_path,2) as pool:
        for row,path in zip(rows,paths,strict=True):
            with path.open(encoding='utf-8') as f:
                for line in f:
                    frame=json.loads(line);stage=frame['stage']
                    if stage=='preview':reset(pool,row);equal(pool.startup_chance_trusted(0),frame['chance']['startup'],'preview')
                    elif stage=='initial':state=pool.submit_preview_diagnostic(0,[row['bring'][:4],row['bring'][4:]],0);equal({'startup':pool.startup_chance_trusted(0),'semantic':pool.semantic_chance_trusted(0)},frame['chance'],'entry')
                    elif stage=='boundary':
                        snap=pool.snapshot_trusted(0);pool.restore_trusted(1,snap);pool.free_snapshot(snap)
                        revision=state['core']['roster']['revision'];state=pool.step_diagnostic(0,frame['choices'],revision);clone=pool.step_diagnostic(1,frame['choices'],revision);equal(state,clone,'restored-state')
                        for index in (0,1):
                            equal(pool.rewards_diagnostic(index),frame['rewards'],'reward');equal({'startup':pool.startup_chance_trusted(index),'semantic':pool.semantic_chance_trusted(index)},frame['chance'],'complete-chance');equal(pool.future_trusted(index,2),frame['trace'],'ordered-words')
                        hashes.append(digest(frame['chance']));count+=1;restored+=1
                        if frame['terminal']:
                            values={k:getattr(pool,k+'_trusted')(0) for k in ('dependencies','queue','forward','payload','constructor','transport','control','retention','callbacks')};values['future']=pool.future_trusted(0)
                            values['components']=[pool.side_components(0,s) for s in range(2)];values['journals']=[pool.public_journal(0,s) for s in range(2)]
                            values['views']=[pool.preview_view(0,s) for s in range(2)];values['actors']=[stored_actor(pool.preview_actor(0,s)) for s in range(2)]
                            for k,value in values.items():equal(js_digest(value),old_frames[row['id']]['hashes'][k],'preserved-terminal-'+k)
                            equal(pool.future_trusted(0,1),pool.future_trusted(1,1),'terminal-complete-snapshot')
                    elif stage=='end':
                        equal(pool.logging_trusted(0),frame['logging'],'terminal-raw-protocol');equal([pool.preview_view(0,s) for s in range(2)],frame['views'],'terminal-views')
                        for s in range(2):equal(stored_actor(pool.preview_actor(0,s)),frame['actors'][s],'terminal-actor');equal(stored_actor(project_actor(frame['views'][s],pool.dex)),frame['actors'][s],'terminal-python-actor')
                        equal((state['core']['roster']['turn'],state['winner']),(1001,2),'full-tie');games+=1
                    else:raise ValueError('Unknown frame')
    if (games,count,restored)!=(2,2000,2000):raise ValueError('Incomplete targeted horizon')
    for name,sha in source_hashes.items():
        if file_hash(ROOT/name)!=sha:raise ValueError('Horizon source changed')
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    payload={'schema':'native-chance-horizon-v1','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},'complete_diagnostic_games':games,'chance_boundaries':count,'restored_chance_boundaries':restored,'terminal_complete_snapshot_comparisons':2,'terminal_all_previous_export_comparisons':2,'native_sequence_sha256':digest(hashes),'errors':0,'native_training_teams_admitted':0,
        'scope':'Fresh full legal startup/semantic/ordered-word/reward/restored-state checks at all 2000 boundaries; full actors/raw logs/all previous exports/complete raw snapshots at terminal only. Earlier complete P3s horizon is separately verified, not claimed freshly rerun at every boundary.',
        'artifacts':{**{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()},'previous-full-horizon':{'path':str(old_path),'sha256':file_hash(old_path)}}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--schedule',type=Path,required=True);a=p.parse_args();check(a.out,a.build,a.schedule)
