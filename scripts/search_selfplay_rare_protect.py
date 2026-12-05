"""Bounded selected-initial-seed search; never a natural-frequency campaign."""
from pathlib import Path
import argparse,json,sys,subprocess,shutil,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.doubles.selfplay.rare_protect import design,candidate,passes,contract,validate_schedule
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.corpus import verify_engine_manifest
from config.regulation import REGULATION
SOURCES=('scripts/search_selfplay_rare_protect.py','scripts/selfplay_rare_protect_profile.js','scripts/selfplay_rare_protect_policy.js','tools/selfplay_general/rare_protect_search.rs','src/doubles/selfplay/rare_protect.py','config/selfplay/rare_protect.json','config/selfplay/rare_protect_driver.json')
def search(out,build):
    out=out.resolve();d=design();contract()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    if file_hash(build)!=d['build_sha256']:raise ValueError('Exact frozen foundation required')
    b=verify_manifest(build)
    if b['format_id']!=REGULATION.doubles_format or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Wrong regulation/admission state')
    for n,r in b['artifacts'].items():
        if n.startswith('source/') and file_hash(ROOT/n.removeprefix('source/'))!=r['sha256']:raise ValueError('Native source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    out.mkdir(parents=True);hashes={n:file_hash(ROOT/n) for n in SOURCES}
    # Freeze before profiling/search; selected schedules are necessarily produced later.
    write_json(out/'search-freeze.json',{'build_sha256':file_hash(build),'sources':hashes,'design':d,'time_ns':time.time_ns()})
    def run(label,args):
        t=time.perf_counter();r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,encoding='utf-8',timeout=300)
        write_json(out/(label+'-command.json'),{'args':args,'cwd':str(ROOT),'timeout_seconds':300,'exit_code':r.returncode,'seconds':time.perf_counter()-t,'stdout':r.stdout,'stderr':r.stderr})
        if r.returncode:raise RuntimeError(label+': '+r.stderr[-2500:])
        return r
    run('supplied-profile',['node','scripts/selfplay_rare_protect_profile.js',str(build),str(out/'supplied-profile.json')]);profile=strict_json(out/'supplied-profile.json')
    if profile['constructor_words']!=d['prefix_constructor_words'] or profile['entry_words']!=d['prefix_entry_words'] or [r['ordinal'] for r in profile['calls'][:5]]!=d['protect_word_ordinals'] or [r['denominator'] for r in profile['calls'][:5]]!=d['protect_denominators'] or any(r['words']!=1 or r['numerator']!=1 for r in profile['calls']):raise ValueError('Supplied branch profile disagrees with frozen design')
    if [r['speed'] for r in profile['active']]!=[168,136,149,103] or [r['counter'] for r in profile['turns']]!=[3,9,27,81,243,729,729,729]:raise ValueError('Unexpected active prefix')
    tc=ROOT/strict_json(ROOT/'config/selfplay/p3b.json')['toolchain'];source=out/'rare_protect_search.rs';shutil.copyfile(ROOT/'tools/selfplay_general/rare_protect_search.rs',source)
    common=[str(tc/'bin/rustc.exe'),str(source),'--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld','-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes','-C','link-arg=--entry=mainCRTStartup']
    run('compile',common+['-o',str(out/'search.exe')]);run('test-compile',common+['--test','-o',str(out/'search-tests.exe')]);run('rust-tests',[str(out/'search-tests.exe')])
    result=json.loads(run('search',[str(out/'search.exe'),d['candidate_offset'],d['candidate_stride'],str(d['maximum_trials']),str(d['maximum_witnesses'])]).stdout);write_json(out/'search-result.json',result)
    indices=result['indices']
    if indices!=sorted(set(indices)) or result['limit']!=d['maximum_trials'] or result['maximum_witnesses']!=d['maximum_witnesses'] or not 0<result['trials']<=d['maximum_trials'] or len(indices)>d['maximum_witnesses'] or (len(indices)==d['maximum_witnesses'] and result['trials']!=indices[-1]+1) or (len(indices)<d['maximum_witnesses'] and result['trials']!=d['maximum_trials']):raise ValueError('Invalid search bounds/stop rule')
    rows=[]
    for i,index in enumerate(indices):
        seed=candidate(index)
        if index>=result['trials'] or not passes(seed):raise ValueError('Candidate constraint failed independent Python words')
        rows.append({'id':f'p3ab-selected-{i:02d}','chance_mode':'gen5','seed':d['policy_seed'],'construction_seed':seed,**{k:d[k] for k in ('teams','permutations','bring','mode')},'cap':d['complete_game_cap'],'mechanics_policy':d['policy']})
    if rows:
        schedule={'schema':contract()['schedule_schema'],'origin':'Outcome-selected bounded initial-seed witnesses; zero frequency/admission credit','design_sha256':file_hash(ROOT/'config/selfplay/rare_protect.json'),'games':rows,'admission':False};validate_schedule(schedule);write_json(out/'selected-schedule.json',schedule)
    for n,sha in hashes.items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Search sources changed')
        q=out/'source'/n;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,q)
    payload={'schema':'rare-protect-selected-seed-search-v1','build':{'path':str(build.resolve()),'sha256':file_hash(build)},'trials':result['trials'],'selected_seeds':len(rows),'normal_complete_games':0,'natural_frequency_samples':0,'admission_games':0,'admission_boundaries':0,'native_training_teams_admitted':0,'complete_supported_domain_contract':False,'supported_driver_reachability_proved':False,'qualification':'Seed constraints only; complete unpatched original/native witness games still required','artifacts':{q.relative_to(out).as_posix():{'path':str(q),'sha256':file_hash(q)} for q in out.rglob('*') if q.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();search(a.out,a.build)
