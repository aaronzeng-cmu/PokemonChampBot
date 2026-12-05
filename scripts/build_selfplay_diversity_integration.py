"""Freeze a source-observer overlay; native DLL and prior sources stay exact."""
from pathlib import Path
import argparse,sys,shutil,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from src.doubles.selfplay.engine_validation import verify_engine_manifest
BASE=ROOT/'tmp/selfplay-p3aw-build-03/build-manifest.json'
SOURCES=('scripts/build_selfplay_diversity_integration.py','scripts/selfplay_diversity_historical_state.js','scripts/selfplay_diversity_integration_policy.js',
 'src/doubles/selfplay/diversity_historical.py','scripts/selfplay_diversity_integration_oracle.js',
 'scripts/check_selfplay_diversity_integration.py')


def driver_sources():
    text=(ROOT/'scripts/selfplay_diversity_mechanics_oracle.js').read_text()
    text=replace_once(text,"const Mechanics=require('./selfplay_diversity_mechanics_state');",
        "const Mechanics=require('./selfplay_diversity_mechanics_state');\nconst Historical=require('./selfplay_diversity_historical_state');\nconst Policy=require('./selfplay_diversity_integration_policy');")
    text=replace_once(text,'const r=v.request;if(!r.requires_action)return null;',
        "if(row.policy==='suffix')return Policy.choose(v,s,row.policy_seed,n);\n     const r=v.request;if(!r.requires_action)return null;")
    text=replace_once(text,'const preview={views:e.views(),actors:e.views().map(actor),proof:proof(false)};',
        'const preview={views:e.views(),actors:e.views().map(actor),proof:proof(false),constructor_genders:e.battle.sides.map(s=>s.pokemon.map(p=>p.gender))};')
    text=replace_once(text,"const entry=[...b.prng.rng.seed];let channel=7", "let historical=null;\n const entry=[...b.prng.rng.seed];let channel=7")
    text=replace_once(text,'words.push(value);counters[channel]++;return value;', 'words.push(value);counters[channel]++;historical?.word(value);return value;')
    text=replace_once(text,' function effects(){', " if(enabled&&row.historical_audit===true)historical=Historical.attach(e,()=>semanticDraws);\n function effects(){")
    text=replace_once(text,'words:[...words],proof:proof(true)};', 'words:[...words],proof:proof(true),historical:historical?historical.drain():null};')
    text=replace_once(text,'if(enabled){Deps.closeDependencies(e);Logs.closeLogging(e);mechanics?.close();}',
        'if(enabled){historical?.close();Deps.closeDependencies(e);Logs.closeLogging(e);mechanics?.close();}')
    oracle=text
    text=(ROOT/'scripts/check_selfplay_diversity_mechanics.py').read_text()
    text=text.replace('selfplay_diversity_mechanics_oracle.js','selfplay_diversity_integration_oracle.js')
    text=replace_once(text,"SOURCES=('scripts/check_selfplay_diversity_mechanics.py'", "SOURCES=('scripts/check_selfplay_diversity_integration.py','scripts/selfplay_diversity_historical_state.js','scripts/selfplay_diversity_integration_policy.js','src/doubles/selfplay/diversity_historical.py','scripts/check_selfplay_diversity_mechanics.py'")
    text=replace_once(text,"from src.doubles.selfplay.general_observation import project_actor", "from src.doubles.selfplay.general_observation import project_actor\nfrom src.doubles.selfplay.diversity_historical import collect")
    text=replace_once(text,"build=verify_manifest(build_path);schedule=json.loads(schedule_path.read_text(encoding='utf-8'))",
        "build=verify_manifest(build_path);schedule=json.loads(schedule_path.read_text(encoding='utf-8'))\n    from scripts.build_selfplay_diversity_integration import SOURCES as INTEGRATION_SOURCES\n    if build.get('diversity_integration_extension')!='three-team-historical-application-diagnostic-v1':raise ValueError('Integrated diagnostic build required')\n    for name in INTEGRATION_SOURCES:\n        if file_hash(ROOT/name)!=build['artifacts']['source/'+name]['sha256']:raise ValueError('Integrated source drift: '+name)")
    text=replace_once(text,"errors=[];counts=Counter();coverage=Counter();hashes=[];t=time.perf_counter()", "errors=[];counts=Counter();coverage=Counter();hashes=[];historical_samples=[];t=time.perf_counter()")
    text=replace_once(text,"counts['complete_games']+=1", "if row.get('historical_audit') is True:\n                    historical_samples.append(collect(ref,row));counts['historical_events']+=historical_samples[-1]['unique_words']\n                counts['complete_games']+=1")
    text=replace_once(text,"native_seconds=time.perf_counter()-t;write_json(out/'errors.json',errors)", "native_seconds=time.perf_counter()-t;write_json(out/'errors.json',errors);write_json(out/'historical-samples.json',historical_samples)")
    return {'scripts/selfplay_diversity_integration_oracle.js':oracle,'scripts/check_selfplay_diversity_integration.py':text}


def build(out):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp build required')
    if file_hash(BASE)!='24f755a3ef41f7470286f4aadef3c23a5cc471c4c578a48783f0b7664da1f79c':raise ValueError('Exact native foundation required')
    b=verify_manifest(BASE);prior=verify_manifest(ROOT/'tmp/selfplay-p3aw-freeze-01/run-manifest.json')
    if any(file_hash(ROOT/n)!=h for n,h in prior['sources'].items()):raise ValueError('Frozen foundation changed')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    for n,text in driver_sources().items():
        if (ROOT/n).read_text()!=text:raise ValueError('Generated source drift: '+n)
    out.mkdir(parents=True)
    for n in SOURCES:
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    artifacts={**b['artifacts'],**{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    m={**{k:v for k,v in b.items() if k not in ('artifacts','manifest_sha256')},'artifacts':artifacts,
       'diversity_integration_extension':'three-team-historical-application-diagnostic-v1',
       'integration_foundation':{'path':str(BASE),'sha256':file_hash(BASE)},'independent_review_accepted':False}
    write_json(out/'build-manifest.json',{**m,'manifest_sha256':digest(m)});verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':str(out/'build-manifest.json'),'native_rebuilt':False,'admission':False}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();build(a.out)
