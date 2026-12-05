"""Bind expanded source arguments and diagnostic drivers over the sealed DLL."""
from pathlib import Path
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_boundary import replace_once
from scripts.build_selfplay_native_diversity import run
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from src.doubles.selfplay.diversity_connected_contract import source_ledger,validate
from src.doubles.selfplay.engine_validation import verify_engine_manifest

BASE=ROOT/'tmp/selfplay-p3au-build-03/build-manifest.json'
SOURCES=('scripts/prepare_selfplay_diversity_connected.py','scripts/selfplay_diversity_connected_state.js',
 'scripts/selfplay_diversity_connected_sources.js','src/doubles/selfplay/diversity_connected.py',
 'src/doubles/selfplay/diversity_connected_contract.py','config/selfplay/diversity_connected_contract.json',
 'scripts/selfplay_diversity_connected_payload.js','scripts/selfplay_diversity_connected_future.js',
 'scripts/selfplay_diversity_connected_omissions.js','scripts/selfplay_diversity_connected_oracle.js',
 'scripts/check_selfplay_diversity_connected.py','tools/selfplay_general/diversity_connected.rs')

def rust(v):
    if v is None:return 'J::Null'
    if isinstance(v,bool):return 'J::Bool('+str(v).lower()+')'
    if isinstance(v,str):return 'js('+json.dumps(v,ensure_ascii=False)+')'
    if isinstance(v,int):return 'ji('+str(v)+')'
    if isinstance(v,list):return 'ja(['+','.join(rust(x) for x in v)+'])'
    if isinstance(v,dict):return 'jo(['+','.join('('+json.dumps(k)+','+rust(x)+')' for k,x in v.items())+'])'
    raise ValueError('Unexpected typed queue value')

def driver_sources():
    result={}
    for old,new in [('payload','payload'),('future','future'),('omission','omissions')]:
        text=(ROOT/f'scripts/selfplay_{old}_state.js').read_text()
        if old=='payload':
            text=replace_once(text,'keys(s.sideConditions,[]);own(s.sideConditions);','own(s.sideConditions);')
        elif old=='future':
            text=replace_once(text,"||b.sides.some(s=>Object.keys(s.sideConditions).length)",'')
        else:
            text=replace_once(text,"Object.keys(s.sideConditions).length||",'')
            text=replace_once(text,'module.exports={closure,','module.exports={signature,closure,')
        result[f'scripts/selfplay_diversity_connected_{new}.js']=text
    text=(ROOT/'scripts/selfplay_diversity_certification_oracle.js').read_text()
    text=replace_once(text,"const Deps=require('./selfplay_diversity_certification_dependencies');",
        "const Deps=require('./selfplay_diversity_certification_dependencies');\nconst Connected=require('./selfplay_diversity_connected_state'),Forward=require('./selfplay_forward_state');")
    text=replace_once(text,'construction?.constructed(e);','construction?.constructed(e);\n if(enabled)Connected.load(e,cohort,build);')
    # Forward.installForwardResidual installs the same residual-completion
    # observer after entry, with an explicitly captured dispatcher identity.
    text=replace_once(text,'CB.attachCallbackAudit(e);','')
    text=replace_once(text,"Deps.perturbDiversityDefinitions(e):0;", "Deps.perturbDiversityDefinitions(e)+Connected.guardRejections(e):0;")
    text=replace_once(text,'const ids=Object.fromEntries(["species","moves","items","abilities","types"]',
        'const ids=Object.fromEntries(["species","moves","items","abilities","types","natures"]')
    text=replace_once(text,'guard_rejections:guardRejections};',
        'guard_rejections:guardRejections,connected:entry?Connected.state(e,all,ids,counters):null,live_queue_marker_controls:entry?Connected.queueMarkerControls(e):0};')
    start="   const sort=b.speedSort,field=b.fieldEvent,random=b.prng.random;"
    end="   b.prng.random=function(from,to)"
    before=text.index(start);after=text.index(end,before)
    text=text[:before]+"   const random=b.prng.random;\n   Forward.installForwardOrdering(e,all,()=>[],()=>channel,x=>channel=x);Forward.installForwardResidual(e);\n"+text[after:]
    text=replace_once(text,'const result=e.step(choices);',
        "const changes=enabled?Connected.perturb(e,all,row.perturb||'none',n):0;\n   const result=e.step(choices);")
    text=replace_once(text,'boundaries.push({...capture(),choices:codes,rewards:result.rewards});',
        'boundaries.push({...capture(),choices:codes,rewards:result.rewards,perturbations:changes});')
    result['scripts/selfplay_diversity_connected_oracle.js']=text
    text=(ROOT/'scripts/check_selfplay_diversity_certification.py').read_text()
    text=text.replace('selfplay_diversity_certification_oracle.js','selfplay_diversity_connected_oracle.js')
    text=replace_once(text,'from src.doubles.selfplay.diversity_certification import NativeDiversityCertificationPool as NativeDiversityPool',
        'from src.doubles.selfplay.diversity_connected import NativeDiversityConnectedPool as NativeDiversityPool')
    text=replace_once(text,"compare(pool.certification_state_trusted(index),expected['state'],'independent-retained-callback-constructor-state')",
        "compare(pool.certification_state_trusted(index),expected['state'],'independent-retained-callback-constructor-state')\n                        compare(pool.connected_state_trusted(index),expected['connected'],'expanded-six-layer-state')")
    rewards="compare(pool.rewards_diagnostic(0),b['rewards'],'reward');compare(pool.rewards_diagnostic(1),b['rewards'],'restored-reward')"
    text=replace_once(text,rewards,'')
    text=replace_once(text,"compare(state,clone,'snapshot-owned-state');boundary(b);boundary(b,1)",
        "compare(state,clone,'snapshot-owned-state');"+rewards+";boundary(b);boundary(b,1)")
    text=replace_once(text,"SOURCES=('scripts/check_selfplay_diversity_certification.py'", "SOURCES=('src/doubles/selfplay/diversity_connected.py','scripts/selfplay_diversity_connected_state.js','scripts/selfplay_diversity_connected_payload.js','scripts/selfplay_diversity_connected_future.js','scripts/selfplay_diversity_connected_omissions.js','scripts/check_selfplay_diversity_connected.py'")
    result['scripts/check_selfplay_diversity_connected.py']=text
    return result

def prepare(out):
    if out.exists() or not out.resolve().is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp output required')
    if file_hash(BASE)!='a9239476882d7bb0f665a87f959257946e45fe494cdf230a960ac6cbbaed9c40':raise ValueError('Exact P3AU DLL binding required')
    base=verify_manifest(BASE);freeze=verify_manifest(ROOT/'tmp/selfplay-p3au-freeze-01/run-manifest.json')
    if any(file_hash(ROOT/n)!=h for n,h in freeze['sources'].items()):raise ValueError('Prior source drift')
    verify_engine_manifest(Path(base['engine']['manifest_path']),Path(base['engine_root']))
    for n,s in driver_sources().items():
        if (ROOT/n).read_text()!=s:raise ValueError('Generated driver drift: '+n)
    out.mkdir(parents=True);hashes={n:file_hash(ROOT/n) for n in SOURCES}
    run(out,'source-capture',['node',ROOT/'scripts/selfplay_diversity_connected_sources.js',BASE,out/'source-capture.json'])
    capture=json.loads((out/'source-capture.json').read_text());contract=json.loads((ROOT/'config/selfplay/diversity_connected_contract.json').read_text())
    ledger=source_ledger(capture,Path(base['engine_root']));write_json(out/'source-ledger.json',ledger)
    write_json(out/'source-argument-check.json',validate(capture,ledger,contract,base))
    d=json.loads(Path(base['artifacts']['dependencies-domain.json']['path']).read_text())
    for n,v in [('queue',d['queue']),('forward',d['queue']['forward']),('constructor',d['queue']['forward']['payload']['constructor'])]:write_json(out/(n+'-domain.json'),v)
    for n,row in base['artifacts'].items():
        if '/' not in n and n.endswith('.rs'):shutil.copyfile(row['path'],out/n)
    ids={r['id']:r['numeric_id'] for r in json.loads(Path(base['artifacts']['dex.json']['path']).read_text())['moves']}
    arms=[str(ids[k])+'=>Ok('+rust(v)+')' for k,v in d['queue']['moves'].items()]
    (out/'queue_dex.rs').write_text('fn q_move(id:u32)->Result<J,u32>{match id{'+','.join(arms)+',_=>Err(3)}}\n',encoding='utf-8')
    shutil.copyfile(ROOT/'tools/selfplay_general/diversity_connected.rs',out/'diversity_connected.rs')
    with (out/'combined.rs').open('a',encoding='utf-8') as f:f.write('\ninclude!("diversity_connected.rs");\n')
    unchanged=[]
    for n,row in base['artifacts'].items():
        if '/' not in n and n.endswith('.rs') and n not in ('combined.rs','queue_dex.rs'):
            if file_hash(out/n)!=row['sha256']:raise ValueError('Unexpected native mechanic edit: '+n)
            unchanged.append(n)
    write_json(out/'native-source-delta.json',{'unchanged_native_sources':unchanged,'changed':['combined.rs','queue_dex.rs'],
        'added':['diversity_connected.rs'],'mechanics_unchanged':True,'scope':'Complete diagnostic Move table plus test-only include'})
    recipe=json.loads((ROOT/'config/selfplay/p3b.json').read_text());tc=ROOT/recipe['toolchain']
    common=[tc/'bin/rustc.exe',out/'combined.rs','--edition','2021','-C','opt-level=3','-C','linker-flavor=ld.lld',
        '-C','linker='+str(tc/'lib/rustlib/x86_64-pc-windows-gnu/bin/rust-lld.exe'),'-C','link-self-contained=yes']
    run(out,'compile',common+['--crate-type','cdylib','-C','panic=abort','-C','link-arg=--entry=DllMainCRTStartup','-o',out/'preview.dll'])
    run(out,'test-compile',common+['--test','-C','link-arg=--entry=mainCRTStartup','-o',out/'native-tests.exe'])
    run(out,'native-test',[out/'native-tests.exe'])
    for n,h in hashes.items():
        if file_hash(ROOT/n)!=h:raise ValueError('Source drift during binding')
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    artifacts={**base['artifacts'],**{p.relative_to(out).as_posix():{'path':str(p.resolve()),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    payload={**{k:v for k,v in base.items() if k not in ('artifacts','manifest_sha256')},'artifacts':artifacts,
        'diversity_connected_extension':'three-team-connected-diagnostic-v1','connected_foundation':{'path':str(BASE),'sha256':file_hash(BASE)},
        'independent_review_accepted':False,'admission':False,'complete_supported_domain_contract':False,
        'scope':'Expanded original-source arguments and complete diagnostic inspectors; no historical acceptance inherited.'}
    write_json(out/'build-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'build-manifest.json')
    print(json.dumps({'build':str(out/'build-manifest.json'),'source_argument_check':json.loads((out/'source-argument-check.json').read_text()),'native_mechanics_unchanged':True}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.out)
