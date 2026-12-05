"""Exact pinned RNG primitives and prospectively frozen statistical diagnostics."""
from __future__ import annotations
import argparse,collections,ctypes as C,itertools,json,math,random,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scipy.stats import binomtest
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.chance import NativeChancePool
from src.doubles.selfplay.provenance import digest,file_hash,write_json

def check(out,build_path,design_path):
    out=out.resolve();b=verify_manifest(build_path);design=json.loads(design_path.read_text())
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh tmp output required')
    out.mkdir(parents=True);shutil.copyfile(design_path,out/'design.json');r=random.Random(design['seed'])
    seeds=[[r.randrange(65536) for _ in range(4)] for _ in range(design['sample_seeds'])];requests=[]
    for n in design['ranges']:
        words=set(design['word_boundaries'])
        for k in range(n+1):
            edge=(k*(1<<32)+n-1)//n;words.update(v for v in (edge-1,edge,edge+1) if 0<=v<1<<32)
        for origin in (0,1,5):requests.extend({'word':w,'from':origin,'to':origin+n} for w in sorted(words))
    data={'seeds':seeds,'ranges':requests,'widths':design['ranges'],'permutation_sizes':design['permutation_sizes']};write_json(out/'input.json',data)
    sources=('scripts/check_selfplay_chance_primitives.py','scripts/selfplay_chance_primitives.js','src/doubles/selfplay/chance.py')
    source_hashes={name:file_hash(ROOT/name) for name in sources}
    args=['node',str(ROOT/'scripts/selfplay_chance_primitives.js'),b['engine_root'],str(out/'input.json'),str(out/'reference.json')]
    run=subprocess.run(args,capture_output=True,text=True,timeout=120);write_json(out/'reference-command.json',{'args':args,'exit_code':run.returncode,'stdout':run.stdout,'stderr':run.stderr})
    if run.returncode:raise RuntimeError(run.stderr)
    ref=json.loads((out/'reference.json').read_text());counts={n:[0]*n for n in design['ranges']};perms={n:collections.Counter() for n in design['permutation_sizes']};joint=[0]*4
    with NativeChancePool(build_path) as pool:
        for row,expected in zip(requests,ref['ranges'],strict=True):
            value=C.c_uint32();assert pool.lib.pch_range(row['word'],row['from'],row['to'],C.byref(value))==0
            if value.value!=expected:raise ValueError('Exact range mismatch')
        for seed,expected in zip(seeds,ref['samples'],strict=True):
            state=(C.c_uint32*4)(*seed);words=(C.c_uint32*4)();assert pool.lib.pch_gen5(state,words,4)==0
            if list(words)!=expected['words'] or list(state)!=expected['seed']:raise ValueError('Exact Gen5 transition mismatch')
            for n,target in zip(design['ranges'],expected['values'],strict=True):
                value=C.c_uint32();assert pool.lib.pch_range(words[0],0,n,C.byref(value))==0
                if value.value!=target:raise ValueError('Exact sampled range mismatch')
                counts[n][value.value]+=1
            joint[(words[0]>>31)*2+(words[1]>>31)]+=1
            for n,target in zip(design['permutation_sizes'],expected['permutations'],strict=True):
                state=(C.c_uint32*4)(*seed);items=(C.c_uint32*n)(*range(n));assert pool.lib.pch_shuffle(state,items,n)==0
                if list(items)!=target['items'] or list(state)!=target['seed']:raise ValueError('Exact shuffle/state mismatch')
                perms[n][tuple(items)]+=1
    samples=len(seeds);tests=[]
    def add(family,label,count,prob):
        variance=samples*prob*(1-prob);z=abs(count-samples*prob)/math.sqrt(variance) if variance else 0
        tests.append({'family':family,'cell':label,'count':count,'probability':prob,'z':z,'pvalue':float(binomtest(count,samples,prob).pvalue)})
    for n,cs in counts.items():
        for j,c in enumerate(cs):add('range',f'{n}:{j}',c,(((j+1)*(1<<32)+n-1)//n-(j*(1<<32)+n-1)//n)/(1<<32))
    for n,cs in perms.items():
        for permutation in itertools.permutations(range(n)):add('permutation',str(permutation),cs[permutation],1/math.factorial(n))
    for i,c in enumerate(joint):add('joint-leading-bits',str(i),c,.25)
    threshold=design['familywise_alpha']/len(tests);failures=[t for t in tests if t['pvalue']<threshold or t['z']>design['max_z_score']]
    write_json(out/'statistical-tests.json',{'tests':tests,'bonferroni_threshold':threshold,'failures':failures})
    for name,sha in source_hashes.items():
        if file_hash(ROOT/name)!=sha:raise ValueError('Primitive source changed')
        dest=out/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,dest)
    payload={'schema':'native-chance-primitives-v1','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},'design':{'path':str(design_path.resolve()),'sha256':file_hash(design_path)},
        'sample_seeds':samples,'gen5_words':samples*4,'boundary_range_cases':len(requests),'sample_range_cases':samples*len(counts),'permutation_cases':samples*len(perms),
        'statistical_cells':len(tests),'maximum_z':max(t['z'] for t in tests),'minimum_pvalue':min(t['pvalue'] for t in tests),'bonferroni_threshold':threshold,'errors':len(failures),
        'scope':'Exact source Gen5 transitions/ranges/permutations and predeclared primitive marginal/joint diagnostics; not mechanic/combined-interaction gates or probability-law/admission certification','native_training_teams_admitted':0,
        'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
    if failures:raise SystemExit(1)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);p.add_argument('--design',type=Path,required=True);a=p.parse_args();check(a.out,a.build,a.design)
