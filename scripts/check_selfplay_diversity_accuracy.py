"""Exact isolated High Horsepower accuracy law; not a statistical admission sample."""
from pathlib import Path
from fractions import Fraction
import argparse,ctypes as C,json,sys,subprocess,shutil
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.mechanics import AccuracyInput,AccuracyOutput
from src.doubles.selfplay.provenance import digest,file_hash,write_json

def cases(move):
    rows=[];size=1<<32
    for accuracy in range(-6,7):
        for evasion in range(-6,7):
            stage=max(-6,min(6,accuracy-evasion));a=95*(3+stage)//3 if stage>0 else 95*3//(3-stage)
            threshold=min(size,(a*size+99)//100)
            words=sorted({0,size-1,*[w for w in (threshold-1,threshold,threshold+1) if 0<=w<size]})
            for forced in (0,1):
                for word in words:rows.append({'move_id':move,'accuracy_stage':accuracy,'evasion_stage':evasion,'draw':word,'force_hit':forced,
                    'expected':{'accuracy':0 if forced else a,'hit':int(forced or word<threshold),'draws_used':int(not forced)}})
    return rows

def check(out,build_path):
    out=out.resolve()
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    build=verify_manifest(build_path);out.mkdir(parents=True)
    dex=json.loads(Path(build['artifacts']['dex.json']['path']).read_text(encoding='utf-8'))
    move=next(m['numeric_id'] for m in dex['moves'] if m['id']=='highhorsepower');rows=cases(move)
    write_json(out/'cases.json',rows)
    args=['node',str(ROOT/'scripts/selfplay_diversity_accuracy_oracle.js'),build['engine_root'],build['artifacts']['cohort.json']['path'],str(out/'cases.json'),str(out/'reference.json')]
    r=subprocess.run(args,capture_output=True,text=True,encoding='utf-8',timeout=120)
    write_json(out/'reference-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stderr)
    ref=json.loads((out/'reference.json').read_text());lib=C.CDLL(build['artifacts']['preview.dll']['path']);f=lib.pm_accuracy
    f.argtypes=[C.POINTER(AccuracyInput),C.POINTER(AccuracyOutput)];f.restype=C.c_uint32;result=[]
    for row,source in zip(rows,ref,strict=True):
        data=AccuracyInput(**{k:v for k,v in row.items() if k!='expected'});v=AccuracyOutput();assert f(C.byref(data),C.byref(v))==0
        native={k:getattr(v,k) for k in ('accuracy','hit','draws_used')}
        if native!=row['expected'] or {'hit':native['hit'],'draws_used':native['draws_used']}!=source:raise ValueError('High Horsepower boundary law mismatch')
        result.append(native)
    numerator=(95*(1<<32)+99)//100;p=Fraction(numerator,1<<32)
    for name in ('scripts/check_selfplay_diversity_accuracy.py','scripts/selfplay_diversity_accuracy_oracle.js'):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'isolated-diversity-accuracy-law-v1','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},
        'cases':len(rows),'stage_pairs':169,'forced_hit_modes':2,'mismatches':0,'normal_hit_probability':{'numerator':p.numerator,'denominator':p.denominator},
        'scope':'Independent source hitStepAccuracy with explicit word injection and controlled stage/No Guard fixtures; all threshold neighbors, not battle samples or empirical distribution acceptance.',
        'admission':False,'strength':'unmeasured','results_sha256':digest(result),'artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json')
    print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();check(a.out,a.build)
