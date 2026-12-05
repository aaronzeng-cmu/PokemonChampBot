"""Check complete finite bins and isolated original/native chance boundaries."""
from __future__ import annotations
import argparse,ctypes as C,json,shutil,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.corpus import verify_engine_manifest
from src.doubles.selfplay.integer_law import WIDTHS,N,bins,verify_partition,probes,reachability
from src.doubles.selfplay.provenance import file_hash,digest,write_json
def check(out,build_path):
    out=out.resolve();spec=strict_json(ROOT/'config/selfplay/integer_law.json')
    if out.exists() or not out.is_relative_to(ROOT/'tmp'):raise ValueError('Fresh workspace tmp required')
    if file_hash(build_path)!=spec['build_sha256'] or spec['widths']!=list(WIDTHS) or spec['full_games'] or spec['admission'] or spec['complete_supported_domain_contract']:raise ValueError('Isolated law scope changed')
    b=verify_manifest(build_path)
    if b['format_id']!=REGULATION.doubles_format:raise ValueError('Current regulation differs from law foundation')
    for name,row in b['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Law native source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    native=Path(b['artifacts']['mechanics.rs']['path']);body='fn uniform(word:u32,n:u32)->u32 {((word as u64*n as u64)>>32) as u32}'
    if native.read_text(encoding='utf-8-sig').count(body)!=1:raise ValueError('Native integer formula changed')
    inventory={'format_id':b['format_id'],**spec['inventory']};random=inventory['bodies']['random'];coin=inventory['bodies']['randomChance']
    if inventory['counter_max']!=729 or 'Math.floor(result * from / 2 ** 32)' not in random or 'Math.floor(result * (to - from) / 2 ** 32) + from' not in random or 'this.random(denominator) < numerator' not in coin:raise ValueError('Original integer formula changed')
    if (N-1)*max(WIDTHS)>=1<<42 or 1<<42>=1<<53:raise ValueError('Double exactness premise failed')
    partitions=[{'width':w,'covered_words':verify_partition(w,bins(w)),'bins':bins(w)} for w in WIDTHS];rows=probes()
    out.mkdir(parents=True);write_json(out/'partitions.json',partitions);write_json(out/'probes.json',{'inventory':inventory,'probes':rows});write_json(out/'reachability.json',reachability())
    args=['node','scripts/selfplay_integer_law.js',str(build_path),str(out/'probes.json'),str(out/'original.json')];r=subprocess.run(args,cwd=ROOT,capture_output=True,text=True,timeout=120)
    write_json(out/'original-command.json',{'args':args,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    if r.returncode:raise RuntimeError(r.stderr)
    original=strict_json(out/'original.json')
    from src.doubles.selfplay.gen5 import NativeGen5Pool
    with NativeGen5Pool(build_path) as pool:
        result=C.c_uint32()
        for row,source in zip(rows,original['rows'],strict=True):
            code=pool.lib.pch_range(row['word'],row['from'],row['from']+row['width'],C.byref(result))
            if code or result.value!=row['expected'] or source['range']!=result.value:raise ValueError('Native/original bin-boundary mismatch')
    for name in ('scripts/check_selfplay_integer_law.py','scripts/selfplay_integer_law.js','src/doubles/selfplay/integer_law.py','config/selfplay/integer_law.json'):
        target=out/'source'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    payload={'schema':'finite-integer-law-run-v1','build':{'path':str(build_path.resolve()),'sha256':file_hash(build_path)},'partitions':len(partitions),'integer_bins':sum(len(r['bins']) for r in partitions),'covered_word_domain_per_width':N,'boundary_probes':len(rows),'original_checks':original['source_checks'],'original_stall_callback_checks':original['stall_checks'],'native_range_checks':len(rows),'source_bound_analytic_argument':True,'independent_machine_checked_semantic_proof':False,'normal_battle_games':0,'supplied_words_are_normal_samples':False,'full_supported_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0,'strength':'unmeasured','artifacts':{p.relative_to(out).as_posix():{'path':str(p),'sha256':file_hash(p)} for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)});verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in payload.items() if k!='artifacts'}))
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True);a=p.parse_args();check(a.out,a.build)
