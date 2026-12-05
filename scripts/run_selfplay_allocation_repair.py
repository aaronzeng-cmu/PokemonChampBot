"""Freeze/use the isolated allocation reader repair; no native/source edits."""
from pathlib import Path
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.diversity_allocation_repair import read_contract,assess,benchmark,OLD,NEW,READER
from src.doubles.selfplay.diversity_coverage_execution import source_guard
from src.doubles.selfplay.validation_sources import import_closure
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from src.doubles.selfplay.campaign_preparation import binding,fresh_output,seal
EXTRA={'src/doubles/selfplay/diversity_allocation_repair.py','scripts/run_selfplay_allocation_repair.py','tests/selfplay/test_diversity_allocation_repair.py'}


def prepare(out,contract):
    out=fresh_output(out);c=read_contract(contract);sources={n:file_hash(ROOT/n) for n in sorted(import_closure(ROOT,set(c['sources'])|EXTRA))}
    out.mkdir();write_json(out/'source-edit.json',{'file':READER,'original_sha256':file_hash(ROOT/READER),'old':OLD,'new':NEW,
        'original_file_edited':False,'interpretation':'Pass the already-declared block size during regeneration. No allocation, seed, threshold, comparison or simulator change.'})
    for n in sources:
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    return seal(out,{'schema':'isolated-allocation-reader-repair-v1','contract':binding(contract),'sources':sources,'source_digest':digest(sources),
        'parent_sources_preserved':len(c['sources']),'native_changed':False,'sampling_changed':False,'independent_review_accepted':False,
        'long_campaign_allowed':False,'four_lane_execution_allowed':False,'admission':False})


def read_repair(path):
    m=verify_manifest(path);source_guard(m)
    if (m['schema']!='isolated-allocation-reader-repair-v1' or m['native_changed'] is not False or m['sampling_changed'] is not False
            or any(m[k] is not False for k in ('long_campaign_allowed','four_lane_execution_allowed','admission'))
            or binding(Path(m['contract']['path']))!=m['contract']):raise ValueError('Closed allocation repair scope changed')
    c=read_contract(Path(m['contract']['path']))
    if any(m['sources'].get(n)!=h for n,h in c['sources'].items()):raise ValueError('Parent source identity changed')
    return m


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('phase',choices=['prepare','assess','benchmark'])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--contract',type=Path);p.add_argument('--repair',type=Path)
    p.add_argument('--job',type=Path);p.add_argument('--outer',type=Path);p.add_argument('--lanes',type=int,default=2);a=p.parse_args()
    if a.phase=='prepare':result=prepare(a.out,a.contract.resolve())
    else:
        m=read_repair(a.repair.resolve());contract=Path(m['contract']['path'])
        result=assess(contract,a.job.resolve(),a.outer.resolve(),a.out) if a.phase=='assess' else benchmark(a.out,contract,a.lanes)
        source_guard(m)
    print(json.dumps({'result':binding(result),'runtime_repair':binding(a.repair.resolve()) if a.repair else None}))
