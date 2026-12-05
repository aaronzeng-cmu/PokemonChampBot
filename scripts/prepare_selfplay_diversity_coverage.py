"""Freeze at most 288 prospective diagnostic games; never an admission plan."""
from pathlib import Path
import argparse,json,shutil,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.build_selfplay_diversity_coverage import SOURCES
from scripts.check_selfplay_diversity_coverage import SOURCES as CHECK_SOURCES
from src.doubles.selfplay.campaign_preparation import fresh_output,binding,seal
from src.doubles.selfplay.provenance import file_hash,digest,write_json
from src.doubles.selfplay.validation_sources import import_closure
from src.doubles.selfplay.diversity_mechanics_statistics import specification
from src.doubles.selfplay.diversity_coverage_execution import read_freeze


def prepare(out,build,schedule,shard_size=24,lanes=2):
    out=fresh_output(out);b=verify_manifest(build);s=json.loads(schedule.read_text())
    if type(shard_size) is not int or not 1<=shard_size<=24 or type(lanes) is not int or not 1<=lanes<=2:
        raise ValueError('Bounded CPU lanes/shard size required')
    if b.get('diversity_integration_extension')!='three-team-historical-application-diagnostic-v1':raise ValueError('Integrated build required')
    if not 1<=len(s['games'])<=288:raise ValueError('Bounded diagnostic only')
    prior=ROOT/'tmp/selfplay-p3ax-freeze-02/run-manifest.json';p=verify_manifest(prior)
    names=import_closure(ROOT,set(p['sources'])|set(SOURCES)|set(CHECK_SOURCES)|{
        'scripts/prepare_selfplay_diversity_coverage.py','scripts/run_selfplay_diversity_coverage.py',
        'src/doubles/selfplay/diversity_coverage_execution.py','tests/selfplay/test_diversity_coverage.py',
        'scripts/prepare_selfplay_diversity_campaign.py','scripts/assess_selfplay_diversity_campaign.py',
        'scripts/benchmark_selfplay_diversity_coverage.py',
        'src/doubles/selfplay/diversity_sampling.py','src/doubles/selfplay/diversity_campaign_gates.py',
        'config/selfplay/diversity_campaign_gates.json'})
    sources={n:file_hash(ROOT/n) for n in sorted(names)}
    if any(sources.get(n)!=h for n,h in p['sources'].items()):raise ValueError('Prior frozen source changed')
    for n in SOURCES:
        if b['artifacts']['source/'+n]['sha256']!=sources[n]:raise ValueError('Overlay build needs rebinding: '+n)
    specification();out.mkdir(parents=True)
    write_json(out/'schedule.json',s);shards=[]
    for off in range(0,len(s['games']),shard_size):
        name=f'shard-{len(shards):04d}.json';rows=s['games'][off:off+shard_size]
        write_json(out/name,{**s,'games':rows});shards.append({'index':len(shards),'schedule':name,'ids':[r['id'] for r in rows]})
    for n in sources:
        target=out/'source'/n;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,target)
    path=seal(out,{'schema':'three-team-coverage-diagnostic-freeze-v1','prior_contract':binding(prior),'build':binding(build),
        'sources':sources,'source_digest':digest(sources),'games':len(s['games']),'shards':shards,'lanes':lanes,
        'diagnostic_acceptance':binding(ROOT/'tmp/p3ax-independent-review-01/acceptance/run-manifest.json'),'maximum_attempts_per_shard':1,'diagnostic_only':True,'admission':False,'complete_supported_domain_contract':False,
        'historical_thresholds_changed':False,'independent_review_accepted':False,'strength':'unmeasured'})
    read_freeze(path);return path


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);p.add_argument('--build',type=Path,required=True)
    p.add_argument('--schedule',type=Path,required=True);p.add_argument('--shard-size',type=int,default=24);p.add_argument('--lanes',type=int,default=2)
    a=p.parse_args();print(json.dumps(binding(prepare(a.out,a.build,a.schedule,a.shard_size,a.lanes))))
