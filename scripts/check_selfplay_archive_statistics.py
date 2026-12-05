"""Decode a diagnostic archive and check exact original statistical replay parity."""
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.campaign_preparation import fresh_output,binding,seal
from src.doubles.selfplay.campaign_statistics import sample,evaluate
from src.doubles.selfplay.trace_archive import games,verify_archive,SOURCES
from src.doubles.selfplay.trace_archive import relative_file
from src.doubles.selfplay.archive_statistics_contract import pinned_dependencies,SOURCES as STATISTICAL_SOURCES
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import write_json,file_hash

def check(archive,out,reference=None):
    out=fresh_output(out);frozen=file_hash(archive);m=verify_archive(archive,frozen)
    original_runs=[strict_json(relative_file(archive.parent,row['run_metadata'])) for row in m['entries']]
    sources=tuple(dict.fromkeys(SOURCES+STATISTICAL_SOURCES))
    hashes={n:file_hash(ROOT/n) for n in sources}
    consumer=pinned_dependencies(original_runs)
    samples=[sample(g) for g in games(archive,frozen)];result=evaluate(samples)
    if (result['games'],result['boundaries'],result['unique_words'])!=(m['games'],m['boundaries'],m['unique_words']):
        raise ValueError('Archive/statistical accounting differs')
    baseline=None
    if reference:
        old=verify_manifest(reference)
        if [r['sha256'] for r in old['runs']]!=[r['source_run']['sha256'] for r in m['entries']]:
            raise ValueError('Statistical parity must use the exact same prior runs/order')
        if strict_json(Path(old['artifacts']['samples.json']['path']))!=samples or strict_json(Path(old['artifacts']['statistics.json']['path']))!=result:
            raise ValueError('Archive changed original samples, receipts or statistical verdicts')
        baseline=binding(reference)
    if file_hash(archive)!=frozen:raise ValueError('Archive changed during statistical replay')
    if pinned_dependencies(original_runs)!=consumer:raise ValueError('Statistical consumer changed during replay')
    for n,sha in hashes.items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Archive replay implementation changed: '+n)
    out.mkdir();write_json(out/'samples.json',samples);write_json(out/'statistics.json',result)
    for n in sources:
        if file_hash(ROOT/n)!=hashes[n]:raise ValueError('Archive replay implementation changed')
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    payload={'schema':'archived-diagnostic-statistics-v1','archive':binding(archive),'reference':baseline,
        'statistical_consumer':consumer,
        'exact_sample_and_verdict_parity':bool(reference),'all_original_game_records_consumed':True,
        **{k:v for k,v in result.items() if k not in ('schema','tests')},'new_comparison_games':0}
    path=seal(out,payload);verify_manifest(path)
    print(json.dumps({k:v for k,v in payload.items() if k not in ('archive','reference')}))
    return path

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference-statistics',type=Path);a=p.parse_args();check(a.archive,a.out,a.reference_statistics)
