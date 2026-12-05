"""Replay compressed historical diagnostics through the unchanged timed native body."""
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from config.regulation import REGULATION
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.trace_archive import verify_archive,games,relative_file,SOURCES
from src.doubles.selfplay.campaign_preparation import fresh_output,binding
from src.doubles.selfplay.campaign_preparation import specification as driver_specification
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import file_hash,write_json,digest

def preflight_native_archive(m):
    expected=driver_specification()['foundation_build_sha256']
    if m['build']['sha256']!=expected:raise ValueError('Only the pinned diagnostic native build may replay archives')
    path=Path(m['build']['path'])
    if file_hash(path)!=expected:raise ValueError('Archive native build bytes differ from approved build')
    build=verify_manifest(path)
    if build['format_id']!=REGULATION.doubles_format or build.get('flinch_audit_extension')!='native-flinch-application-audit-v1':
        raise ValueError('Archive native build regulation/extension changed')
    return build

def pinned_sources(original,required):
    result={}
    for n in sorted(required):
        name='source/'+n;record=original['artifacts'][name];actual=relative_file(ROOT,n)
        if file_hash(actual)!=record['sha256']:raise ValueError('Pinned source needed for native replay: '+name)
        result[name]=binding(actual)
    return result

def write_benchmark_input(folder,payload):
    path=folder/'run-manifest.json'
    # These include explicit external archive/current-source bindings. The
    # generic directory sealer deliberately replaces its artifact mapping.
    write_json(path,{**payload,'manifest_sha256':digest(payload)})
    verify_manifest(path)
    return path

def benchmark(archive,out,reference=None):
    out=fresh_output(out);archive_hash=file_hash(archive);m=verify_archive(archive,archive_hash)
    if not 8<=m['games']<=64:raise ValueError('Bounded 8..64-game archive benchmark required')
    preflight_native_archive(m)
    from scripts.check_selfplay_gen5 import SOURCES as GENERAL_SOURCES
    from scripts.check_selfplay_campaign import SOURCES as CAMPAIGN_SOURCES
    required=set(GENERAL_SOURCES)|set(CAMPAIGN_SOURCES)
    rows=[];sources={}
    for row in m['entries']:
        original=strict_json(relative_file(archive.parent,row['run_metadata']))
        if any('source/'+n not in original['artifacts'] for n in required):raise ValueError('Complete pinned comparison sources required')
        rows.extend(strict_json(relative_file(archive.parent,row['schedule_metadata']))['games'])
        for name,record in pinned_sources(original,required).items():
            if name in sources and sources[name]['sha256']!=record['sha256']:raise ValueError('Mixed native sources')
            sources[name]=record
    out.mkdir();inputs=out/'archived-input';inputs.mkdir()
    write_json(inputs/'schedule.json',{'games':rows,'admission':False})
    payload={'schema':'archived-native-benchmark-input-v1','build':m['build'],'errors':0,
        'complete_diagnostic_games':m['games'],'new_comparison_games':0,'admission_games':0,
        'artifacts':{**sources,'schedule.json':binding(inputs/'schedule.json'),'reference_archive.json':binding(archive)}}
    write_benchmark_input(inputs,payload)
    base=ROOT/'scripts/benchmark_selfplay_gen5.py';body=base.read_text(encoding='utf-8')
    if body.count("'native-continuous-gen5-run-v1'")!=1 or body.count("'reference.jsonl'")!=1:raise ValueError('Base archive benchmark guard drift')
    adapter=ROOT/'scripts/benchmark_selfplay_flinch_audit.py';text=adapter.read_text(encoding='utf-8')
    start="text=path.read_text(encoding='utf-8')";end="return scope['benchmark'](run,out)"
    if text.count(start)!=1 or text.count(end)!=1:raise ValueError('Archive benchmark adapter drift')
    text=text.replace(start,start+''';text=text.replace("'native-continuous-gen5-run-v1'","'archived-native-benchmark-input-v1'").replace("'reference.jsonl'","'reference_archive.json'")''')
    text=text.replace(end,"scope['references']=archive_references;"+end)
    def archive_references(path):
        if path.resolve()!=archive.resolve():raise ValueError('Unexpected archive reader input')
        return games(path,archive_hash)
    scope={'__file__':str(adapter),'__name__':'archived_native_benchmark_adapter','archive_references':archive_references}
    exec(compile(text,str(adapter),'exec'),scope);scope['benchmark'](inputs/'run-manifest.json',out/'measurement')
    measured=verify_manifest(out/'measurement/run-manifest.json');parity=None
    if reference:
        old=verify_manifest(reference)
        if old['games_per_repetition']!=m['games'] or old['boundaries_per_repetition']!=m['boundaries']:
            raise ValueError('Native parity requires the same full benchmark game set')
        if {r['sequence_sha256'] for r in old['results']}!={r['sequence_sha256'] for r in measured['results']}:
            raise ValueError('Archive changed native replay trajectories/actors/journals/random draws')
        parity=binding(reference)
    if file_hash(archive)!=archive_hash:raise ValueError('Archive changed during native replay')
    for n in SOURCES+('scripts/benchmark_selfplay_gen5.py','scripts/benchmark_selfplay_flinch_audit.py'):
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    result={**{k:v for k,v in measured.items() if k not in ('artifacts','manifest_sha256')},
        'schema':'archived-native-diagnostic-benchmark-v1','archive':binding(archive),'reference_benchmark':parity,
        'native_sequence_parity':bool(reference),'new_comparison_games':0,'admission_games':0,
        'artifacts':{p.relative_to(out).as_posix():binding(p) for p in out.rglob('*') if p.is_file()}}
    write_json(out/'run-manifest.json',{**result,'manifest_sha256':digest(result)})
    verify_manifest(out/'run-manifest.json');print(json.dumps({k:v for k,v in result.items() if k not in ('artifacts','results')}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--reference-benchmark',type=Path);a=p.parse_args();benchmark(a.archive,a.out,a.reference_benchmark)
