"""Join deeply verified shards for timing; no new native-comparison/game credit."""
import argparse,json,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from src.doubles.selfplay.campaign_execution import status,read_header
from src.doubles.selfplay.campaign_preparation import fresh_output,binding
from src.doubles.selfplay.closed_driver import strict_json
from src.doubles.selfplay.provenance import write_json,digest,file_hash

def seal(folder,payload):
    write_json(folder/'run-manifest.json',{**payload,'manifest_sha256':digest(payload)})
    verify_manifest(folder/'run-manifest.json')

def benchmark(session,out):
    out=fresh_output(out);s=status(session);header,catalog=read_header(session)
    if not s['all_shards_complete'] or not s['clean_execution'] or not 8<=s['diagnostic_games']<=64:
        raise ValueError('Clean complete 8..64-game diagnostic execution required')
    out.mkdir();joined=out/'joined-input';joined.mkdir();runs=[];rows=[];sources={}
    with (joined/'reference.jsonl').open('xb') as target:
        for entry in s['completed_shards']:
            p=Path(entry['result']['path']);m=verify_manifest(p);runs.append(binding(p))
            if m['build']!=header['build']:raise ValueError('Mixed builds')
            part=strict_json(Path(m['artifacts']['schedule.json']['path']))
            if part['games']!=strict_json(Path(catalog[entry['shard']]['schedule']['path']))['games']:
                raise ValueError('Substituted shard rows')
            rows.extend(part['games'])
            with Path(m['artifacts']['reference.jsonl']['path']).open('rb') as source:
                shutil.copyfileobj(source,target)
            for name,row in m['artifacts'].items():
                if name.startswith('source/'):
                    if name in sources and sources[name]['sha256']!=row['sha256']:raise ValueError('Mixed comparison sources')
                    sources[name]=row
    prepared_path=Path(header['preparation']['path']);prepared=verify_manifest(prepared_path)
    scheduled=strict_json(Path(prepared['artifacts']['schedule.json']['path']))
    if rows!=scheduled['games'] or len(rows)!=s['diagnostic_games']:raise ValueError('Incomplete/misordered join')
    write_json(joined/'schedule.json',scheduled);write_json(joined/'deep-execution-status.json',s)
    payload={'schema':'joined-diagnostic-benchmark-input-v1','origin':'Storage join of already compared shards; not a fresh comparison campaign',
        'build':header['build'],'errors':0,'complete_diagnostic_games':len(rows),'runs':runs,
        'new_comparison_games':0,'admission_games':0,'native_training_teams_admitted':0,
        'artifacts':{**sources,**{p.relative_to(joined).as_posix():binding(p) for p in joined.iterdir() if p.is_file()}}}
    seal(joined,payload)
    # Retain the original >=8 preflight; change only its accepted *input label*.
    base=ROOT/'scripts/benchmark_selfplay_gen5.py'
    if base.read_text(encoding='utf-8').count("'native-continuous-gen5-run-v1'")!=1:
        raise ValueError('Base benchmark schema guard drift')
    adapter=ROOT/'scripts/benchmark_selfplay_flinch_audit.py';text=adapter.read_text(encoding='utf-8')
    a="text=path.read_text(encoding='utf-8')"
    if text.count(a)!=1:raise ValueError('Flinch benchmark adapter drift')
    text=text.replace(a,a+''';text=text.replace("'native-continuous-gen5-run-v1'","'joined-diagnostic-benchmark-input-v1'")''')
    scope={'__file__':str(adapter),'__name__':'joined_execution_benchmark_adapter'}
    exec(compile(text,str(adapter),'exec'),scope)
    scope['benchmark'](joined/'run-manifest.json',out/'measurement')
    measured=verify_manifest(out/'measurement/run-manifest.json')
    for name in ('scripts/benchmark_selfplay_campaign_execution.py','scripts/benchmark_selfplay_gen5.py','scripts/benchmark_selfplay_flinch_audit.py'):
        p=out/'source'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,p)
    result={**{k:v for k,v in measured.items() if k not in ('artifacts','manifest_sha256')},
        'schema':'diagnostic-campaign-execution-benchmark-v1','session':binding(session),
        'joined_input':binding(joined/'run-manifest.json'),'new_comparison_games':0,'admission_games':0,
        'artifacts':{p.relative_to(out).as_posix():binding(p) for p in out.rglob('*') if p.is_file()}}
    seal(out,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('artifacts','results')}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--session',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();benchmark(a.session,a.out)
