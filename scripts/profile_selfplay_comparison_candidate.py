"""Saved-trace equivalence and isolated comparator timings; never run battles."""
from pathlib import Path
import argparse,copy,json,random,statistics,sys,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_selfplay_admission import verify_manifest
from scripts.check_selfplay_battle import difference as original
from src.doubles.selfplay.strict_difference_candidate import difference as candidate
from src.doubles.selfplay.diversity_coverage_execution import source_guard
from src.doubles.selfplay.campaign_preparation import binding,fresh_output,seal
from src.doubles.selfplay.provenance import digest,write_json


def paths(value,path=()):
    yield path,value
    if isinstance(value,dict):
        for key,child in value.items():yield from paths(child,path+(key,))
    elif isinstance(value,list):
        for index,child in enumerate(value):yield from paths(child,path+(index,))


def changed(value):
    if type(value) is bool:return not value
    if type(value) is int:return value+1
    if type(value) is float:return value+.5
    if type(value) is str:return value+'#mutation'
    if value is None:return False
    if isinstance(value,list):return value+[False]
    if isinstance(value,dict):return {**value,'#mutation-new-key':False}
    raise ValueError('JSON-only mutation evidence')


def mutations(value):
    """First of each JSON type plus middle/last leaf; selection never uses outcomes."""
    entries=list(paths(value));chosen={};leaves=[]
    for path,item in entries:
        chosen.setdefault(type(item).__name__,(path,item))
        if not isinstance(item,(list,dict)):leaves.append((path,item))
    if leaves:
        chosen['middle']=leaves[len(leaves)//2];chosen['last']=leaves[-1]
    for name,(path,item) in chosen.items():
        result=copy.deepcopy(value)
        if not path:result=changed(result)
        else:
            owner=result
            for key in path[:-1]:owner=owner[key]
            owner[path[-1]]=changed(item)
        yield name,result
    # A value-only equality shortcut would miss this real-frame type mutation.
    typed=next(((path,item) for path,item in entries if type(item) is bool),None)
    if typed is not None:
        path,item=typed;result=copy.deepcopy(value);replacement=int(item)
        if not path:result=replacement
        else:
            owner=result
            for key in path[:-1]:owner=owner[key]
            owner[path[-1]]=replacement
        yield 'bool-to-equal-int',result


def checked(a,b):
    old=original(a,b);new=candidate(a,b)
    if digest(old)!=digest(new):raise ValueError('Candidate changed exact first difference')
    return old


def benchmark(pairs,rounds=8):
    if type(rounds) is not int or rounds<2 or rounds%2 or not pairs:
        raise ValueError('Nonempty pairs and even counterbalanced rounds required')
    rows=[]
    for index in range(rounds):
        row={}
        order=('original','candidate') if index%2==0 else ('candidate','original')
        for name in order:
            fn=original if name=='original' else candidate;start=time.perf_counter()
            for a,b in pairs:
                if fn(a,b) is not None:raise ValueError('Timing payload unexpectedly differs')
            row[name+'_seconds']=time.perf_counter()-start
        rows.append({'order':list(order),**row})
    old=statistics.median(r['original_seconds'] for r in rows);new=statistics.median(r['candidate_seconds'] for r in rows)
    return {'trials':rows,'original_median_seconds':old,'candidate_median_seconds':new,'median_ratio_original_over_candidate':old/new,
        'timed_pairs_per_trial':len(pairs),'scope':'Comparator calls only on independent equal JSON graphs; excludes IO, decoding, copying and mutations. No end-to-end acceleration claim.'}


def profile(out,proposal,runs_path):
    p=verify_manifest(proposal);source_guard(p);out=fresh_output(out)
    declared=json.loads(runs_path.read_text(encoding='utf-8'));records=declared['runs']
    if not records or len({r['path'] for r in records})!=len(records):raise ValueError('Distinct explicit saved run bindings required')
    out.mkdir();rng=random.Random(320261239);reservoir=[];frames=games=boundaries=mutated=0;receipts_checked=0;rows=[]
    for record in records:
        manifest=Path(record['path'])
        if binding(manifest)!=record:raise ValueError('Saved run binding changed')
        r=verify_manifest(manifest)
        if r['errors']!=0 or r['counts']['boundaries']!=r['counts']['restored_boundaries']:raise ValueError('Successful complete saved runs required')
        local_games=local_boundaries=0
        with Path(r['artifacts']['reference.jsonl']['path']).open(encoding='utf-8') as refs,Path(r['artifacts']['receipts.jsonl']['path']).open(encoding='utf-8') as receipts:
            for line in refs:
                g=json.loads(line)
                if not g['complete']:raise ValueError('Cutoff game excluded from equivalence claim')
                local_games+=1
                for boundary,frame in enumerate(g['boundaries']):
                    receipt=json.loads(next(receipts))
                    if receipt['game']!=g['id'] or receipt['boundary']!=boundary or receipt['reference_sha256']!=digest(frame):
                        raise ValueError('Detached saved boundary receipt')
                    receipts_checked+=1;local_boundaries+=1
                for frame in [g['initial'],*g['boundaries']]:
                    frames+=1
                    if checked(frame,copy.deepcopy(frame)) is not None:raise ValueError('Equal frame rejected')
                    if len(reservoir)<64:reservoir.append(frame)
                    else:
                        index=rng.randrange(frames)
                        if index<64:reservoir[index]=frame
                for label,mutant in mutations(g['boundaries'][0] if g['boundaries'] else g['initial']):
                    source=g['boundaries'][0] if g['boundaries'] else g['initial']
                    if checked(source,mutant) is None:raise ValueError('Mutation silently accepted')
                    mutated+=1
            if next(receipts,None) is not None:raise ValueError('Extra saved receipt')
        if local_games!=r['counts']['complete_games'] or local_boundaries!=r['counts']['boundaries']:
            raise ValueError('Saved count mismatch')
        rows.append({'run':record,'games':local_games,'boundaries':local_boundaries})
        games+=local_games;boundaries+=local_boundaries
    pairs=[(frame,copy.deepcopy(frame)) for frame in reservoir];timing=benchmark(pairs)
    source_guard(p)
    write_json(out/'equivalence.json',{'saved_runs':rows,'games':games,'boundaries':boundaries,'startup_and_boundary_equal_pairs':frames,
        'negative_mutations':mutated,'receipts_checked':receipts_checked,'exact_difference_mismatches':0,'timing_payload_digest':digest(reservoir),
        'limitation':'Reference DTO frames only; native outputs were not persisted as full pairs. Not a native re-execution or complete production integration.'})
    write_json(out/'timings.json',timing)
    return seal(out,{'schema':'offline-strict-comparator-candidate-evidence-v1','proposal':binding(proposal),'run_list':binding(runs_path),
        'sources':{n:p['sources'][n] for n in ('scripts/profile_selfplay_comparison_candidate.py','src/doubles/selfplay/strict_difference_candidate.py')},
        'new_battles':0,'native_reexecution':False,'runtime_candidate_integrated':False,'statistical_credit':False,'strength':'unmeasured'})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--proposal',type=Path,required=True);parser.add_argument('--runs-json',type=Path,required=True)
    a=parser.parse_args();print(json.dumps(binding(profile(a.out,a.proposal,a.runs_json))))
