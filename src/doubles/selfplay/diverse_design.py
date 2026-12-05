"""Versioned family-held-out reference proposal, source closure and one-use authority."""
from __future__ import annotations
import random
import re
import shutil
from collections import Counter
from pathlib import Path

from config.regulation import REGULATION
from . import archival_contract as archive
from .admission import requirements
from .campaign_preparation import binding, fresh_output, seal
from .diverse_scope import SplitCorpus, choose_holdouts, pool_document, validate_review
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .three_team_learner import assets
from .validation_sources import import_closure

CONFIG='config/selfplay/diverse_learning.json'
PARENT='tmp/selfplay-p3bl-experiment-proposal-03/run-manifest.json'
PARENT_RESULT='tmp/selfplay-learning-runs/32797d5c131c49e7b5bf60d71b319cf0'
COHORT='tmp/selfplay-p3bj-cohort-proposal-05/run-manifest.json'
REVIEW='tmp/p3bm-independent-review-01/review/run-manifest.json'


def source_names(parent):
    names=set(parent['sources'])|{CONFIG}
    names|={p.relative_to(ROOT).as_posix() for folder in ('src/doubles/selfplay','tests/selfplay','scripts')
        for p in (ROOT/folder).glob('*diverse*.py')}
    return import_closure(ROOT,names)


def runtime_fingerprint(c):
    from .smoke_model import seed_runtime
    from .smoke_pilot import environment
    from .restricted_capability import runtime_binding
    seed_runtime(c['training_seeds'][0])
    return {'executables':runtime_binding(),'learner':environment(c['device'])}


def validate(c):
    require(c['schema']=='diverse-reference-learning-design-v1' and c['launch_approved'] is False,
        'Diverse design is not launch authority')
    require(c['training_seeds']==[2026102801,2026102802,2026102803]
        and c['parent_seeds']==[2026102701,2026102702,2026102703], 'Exact three continuation ancestries required')
    require(c['games_per_seed']==4096 and c['games_per_rollout']==64 and c['epochs']==2
        and c['microbatch']==16 and c['recovery_rollout']==1 and c['training_opponent']=='current'
        and c['training_sampling']=='uniform-family-no-anchors', 'Frozen incremental PPO contract')
    for k in ('pool_width','maximum_inference_batch','maximum_boundaries','evaluation_chunk_games',
              'train_contexts_per_family','development_contexts_per_family','final_contexts_per_family',
              'wall_seconds','cpu_seconds','rss_bytes','gpu_reserved_bytes','output_bytes'):
        require(type(c[k]) is int and c[k]>0, 'Positive bounded diverse setting:'+k)
    require(c['pool_width']<=16 and c['maximum_inference_batch']<=32 and c['evaluation_chunk_games']<=64
        and c['development_families']==8 and c['final_families']==16
        and all(c[k]%4==0 for k in ('train_contexts_per_family','development_contexts_per_family','final_contexts_per_family')),
        'Balanced family/mode/side floors')
    require(c['evaluation_opponents']==['predecessor','ensemble','heuristic']
        and c['evaluation_policies']==['final','predecessor'] and c['device'] in ('cpu','cuda')
        and c['minimum_useful_score_gain']==.05 and c['bootstrap_draws']==10000
        and c['maximum_cuda_processes']==2,
        'Frozen opponent/endpoint/uncertainty contract')
    return c


def contexts(seed, phase, ids, count, *, start=0):
    """Uniform family exposures, four mode/role strata and cyclic partners.

    No variants or original three-team anchors are sampled. All identities and
    RNG streams are independent across phases. Same row is reused for pairing
    policies/opponents; paired evaluations are not independent contexts.
    """
    require(len(ids)>=2 and type(count) is int and count>0, 'Nonempty cross-family schedule')
    rows=[]; n=len(ids)
    for i in range(start,start+count):
        family=i%n; cycle=i//n
        partner=(family+1+(cycle//4)%(n-1))%n
        mode=('cts','ots')[cycle%2]; side=(cycle//2)%2
        # A family owns the learner's team independent of battle side.
        teams=[0,0];teams[side]=family;teams[1-side]=partner
        rng=random.Random(int(digest(['diverse-v1',seed,phase,i]),16))
        rows.append({'id':i,'context_id':digest(['diverse-v1',seed,phase,i]),
            'teams':teams,'mode':mode,'learner_side':side,'phase':phase,
            'seed':[rng.randrange(65536) for _ in range(4)],
            'permutations':[rng.sample(list(range(6)),6) for _ in range(2)],
            'policy_seeds':[rng.randrange(2**31) for _ in range(2)],
            'ensemble_member':rng.randrange(6)})
    return rows


def opponent_rows(rows, opponent):
    # Uniform seeded draw, independent of mode, role, family and policy RNG;
    # selected before outcomes. Actual six-member counts are reported.
    return [dict(r,opponent=(f'prior-{r["ensemble_member"]}'
        if opponent=='ensemble' else opponent)) for r in rows]


def schedules(c,pool):
    result={}
    for seed in c['training_seeds']:
        result[str(seed)]={'train':contexts(seed,'train',pool['selected']['train'],c['games_per_seed'])}
        result[str(seed)]['learned-control']=contexts(seed,'learned-control',pool['selected']['train'],4*len(pool['selected']['train']))
        for split,key in (('train','train_contexts_per_family'),('development','development_contexts_per_family'),('final','final_contexts_per_family')):
            phase=split+'-evaluation'
            result[str(seed)][phase]=contexts(seed,phase,pool['selected'][split],len(pool['selected'][split])*c[key])
    allrows=[r for v in result.values() for rows in v.values() for r in rows]
    require(len({r['context_id'] for r in allrows})==len(allrows)
        and len({tuple(r['seed']) for r in allrows})==len(allrows),'Repeated diverse context/constructor seed')
    return result


def exposure(rows,ids,pool):
    return dict(sorted(Counter(f'{pool[ids[r["teams"][r["learner_side"]]]]["family_id"]}:{r["mode"]}:side{r["learner_side"]}:{r.get("opponent","unassigned")}' for r in rows).items()))


def budget(c,pool):
    evaluation_per_seed=sum(len(pool['selected'][s])*c[k] for s,k in (
        ('train','train_contexts_per_family'),('development','development_contexts_per_family'),('final','final_contexts_per_family')))
    n=len(c['training_seeds'])
    return {'primary_training_games':n*c['games_per_seed'],
        'evaluation_games':n*evaluation_per_seed*len(c['evaluation_opponents'])*len(c['evaluation_policies']),
        'recovery_replays':n*c['games_per_rollout'],
        'learned_reference_control_executions':n*len(pool['selected']['train'])*4*2,
        'maximum_primary_optimizer_steps':n*(c['games_per_seed']//c['games_per_rollout'])*c['epochs'],
        'maximum_replayed_optimizer_steps':n*c['epochs'],
        'calibration_executions':336,
        'independent_training_seeds':n,
        'total_backend_executions':n*c['games_per_seed']+n*evaluation_per_seed*6+n*c['games_per_rollout']+n*len(pool['selected']['train'])*8+336}


def prepare(out,run_id):
    out=fresh_output(Path(out));require(re.fullmatch('[a-f0-9]{32}',run_id),'Fresh canonical identity required')
    c=validate(archive.strict_json(ROOT/CONFIG));parent=archive.manifest(ROOT/PARENT)
    review=archive.manifest(ROOT/REVIEW)
    require(review['schema']=='independent-learning-outcome-review-v1' and review.get('accepted') is True,
        'Accepted P3BM outcome ancestry required')
    source_guard(parent)
    _,learner,_,cap,_,_,dex_path,vocab=assets()
    cohort=archive.manifest(ROOT/COHORT)
    require(cohort['schema']=='reference-cohort-proposal-v1' and len(cohort['team_ids'])==32,
        'Exact historical training cohort lineage required')
    engine=cap._corpus._data['engine_tree_sha256']; corpora={'train':cap._corpus}
    for split in ('development','final'):
        p=cap._corpus.path.parent/f'corpus-{split}.json'
        corpora[split]=SplitCorpus(p,file_hash(p),engine,split)
    dex=archive.strict_json(dex_path);inventory=archive.strict_json(ROOT/archive.strict_json(ROOT/'config/selfplay/p3b.json')['mechanics_inventory'])
    selected={'train':cohort['team_ids']};excluded={}
    known=set().union(*(set(requirements(corpora['train'].team(t),dex,inventory)) for t in selected['train']))
    for split,key in (('development','development_families'),('final','final_families')):
        selected[split],excluded[split]=choose_holdouts(corpora[split],c[key],dex,inventory,known)
    pool=pool_document(corpora,selected)
    names=source_names(parent);sources={n:file_hash(ROOT/n) for n in sorted(names)}
    require(all(sources[n]==h for n,h in parent['sources'].items()),'Previous345 sources must remain unchanged')
    checkpoints=[]
    for seed in c['parent_seeds']:
        for arm in ('latest','population'):
            p=ROOT/PARENT_RESULT/f'{seed}-{arm}/checkpoint-4096/run-manifest.json'
            ck=archive.manifest(p)
            require(ck['cursor']['games']==4096 and ck['contract']['training_seed']==seed and ck['contract']['arm']==arm,
                'P3BM checkpoint ancestry changed')
            checkpoints.append({'seed':seed,'arm':arm,'checkpoint':binding(p),'parameters':ck['versions']['learner']})
    out.mkdir();write_json(out/'pool.json',pool);write_json(out/'exclusions.json',excluded)
    rows=schedules(c,pool);write_json(out/'schedule.json',rows)
    from .diverse_diagnostic import calibration_schedule
    write_json(out/'calibration-schedule.json',calibration_schedule({'pool':pool},True))
    for n in sources:
        p=out/'source'/n;p.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/n,p)
    canonical=(ROOT/'tmp/selfplay-diverse-runs'/run_id).resolve()
    m={'schema':'diverse-reference-proposal-v1','format_id':REGULATION.doubles_format,'design':c,
        'sources':sources,'source_digest':digest(sources),'preserved_sources':parent['sources'],
        'historical_cohort':binding(ROOT/COHORT),'parent_proposal':binding(ROOT/PARENT),
        'parent_review':binding(ROOT/REVIEW),'parent_checkpoints':checkpoints,'pool':pool,
        'schedule':binding(out/'schedule.json'),'calibration_schedule':binding(out/'calibration-schedule.json'),'budget':budget(c,pool),
        'build':binding(cap.build_path),'dex':binding(dex_path),'vocabulary':vocab,
        'learner':learner,'run_id':run_id,'canonical_output':str(canonical),
        'claim':str(canonical.parent/(run_id+'.claim.json')),
        'runtime':runtime_fingerprint(c),'launch_approved':False,'reference_training_admitted':False,
        'native_training_teams_admitted':3,'strength':'competitive strength unmeasured'}
    return seal(out,m)


def load(path,sha):
    path=archive.checked({'path':str(Path(path).resolve()),'sha256':sha});m=archive.manifest(path)
    require(m['schema']=='diverse-reference-proposal-v1' and m['format_id']==REGULATION.doubles_format,
        'Diverse proposal schema/regulation mismatch')
    validate(m['design']);source_guard(m)
    parent=archive.envelope(archive.checked(m['parent_proposal']))
    require(set(m['sources'])==source_names(parent) and m['preserved_sources']==parent['sources']
        and all(m['sources'].get(n)==h for n,h in parent['sources'].items()),'Diverse runtime source closure drift')
    require([len(m['pool']['selected'][s]) for s in ('train','development','final')]==[32,8,16]
        and m['pool']['selected']['train']==archive.envelope(archive.checked(m['historical_cohort']))['team_ids'],
        'Exact frozen32/8/16 family cohorts required')
    build=archive.envelope(archive.checked(m['build']))
    for row in m['pool']['corpora'].values():archive.checked(row)
    archive.checked(m['dex']);archive.checked(m['parent_review'])
    native_basis=archive.envelope(archive.checked(parent['capability']))
    require(m['learner']==parent['learner'] and m['vocabulary']==parent['vocabulary']
        and m['dex']==parent['dex']==build['artifacts']['dex.json']
        and m['build']==native_basis['build'] and m['pool']['corpora']['train']==native_basis['corpus']
        and build['format_id']==REGULATION.doubles_format,
        'Parent representation/build/training-corpus migration is outside this continuation contract')
    from .engine_validation import verify_engine_manifest
    verify_engine_manifest(Path(build['engine']['manifest_path']),Path(build['engine_root']))
    require(m['budget']==budget(m['design'],m['pool'])
        and archive.strict_json(archive.checked(m['schedule']))==schedules(m['design'],m['pool']),
        'Diverse budget/schedule drift')
    from .diverse_diagnostic import calibration_schedule
    require(archive.strict_json(archive.checked(m['calibration_schedule']))==calibration_schedule(m,True),
        'Frozen stronger-opponent calibration schedule drift')
    canonical=(ROOT/'tmp/selfplay-diverse-runs'/m['run_id']).resolve()
    require(re.fullmatch('[a-f0-9]{32}',m['run_id']) and Path(m['canonical_output']).resolve()==canonical
        and Path(m['claim']).resolve()==canonical.parent/(m['run_id']+'.claim.json'), 'Diverse canonical identity drift')
    return m


def load_corpora(m):
    build=archive.manifest(archive.checked(m['build']));engine=build['engine']['tree_sha256']
    corpora={s:SplitCorpus(archive.checked(r),r['sha256'],engine,s) for s,r in m['pool']['corpora'].items()}
    require(pool_document(corpora,m['pool']['selected'])==m['pool'],'Family/source/spread pool drift')
    return corpora


def authority(path,sha,integration,approval,out):
    m=load(path,sha);pin=binding(Path(path))
    validate_review(m,pin,integration,'train')
    r=archive.manifest(archive.checked(approval))
    require(r.get('schema')=='human-diverse-launch-approval-v1' and r.get('launch_approved') is True
        and r.get('proposal')==pin and r.get('integration')==integration
        and r.get('budget')==m['budget'] and r.get('source_digest')==m['source_digest']
        and r.get('run_id')==m['run_id'] and r.get('canonical_output')==m['canonical_output']
        and Path(out).resolve()==Path(m['canonical_output']).resolve(),
        'Separate exact fresh human launch grant required')
    require(runtime_fingerprint(m['design'])==m['runtime'],'Reviewed diverse runtime/environment changed')
    return m
