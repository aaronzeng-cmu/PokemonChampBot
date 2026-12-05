"""Separate passive assessment of failed P3BT. Never overrides its shutdown gate.

Reconstruct raw rewards/statistics and verify stored boundary/audit lineage.
No policy forward, optimizer step, teacher fit, battle reset or finalizer runs.
Historical orphan resource coverage cannot be recovered from sampled counters:
scientific acceptance therefore remains provisional under this policy.
"""
from collections import Counter
from pathlib import Path
import hashlib, json, math, time
import torch
from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .experiment_storage import checked_index, read_batch
from .provenance import digest, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_ppo import state_hash
from .three_team_pilot_audit import exact_manifest, normal_exit, validate_stream, finite_tree
from .tactical_corrections import validate_corrections
from .tactical_protocol import opponent_rows
from .tactical_control_scope import control_rows
from .diverse_design import contexts
from .competence_statistics import statistics, family_outcomes
from .tactical_campaign import outcome_rows, check_recovery

PROPOSAL=ROOT/'tmp/selfplay-p3bt-proposal-01/run-manifest.json'
PROPOSAL_SHA='fc9e0794b6bc50965e60777eb09a44a18508e01ba3132106750eba378cd3f81f'
FAILURE=ROOT/'tmp/selfplay-p3bt-failure-01/run-manifest.json'
FAILURE_SHA='83882cc60888c5c8fb202e42369840957dba723fbcfc91d36761fa6a379753ea'
RESULT=ROOT/'tmp/selfplay-competence-runs/ecad41a969954b18950750e34cb4fd4f/run-manifest.json'
RESULT_SHA='3f305e6ced8fe0ca7d1e9f3eadafa19375d8a9ce2bb0822e41a0481ea4cd97fa'
AUDIT=RESULT.parent.parent/(RESULT.parent.name+'.audit/run-manifest.json')
AUDIT_SHA='625fb8d04bc7a2acb329c4a76be980da72051ca58334463bfcb14645d2124d81'
POLICY=ROOT/'config/selfplay/p3bu_archival_policy.json'
REPAIR_SOURCES=('src/doubles/selfplay/windows_job_v2.py','src/doubles/selfplay/process_ownership_v2.py',
    'src/doubles/selfplay/owned_host_v2.py','src/doubles/selfplay/p3bt_archive_v1.py',
    'scripts/owned_child_bootstrap_v2.py','scripts/validate_shutdown_repair.py','scripts/assess_p3bt_archive.py',
    'tests/selfplay/test_owned_host_v2.py','tests/selfplay/test_p3bt_archive_v1.py')


def assessment_status(checks):
    require(checks and all(v is True for v in checks.values()), 'Archival verification failed')
    return {'operational_status':'failed','clean_shutdown_pass':False,'forced_termination_retained':True,
        'historical_survivor_identity':'unresolved','historical_resource_assurance':'not-established',
        'scientific_status':'provisional-resource-assurance-unresolved','scientific_acceptance_issued':False,
        'original_campaign_success':False,'original_finalization_allowed':False,
        'new_training_or_promotion_allowed':False}


def tensor_versions(models):
    result={}
    for role,state in models.items():
        h=hashlib.sha256()
        for name,tensor in sorted(state.items()):
            h.update(name.encode());h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        result[role]=h.hexdigest()
    return result


def boundary(path,m,*,seed,arm):
    r=archive.manifest(path)
    state=torch.load(archive.checked(r['artifacts']['state.pt']),map_location='cpu',weights_only=True)
    require(state_hash(state)==r['state_sha256'] and state['contract']==r['contract']
        and state['cursor']==r['cursor'] and tensor_versions(state['models'])==r['versions']
        and finite_tree(state), 'Stored checkpoint tensor/optimizer/RNG lineage drift')
    ct=r['contract']
    require(ct['proposal']==binding(PROPOSAL) and ct['sources']==m['sources']
        and ct['source_digest']==m['source_digest'] and ct['seed']==seed and ct['arm']==arm
        and ct['diagnostic'] is False,'Foreign/diagnostic checkpoint in historical learning chain')
    return r,state


def validate_game(game,expected_version):
    require(game['complete'] is True and game['terminated'] is True and game['truncated'] is False,
            'Partial historical game')
    require(sum(game['rewards'])==0 and all(type(v) is int and v in (-1,0,1) for v in game['rewards']),
            'Invalid raw rewards')
    for side in (0,1):
        stream=game['trajectories'][side]
        require(bool(stream),'Missing player stream')
        validate_stream(game,side,stream[0]['policy_version'])
    return validate_corrections(game)


def groups(m,schedule):
    root=RESULT.parent
    for seed in m['design']['training_seeds']:
        base=root/str(seed)
        # Original producer order: parent,continuation,warm-only,candidate.
        for policy in ('parent','continuation','warm-only','candidate'):
            if policy=='parent':version=m['parent_checkpoints'][m['design']['training_seeds'].index(seed)]['parameters']
            elif policy=='warm-only':version=archive.envelope(base/'candidate/warm/after/run-manifest.json')['versions']['learner']
            else:version=archive.envelope(base/policy/'round-47/after/run-manifest.json')['versions']['learner']
            for split in ('train','development','final'):
                folder=base/(policy+'-'+split) if policy in ('parent','warm-only') else base/policy/(split+'-evaluation')
                category={'parent':'frozen_parent_evaluation_games','warm-only':'frozen_warm_only_evaluation_games'}.get(policy,'treatment_evaluation_games')
                for opponent in m['design']['evaluation_opponents']:
                    yield dict(folder=folder/opponent,rows=opponent_rows(schedule[str(seed)][split],opponent),
                        category=category,version=version,seed=seed,policy=policy,split=split,opponent=opponent,
                        law='stochastic-v1',endpoint=True)
        for arm in m['design']['arms']:
            case=base/arm
            for i in range(48):
                before=case/('initial' if i==0 else f'round-{i-1}/after')/'run-manifest.json'
                version=archive.envelope(before)['versions']['learner']
                yield dict(folder=case/f'round-{i}/games',rows=schedule[str(seed)][arm][64*i:64*(i+1)],
                    category='primary_training_games',version=version,seed=seed,policy=arm,split='train',endpoint=False)
            version=archive.envelope(case/'round-1/live/run-manifest.json')['versions']['learner']
            yield dict(folder=case/'round-1/live/replay/games',rows=schedule[str(seed)][arm][64:128],
                category='recovery_replays',version=version,seed=seed,policy=arm,split='train',endpoint=False)
            version=archive.envelope(case/'round-47/after/run-manifest.json')['versions']['learner']
            for adapter in ('original','cached'):
                yield dict(folder=case/'learned-control'/adapter,rows=control_rows(seed,arm,m['pool']['selected']['train'],128),
                    category='learned_reference_controls',version=version,seed=seed,policy=arm,split='train',endpoint=False)
        for law in ('stochastic','argmax'):
            version=m['parent_checkpoints'][m['design']['training_seeds'].index(seed)]['parameters']
            yield dict(folder=root/'fixed-law-ablations'/f'{seed}-{law}'/'heuristic',
                rows=opponent_rows(contexts(seed,'p3bt-fixed-law-ablation',m['pool']['selected']['development'],32),'heuristic'),
                category='fixed_law_ablations',version=version,seed=seed,policy=law,split='development',opponent='heuristic',
                law='canonical-argmax-v1' if law=='argmax' else 'stochastic-v1',endpoint=False)


def learning_lineage(m,audited,out):
    root=RESULT.parent;entries=archive.strict_json(AUDIT.parent/'ppo-audits.json')
    table={(x['seed'],x['arm'],x['round']):x['audit'] for x in entries}
    require(len(table)==len(entries)==288,'Missing/duplicate recorded PPO audits')
    checked=[];teachers=[];recoveries=[]
    for seed in m['design']['training_seeds']:
        ancestor=m['parent_checkpoints'][m['design']['training_seeds'].index(seed)]
        parent_ck=archive.manifest(archive.checked(ancestor['checkpoint']))
        parent_state=torch.load(archive.checked(parent_ck['artifacts']['state.pt']),map_location='cpu',weights_only=True)
        require(state_hash(parent_state)==parent_ck['state_sha256']
            and tensor_versions(parent_state['models'])==parent_ck['versions']
            and parent_ck['versions']['learner']==ancestor['parameters'],'Original typed ancestry changed')
        parent_optimizer=state_hash(parent_state['optimizer']);parent_rng=state_hash(parent_state['rng'])
        for arm in m['design']['arms']:
            case=root/str(seed)/arm
            previous,state=boundary(case/'initial/run-manifest.json',m,seed=seed,arm=arm)
            require(previous['cursor']=={'games':0,'steps':304},'Wrong inherited continuing cursor')
            original_optimizer=state_hash(state['optimizer'])
            require(original_optimizer==parent_optimizer,'PPO moments differ from exact ancestor')
            if arm=='continuation':
                require(previous['versions']['learner']==ancestor['parameters']
                    and state_hash(state['rng'])==parent_rng,'Continuation model/RNG did not inherit its exact ancestor')
            if arm=='candidate':
                warm=archive.manifest(case/'warm/run-manifest.json')
                ck,fitstate=boundary(case/'warm/after/run-manifest.json',m,seed=seed,arm=arm)
                teacher_opt=torch.load(case/'warm/teacher-optimizer.pt',map_location='cpu',weights_only=True)
                require(warm['teacher_steps']==512 and warm['ppo_steps_added']==0 and warm['primary_training_games']==0
                    and warm['dataset']==m['dataset'] and warm['ppo_optimizer_before']==warm['ppo_optimizer_after']==original_optimizer
                    and state_hash(fitstate['optimizer'])==original_optimizer and state_hash(teacher_opt)==warm['teacher_optimizer']
                    and ck['versions']==previous['versions'] and ck['cursor']==previous['cursor']
                    and state_hash(fitstate['rng'])==warm['metrics']['global_rng_after'], 'Warm-only/teacher/PPO separation drift')
                teachers.append({'seed':seed,'stored_fit_steps':512,'recorded_exact_replay':True,'new_fit_steps':0})
                del fitstate,teacher_opt
            for i in range(48):
                folder=case/f'round-{i}';r=archive.strict_json(folder/'rollout.json')
                after,after_state=boundary(folder/'after/run-manifest.json',m,seed=seed,arm=arm)
                steps=r['learning']['optimizer_steps']
                require(type(steps) is int and 1<=steps<=2 and r['games']==64 and r['primary_training_credit']==64
                    and r['cursor']==after['cursor']=={'games':previous['cursor']['games']+64,'steps':previous['cursor']['steps']+steps}
                    and r['learning']['parameter_before']==previous['versions']['learner']
                    and r['learning']['parameter_after']==after['versions']['learner']
                    and r['checkpoint']==binding(folder/'after/run-manifest.json')
                    and r['update_audit']==table[(seed,arm,i)]
                    and r['target']['versions']==after['versions']
                    and r['target']['optimizer']==state_hash(after_state['optimizer'])
                    and r['target']['global_rng']==state_hash(after_state['rng']), 'Recorded PPO audit/boundary chain drift')
                require(after['contract']==previous['contract']
                    and all(after['versions'][k]==v for k,v in previous['versions'].items() if k not in ('learner','current'))
                    and after['versions']['current']==after['versions']['learner'],'Frozen population changed')
                require(set(state['optimizer']['state'])==set(after_state['optimizer']['state']), 'Inherited optimizer slots changed')
                for key,slot in state['optimizer']['state'].items():
                    require(float(after_state['optimizer']['state'][key]['step'])==float(slot['step'])+steps,
                        'Per-parameter inherited AdamW clock drift')
                if i==1:
                    command=archive.strict_json(folder/'recovery-command/command.json');normal_exit(command,outer=True)
                    require(archive.strict_json(folder/'recovery-command/power-released.json')['released'] is True,
                            'Recovery power not released')
                    check_recovery(exact_manifest(folder/'live/replay/run-manifest.json'),r)
                    recoveries.append({'seed':seed,'arm':arm,'exact_saved_target_match':True,'new_recovery_runs':0})
                checked.append({'seed':seed,'arm':arm,'round':i,'recorded_objective_audit_matches':True,
                    'stored_tensor_optimizer_rng_chain_verified':True,'objective_or_gradient_replayed_here':False})
                previous,state=after,after_state
            write_json(out/'progress.json',{'stage':'stored-learning-lineage','seed':seed,'arm':arm,'boundaries':len(checked)})
            del state
    require(archive.strict_json(AUDIT.parent/'teacher-replays.json')==[
        {'seed':s,'teacher_steps':512,'ppo_steps':0,'exact_replay':True} for s in m['design']['training_seeds']],
        'Stored exact teacher-replay lineage differs')
    return {'ppo_boundaries':checked,'teacher_fits_and_recorded_replays':teachers,'recoveries':recoveries,
        'scope':'Revalidated saved tensors,moments,RNG,clocks and recorded audit lineage;no new forward/objective/gradient/teacher replay'}


def assess(policy_pin,out):
    begin=time.perf_counter();torch.set_num_threads(1)
    policy=archive.strict_json(archive.checked(policy_pin))
    require(policy['schema']=='p3bt-separate-archival-policy-v1'
        and policy['clean_shutdown_pass'] is False and policy['original_finalization_allowed'] is False
        and policy['historical_resource_assurance']=='not-established'
        and policy['acceptance_when_resource_assurance_missing']=='provisional', 'Archival policy cannot retrofit success')
    for key,path,sha in [('proposal',PROPOSAL,PROPOSAL_SHA),('failure',FAILURE,FAILURE_SHA),('result',RESULT,RESULT_SHA),('audit',AUDIT,AUDIT_SHA)]:
        require(policy['inputs'][key]=={'path':str(path),'sha256':sha},'Fixed failed-run trust root changed')
        archive.checked(policy['inputs'][key])
    m=archive.manifest(PROPOSAL);source_guard(m)
    require(set(policy['assessment_sources'])==set(REPAIR_SOURCES),'Incomplete/substituted assessment source inventory')
    for name,pin in policy['assessment_sources'].items():require(binding(ROOT/name)==pin,'Assessment basis changed:'+name)
    failure=exact_manifest(FAILURE);result=exact_manifest(RESULT);audited=exact_manifest(AUDIT)
    require(failure['failed'] is True and failure['pipeline_pass'] is False and audited['passed'] is True
        and result['execution_complete'] is True and result['proposal']==audited['proposal']==binding(PROPOSAL),
        'Original failure or historical audit/result binding changed')
    out=fresh_output(Path(out));out.mkdir()
    schedule=archive.strict_json(archive.checked(m['schedule']));all_groups=list(groups(m,schedule))
    expected_indices={str((g['folder']/'games.json').relative_to(RESULT.parent)).replace('\\','/') for g in all_groups}
    actual_indices={name for name in result['artifacts'] if name.endswith('/games.json')}
    require(expected_indices==actual_indices,'Foreign/missing historical game groups')
    counts=Counter();corrected=Counter();boundaries=Counter();correction_events=Counter();outcomes=[];group_receipts=[];adapter_pairs={}
    for index,g in enumerate(all_groups):
        records=checked_index(g['folder'],g['rows'])
        if g['category']=='learned_reference_controls':
            pair=adapter_pairs.setdefault(str(g['folder'].parent),{})
            pair[g['folder'].name]=[r['semantic_sha256'] for r in records]
        prefix='canonical-argmax-evaluation-v1:' if g.get('law')=='canonical-argmax-v1' else ''
        require(all(r['behavior_version']==prefix+g['version'] for r in records),'Wrong stored behavior boundary')
        group_outcomes=[]
        for start in range(0,len(records),16):
            rows=g['rows'][start:start+16];games=read_batch(g['folder'],rows,records[start:start+16])
            for row,game in zip(rows,games,strict=True):
                n=validate_game(game,g['version'])
                require(game['trajectories'][row['learner_side']][0]['policy_version']==prefix+g['version'],
                    'Stored learner action law/version differs')
                counts[g['category']]+=1
                if n:
                    corrected[g['category']]+=1;correction_events[g['category']]+=n
                    boundaries[g['category']]+=game['boundaries']
            if g['endpoint']:
                group_outcomes+=outcome_rows(rows,games,m['pool']['selected'][g['split']],m,g['seed'],
                    g['policy'],g['split'],g['opponent'],g['law'])
        if g['endpoint']:
            outcomes+=group_outcomes
        group_receipts.append({'path':str(g['folder']),'games':len(records),'category':g['category'],
            'index':binding(g['folder']/'games.json')})
        if index%12==0:write_json(out/'progress.json',{'stage':'raw-game-reconstruction','groups':index+1,'counts':dict(counts)})
    require(dict(counts)==audited['counts'] and sum(counts.values())==40512,'Nominal count reconciliation failed')
    require(len(adapter_pairs)==6 and all(p['original']==p['cached'] for p in adapter_pairs.values()),
            'Stored original/cached full32-family control parity differs')
    require(outcomes==archive.strict_json(RESULT.parent/'outcomes.json') and len(outcomes)==19968,
            'Raw evaluation rewards do not reproduce saved endpoints')
    report=statistics(outcomes,m,schedule)
    require(report==result['statistics']==audited['statistics']==archive.strict_json(RESULT.parent/'statistics.json'),
            'Independent raw-reward statistics mismatch')
    require(family_outcomes(outcomes)==archive.strict_json(RESULT.parent/'family-outcomes.json'),
            'Descriptive family outcomes mismatch')
    learning=learning_lineage(m,audited,out)
    dataset=archive.manifest(archive.checked(m['dataset']));teacher_root=Path(m['dataset']['path']).parent
    teacher_games=0;teacher_corrected=0
    checked_teacher_files=[]
    for seed in m['design']['training_seeds']:
        rows=schedule[str(seed)]['teacher-collection'];folder=teacher_root/str(seed);index=checked_index(folder,rows)
        for row,record in zip(rows,index,strict=True):
            game=read_batch(folder,[row],[record])[0];teacher_corrected+=bool(validate_game(game,record['behavior_version']))
            teacher_games+=1;checked_teacher_files.append(binding(folder/record['file']))
    require(teacher_games==384 and checked_teacher_files==dataset['source_games'], 'Teacher source-game lineage differs')
    # Reconcile stored natural corrections with the frozen producer/passive replay law.
    extra_games=2*sum(v for k,v in corrected.items() if k!='recovery_replays')+corrected['recovery_replays']
    extra_boundaries=2*sum(v for k,v in boundaries.items() if k!='recovery_replays')+boundaries['recovery_replays']
    corrections={'stored_corrected_games_by_category':dict(corrected),'stored_correction_events':dict(correction_events),
        'corrected_game_boundaries_by_category':dict(boundaries),'historical_contract_extra_reference_replays':extra_games,
        'historical_contract_extra_reference_boundaries':extra_boundaries,
        'scope':'Reconciled from stored histories and bound producer/passive code;no new simulator replay here',
        'nominal_post_launch':40512,'preparation_teacher_games':384,'new_assessment_games':0,
        'preparation_teacher_raw_games_checked':teacher_games,'preparation_teacher_corrected_games':teacher_corrected,
        'new_assessment_optimizer_steps':0,'zero_additional_statistical_credit':True}
    # A new clean test cannot repair missing historical orphan resource coverage.
    status=assessment_status({'raw_games':True,'raw_rewards':True,'statistics':True,'stored_learning_lineage':True,
        'correction_histories':True,'failed_boundary_retained':True})
    source_guard(m)
    for name,pin in policy['assessment_sources'].items():require(binding(ROOT/name)==pin,'Assessment source changed')
    for row in policy['inputs'].values():archive.checked(row)
    write_json(out/'statistics.json',report);write_json(out/'raw-outcomes.json',outcomes)
    write_json(out/'family-outcomes.json',family_outcomes(outcomes));write_json(out/'game-groups.json',group_receipts)
    write_json(out/'learning-lineage.json',learning);write_json(out/'correction-accounting.json',corrections)
    write_json(out/'status.json',status)
    return seal(out,{'schema':'p3bt-separate-archival-assessment-v1','assessment_checks_passed':True,**status,
        'policy':policy_pin,'proposal':binding(PROPOSAL),'failed_campaign':binding(FAILURE),'result':binding(RESULT),
        'historical_automatic_audit':binding(AUDIT),'raw_games_checked':sum(counts.values()),'counts':dict(counts),
        'raw_evaluation_outcomes_reconstructed':len(outcomes),'stored_learning_boundaries_verified':288,
        'preparation_teacher_raw_games_checked':teacher_games,
        'stored_teacher_replay_lineages_verified':3,'stored_recoveries_verified':6,
        'new_battles':0,'new_optimizer_steps':0,'statistics':report,'seconds':time.perf_counter()-begin,
        'native_training_teams':3,'reference_training_teams':32,'competitive_strength_claim':False})
