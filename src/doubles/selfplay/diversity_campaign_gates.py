"""Complete exact-pool prospective gate conjunction; never issues admission.

Old accepted two-team evidence is bound, not relabelled as new sample credit.
The current pool transfer and full campaign require separate review records.
"""
from pathlib import Path
import json
from .provenance import digest,file_hash
from .campaign_statistics import specification as historical_spec,family
from .diversity_mechanics_statistics import specification as extension_spec
from .integer_law import bins,verify_partition,N
from .admission import TrainingCorpus
from .campaign_preparation import binding
from config.regulation import REGULATION

ROOT=Path(__file__).resolve().parents[3]
SPEC=ROOT/'config/selfplay/diversity_campaign_gates.json'
SOURCE_OBLIGATIONS=('exact_training_pool','engine_membership_content','native_identity','dex_rules_dependencies',
    'retention_and_logging_bounds','connected_constructor_prng','history_control_transport',
    'pending_payload_forward_queue','flinch_lifetime','rare_protect_transfer','actual_application_observers')
COMPARISONS=('actors','requests','battle_state','retained_state','journals','startup','chance_words',
    'mechanic_applications','restored_continuations','terminal_rewards')


def specification():
    d=json.loads(SPEC.read_text(encoding='utf-8'));h=historical_spec();x=extension_spec()
    expected_h={'cells':22,'minimum_eligible_games_per_cell':h['family']['minimum_eligible_games'],
        **{k:h['family'][k] for k in ('familywise_alpha','simultaneous_confidence','maximum_interval_width','deterministic_interval_width','rare_interval_width')}}
    if (d['schema']!='exact-three-team-complete-gate-proposal-v1' or d['status']!='pending_independent_contract_review'
            or any(d[k] is not False for k in ('long_campaign_allowed','third_team_admission_allowed','learner_scaling_allowed','complete_admission_certificate'))
            or d['execution']!={'minimum_complete_games':1000,'minimum_boundaries':100000,'mismatches':0,'unexplained_exits':0,'maximum_attempts_per_shard':1}
            or d['historical']!=expected_h or d['highhorsepower']!=x['highhorsepower']
            or tuple(d['source_obligations'])!=SOURCE_OBLIGATIONS or tuple(d['required_comparisons'])!=COMPARISONS
            or d['sampling']!={'first_eligible_per_game':True,'include_misses':True,'no_guard_numeric_credit':False,'historical_pooling':False,'sample_extension':False,'retry':False,'partial_promotion':False}
            or d['rare_protect']!={'replaced_frequency_cells':[81,243,729],'integer_law_and_original_callback_required':True,
                'current_pool_transfer_review_required':True,'selected_witness_frequency_credit':0,'further_success_seed_search_required':False}):
        raise ValueError('Full gates cannot weaken historical or extension requirements')
    return d


def block(text,anchor):
    if text.count(anchor)!=1:raise ValueError('Unique source anchor required')
    start=text.index(anchor);opening=text.index('{',start);depth=0
    for i in range(opening,len(text)):
        depth+=(text[i]=='{')-(text[i]=='}')
        if depth==0:return text[start:i+1]
    raise ValueError('Unterminated reviewed source block')


def source_evidence(build):
    from scripts.audit_selfplay_admission import verify_manifest
    from .engine_validation import verify_engine_manifest
    from .retention import audit_contract
    specification();b=verify_manifest(build)
    approved=ROOT/'tmp/p3ax-independent-review-01/acceptance/run-manifest.json';a=verify_manifest(approved)
    if file_hash(approved)!='b21eb3c3679607b5aa7fc5116e7a536f32382a26913d92d6c42690582b204b7d' or a['accepted'] is not True:
        raise ValueError('Diagnostic foundation acceptance changed')
    base=verify_manifest(ROOT/'tmp/selfplay-p3ax-build-03/build-manifest.json')
    for n,row in base['artifacts'].items():
        if '/' not in n and n.endswith(('.rs','.dll','.json')) and n not in ('build-manifest.json',):
            if b['artifacts'].get(n)!=row:raise ValueError('Accepted native/data/source argument changed: '+n)
    engine=verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    cohort=json.loads(Path(b['artifacts']['cohort.json']['path']).read_text(encoding='utf-8'))
    corpus=TrainingCorpus(ROOT/'tmp/selfplay-p1b-build-05/corpus-train.json',cohort['corpus_sha256'],b['engine']['tree_sha256'])
    if len(cohort['teams'])!=3 or cohort['format_id']!=REGULATION.doubles_format:raise ValueError('Exact three-team pool required')
    for team in cohort['teams']:
        if {k:v for k,v in team.items() if k!='runtime'}!=corpus.binding(team['semantic_team_id']) or team['runtime']!=corpus.runtime_team(team['semantic_team_id']):
            raise ValueError('Exact training slot/move order/spread binding changed')
    retained=json.loads(Path(b['artifacts']['mechanic-retention-contract.json']['path']).read_text(encoding='utf-8'))
    inventory=audit_contract(b,retained)
    if (inventory['types'],inventory['fields'])!=(18,143):raise ValueError('Retained-state classification changed')
    old=verify_manifest(ROOT/'tmp/selfplay-p3ai-build-01/build-manifest.json')
    source=lambda manifest,name:Path(manifest['artifacts'][name]['path']).read_text(encoding='utf-8')
    current_protect=block(source(b,'battle_core.rs'),'if m==M_PROTECT {')
    if current_protect!=block(source(old,'battle_core.rs'),'if m==M_PROTECT {'):raise ValueError('Rare Protect application changed')
    partitions={str(n):{'bins':len(bins(n)),'words':verify_partition(n,bins(n)),'success_words':bins(n)[0]['upper'],'denominator':N} for n in (81,243,729)}
    rare=json.loads((ROOT/'config/selfplay/rare_protect_replacement.json').read_text(encoding='utf-8'))
    for row in rare['inputs'].values():
        if binding(Path(row['path']))!=row:raise ValueError('Historical rare evidence changed')
        verify_manifest(Path(row['path']))
    obligations={name:{'evidence_ready':True,'contract_transfer_independently_accepted':False} for name in SOURCE_OBLIGATIONS}
    return {'schema':'three-team-campaign-source-evidence-v1','build':binding(build),'diagnostic_acceptance':binding(approved),
        'pool':[{k:v for k,v in t.items() if k!='runtime'} for t in cohort['teams']],
        'obligations':obligations,'retained_types':18,'retained_fields':143,'rare_partitions':partitions,
        'rare_protect_application_sha256':digest(current_protect),'historical_rare_inputs':rare['inputs'],
        'interpretation':'Exact native/data identity and accepted scoped source arguments support a proposed transfer. Byte equality of the Protect block alone is not a complete future-state proof; current-pool transfer still requires independent contract review.',
        'complete_admission_certificate':False,'admission':False}


def decision(execution,historical,extension,source,*,review=None,benchmark=None,prelaunch=None):
    """One fail-closed conjunction; input receipts must be audited by the caller.

    The separately bound preparation CLI never accepts review booleans or runs a
    long schedule. This pure verdict is also mutation-tested with synthetic data.
    """
    d=specification();reasons=[]
    def need(ok,reason):
        if ok is not True:reasons.append(reason)
    integer=lambda v:type(v) is int and v>=0
    need(all(integer(execution.get(k)) for k in ('scheduled_games','complete_games','unique_games','boundaries','mismatches','unexplained_exits')),'invalid-execution-counts')
    n=execution.get('complete_games',-1);boundaries=execution.get('boundaries',-1)
    need(integer(n) and n>=d['execution']['minimum_complete_games'],'complete-game-floor')
    need(integer(boundaries) and boundaries>=d['execution']['minimum_boundaries'],'boundary-floor')
    need(n==execution.get('scheduled_games')==execution.get('unique_games'),'exact-complete-unique-schedule')
    need(execution.get('mismatches')==0 and type(execution.get('mismatches')) is int,'comparison-mismatches')
    need(execution.get('unexplained_exits')==0 and type(execution.get('unexplained_exits')) is int,'unexplained-exits')
    need(execution.get('all_actual_exits_zero') is True,'actual-outer-child-exits')
    need(execution.get('all_single_attempts') is True,'single-attempt-shards')
    need(execution.get('receipts_reconciled') is True,'all-receipts-reconciled')
    comparisons=execution.get('all_complete_comparisons',{})
    need(set(comparisons)==set(COMPARISONS) and all(v is True for v in comparisons.values()),'complete-comparison-surfaces')
    need(historical.get('test_count')==22 and historical.get('games')==n and historical.get('boundaries')==boundaries,'historical-reconciliation')
    cells=historical.get('tests',[])
    need(historical.get('ordinary_family_pass') is True and not historical.get('coverage_missing') and not historical.get('precision_missing') and not historical.get('distribution_rejections')
        and [c.get('id') for c in cells]==[label for label,p in family()]
        and all(c.get('coverage_pass') is True and c.get('precision_pass') is True and c.get('distribution_rejected') is False
            and integer(c.get('eligible_games')) and c['eligible_games']>=64 for c in cells),'historical-coverage-precision-distribution')
    need(extension.get('games')==n and extension.get('boundaries')==boundaries,'extension-reconciliation')
    hh=extension.get('highhorsepower',{});interactions=extension.get('interactions',{});floors=extension_spec()['interaction_minimum_eligible_games']
    need(extension.get('extension_validation_pass') is True and all(hh.get(k) is True for k in ('coverage_pass','precision_pass','distribution_pass'))
         and integer(hh.get('eligible_games')) and hh['eligible_games']>=1000
         and type(hh.get('half_width')) in (int,float) and 0<=hh['half_width']<=.025
         and set(interactions)==set(floors) and all(v.get('pass') is True and integer(v.get('eligible_games'))
             and v['eligible_games']>=floors[k] for k,v in interactions.items()),'hh-and-nine-interactions')
    need(set(source.get('obligations',{}))==set(SOURCE_OBLIGATIONS) and all(r.get('evidence_ready') is True for r in source.get('obligations',{}).values()),'all-source-obligations')
    # Actual review/benchmark/prelaunch receipts are attached by a future accepted
    # contract revision. This preparation cannot turn arbitrary booleans into one.
    need(review is not None and review.get('accepted') is True and review.get('contract_source_transfer_accepted') is True,'independent-complete-contract-review')
    need(review is not None and review.get('rare_transfer_accepted') is True,'rare-protect-current-pool-transfer-review')
    need(benchmark is not None and benchmark.get('reviewed_for_frozen_plan') is True,'representative-balanced-benchmark')
    need(prelaunch is not None and prelaunch.get('resource_refresh_pass') is True and prelaunch.get('window_announced') is True,'resource-refresh-and-warning')
    return {'schema':'exact-three-team-complete-evidence-verdict-v1','validation_evidence_pass':not reasons,
        'failure_reasons':reasons,'statistical_families_combined_as_23':False,'conditional_iid_claim':False,
        'independent_final_verdict_required':True,'complete_admission_certificate':False,'admission':False,
        'third_team_admitted':False,'strength':'unmeasured'}
