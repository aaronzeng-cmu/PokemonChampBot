"""Fail-closed prospective rare-cell proposal. Evidence readiness != acceptance."""
from pathlib import Path
from .closed_driver import strict_json
from .provenance import file_hash
from .integer_law import bins,verify_partition,N
from .effects_statistics import cells
ROOT=Path(__file__).resolve().parents[3]
def specification():
    d=strict_json(ROOT/'config/selfplay/rare_protect_replacement.json')
    rare=['protect-81','protect-243','protect-729']
    ordinary=[k for k,p in cells(strict_json(ROOT/'config/selfplay/coverage_statistics.json')) if k not in rare]
    f=d['ordinary_family']
    if d['schema']!='prospective-rare-protect-replacement-v1' or d['review_status']!='pending_independent_review' or d['replaced_frequency_cells']!=rare or f['cells']!=ordinary or f['test_count']!=22 or f['minimum_eligible_games']!=64 or f['familywise_alpha']!=.01 or f['simultaneous_confidence']!=.95 or not f['must_run_fresh_after_review'] or d['selected_witness_frequency_credit'] or d['historical_admission_credit'] or d['admission'] or d['complete_supported_domain_contract']:raise ValueError('Prospective gate cannot silently self-approve or weaken statistics')
    if d['admission_minimum']!={'full_games':1000,'boundaries':100000,'mismatches':0,'unexplained_exits':0}:raise ValueError('Admission floor changed')
    for n,sha in d['previous_designs'].items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Historical statistical design changed')
    r=d['independent_review_evidence']
    if file_hash(ROOT/r['path'])!=r['sha256']:raise ValueError('Independent historical review changed')
    return d

def assess(d=None):
    from scripts.audit_selfplay_admission import verify_manifest
    from scripts.audit_selfplay_transitions import source_check
    d=specification() if d is None else d
    # The caller may provide a decoded spec for tests, but never bypass its
    # exact frozen bytes or turn a pending proposal into an accepted gate.
    if d!=specification():raise ValueError('Unfrozen/approved gate argument rejected')
    ms={}
    for name,row in d['inputs'].items():
        p=Path(row['path'])
        if file_hash(p)!=row['sha256']:raise ValueError('Frozen gate input changed')
        ms[name]=verify_manifest(p)
    for name in ('closure','current_protect_matrix','before_move_matrix','legal_witnesses','legal_729_success'):source_check(ms[name])
    c=ms['closure'];matrix=ms['current_protect_matrix'];before=ms['before_move_matrix'];law=ms['integer_law'];w=ms['legal_witnesses'];success=ms['legal_729_success'];old=ms['old_family']
    if not c['source_argument_candidate_ready'] or c['review_status']!='pending_independent_review' or c['build']['sha256']!=d['build_sha256']:raise ValueError('Connected source candidate missing')
    if matrix['errors'] or matrix['fixtures']!=660 or matrix['compared_stages']!=1980 or matrix['private_clone_continuations']!=660 or matrix['build']['sha256']!=d['build_sha256']:raise ValueError('Current Protect matrix incomplete')
    if before['errors'] or before['fixtures']!=40 or before['build']['sha256']!=d['build_sha256']:raise ValueError('BeforeMove matrix incomplete')
    if law['boundary_probes']!=5028 or law['original_stall_callback_checks']!=4368 or not law['source_bound_analytic_argument'] or law['independent_machine_checked_semantic_proof']:raise ValueError('Bounded integer law evidence changed')
    if not w['all_six_counters_have_supported_driver_witnesses'] or w['errors'] or success['errors'] or success['counter_729_successes']!=1:raise ValueError('Unpatched legal witnesses missing')
    if old['applied_family_pass'] or old['test_count']!=25 or old['coverage_missing']!=['secondary-spa-10','protect-81','protect-243','protect-729'] or old['prior_family_pooled']:raise ValueError('Old incomplete family was changed')
    partitions={str(n):{'bins':len(bins(n)),'covered_words':verify_partition(n,bins(n)),'success_words':bins(n)[0]['upper'],'denominator':N} for n in (81,243,729)}
    return {'schema':'prospective-rare-protect-gate-readiness-v1','replacement_evidence_ready':True,'rare_integer_partitions':partitions,'review_status':'pending_independent_review','gate_accepted':False,'admission_campaign_allowed':False,'review_blockers':list(d['required_review']),'complementary_fresh_statistical_cells':22,'historical_family_test_count':25,'historical_family_pass':False,'selected_witness_frequency_credit':0,'historical_admission_credit':0,'complete_supported_domain_contract':False,'native_training_teams_admitted':0,'admission_games':0,'admission_boundaries':0}

def require_admission_ready(readiness):
    # A future accepted revision needs a separately bound independent review
    # and full campaign contract. This pending revision has no promotion path.
    if readiness!=assess() or readiness['review_status']!='accepted' or not readiness['gate_accepted'] or not readiness['admission_campaign_allowed']:raise ValueError('Independent connected-contract and prospective rare-cell review required before admission')
    raise ValueError('This proposal revision never authorizes admission')
