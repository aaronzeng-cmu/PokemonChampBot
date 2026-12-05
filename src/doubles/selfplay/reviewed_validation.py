"""Separate reviewed native repair basis and current production preflight.

Old acceptance remains immutable. Current integration may run bounded diagnostics
while its own milestone review is pending; it cannot start admission validation.
"""
from pathlib import Path
from config.regulation import REGULATION
from .closed_driver import strict_json
from .provenance import digest,file_hash
from .campaign_preparation import binding,validate_schedule
from .accepted_contract import SPEC as LEGACY,REQUIREMENTS,source_names as legacy_sources

ROOT=Path(__file__).resolve().parents[3]
SPEC=ROOT/'config/selfplay/application_validation_contract.json'
EXTRA=(
    'src/doubles/selfplay/reviewed_validation.py','src/doubles/selfplay/production_campaign.py',
    'scripts/check_selfplay_production_campaign.py','scripts/validate_selfplay_campaign.py',
    'src/doubles/selfplay/execution_host.py','scripts/host_selfplay_campaign.py',
    'config/selfplay/production_campaign.json','scripts/benchmark_selfplay_production.py',
    'tests/selfplay/test_production_campaign.py','tests/selfplay/test_strict_comparison.py',
    'scripts/check_selfplay_flinch_repair.py','tools/selfplay_general/flinch_audit.rs',
    'src/doubles/selfplay/validation_sources.py','tests/selfplay/test_runtime_source_bindings.py',
    'tests/selfplay/test_application_attribution.py',
    'tests/fixtures/selfplay_effects/parting_shot_overlap.json',
)

def source_names():
    from .validation_sources import import_closure
    return import_closure(ROOT,legacy_sources()|set(EXTRA))

def envelope(path):
    d=strict_json(path)
    if digest({k:v for k,v in d.items() if k!='manifest_sha256'})!=d.get('manifest_sha256'):
        raise ValueError('Validation envelope changed: '+str(path))
    return d

def historical_basis():
    """Verify historical accepted bytes through their immutable source capsule."""
    if file_hash(LEGACY)!='9274a6a13b723317f0a7e652804f4c4a748d1b03af5f2e2ddf288104b102e351':
        raise ValueError('Historical accepted contract changed')
    d=envelope(LEGACY)
    capsule=ROOT/'tmp/selfplay-p3ah-campaign-01/source'
    for n,sha in d['sources'].items():
        if file_hash(capsule/n)!=sha:raise ValueError('Historical accepted source changed: '+n)
    for n,r in d['inputs'].items():
        if file_hash(ROOT/r['path'])!=r['sha256']:raise ValueError('Historical accepted input changed: '+n)
    return d

def read_basis(path=SPEC):
    from scripts.audit_selfplay_admission import verify_manifest
    d=envelope(path)
    if (d['schema']!='reviewed-repair-validation-basis-v2' or d['format_id']!=REGULATION.doubles_format
            or d['source_inventory']!='explicit-inputs-and-local-python-import-closure-v1'
            or d['native_repair_review_accepted'] is not True or type(d['integration_review_accepted']) is not bool
            or d['training_admitted'] is not False or d['complete_admission_certificate'] is not False
            or d['historical_admission_credit']!=0 or d['requirements']!=REQUIREMENTS
            or set(d['sources'])!=source_names()
            or set(d['inputs'])!=({'prior_acceptance','repair_review','build','oracle_build','preservation','review_evidence',
                                  'binding_review','binding_review_evidence'}
                |({'integration_review'} if d['integration_review_accepted'] else set()))):
        raise ValueError('Repair basis cannot self-approve integration or admission')
    historical_basis()
    for n,r in d['inputs'].items():
        if binding(ROOT/r['path'])!={'path':str((ROOT/r['path']).resolve()),'sha256':r['sha256']}:
            raise ValueError('Reviewed repair input changed: '+n)
    review=verify_manifest(ROOT/d['inputs']['review_evidence']['path'])
    if (review['report']!=binding(ROOT/d['inputs']['repair_review']['path'])
            or review['finding']!='P2-accepted-checker-false-readiness'
            or review['ready_for_long_campaign'] is not False):raise ValueError('Repair review scope changed')
    followup=verify_manifest(ROOT/d['inputs']['binding_review_evidence']['path'])
    if (followup['report']!=binding(ROOT/d['inputs']['binding_review']['path'])
            or followup['finding']!='P2-production-validation-dependency-bindings'
            or followup['integration_accepted'] is not False
            or followup['ready_for_long_campaign'] is not False):raise ValueError('Source-binding review scope changed')
    for n,sha in d['sources'].items():
        if file_hash(ROOT/n)!=sha:raise ValueError('Current production source changed: '+n)
    if d['integration_review_accepted']:
        accepted=verify_manifest(ROOT/d['inputs']['integration_review']['path'])
        if (accepted['schema']!='independent-production-integration-acceptance-v1'
                or accepted['accepted'] is not True or accepted['diagnostic_execution_verified'] is not True
                or accepted['current_sources_sha256']!=digest(d['sources'])
                or accepted['native_build_sha256']!=d['inputs']['build']['sha256']
                or accepted['required_gates']!=REQUIREMENTS):raise ValueError('Integration review does not bind current production')
    b=verify_manifest(ROOT/d['inputs']['build']['path'])
    if (b.get('flinch_move_identity_repair')!='canonical-struggle-v1'
            or d['inputs']['build']['sha256']!='cffcb217cd16c2f01ec53bb4fc30e292ab5cd401234ca1d9773fe9e3968028ab'
            or b['repair_foundation']['sha256']!='388044c3c07dd3f8fe823f2a52f5e174562210f41b8808bfd4232efa61c53358'
            or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']):
        raise ValueError('Exact unadmitted repaired native build required')
    supplement=verify_manifest(ROOT/d['inputs']['preservation']['path'])
    if (supplement['build']!=binding(ROOT/d['inputs']['build']['path'])
            or supplement['future']['inherited_partial_fields']!=27
            or supplement['output_erasure']['maximum_events_per_valid_atomic_step']!=12
            or supplement['training_admitted'] is not False):raise ValueError('Repair preservation supplement incomplete')
    differences={}
    for name,r in b['artifacts'].items():
        if name.startswith('source/'):
            n=name.removeprefix('source/');actual=file_hash(ROOT/n)
            if actual!=r['sha256']:differences[n]={'capsule':r['sha256'],'current':actual}
    if differences!=d['capsule_current_differences']:
        raise ValueError('Native capsule/current source separation changed')
    return d,b

def preflight(build_path,schedule_path,basis_path=SPEC):
    from .engine_validation import verify_engine_manifest
    d,b=read_basis(basis_path);s=validate_schedule(strict_json(schedule_path))
    if binding(build_path)!=binding(ROOT/d['inputs']['build']['path']):
        raise ValueError('Build is not bound by reviewed repair basis')
    # The original oracle retains its own exact historical build/input guard.
    original=ROOT/d['inputs']['oracle_build']['path']
    from scripts.audit_selfplay_admission import verify_manifest
    from scripts.check_selfplay_gen5 import verify_reference_inputs
    verify_reference_inputs(b,verify_manifest(original))
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    return s,b

def readiness():
    result={'historical_accepted_basis_intact':False,'ready_for_diagnostic_freeze':False,
            'ready_to_freeze_new_campaign':False,'blockers':[]}
    try:historical_basis();result['historical_accepted_basis_intact']=True
    except (ValueError,OSError,KeyError) as exc:result['blockers'].append(str(exc))
    try:
        d,b=read_basis();preflight(ROOT/d['inputs']['build']['path'],ROOT/'tmp/selfplay-p3ad-preparation-01/schedule.json')
        result['ready_for_diagnostic_freeze']=True
        result['ready_to_freeze_new_campaign']=d['integration_review_accepted']
        if not d['integration_review_accepted']:result['blockers'].append('Current production integration requires milestone review before long validation')
    except (ValueError,OSError,KeyError) as exc:result['blockers'].append(str(exc))
    return result
