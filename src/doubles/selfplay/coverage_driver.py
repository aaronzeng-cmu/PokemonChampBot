"""Fresh, bounded public-view coverage diagnostics; original P3w stays sealed."""
from pathlib import Path
from config.regulation import REGULATION
from .closed_driver import strict_json,validate_schedule as original_validate,ROW_KEYS,TOP_KEYS
from .provenance import file_hash
ROOT=Path(__file__).resolve().parents[3]
SPEC=ROOT/'config/selfplay/coverage_driver.json'
DESIGN=ROOT/'config/selfplay/coverage_statistics.json'
POLICIES=['burn','freeze','contact','terrain']
def specification():
    c=strict_json(SPEC)
    if c['schema']!='coverage-gen5-driver-v1' or c['policies']!=POLICIES or set(c['row_keys'])!=ROW_KEYS or set(c['schedule_keys'])!=TOP_KEYS or c['maximum_cases']!=10000 or c['maximum_boundaries_per_case']!=1000 or c['admission'] is not False or c['complete_supported_domain_contract'] is not False or 'reference_replay_sha256' in c:raise ValueError('Fresh coverage contract drift')
    return c
def validate_schedule(schedule):return original_validate(schedule,contract=specification(),design_sha=file_hash(DESIGN))
def preflight(build_path,schedule_path):
    c=specification();schedule=validate_schedule(strict_json(schedule_path))
    if file_hash(build_path)!=c['foundation_build_sha256']:raise ValueError('Exact coverage foundation required')
    from scripts.audit_selfplay_admission import verify_manifest
    from .corpus import verify_engine_manifest
    b=verify_manifest(build_path)
    if b['format_id']!=REGULATION.doubles_format or b.get('gen5_extension')!='native-continuous-gen5-v1' or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Wrong regulation or admission state')
    for name,row in b['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Native source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    return schedule,b
