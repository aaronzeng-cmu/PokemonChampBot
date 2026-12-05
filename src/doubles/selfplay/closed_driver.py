"""Closed diagnostic input/operation contract, validated before native loading."""
from __future__ import annotations
import json,re
from pathlib import Path
from config.regulation import REGULATION
from .provenance import file_hash

ROOT=Path(__file__).resolve().parents[3]
SPEC=ROOT/'config/selfplay/closed_driver.json'
DESIGN=ROOT/'config/selfplay/effects_statistics.json'
ROW_KEYS={'id','chance_mode','seed','construction_seed','teams','permutations','bring','mode','cap','mechanics_policy'}
TOP_KEYS={'schema','origin','design_sha256','games','admission'}
def strict_json(path):
    def pairs(xs):
        result={}
        for key,value in xs:
            if key in result:raise ValueError('Duplicate JSON key: '+key)
            result[key]=value
        return result
    def invalid(value):raise ValueError('Nonfinite JSON value: '+value)
    return json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=pairs,parse_constant=invalid)

def specification():
    c=strict_json(SPEC)
    if c['schema']!='closed-gen5-driver-v1' or set(c['row_keys'])!=ROW_KEYS or set(c['schedule_keys'])!=TOP_KEYS or c['policies']!=['uniform','ice','protect','focus','freeze'] or c['maximum_boundaries_per_case']!=1000 or c['maximum_cases']!=10000 or c['admission'] is not False or c['complete_supported_domain_contract'] is not False:raise ValueError('Closed driver specification drift')
    return c

def validate_schedule(schedule,contract=None,design_sha=None):
    c=contract or specification();integer=lambda x,a,b:type(x) is int and a<=x<=b
    if type(schedule) is not dict or set(schedule)!=TOP_KEYS or schedule['schema']!=c['schedule_schema'] or schedule['admission'] is not False:raise ValueError('Closed schedule schema/keys required')
    if type(schedule['origin']) is not str or not re.fullmatch('[\x20-\x7e]{1,512}',schedule['origin']) or type(schedule['design_sha256']) is not str or not re.fullmatch('[a-f0-9]{64}',schedule['design_sha256']):raise ValueError('Explicit bounded ASCII provenance required')
    if schedule['design_sha256']!=(design_sha or file_hash(DESIGN)):raise ValueError('Applied-effect design binding changed')
    if type(schedule['games']) is not list or not 1<=len(schedule['games'])<=c['maximum_cases']:raise ValueError('Bounded nonempty game list required')
    seen=set()
    for r in schedule['games']:
        if type(r) is not dict or set(r)!=ROW_KEYS or r['chance_mode']!='gen5' or r['mode'] not in ('cts','ots') or r['mechanics_policy'] not in c['policies']:raise ValueError('Unsupported row keys/mode/policy')
        if type(r['id']) is not str or not re.fullmatch('[a-z0-9][a-z0-9-]{0,79}',r['id']) or r['id'] in seen:raise ValueError('Unique bounded ASCII identity required')
        seen.add(r['id'])
        if not integer(r['seed'],0,2**32-1) or not integer(r['cap'],1,c['maximum_boundaries_per_case']):raise ValueError('Invalid choice seed/cap')
        if type(r['construction_seed']) is not list or len(r['construction_seed'])!=4 or not all(integer(x,0,65535) for x in r['construction_seed']):raise ValueError('Four uint16 constructor seed words required')
        if type(r['teams']) is not list or len(r['teams'])!=2 or not all(integer(x,0,1) for x in r['teams']):raise ValueError('Exact certified diagnostic pool required')
        if type(r['permutations']) is not list or len(r['permutations'])!=2 or any(type(p) is not list or len(p)!=6 or not all(integer(x,0,5) for x in p) or len(set(p))!=6 for p in r['permutations']):raise ValueError('Two complete roster permutations required')
        if type(r['bring']) is not list or len(r['bring'])!=8 or not all(integer(x,0,5) for x in r['bring']) or any(len(set(r['bring'][i:i+4]))!=4 for i in (0,4)):raise ValueError('Two distinct ordered bring-four lists required')
    return schedule

def preflight(build_path,schedule_path):
    # No native, reference, socket, model or simulator import occurs above this boundary.
    c=specification();schedule=validate_schedule(strict_json(schedule_path),c)
    if file_hash(build_path)!=c['foundation_build_sha256']:raise ValueError('Unreviewed native build')
    from scripts.audit_selfplay_admission import verify_manifest
    from .corpus import verify_engine_manifest
    b=verify_manifest(build_path)
    if b['format_id']!=REGULATION.doubles_format or b.get('gen5_extension')!='native-continuous-gen5-v1' or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Wrong regulation or admission state')
    for name,row in b['artifacts'].items():
        if name.startswith('source/') and file_hash(ROOT/name.removeprefix('source/'))!=row['sha256']:raise ValueError('Native source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']))
    return schedule,b
