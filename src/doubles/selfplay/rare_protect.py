"""Closed, outcome-selected Protect reachability diagnostics; no admission."""
from pathlib import Path
from config.regulation import REGULATION
from .closed_driver import strict_json,validate_schedule as base_validate
from .coverage_driver import specification
from .provenance import file_hash
from .protect_transitions import words,MASK
ROOT=Path(__file__).resolve().parents[3]
DESIGN=ROOT/'config/selfplay/rare_protect.json'

def design():
    d=strict_json(DESIGN)
    if d['schema']!='rare-protect-reachability-design-v1' or d['protect_word_ordinals']!=[11,13,15,17,19] or d['protect_denominators']!=[3,9,27,81,243] or d['maximum_trials']!=268435456 or d['maximum_witnesses']!=8 or d['candidate_offset']!='2026101663' or d['candidate_stride']!='11400714819323198485' or d['admission'] is not False or d['complete_supported_domain_contract'] is not False:raise ValueError('Frozen rare Protect search changed')
    return d

def contract():
    c=strict_json(ROOT/'config/selfplay/rare_protect_driver.json');old=specification()
    if c!={**old,'schema':'rare-protect-gen5-driver-v1','foundation_build_sha256':design()['build_sha256'],'policies':['rareprotect'],'argument':'Closed public-view-only Protect/self-boost prefix, then legal attacking continuation. Outcome-selected initial seeds; no state/word patch, frequency claim or admission.'}:raise ValueError('Rare Protect driver drift')
    return c

def candidate(index):
    d=design()
    if type(index) is not int or not 0<=index<d['maximum_trials']:raise ValueError('Candidate outside frozen bound')
    n=(int(d['candidate_offset'])+index*int(d['candidate_stride']))&MASK
    return [(n>>(16*(3-i)))&65535 for i in range(4)]

def passes(seed):
    d=design();xs=words(seed,20)
    return all((xs[i]*n)>>32==0 for i,n in zip(d['protect_word_ordinals'],d['protect_denominators'],strict=True))

def validate_schedule(s):
    s=base_validate(s,contract=contract(),design_sha=file_hash(DESIGN));d=design()
    for r in s['games']:
        if any(r[k]!=d[k] for k in ('teams','permutations','bring','mode')) or r['cap']!=d['complete_game_cap'] or r['seed']!=d['policy_seed']:raise ValueError('Rare Protect cohort/policy changed')
    return s

def preflight(build,schedule):
    s=validate_schedule(strict_json(schedule));d=design()
    if file_hash(build)!=d['build_sha256']:raise ValueError('Exact rare Protect build required')
    from scripts.audit_selfplay_admission import verify_manifest
    from .corpus import verify_engine_manifest
    b=verify_manifest(build)
    if b['format_id']!=REGULATION.doubles_format or b.get('gen5_extension')!='native-continuous-gen5-v1' or b['native_training_teams_admitted'] or b['complete_supported_domain_contract']:raise ValueError('Wrong regulation/admission state')
    for n,r in b['artifacts'].items():
        if n.startswith('source/') and file_hash(ROOT/n.removeprefix('source/'))!=r['sha256']:raise ValueError('Native source drift')
    verify_engine_manifest(Path(b['engine']['manifest_path']),Path(b['engine_root']));return s,b
