"""Executable source ledger for candidate three-team arguments, not acceptance."""
from pathlib import Path
import json
import re
from .omissions import core_read_sites
from .provenance import digest, file_hash

ROOT = Path(__file__).resolve().parents[3]
LAYERS = ('history_omissions', 'control_contract', 'transport_contract',
          'constructor_contract', 'payload_contract', 'forward_contract',
          'queue_contract', 'connected_contract')
MARKER_LIFETIMES = ('definition', 'pending', 'executing', 'boundary', 'reentry')
INTERACTION_FLOORS = dict(tailwind_start=32, tailwind_restart_failure=16,
    tailwind_expiration=32, tailwind_source_switch_or_faint=16,
    tailwind_paralysis_speed=16, aerilate_hypervoice_damage=32,
    aerilate_protect_or_immunity=16, aerilate_pending_suffix=16,
    tailwind_aerilate_same_side=16)


def source_ledger(capture, engine):
    """Exhaustive textual inventory; human arguments supply semantic exclusions."""
    rows = []
    callbacks = capture['closure']['functions']
    for name in LAYERS:
        p = ROOT / f'config/selfplay/{name}.json'
        c = json.loads(p.read_text())
        fields = sorted(c.get('reviewed_core_methods', {}))
        if name == 'connected_contract':
            fields = ['prng', 'prngSeed', 'typeChangerBoosted']
        sites = core_read_sites(engine, fields)
        # Callback scan is a bound drift/triage inventory, never an access proof.
        hits = [{'kind': f['kind'], 'effect': f['effect'], 'path': f['path'],
                 'body_sha256': digest(f['body']),
                 'fields': [k for k in fields if re.search(r'\.\s*'+re.escape(k)+r'\b', f['body'])]}
                for f in callbacks]
        hits = [f for f in hits if f['fields']]
        rows.append({'layer': name, 'prior_contract_sha256': file_hash(p),
                     'proof_ids': [p['id'] for p in c['proofs']], 'fields': fields,
                     'core_sites': sites, 'callback_sites': hits})
    return rows


def validate(capture, ledger, contract, build):
    if (contract.get('schema') != 'three-team-connected-arguments-v1'
            or contract.get('review_status') != 'pending_independent_review'
            or any(contract.get(k) is not False for k in
                   ('admission', 'complete_supported_domain_contract', 'conditional_iid_claim'))):
        raise ValueError('Candidate source arguments cannot self-approve')
    if tuple(contract['layers']) != LAYERS or not all(contract['layers'].values()):
        raise ValueError('Incomplete layer argument')
    if tuple(contract['aerilate_lifetimes']) != MARKER_LIFETIMES or not all(contract['aerilate_lifetimes'].values()):
        raise ValueError('Incomplete live/historical Aerilate argument')
    expected = source_ledger(capture, Path(build['engine_root']))
    if ledger != expected:
        raise ValueError('Connected source reader ledger changed')
    funcs = capture['closure']['functions']
    new = {(f['kind'], f['effect'], f['path']) for f in funcs
           if f['effect'] in ('aerilate', 'tailwind', 'highhorsepower')}
    required = {('abilities', 'aerilate', 'onModifyType'), ('abilities', 'aerilate', 'onBasePower'),
                ('conditions', 'tailwind', 'onModifySpe'), ('conditions', 'tailwind', 'onSideEnd')}
    if not required <= new or any(v is not None for v in capture['trap_probes'].values()):
        raise ValueError('Unclassified callback/trap closure')
    marker = {(f['kind'], f['effect'], f['path']) for f in funcs if 'typeChangerBoosted' in f['body']}
    if marker != {('abilities', 'aerilate', 'onModifyType'), ('abilities', 'aerilate', 'onBasePower')}:
        raise ValueError('Unclassified Aerilate marker consumer')
    if any('typeChangerBoosted' in body for body in capture['functions'].values()):
        raise ValueError('Unclassified core Aerilate marker access')
    for key in ('Dex.getActiveMove', 'Battle.runAction', 'Actions.runMove', 'Actions.useMoveInner', 'Battle.clearActiveMove'):
        if not capture['functions'].get(key):
            raise ValueError('Missing live Move lifetime source')
    chance = {(f['kind'], f['effect'], f['path']) for f in funcs
              if any(s in f['body'] for s in ('random(', 'randomChance(', '.sample(', '.shuffle(', '.prng'))}
    if chance != {('abilities', 'static', 'onDamagingHit'), ('conditions', 'frz', 'onBeforeMove'),
                  ('conditions', 'par', 'onBeforeMove'), ('conditions', 'stall', 'onStallMove'),
                  ('scripts', 'current', 'actions.hitStepMoveHitLoop')}:
        raise ValueError('New selected chance consumer needs classification')
    proposal = contract['statistical_proposal']
    hh = proposal['highhorsepower']
    if (proposal['status'] != 'pending_independent_review_no_campaign_authorization'
            or proposal['no_pooling'] is not True or proposal['complete_sampling_design_required'] is not True
            or proposal['minimum_complete_games'] != 1000 or proposal['minimum_boundaries'] != 100000
            or (hh['minimum_samples'], hh['probability_numerator'], hh['probability_denominator'],
                hh['confidence'], hh['maximum_wilson_half_width']) != (1000, 1020054733, 1073741824, .99, .025)
            or proposal['interaction_minimum_contexts'] != INTERACTION_FLOORS):
        raise ValueError('Prospective statistical proposal changed')
    return {'schema': 'three-team-connected-argument-check-v1', 'layers': len(ledger),
            'proof_cases': sum(len(r['proof_ids']) for r in ledger),
            'core_read_sites': sum(len(r['core_sites']) for r in ledger),
            'selected_callbacks': len(funcs), 'new_callback_paths': sorted(new),
            'review_status': 'pending_independent_review', 'lexical_inventory_is_proof': False,
            'complete_supported_domain_contract': False, 'admission': False}
