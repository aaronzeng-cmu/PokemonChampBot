"""Frozen opponent command panels for paired terminal Protect labels."""
from collections import Counter, defaultdict
from dataclasses import replace
from functools import lru_cache
import math
from pathlib import Path
import time

from config.regulation import REGULATION

from . import archival_contract as archive, rollout_storage
from .actions import SemanticAction
from .batched_pilot import gpu_memory
from .campaign_preparation import binding, fresh_output, seal
from .competence_assets import historical_assets
from .competence_learning import initialize
from .defensive_evidence import historical_proposal, original_history, turn_effect
from .defensive_parity import correction_prefix, fixture_pin, load_fixture
from .defensive_pilot import InferenceTimer, store_games
from .defensive_pilot_plan import reviewed_host
from .defensive_tactics import actor_context
from .diverse_coordinates import canonical
from .diverse_design import runtime_fingerprint
from .diverse_opponents import JointHeuristic
from .experiment_storage import checked_index, read_batch
from .protect_branches import BranchCollector, family_interval, gather_cases, pinned, pilot_manifests
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import from_json
from .tactical_corrections import CorrectionSession, audit_corrections
from .tactical_protocol import TacticalPool
from .tactical_teacher import TacticalTeacher
from .three_team_pilot_audit import validate_stream

P3BW = ROOT / 'tmp/selfplay-p3bw-close-01/run-manifest.json'
P3BW_SHA = '4aa312da6c35d63df0badc6b5cafcd0bea6986f5f33cc84025c7f68c07071b02'
WEIGHTS = (0.45, 0.35, 0.20)
HALF = 3
CAPS = {'wall_seconds': 4800, 'cpu_seconds': 9000, 'rss_bytes': 7*2**29, 'output_bytes': 2*2**30}
MIN_AVAILABLE = 7*2**29
FIT_AND_SCORE_WALL_CAP = 1200
GPU_CAP = 4*2**30
GATES = {
    'minimum_cases_with_two_commands': .80, 'minimum_median_command_ess': 2.,
    'minimum_training_per_sign': 14, 'minimum_reference_per_sign': 8,
    'practical_terminal_delta': .125, 'minimum_relative_mse_reduction': .10,
    'minimum_mse_improvement_lower95': 0.,
}
FIT_DESIGN = {
    'steps_per_arm': 192, 'pair_batch_per_sign': 6,
    'objective': 'Standard teacher CE plus P3BW signed pair rank loss; include clear signs only',
    'matched_arms': ['single', 'averaged'], 'minimum_training_per_sign_for_diagnostic': 2,
    'minimum_auc_each_ancestry': .60, 'minimum_balanced_accuracy_each_ancestry': .60,
    'maximum_costly_preference_each_ancestry': .35, 'minimum_value_gain_vs_single': .015,
    'minimum_value_gain_vs_public_ridge': 0., 'value_gain_lower95_floor': -.02,
    'ridge_penalty': 8., 'hp_only_threshold': .15,
    'games_per_ancestry_condition_arm': 32,
    'fixed_preview_conditions_on_fit': 1, 'free_preview_conditions_on_label_and_fit_pass': 1,
    'minimum_fresh_eligible_protect_choices': 5, 'minimum_fixed_preview_score_gain': .03,
    'minimum_fixed_preview_score_lower95': -.05,
}


def command_signature(pair):
    """Keep distinct moves, targets, switches and passes. Ignore Mega-only variants."""
    result = []
    for slot, code in enumerate(pair):
        a = SemanticAction.decode(int(code), slot)
        result.append((a.kind, a.roster_id, a.move_slot, a.target))
    return tuple(result)


def opponent_commands(opposing_actor, heuristic, variant):
    """The opponent law sees only its own detached actor and joint menu."""
    chart = canonical(opposing_actor)
    require(chart.actor.phase == 'move', 'Expected simultaneous opposing move choice')
    first = heuristic.decision(chart.actor).candidate
    scores = variant.scores(chart.actor)
    require(len(scores) == len(chart.actor.pairs) and len(scores) and all(math.isfinite(v) for v in scores),
            'Opponent scored an invalid legal support')
    best = float(max(scores))
    plausible_floor = best - max(40., abs(best)*.35)
    candidates = [first]
    used = {command_signature(chart.actor.pairs[first])}
    for i in sorted(range(len(scores)), key=lambda i: (-scores[i], i)):
        signature = command_signature(chart.actor.pairs[i])
        if signature in used or scores[i] < plausible_floor:
            continue
        candidates.append(i)
        used.add(signature)
        if len(candidates) == len(WEIGHTS):
            break
    norm = sum(WEIGHTS[:len(candidates)])
    return [{'candidate': chart.to_original[i], 'codes': chart.actor.pairs[i].tolist(),
             'original_codes': opposing_actor.pairs[chart.to_original[i]].tolist(),
             'weight': w/norm, 'variant_score': float(scores[i])}
            for i, w in zip(candidates, WEIGHTS[:len(candidates)], strict=True)]


def law_cases(cases, dex):
    heuristic = JointHeuristic(dex)
    variant = TacticalTeacher(dex, conservative=True)
    for case in cases:
        game = rollout_storage.read(Path(case['game']['path']), case['game']['sha256'])
        side = case['row']['learner_side']
        other = next(t for t in game['trajectories'][1-side] if t['boundary'] == case['boundary'])
        require(digest(other['actor']) == case['opposing_actor_sha256'], 'Archived opposing menu changed')
        commands = opponent_commands(from_json(other['actor']), heuristic, variant)
        u = int(digest(['p3bx-single-from-Q-v1', case['case_id']])[:12], 16)/2**48
        cumulative = 0.
        for i, cmd in enumerate(commands):
            cumulative += cmd['weight']
            if u < cumulative or i+1 == len(commands):
                single = i
                break
        yield case | {'commands': commands, 'single_command': single,
                      'archive_command': other['candidate'],
                      'command_ess': 1/sum(cmd['weight']**2 for cmd in commands)}


def half_slots(commands):
    """Give every support point a rollout in each independent half-panel."""
    return tuple(i % commands for i in range(HALF))


def experiment_rows(cases):
    """Union of (command, continuation stream) cells. Common cells are simulated once."""
    rows = []
    for case in cases:
        support = len(case['commands'])
        require(1 <= support <= HALF and 0 <= case['single_command'] < support, 'Invalid command support')
        schedules = [('fit', 2, half_slots(support), True)]
        if case['partition'] == 'validation':
            schedules.append(('reference', 4, half_slots(support), False))
        for panel, halves, slots, include_single in schedules:
            for half in range(halves):
                for slot, cmd in enumerate(slots):
                    numbers = {cmd, case['single_command']} if include_single else {cmd}
                    seeds = [int(digest(['p3bx-continuation-v1', case['case_id'], panel, half, slot, side])[:8], 16)
                             for side in (0, 1)]
                    for i in sorted(numbers):
                        for action in ('attack', 'guard'):
                            rows.append(case['row'] | {
                                'id': len(rows), 'policy_seeds': seeds, 'branch_case': case['case_id'],
                                'first_action': action, 'panel': panel, 'half': half, 'slot': slot, 'command': i,
                            })
    return rows


def support_summary(cases):
    counts = Counter(len(case['commands']) for case in cases)
    ess = sorted(case['command_ess'] for case in cases)
    return {'cases_by_number_of_commands': dict(counts), 'fraction_multi_command': 1-counts[1]/len(cases),
            'median_effective_commands': (ess[(len(ess)-1)//2]+ess[len(ess)//2])/2,
            'archived_command_in_support': sum(
                any(cmd['candidate'] == case['archive_command'] for cmd in case['commands']) for case in cases)}


def prepare(out, cli):
    out = fresh_output(Path(out))
    closure = archive.manifest(pinned(P3BW, P3BW_SHA))
    old_labels = archive.envelope(archive.checked(closure['branch_result']))
    old_plan = archive.envelope(archive.checked(closure['fit_result']))['plan']
    prior_sources = archive.envelope(archive.checked(old_plan))
    source_guard(prior_sources)
    basis, prior = pilot_manifests()
    proposal = historical_proposal()
    require(proposal['format_id'] == REGULATION.doubles_format and closure['fit_gate_pass'] is False,
            'P3BX source scope changed')
    dex = archive.strict_json(archive.checked(proposal['dex']))
    eligible, prevalence = gather_cases(proposal, basis, prior, {m['id']: m for m in dex['moves']})
    cases = list(law_cases(eligible, dex))
    case_ids = {r['case_id'] for r in cases}
    historical_cases = archive.strict_json(archive.checked(old_labels['artifacts']['paired.json']))
    require(len(case_ids) == len(cases) and all(r['case_id'] in case_ids for r in historical_cases)
            and Counter(c['partition'] for c in cases) == {'train': 164, 'validation': 89},
            'Episode counts or P3BW overlap changed')
    trajectories = Counter()
    for seed in proposal['design']['training_seeds']:
        batch = experiment_rows([r for r in cases if r['seed'] == seed])
        trajectories.update(r['panel'] for r in batch)
    games = sum(trajectories.values())
    branch_reference = archive.strict_json(archive.checked(closure['artifacts']['resources.json']))['branches']
    branch_rate = branch_reference['wall_seconds']/870
    conservative_branch_seconds = round((games+6)*branch_rate*1.6)
    forecast = conservative_branch_seconds + round(closure_fit_time(closure)*1.4) + 600
    require(forecast < 7200 and CAPS['wall_seconds']+FIT_AND_SCORE_WALL_CAP < 7200,
            'P3BX combined forecast needs agreement before launch')
    out.mkdir()
    directory = out / 'basis'
    directory.mkdir()
    write_json(directory / 'cases.json', cases)
    package, _ = reviewed_host()
    sources = prior_sources['sources'] | {p.relative_to(ROOT).as_posix(): file_hash(p) for p in [cli, Path(__file__)]}
    return seal(directory, {'schema': 'p3bx-command-label-plan-v1', 'out': str(out),
        'format_id': REGULATION.doubles_format, 'p3bw_closure': binding(P3BW), 'p3bw_branches': closure['branch_result'],
        'host_package': package, 'correction_fixture': fixture_pin(), 'runtime': runtime_fingerprint(proposal['design']),
        'caps': CAPS, 'minimum_available_bytes': MIN_AVAILABLE,
        'gpu_cap': GPU_CAP, 'sources': sources, 'source_digest': digest(sources),
        'opponent_law': {'name': 'p3bx-frozen-heuristic-command-mixture-v1', 'weights': list(WEIGHTS),
                         'alternatives_floor': 'Best conservative actor score minus max(40, 35% of abs(best))',
                         'first': 'Canonical original heuristic top command',
                         'remainder': 'Next distinct move/target/switch commands by frozen conservative tactical score',
                         'short_support': 'Prefix weights renormalized'},
        'comparators': ['equal-budget single command selected from Q before outcomes', 'historical archived command (P3BW overlap)'],
        'panels': {'fit_half_size': HALF, 'fit_halves': 2, 'reference_halves': 4},
        'support': support_summary(cases), 'eligibility': prevalence, 'gates': GATES, 'fit_design': FIT_DESIGN,
        'complete_games': games, 'games_by_panel': dict(trajectories), 'raw_parity_games': 6,
        'forecast_seconds': forecast, 'conservative_branch_seconds': conservative_branch_seconds,
        'combined_owned_wall_caps_seconds': CAPS['wall_seconds']+FIT_AND_SCORE_WALL_CAP,
        'credit': {'ppo_games': 0, 'final_family_games': 0, 'development_games': 0}})


def closure_fit_time(closure):
    return archive.strict_json(archive.checked(closure['artifacts']['resources.json']))['fitting']['wall_seconds']


def load_plan(path, sha):
    path = pinned(Path(path).resolve(), sha)
    plan = archive.manifest(path)
    root = Path(plan['out'])
    require(path == root / 'basis/run-manifest.json' and root.is_relative_to(ROOT / 'tmp')
            and plan['schema'] == 'p3bx-command-label-plan-v1' and plan['format_id'] == REGULATION.doubles_format
            and plan['host_package'] == reviewed_host()[0] and plan['caps'] == CAPS
            and plan['minimum_available_bytes'] == MIN_AVAILABLE
            and plan['gpu_cap'] == GPU_CAP and plan['gates'] == GATES and plan['fit_design'] == FIT_DESIGN
            and plan['opponent_law']['weights'] == list(WEIGHTS)
            and plan['combined_owned_wall_caps_seconds'] < 7200 and plan['forecast_seconds'] < 7200,
            'Frozen command experiment basis changed')
    source_guard(plan)
    return plan, root


@lru_cache(maxsize=4)
def archived_game(path, sha):
    return rollout_storage.read(Path(path), sha)


class CommandBranchCollector(BranchCollector):
    """Fork a known committed prefix and then follow the unchanged rollout policy."""

    def _begin(self, index, row, case):
        old = archived_game(case['game']['path'], case['game']['sha256'])
        boundary = case['boundary']
        history = original_history(old)
        side = row['learner_side']
        session = CorrectionSession(self.pool, index, row, [self.team_ids[i] for i in row['teams']],
                                    self.policy.versions(row), self.maximum_boundaries, training=False)
        for choices in history[:boundary]:
            session.advance(choices)
        learner = session.views[side].actor
        opponent = session.views[1-side].actor
        require(session.held == [None, None] and all(x is not None for x in history[boundary])
                and digest(learner.as_json()) == case['actor_sha256']
                and digest(opponent.as_json()) == case['opposing_actor_sha256'],
                'Simultaneous branch prefix changed')
        choices = history[boundary].copy()
        command = case['commands'][row['command']]
        require(opponent.pairs[command['candidate']].tolist() == command['original_codes']
                and choices[side].candidate == case['attack'], 'Fork command no longer matches the exact legal pair')
        choices[1-side] = replace(choices[1-side], candidate=command['candidate'], log_probability=0., value=0.)
        action = case[row['first_action']]
        choices[side] = replace(choices[side], candidate=action, log_probability=0., value=0.)
        event = session.advance(choices)
        public = actor_context(learner)['public']
        foes = [f for f in public['active']['foe'] if f is not None]
        return session, {'event': event, 'board_after': turn_effect(
            session.views[side].actor, public['active']['ally'], foes), 'prefix_boundaries': boundary}


def collect_block(folder, pool, models, rows, cases, dex, deadline):
    folder.mkdir()
    start = time.perf_counter()
    batch = CommandBranchCollector(pool, models, rows, cases, dex)
    batch.policy = InferenceTimer(batch.policy)
    games = batch.finish(deadline, failure_path=folder / 'failure')
    collection = time.perf_counter()-start
    records, serialization = store_games(folder, batch, games)
    start = time.perf_counter()
    games = read_batch(folder / 'games', rows, checked_index(folder / 'games', rows))
    for g in games:
        for side, stream in enumerate(g['trajectories']):
            validate_stream(g, side, stream[0]['policy_version'])
    corrections = audit_corrections(pool.m, 'train', rows, games)
    compact = [
        {**{key: row[key] for key in ('branch_case', 'panel', 'half', 'slot', 'command', 'first_action')},
         'reward': game['rewards'][row['learner_side']], 'boundaries': game['boundaries'],
         'semantic_sha256': record['semantic_sha256'], **batch.branch_events[row['id']]}
        for row, game, record in zip(rows, games, records, strict=True)
    ]
    measurement = {'games': len(games), 'collection': collection, 'serialization': serialization,
                   'inference_within_collection': batch.policy.seconds,
                   'byte_and_correction_audit': time.perf_counter()-start, 'correction_replays': corrections}
    write_json(folder / 'branches.json', compact)
    write_json(folder / 'measurement.json', measurement)
    return compact, measurement


def receipt_key(receipt):
    return tuple(receipt[k] for k in ('panel', 'half', 'slot', 'command', 'first_action'))


def classify(halves):
    value = sum(halves)/len(halves)
    if min(halves) < 0 < max(halves):
        return value, 'conflict'
    if abs(value) < GATES['practical_terminal_delta']:
        return value, 'small_or_tied'
    return value, 'favorable' if value > 0 else 'costly'


def label_case(case, receipts):
    support = case['commands']
    slots = half_slots(len(support))

    def difference(panel, half, slot, cmd):
        x, y = [receipts[panel, half, slot, cmd, a] for a in ('attack', 'guard')]
        left, right = x['event'], y['event']
        side = case['row']['learner_side']
        require(left['before'] == right['before'] and left['decisions'][1-side] == right['decisions'][1-side],
                'Pair changed opposing command or root actors')
        return (y['reward']-x['reward'])/2

    def marginal(panel, half):
        counts = Counter(slots)
        return sum(support[i]['weight']/counts[i]*difference(panel, half, n, i)
                   for n, i in enumerate(slots))

    def signed(halves):
        mean, status = classify(halves)
        return {'delta': mean, 'halves': halves, 'status': status}

    result = {'single': signed([sum(difference('fit', j, n, case['single_command'])
                                   for n in range(HALF))/HALF for j in range(2)]),
              'averaged': signed([marginal('fit', j) for j in range(2)])}
    if case['partition'] == 'validation':
        estimates = [marginal('reference', j) for j in range(4)]
        panels = [(estimates[0]+estimates[1])/2, (estimates[2]+estimates[3])/2]
        result['reference'] = signed(panels) | {'stratified_halves': estimates}
    return case | {'labels': result, 'learner_side': case['row']['learner_side']}


def summarize(cases, p3bw_rows):
    validation = [c for c in cases if c['partition'] == 'validation']
    train = [c for c in cases if c['partition'] == 'train']
    comparison = []
    mse = Counter()
    for case in validation:
        l = case['labels']
        target = l['reference']['delta']
        s = (l['single']['delta']-target)**2
        a = (l['averaged']['delta']-target)**2
        mse.update({'single': s, 'averaged': a, 'zero': target**2})
        comparison.append(case | {'value': s-a})
    confidence = family_interval(comparison, seed=2026111921)
    coverage = {
        'train_single': Counter(c['labels']['single']['status'] for c in train),
        'train_averaged': Counter(c['labels']['averaged']['status'] for c in train),
        'reference': Counter(c['labels']['reference']['status'] for c in validation),
    }
    ess = support_summary(cases)
    relative = (mse['single']-mse['averaged'])/mse['single'] if mse['single'] else 0.
    support_pass = (ess['fraction_multi_command'] >= GATES['minimum_cases_with_two_commands']
                    and ess['median_effective_commands'] >= GATES['minimum_median_command_ess'])
    sign_pass = all(coverage['train_averaged'][s] >= GATES['minimum_training_per_sign']
                    and coverage['reference'][s] >= GATES['minimum_reference_per_sign'] for s in ('favorable', 'costly'))
    p3bw_validation = {r['case_id']: r['value'] for r in p3bw_rows if r['partition'] == 'validation'}
    historical = [c for c in validation if c['case_id'] in p3bw_validation]
    require(len(historical) == 72, 'Historical overlap changed')
    old_mse = {
        'cases': len(historical),
        'p3bw_archived_single': sum((p3bw_validation[c['case_id']]-c['labels']['reference']['delta'])**2
                                   for c in historical)/len(historical),
        **{k: sum((c['labels'][k]['delta']-c['labels']['reference']['delta'])**2 for c in historical)/len(historical)
           for k in ('single', 'averaged')},
    }
    return {'coverage': coverage, 'opponent_support': ess, 'main_mse': {k:v/len(validation) for k,v in mse.items()},
            'relative_mse_reduction': relative, 'mse_improvement_interval': confidence, 'p3bw_matched_mse': old_mse,
            'support_pass': support_pass, 'sign_pass': sign_pass, 'label_gate_pass': support_pass and sign_pass
                and relative >= GATES['minimum_relative_mse_reduction']
                and confidence['lower95'] > GATES['minimum_mse_improvement_lower95']}


def execute(path, plan, root):
    started = time.perf_counter()
    deadline = started+plan['caps']['wall_seconds']-25
    proposal = historical_proposal()
    require(runtime_fingerprint(proposal['design']) == plan['runtime'], 'Label runtime changed')
    parent, accepted, corpora = historical_assets()
    m = proposal | {'sources': plan['sources'], 'source_digest': plan['source_digest']}
    dex = archive.strict_json(archive.checked(m['dex']))
    cases = archive.strict_json(archive.checked(plan['artifacts']['cases.json']))
    folder = root / 'results'
    folder.mkdir()
    fixture, build, fixture_corpus = load_fixture(plan['correction_fixture'])
    raw_state, raw_event = correction_prefix(fixture, build, fixture_corpus, optimized=False)
    cached_state, cached_event = correction_prefix(fixture, build, fixture_corpus, optimized=True)
    require(raw_state == cached_state == fixture and raw_event == cached_event, 'Held correction parity failed')
    write_json(folder/'held-correction.json', cached_event | {'partial_runs': 2, 'scored_games': 0})
    receipts = defaultdict(dict)
    measurements, rows_count, audit_count = [], 0, 0
    pin = binding(path)
    for seed in proposal['design']['training_seeds']:
        models, _, _ = initialize(m, parent, accepted, seed)
        cohort = [r for r in cases if r['seed'] == seed]
        rows = experiment_rows(cohort)
        with TacticalPool(m, pin, {'train': corpora['train']}) as pool:
            for i in range(0, len(rows), 32):
                group = rows[i:i+32]
                compact, clock = collect_block(folder / f'{seed}-{i:05d}', pool, models, group, cohort, dex, deadline)
                for row in compact:
                    index = receipts[row['branch_case']]
                    key = receipt_key(row)
                    require(key not in index, 'Duplicate branch command cell')
                    index[key] = row
                measurements.append(clock)
                rows_count += len(group)
                if rows_count == 128 or i % 320 == 0:
                    print(f'complete_label_games={rows_count} scheduled={plan["complete_games"]} elapsed={time.perf_counter()-started:.1f}s',
                          flush=True)
                require(gpu_memory('cuda')['reserved_bytes'] <= plan['gpu_cap'], 'Label GPU cap exceeded')
        with TacticalPool(m, pin, {'train': corpora['train']}, optimized=False) as raw:
            compact, clock = collect_block(folder / f'{seed}-raw-parity', raw, models, rows[:2], cohort, dex, deadline)
        require(all(receipts[r['branch_case']][receipt_key(r)] == r for r in compact), 'Raw/cached complete branch drift')
        audit_count += len(compact)
        measurements.append(clock)
        del models
    require(rows_count == plan['complete_games'] and audit_count == plan['raw_parity_games'], 'Incomplete command trial')
    assess = [label_case(c, receipts[c['case_id']]) for c in cases]
    write_json(folder/'labels.json', assess)
    write_json(folder/'measurements.json', measurements)
    historical = archive.envelope(archive.checked(plan['p3bw_branches']))
    old = archive.strict_json(archive.checked(historical['artifacts']['paired.json']))
    write_json(folder/'statistics.json', summarize(assess, old))
    source_guard(plan)
    return seal(folder, {'schema': 'p3bx-command-label-results-v1', 'plan': pin,
        'complete_games': rows_count, 'raw_parity_games': audit_count, 'final_family_games': 0,
        'ppo_steps': 0, 'gpu': gpu_memory('cuda'), 'elapsed_seconds': time.perf_counter()-started})
