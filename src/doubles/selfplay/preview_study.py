"""Bounded terminal preview comparisons with the accepted turn actors frozen."""
from collections import Counter
from pathlib import Path
import math
import time

import numpy as np

from config.regulation import REGULATION

from . import archival_contract as archive
from .batched_pilot import gpu_memory
from .batched_rollout import actor_hash
from .campaign_preparation import binding, fresh_output, seal
from .competence_assets import (FINAL, FINAL_SHA, PROPOSAL, PROPOSAL_SHA, RESULT, REVIEW,
                                checkpoint_path, stage_models)
from .defensive_evidence import HISTORICAL_PROPOSAL, historical_proposal
from .defensive_parity import correction_prefix, fixture_pin, load_fixture
from .defensive_pilot import InferenceTimer, store_games
from .defensive_pilot_plan import reviewed_host
from .diverse_coordinates import canonical
from .diverse_design import contexts, runtime_fingerprint
from .diverse_opponents import JointHeuristic
from .diverse_scope import SplitCorpus
from .engine_validation import verify_engine_manifest
from .experiment_storage import checked_index, read_batch
from .preview_selection import (FEATURES, RIDGE_PENALTY, ROLES, SWITCH_THRESHOLD,
                                PreviewCoverage, fit_selector, opportunity, order_receipt, select_preview)
from .protect_branches import family_interval, pinned
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .restricted_collector import PolicyDecision
from .session_checkpoint import source_guard
from .smoke_model import from_json, parameter_hash
from .smoke_ppo import Sample, evaluate_samples, rng_state, state_hash
from .tactical_corrections import audit_corrections, validate_corrections
from .tactical_features import encode
from .tactical_learning import TacticalCollector
from .tactical_model import TypedBank
from .tactical_protocol import TacticalPool
from .three_team_pilot_audit import validate_stream
from .validation_sources import import_closure


CLI = ROOT/'scripts/selfplay_preview_study.py'
MIN_AVAILABLE = 7*2**29
GPU_CAP = 4*2**30
LOGICAL_WALL = 7200
AUDIT_ALLOWANCE = 180
CALIBRATION_CAP = 600
CHUNK = 32
DESIGN = {'train_per_ancestry': 31, 'development_per_ancestry': 32, 'calibration_per_ancestry': 4,
          'streams': 2, 'alternatives': list(ROLES), 'raw_parity_per_ancestry': 2,
          'opponent': 'heuristic', 'ridge_penalty': RIDGE_PENALTY, 'switch_threshold': SWITCH_THRESHOLD,
          'features': list(FEATURES), 'chunk': CHUNK,
          'gates': {'score_gain': .05, 'lower95': 0., 'ancestry_floor': -.05, 'positive_ancestries': 2,
                    'measured_change_contexts': 16, 'selector_p95_ms': 50.}}


def assets(*, open_corpora=False):
    """Verify accepted ancestry and open only the development and training corpora."""
    parent = archive.manifest(pinned(PROPOSAL, PROPOSAL_SHA))
    final = archive.envelope(pinned(FINAL, FINAL_SHA))
    review = archive.manifest(REVIEW)
    result_path = RESULT/'run-manifest.json'
    result = archive.envelope(result_path)
    require(parent['format_id'] == REGULATION.doubles_format and review['accepted'] is True
            and review['schema'] == 'independent-tactical-outcome-review-v1'
            and review['proposal'] == binding(PROPOSAL) and review['final_release'] == binding(FINAL)
            and review['source_digest'] == parent['source_digest']
            and final['pipeline_pass'] is True and final['proposal'] == binding(PROPOSAL)
            and final['result'] == binding(result_path) and result['execution_complete'] is True
            and result['proposal'] == binding(PROPOSAL), 'Unaccepted P3BS ancestry')
    source_guard(parent)
    baseline = historical_proposal()
    pool = baseline['pool']
    partitions = ('train', 'development')
    scoped = pool | {'selected': {s: pool['selected'][s] for s in partitions},
                     'corpora': {s: pool['corpora'][s] for s in partitions},
                     'teams': {k:v for k,v in pool['teams'].items() if v['split'] in partitions}}
    require(scoped['corpora'] == {s: parent['pool']['corpora'][s] for s in partitions}, 'Preview corpus drift')
    corpora = {}
    if open_corpora:
        build = archive.manifest(archive.checked(baseline['build']))
        verify_engine_manifest(Path(build['engine']['manifest_path']), Path(build['engine_root']))
        corpora = {s: SplitCorpus(archive.checked(pin), pin['sha256'], build['engine']['tree_sha256'], s)
                   for s,pin in scoped['corpora'].items()}
    return parent, result, baseline | {'pool': scoped}, corpora


def derive_seed(domain, context, stream, side):
    return int(digest(['p3by', domain, context, stream, side])[:12], 16)


def schedule(proposal, seeds):
    pool = proposal['pool']
    train, dev = [pool['selected'][k] for k in ('train', 'development')]
    require(len(train) == 32 and len(dev) == 8 and len(seeds) == 3, 'Preview scope changed')
    out = {'train': {}, 'development': {}}
    for a, seed in enumerate(seeds):
        # One ownership per family, with all four role/visibility strata.
        universe = contexts(seed, 'p3by-train-v1', train, 4*len(train), start=a*4*len(train))
        dropped = len(train)-1-a
        out['train'][str(seed)] = [universe[((i+a)%4)*len(train)+i] for i in range(len(train)) if i != dropped]
        out['development'][str(seed)] = contexts(seed, 'p3by-development-v1', dev, 4*len(dev), start=a*4*len(dev))
    rows = [r for group in out.values() for panel in group.values() for r in panel]
    owned = [set(pool['teams'][t]['family_id'] for t in ids) for ids in (train, dev)]
    require(len(rows) == len({r['context_id'] for r in rows}) == len({tuple(r['seed']) for r in rows})
            and list(map(len, owned)) == [32,8] and not owned[0] & owned[1], 'Repeated or overlapping preview contexts')
    return out


def checkpoint_bindings(parent):
    return {str(seed): binding(checkpoint_path(seed, 'final')) for seed in parent['design']['training_seeds']}


def caps(stage, calibrated=None):
    if stage == 'calibration':
        return {'wall_seconds': CALIBRATION_CAP, 'cpu_seconds': 1200, 'rss_bytes': MIN_AVAILABLE,
                'output_bytes': 256*2**20}
    require(calibrated is not None and calibrated['complete_games'] > 0, 'Missing calibration')
    rate = max(.70, calibrated['wall_seconds']/calibrated['complete_games'])
    estimate = math.ceil(rate*3*(31-4+32)*4*2*1.6 + AUDIT_ALLOWANCE)
    require(estimate+CALIBRATION_CAP+AUDIT_ALLOWANCE < LOGICAL_WALL,
            f'Preview forecast {estimate}s plus calibration and audit requires agreement')
    return {'wall_seconds': estimate, 'cpu_seconds': 2*estimate, 'rss_bytes': MIN_AVAILABLE,
            'output_bytes': 1024*2**20}


def prepare(out, stage, calibration_path=None):
    parent, _, proposal, _ = assets()
    stage_caps = caps(stage) if stage == 'calibration' else None
    cal = None
    if stage == 'study':
        require(calibration_path is not None, 'Study requires the completed calibration manifest')
        release = archive.manifest(calibration_path)
        cal_plan = archive.manifest(archive.checked(release['plan']))
        require(release['schema'] == 'p3by-preview-calibration-result-v1'
                and cal_plan['checkpoints'] == checkpoint_bindings(parent) and cal_plan['design'] == DESIGN,
                'Calibration does not match the preview study')
        source_guard(cal_plan)
        process = capture_receipt(Path(cal_plan['out']), cal_plan)
        cal = {'result': binding(calibration_path), 'process': process, 'wall_seconds': process['wall_seconds'],
               'complete_games': release['complete_games']}
        stage_caps = caps(stage, cal)
    out = fresh_output(out)
    require(out.is_relative_to(ROOT/'tmp'), 'Use a fresh preview study directory under tmp')
    out.mkdir()
    basis = out/'basis'
    basis.mkdir()
    seeds = parent['design']['training_seeds']
    write_json(basis/'schedule.json', schedule(proposal, seeds))
    package, host_sources = reviewed_host()
    names = import_closure(ROOT, {CLI.relative_to(ROOT).as_posix(), 'tests/selfplay/test_preview_study.py'})
    sources = parent['sources'] | host_sources | {name: file_hash(ROOT/name) for name in names}
    return seal(basis, {'schema': 'p3by-preview-plan-v1', 'stage': stage, 'out': str(out),
        'format_id': REGULATION.doubles_format, 'checkpoints': checkpoint_bindings(parent),
        'parent_proposal': binding(PROPOSAL), 'pool_proposal': binding(ROOT/HISTORICAL_PROPOSAL),
        'host_package': package, 'sources': sources, 'source_digest': digest(sources),
        'design': DESIGN, 'runtime': runtime_fingerprint(parent['design']), 'caps': stage_caps,
        'logical_wall_seconds': LOGICAL_WALL, 'audit_allowance_seconds': AUDIT_ALLOWANCE,
        'minimum_available_bytes': MIN_AVAILABLE, 'gpu_cap': GPU_CAP, 'calibration': cal,
        'held_fixture': fixture_pin(), 'maximum_simulator_games': 3*(31+32)*4*2 + 3*2,
        'final_family_games': 0, 'ppo_steps': 0})


def load_plan(path, sha):
    p = archive.manifest(pinned(path, sha))
    root = Path(p['out'])
    require(path == root/'basis/run-manifest.json' and root.is_relative_to(ROOT/'tmp')
            and p['schema'] == 'p3by-preview-plan-v1' and p['format_id'] == REGULATION.doubles_format
            and p['stage'] in ('calibration','study') and p['design'] == DESIGN
            and p['host_package'] == reviewed_host()[0] and p['held_fixture'] == fixture_pin()
            and p['caps'] == caps(p['stage'], p['calibration']), 'Preview plan drift')
    source_guard(p)
    return p, root


def owned_args(plan_path, sha):
    import sys
    return [sys.executable, '-u', str(CLI), '_worker', '--plan', str(plan_path), '--sha256', sha]


def capture_receipt(root, plan):
    from .defensive_pilot_host import verify_capture
    capture = root/'capture'
    p = root/'basis/run-manifest.json'
    return verify_capture(capture, archive.strict_json(capture/'command.json'), [root],
                          owned_args(p, file_hash(p)), plan['caps'])


def context_panel(pool, model, rows, ancestry, dex, selector=None):
    coverage = PreviewCoverage(dex)
    phase = pool.purpose
    preview_rows = [r | {'policy_seeds': [derive_seed('preview', r['context_id'], 0, s) for s in (0,1)]}
                    for r in rows]
    bank = TypedBank(model, preview_rows, 1, optimized=pool.optimized)
    panel = []
    for r in preview_rows:
        key = (r['id'], r['learner_side'])
        s = key[1]
        teams = [pool.ids[i] for i in r['teams']]
        views = pool.reset_validation(0, teams, r['seed'], information_mode=r['mode'], permutations=r['permutations'])
        actors = [v.actor for v in views]
        require(all(a.phase == 'preview' for a in actors), 'Expected simultaneous preview')
        begin = time.perf_counter_ns()
        sampled = bank.select_many([(key, actors[s])])[key]
        parent_ns = time.perf_counter_ns()-begin
        candidates, aliases = coverage.candidates(actors[s], sampled.candidate)
        role, predicted = select_preview(candidates, selector) if selector is not None else (None, None)
        full_ns = time.perf_counter_ns()-begin
        opposing = coverage.heuristic.decision(actors[1-s])
        opp_order = actors[1-s].preview_orders[opposing.candidate].tolist()
        for choice in candidates.values():
            choice['party'] = order_receipt(actors[s], choice['order'], r['permutations'][s])
        panel.append({'row': r, 'partition': phase, 'ancestry': ancestry,
            'families': [pool.m['pool']['teams'][t]['family_id'] for t in teams], 'team_ids': teams,
            'actor_hashes': [actor_hash(a) for a in actors], 'versions': [bank.version if i == s else opposing.version for i in (0,1)],
            'parent_log_probability': sampled.log_probability, 'parent_value': sampled.value,
            'opposing_candidate': opposing.candidate, 'opposing_party': order_receipt(actors[1-s], opp_order, r['permutations'][1-s]),
            'candidates': candidates, 'aliases': aliases, 'unsupported': {k: v for k,v in {
                'lead': 'No legal same-four single lead/reserve swap',
                'roster': 'No legal same-ordered-leads single reserve replacement'}.items() if aliases[k] is None},
            'selected': role, 'predicted': predicted, 'parent_ns': parent_ns, 'selector_ns': full_ns})
    return panel


def game_rows(panel):
    rows = []
    for c in panel:
        r = c['row']
        # The deployable rule and parent are selected before any diagnostics run.
        order = [k for k in ROLES if k in c['candidates']]
        if c['selected'] not in (None,'parent'):
            order.remove(c['selected']); order.insert(1, c['selected'])
        for stream in range(DESIGN['streams']):
            continuations = [derive_seed('battle', r['context_id'], stream, s) for s in (0,1)]
            for role in order:
                rows.append(r | {'id': len(rows), 'policy_seeds': continuations, 'opponent': DESIGN['opponent'],
                                 'preview_role': role, 'stream': stream})
    return rows


def preview_decision(c, role, side):
    if side != c['row']['learner_side']:
        return PolicyDecision(c['opposing_candidate'], 0., 0., c['versions'][side])
    return PolicyDecision(c['candidates'][role]['candidate'], c['parent_log_probability'] if role == 'parent' else 0.,
                          c['parent_value'], c['versions'][side])


class PreviewPopulation:
    """Install a legal preview without advancing either continuation generator."""

    def __init__(self, population, panel):
        self.population = population
        self.contexts = {c['row']['context_id']: c for c in panel}

    def __getattr__(self, name):
        return getattr(self.population, name)

    def select_many(self, requests):
        selected = self.population.select_many([(key, a) for key,a in requests if a.phase != 'preview'])
        for key, actor in requests:
            if actor.phase == 'preview':
                row = self.specs[key[0]]
                c = self.contexts[row['context_id']]
                require(actor_hash(actor) == c['actor_hashes'][key[1]], 'Paired preview constructor or actor drift')
                selected[key] = preview_decision(c, row['preview_role'], key[1])
        return selected


def verify_games(rows, games, panel, model=None, dex=None, microbatch=None):
    """Reconcile each saved preview, score, and the unchanged battle-policy probability."""
    by_context = {c['row']['context_id']: c for c in panel}
    opponent = JointHeuristic(dex) if model is not None else None
    samples, scores = [], []
    for row, game in zip(rows, games, strict=True):
        c = by_context[row['context_id']]
        for s in (0,1):
            transitions = validate_stream(game, s, c['versions'][s])
            first = transitions[0]
            actor = from_json(first['actor'])
            d = preview_decision(c, row['preview_role'], s)
            party = (c['candidates'][row['preview_role']]['party'] if s == row['learner_side'] else c['opposing_party'])
            require(first['phase'] == 'preview' and first['boundary'] == 0
                    and actor_hash(actor) == c['actor_hashes'][s]
                    and (first['candidate'], first['old_log_probability'], first['old_value']) == (d.candidate, d.log_probability, d.value)
                    and order_receipt(actor, actor.preview_orders[d.candidate].tolist(), row['permutations'][s]) == party,
                    'Stored preview choice or ordered identity drift')
            if model is None:
                continue
            for t in transitions[1:]:
                actor = from_json(t['actor'])
                if s != row['learner_side']:
                    expected = opponent.decision(actor)
                    require((t['candidate'], t['old_log_probability'], t['old_value']) ==
                            (expected.candidate, expected.log_probability, expected.value), 'Frozen opponent drift')
                else:
                    chart = canonical(actor)
                    samples.append(Sample(encode(chart.actor, model.config), chart.to_canonical[t['candidate']],
                        t['old_log_probability'], t['old_value'], 0., 0., t['phase'], s, t['policy_version']))
        scores.append((game['rewards'][row['learner_side']]+1)/2.)
    error = 0.
    if samples:
        lp, v, _ = evaluate_samples(model, samples, microbatch)
        error = max(float(np.max(np.abs(lp-[s.log_probability for s in samples]))),
                    float(np.max(np.abs(v-[s.old_value for s in samples]))))
        require(error <= 5e-4, 'Frozen preview-study battle probabilities drifted')
    return scores, error


def game_block(folder, pool, model, rows, panel, dex, deadline):
    folder.mkdir()
    started = time.perf_counter()
    batch = TacticalCollector(pool, pool.ids, {'learner': model}, rows, dex=dex)
    batch.policy = InferenceTimer(PreviewPopulation(batch.policy, panel))
    games = batch.finish(deadline, failure_path=folder/'failure')
    collect = time.perf_counter()-started
    records, serialization = store_games(folder, batch, games)
    started = time.perf_counter()
    games = read_batch(folder/'games', rows, checked_index(folder/'games', rows))
    values, error = verify_games(rows, games, panel, model, dex, pool.m['learner']['microbatch'])
    corrections = audit_corrections(pool.m, pool.purpose, rows, games)
    timing = {'collection': collect, 'inference_within_collection': batch.policy.seconds, 'serialization': serialization,
              'audit': time.perf_counter()-started, 'behavior_error': error, 'corrections': corrections}
    write_json(folder/'measurement.json', timing)
    return values, records


def attach_scores(panel, rows, values):
    schedules = {c['row']['context_id']: {role: [None]*DESIGN['streams'] for role in c['candidates']} for c in panel}
    for r,v in zip(rows, values, strict=True):
        cell = schedules[r['context_id']][r['preview_role']]
        require(cell[r['stream']] is None and v in (0.,.5,1.), 'Duplicate or invalid preview score')
        cell[r['stream']] = v
    require(all(None not in vs for results in schedules.values() for vs in results.values()), 'Missing preview scores')
    return [c | {'scores': schedules[c['row']['context_id']]} for c in panel]


def run_panel(directory, work, pin, corpus, model, rows, seed, dex, deadline, purpose, selector=None, *, parity=False):
    started = time.perf_counter()
    directory.mkdir(parents=True)
    with TacticalPool(work, pin, corpus, purpose=purpose) as pool:
        panel = context_panel(pool, model, rows, seed, dex, selector)
        scheduled = game_rows(panel)
        write_json(directory/'panel.json', panel)
        write_json(directory/'games-schedule.json', scheduled)
        values, leading = [], []
        for i in range(0, len(scheduled), CHUNK):
            part = scheduled[i:i+CHUNK]
            results, indexed = game_block(directory/f'games-{i:04}', pool, model, part, panel, dex, deadline)
            values.extend(results)
            if i == 0:
                leading = indexed[:DESIGN['raw_parity_per_ancestry']]
    replay_count = 0
    if parity:
        replay_count = DESIGN['raw_parity_per_ancestry']
        with TacticalPool(work, pin, corpus, purpose=purpose, optimized=False) as pool:
            _, replayed = game_block(directory/'raw-parity', pool, model, scheduled[:replay_count], panel, dex, deadline)
        require([r['semantic_sha256'] for r in leading] == [r['semantic_sha256'] for r in replayed], 'Raw/cached preview battle changed')
    data = attach_scores(panel, scheduled, values)
    write_json(directory/'outcomes.json', data)
    timing = {'complete_games': len(scheduled), 'parity_games': replay_count, 'seconds': time.perf_counter()-started}
    write_json(directory/'panel-receipt.json', timing)
    print(f'{purpose} ancestry={seed} contexts={len(panel)} games={len(scheduled)} seconds={timing["seconds"]:.2f}', flush=True)
    return data, timing


def context_outcome(context, delta):
    return {'context_id': context['row']['context_id'], 'seed': context['ancestry'],
            'families': context['families'], 'learner_side': context['row']['learner_side'], 'value': float(delta)}


def contrast(contexts, roles, seed):
    values, observations, paired = [], [], Counter()
    for c, role in zip(contexts, roles, strict=True):
        scores = c['scores']
        deltas = np.subtract(scores[role], scores['parent'])
        paired.update(int(d > 0)-int(d < 0) for d in deltas)
        values.extend(scores[role])
        observations.append(context_outcome(c, np.mean(deltas)))
    return {'interval': family_interval(observations, seed=seed), 'score': float(np.mean(values)),
            'paired_game_directions': dict(paired), 'eligible_contexts': sum(r != 'parent' for r in roles)}


def latency_ns(values):
    return {key: float(stat/1e6) for key,stat in zip(('p50','p90','p95','p99','max'),
                                                       np.percentile(values, [50,90,95,99,100]), strict=True)}


def summary(dev):
    require(len(dev) == 96 and all(c['partition'] == 'development' and c['selected'] in c['candidates'] for c in dev),
            'Fresh preview scoring coverage changed')
    base = contrast(dev, ['parent']*len(dev), seed=2026111929)
    recording = contrast(dev, [c['selected'] for c in dev], seed=2026111930)
    diagnosis = [opportunity(c) for c in dev]
    descriptive = {}
    for i, role in enumerate(ROLES[1:]):
        distinct = [c for c in dev if c['aliases'][role] not in (None,'parent')]
        alternatives = [c['aliases'][role] or 'parent' for c in dev]
        info = contrast(dev, alternatives, seed=2026111931+i)
        info['selected_order_coverage'] = len(distinct)
        info['unavailable_context_ids'] = [c['row']['context_id'] for c in dev if c['aliases'][role] is None]
        info['alias_counts'] = dict(Counter(c['aliases'][role] or 'unsupported' for c in dev))
        info['both_streams_better'] = sum(c['scores'][c['aliases'][role]][0] > c['scores']['parent'][0]
                                          and c['scores'][c['aliases'][role]][1] > c['scores']['parent'][1] for c in distinct)
        info['both_streams_worse'] = sum(c['scores'][c['aliases'][role]][0] < c['scores']['parent'][0]
                                         and c['scores'][c['aliases'][role]][1] < c['scores']['parent'][1] for c in distinct)
        descriptive[role] = info
    by_stratum = {}
    for mode in ('cts','ots'):
        for s in (0,1):
            selected = [c for c in dev if c['row']['mode'] == mode and c['row']['learner_side'] == s]
            deltas = [np.mean(np.subtract(c['scores'][c['selected']], c['scores']['parent'])) for c in selected]
            by_stratum[f'{mode}-side{s}'] = {'contexts': len(selected), 'gain': float(np.mean(deltas))}
    timing = {'parent': latency_ns([c['parent_ns'] for c in dev]),
              'selector': latency_ns([c['selector_ns'] for c in dev]),
              'increment': latency_ns([c['selector_ns']-c['parent_ns'] for c in dev]), 'contexts': len(dev)}
    gains = recording['interval']['per_seed'].values()
    g = DESIGN['gates']
    gate = {'score_gain': recording['interval']['mean'] >= g['score_gain'],
            'lower95': recording['interval']['lower95'] > g['lower95'],
            'ancestry_floor': min(gains) >= g['ancestry_floor'],
            'positive_ancestries': sum(x>0 for x in gains) >= g['positive_ancestries'],
            'measured_change_contexts': recording['eligible_contexts'] >= g['measured_change_contexts'],
            'selector_p95_ms': timing['selector']['p95'] <= g['selector_p95_ms']}
    opportunities = {name: family_interval([context_outcome(c, d[name]) for c,d in zip(dev, diagnosis, strict=True)],
                                            seed=2026111935+i)
                     for i,name in enumerate(('best_of_menu_gain','cross_stream_gain'))}
    opportunities['contexts_with_nonzero_alternative'] = sum(any(any(k != 0 for k in ds)
            for ds in d['stream_directions'].values()) for d in diagnosis)
    opportunities['contexts_with_any_two_stream_better'] = sum(any(ds.get(1)==2 for ds in d['stream_directions'].values())
                                                               for d in diagnosis)
    opportunities['contexts_with_any_two_stream_worse'] = sum(any(ds.get(-1)==2 for ds in d['stream_directions'].values())
                                                              for d in diagnosis)
    return {'development_contexts': len(dev), 'paired_score_replicates': DESIGN['streams']*len(dev),
            'actual_unique_development_games': sum(len(c['scores'])*DESIGN['streams'] for c in dev),
            'shared_parent_selector_game_replicates': DESIGN['streams']*(len(dev)-recording['eligible_contexts']),
            'parent_score': base['score'], 'selector': recording, 'fixed_alternatives': descriptive,
            'selected_roles': dict(Counter(c['selected'] for c in dev)), 'mode_side': by_stratum,
            'opportunity': opportunities, 'decision_latency_ms': timing, 'gate': gate,
            'decision': 'advance' if all(gate.values()) else 'stop'}


def check_assets(plan, path):
    parent, accepted, proposal, corpora = assets(open_corpora=True)
    require(checkpoint_bindings(parent) == plan['checkpoints']
            and runtime_fingerprint(parent['design']) == plan['runtime'], 'Preview ancestry or runtime drift')
    wanted = schedule(proposal, parent['design']['training_seeds'])
    require(archive.strict_json(archive.checked(plan['artifacts']['schedule.json'])) == wanted, 'Preview schedule drift')
    work = proposal | {'sources': plan['sources'], 'source_digest': plan['source_digest']}
    return parent, accepted, work, corpora, wanted, binding(path)


def with_ancestry(parent, accepted, seed, action):
    models, _, steps = stage_models(parent, accepted, seed, 'final')
    model = models['learner'].eval().requires_grad_(False)
    before = parameter_hash(model), state_hash(rng_state())
    output = action(model)
    require(steps == 304 and before == (parameter_hash(model), state_hash(rng_state()))
            and gpu_memory('cuda')['reserved_bytes'] <= GPU_CAP, 'Frozen ancestry weights, RNG or CUDA guard changed')
    return output


def calibration_train(plan, schedule_by_seed):
    release_path = archive.checked(plan['calibration']['result'])
    saved = archive.manifest(release_path)
    cal_basis = archive.manifest(archive.checked(saved['plan']))
    require(capture_receipt(Path(cal_basis['out']), cal_basis) == plan['calibration']['process'], 'Calibration process drift')
    rows, pins = [], []
    for key, contexts_for_seed in schedule_by_seed.items():
        pin = saved['artifacts'][f'train/{key}/outcomes.json']
        cases = archive.strict_json(archive.checked(pin))
        expected = contexts_for_seed[:DESIGN['calibration_per_ancestry']]
        require([c['row']['context_id'] for c in cases] == [r['context_id'] for r in expected]
                and all(c['partition'] == 'train' and str(c['ancestry']) == key for c in cases), 'Foreign calibration cases')
        rows.extend(cases); pins.append(pin)
    return rows, pins


def execute(path, plan, root):
    started = time.perf_counter()
    deadline = started + plan['caps']['wall_seconds']-30
    parent, accepted, work, corpora, wanted, pin = check_assets(plan, path)
    dex = archive.strict_json(archive.checked(work['dex']))
    out = root/'results'
    out.mkdir()
    calibration = plan['stage'] == 'calibration'
    take = DESIGN['calibration_per_ancestry']
    training, train_pins = ([], []) if calibration else calibration_train(plan, wanted['train'])
    counts = Counter()
    if calibration:
        fixture, build, corpus = load_fixture(plan['held_fixture'])
        raw, a = correction_prefix(fixture, build, corpus, optimized=False)
        optimized, b = correction_prefix(fixture, build, corpus, optimized=True)
        require(raw == optimized == fixture and a == b, 'Preview milestone held-choice control diverged')
        write_json(out/'held-correction.json', a | {'partial_runs': 2})
    for key, rows in wanted['train'].items():
        directory = out/'train'/key
        train, timing = with_ancestry(parent, accepted, int(key), lambda model: run_panel(directory, work, pin, corpora,
            model, rows[:take] if calibration else rows[take:], int(key), dex, deadline, 'train', parity=calibration))
        training.extend(train); train_pins.append(binding(directory/'outcomes.json'))
        counts['train'] += timing['complete_games']; counts['parity'] += timing['parity_games']
    decision = None
    if not calibration:
        require(len(training) == 93 and len({c['row']['context_id'] for c in training}) == 93, 'Incomplete preview training coverage')
        frozen = out/'selector'
        frozen.mkdir()
        selector = fit_selector(training)
        write_json(frozen/'model.json', selector)
        selector_pin = binding(seal(frozen, {'schema': 'p3by-frozen-preview-rule-v1', 'plan': pin,
            'training_outcomes': train_pins, 'training_families': sorted({f for c in training for f in c['families']}),
            'inputs': 'Detached actor and the ordinarily sampled parent preview candidate', 'development_inputs': 0}))
        selector = archive.strict_json(archive.checked(archive.manifest(archive.checked(selector_pin))['artifacts']['model.json']))
        dev = []
        for key, rows in wanted['development'].items():
            played, timing = with_ancestry(parent, accepted, int(key), lambda model: run_panel(out/'development'/key,
                work, pin, corpora, model, rows, int(key), dex, deadline, 'development', selector))
            dev.extend(played)
            counts['development'] += timing['complete_games']
        require(not {f for c in training for f in c['families']} & {f for c in dev for f in c['families']},
                'Preview fitting crossed development families')
        stats = summary(dev)
        decision = stats['decision']
        write_json(out/'summary.json', stats | {'selector': selector_pin})
    source_guard(plan)
    return seal(out, {'schema': f'p3by-preview-{plan["stage"]}-result-v1', 'plan': pin,
        'complete_games': counts['train']+counts['development'], 'train_games': counts['train'],
        'development_games': counts['development'], 'raw_parity_games': counts['parity'], 'decision': decision,
        'optimizer_steps': 0, 'final_family_games': 0, 'gpu': gpu_memory('cuda'),
        'elapsed_seconds': time.perf_counter()-started})


def audit_panel(directory, expected, work, purpose, key, version, coverage, selector=None, *, parity=False):
    panel = archive.strict_json(directory/'panel.json')
    ids = work['pool']['selected'][purpose]
    require(len(panel) == len(expected), 'Preview panel size drift')
    for c,r in zip(panel, expected, strict=True):
        teams = [ids[i] for i in r['teams']]
        require(c['row'] == r | {'policy_seeds': [derive_seed('preview', r['context_id'], 0, s) for s in (0,1)]}
                and c['partition'] == purpose and c['ancestry'] == int(key) and c['team_ids'] == teams
                and c['families'] == [work['pool']['teams'][t]['family_id'] for t in teams]
                and c['versions'][r['learner_side']] == version and c['versions'][1-r['learner_side']] == coverage.heuristic.version,
                'Preview case scope or checkpoint drift')
    rows = game_rows(panel)
    require(rows == archive.strict_json(directory/'games-schedule.json'), 'Matched preview game rows drifted')
    lookup = {c['row']['context_id']: c for c in panel}
    values, receipts, corrected, measurements = [], [], 0, []
    for i in range(0,len(rows),CHUNK):
        part = rows[i:i+CHUNK]
        folder = directory/f'games-{i:04}'
        index = checked_index(folder/'games', part)
        games = read_batch(folder/'games', part, index)
        scores, _ = verify_games(part, games, panel)
        values.extend(scores); receipts.extend(index)
        n_corrected = sum(bool(validate_corrections(g)) for g in games)
        measurement = archive.strict_json(folder/'measurement.json')
        require(measurement['corrections']['games'] == n_corrected and 0 <= measurement['behavior_error'] <= 5e-4,
                'Preview behavior or corrections receipt mismatch')
        corrected += n_corrected; measurements.append(measurement)
        for row,g in zip(part, games, strict=True):
            if row['stream'] != 0 or row['preview_role'] != 'parent':
                continue
            c = lookup[row['context_id']]; s = row['learner_side']
            actor = from_json(g['trajectories'][s][0]['actor'])
            opponent = from_json(g['trajectories'][1-s][0]['actor'])
            choices, aliases = coverage.candidates(actor, c['candidates']['parent']['candidate'])
            for v in choices.values():
                v['party'] = order_receipt(actor, v['order'], row['permutations'][s])
            selected, predicted = select_preview(choices, selector) if selector is not None else (None,None)
            require(choices == c['candidates'] and aliases == c['aliases'] and selected == c['selected']
                    and predicted == c['predicted'] and c['opposing_candidate'] == coverage.heuristic.decision(opponent).candidate,
                    'Saved actor-only preview or frozen selector does not reproduce')
    parity_count = 0
    if parity:
        parity_count = DESIGN['raw_parity_per_ancestry']
        folder = directory/'raw-parity/games'
        index = checked_index(folder, rows[:parity_count])
        verify_games(rows[:parity_count], read_batch(folder, rows[:parity_count], index), panel)
        require([r['semantic_sha256'] for r in index] == [r['semantic_sha256'] for r in receipts[:parity_count]],
                'Saved raw/cached parity changed')
    rebuilt = attach_scores(panel, rows, values)
    require(rebuilt == archive.strict_json(directory/'outcomes.json'), 'Stored preview scores do not reproduce')
    return rebuilt, len(rows), parity_count, corrected, measurements


def audit(main_root, out):
    """Rebuild data, rule and effect sizes from both jobs on disk without playing games."""
    import json
    started = time.perf_counter()
    main_path = main_root/'results/run-manifest.json'
    main = archive.manifest(main_path)
    main_basis = archive.manifest(archive.checked(main['plan']))
    cal_path = archive.checked(main_basis['calibration']['result'])
    cal = archive.manifest(cal_path)
    cal_basis = archive.manifest(archive.checked(cal['plan']))
    require(main['schema'] == 'p3by-preview-study-result-v1' and cal['schema'] == 'p3by-preview-calibration-result-v1'
            and main_basis['design'] == cal_basis['design'] == DESIGN
            and main['final_family_games'] == cal['final_family_games'] == main['optimizer_steps'] == cal['optimizer_steps'] == 0,
            'Preview audit scope drift')
    source_guard(main_basis); source_guard(cal_basis)
    cal_root = Path(cal_basis['out'])
    processes = {'calibration': capture_receipt(cal_root, cal_basis), 'study': capture_receipt(main_root, main_basis)}
    require(processes['calibration'] == main_basis['calibration']['process'], 'Pinned calibration accounting drift')
    parent, _, work, _ = assets()
    require(checkpoint_bindings(parent) == main_basis['checkpoints'] == cal_basis['checkpoints'], 'Checkpoint binding drift')
    wanted = schedule(work, parent['design']['training_seeds'])
    require(all(wanted == archive.strict_json(archive.checked(b['artifacts']['schedule.json']))
                for b in (main_basis,cal_basis)), 'Preview schedule binding drift')
    coverage = PreviewCoverage(archive.strict_json(archive.checked(work['dex'])))
    versions = {k: archive.envelope(archive.checked(p))['versions']['learner'] for k,p in main_basis['checkpoints'].items()}
    train, dev, train_pins, timings = [], [], [], []
    n_main_train, n_dev, n_cal, n_parity, corrections = 0,0,0,0,0
    take = DESIGN['calibration_per_ancestry']
    for root, is_cal in ((cal_root,True),(main_root,False)):
        for k, contexts_for_seed in wanted['train'].items():
            d = root/'results/train'/k
            rows = contexts_for_seed[:take] if is_cal else contexts_for_seed[take:]
            cases, n, parity, corrected, ms = audit_panel(d, rows, work, 'train', k, versions[k], coverage, parity=is_cal)
            train.extend(cases); train_pins.append(binding(d/'outcomes.json')); timings.extend(ms)
            n_cal += n if is_cal else 0
            n_main_train += 0 if is_cal else n
            n_parity += parity
            corrections += corrected
    selector_path = main_root/'results/selector/run-manifest.json'
    frozen = archive.manifest(selector_path)
    selector = archive.strict_json(archive.checked(frozen['artifacts']['model.json']))
    require(frozen['training_outcomes'] == train_pins and frozen['development_inputs'] == 0
            and frozen['training_families'] == sorted({f for c in train for f in c['families']})
            and selector == fit_selector(train), 'Frozen selector did not reproduce from training outcomes')
    for k, rows in wanted['development'].items():
        records, n, _, corrected, ms = audit_panel(main_root/'results/development'/k, rows, work, 'development', k,
                                                versions[k], coverage, selector)
        dev.extend(records); timings.extend(ms)
        n_dev += n; corrections += corrected
    stats = summary(dev) | {'selector': binding(selector_path)}
    require(json.loads(json.dumps(stats, allow_nan=False)) == archive.strict_json(main_root/'results/summary.json')
            and n_cal == cal['complete_games'] == cal['train_games'] and n_main_train == main['train_games']
            and n_dev == main['development_games'] and n_parity == cal['raw_parity_games'] == 6
            and n_main_train+n_dev == main['complete_games'] and main['decision'] == stats['decision']
            and n_main_train+n_dev+n_cal+n_parity <= main_basis['maximum_simulator_games']
            and not {f for c in train for f in c['families']} & {f for c in dev for f in c['families']}, 'Preview audit totals drifted')
    held = archive.strict_json(cal_root/'results/held-correction.json')
    require(held['partial_runs'] == 2 and held['held_choice'] == held['committed_event']['decisions'][1-held['rejected_side']],
            'Held-choice calibration evidence drifted')
    out = fresh_output(out)
    out.mkdir()
    write_json(out/'measurements.json', {'processes': processes, 'training_contexts': len(train), 'development_contexts': len(dev),
        'training_games': n_cal+n_main_train, 'development_games': n_dev, 'raw_parity_games': n_parity, 'correction_games': corrections,
        'behavior_error_max': max(t['behavior_error'] for t in timings),
        'block_totals_seconds': {k: sum(t[k] for t in timings) for k in ('collection','inference_within_collection','serialization','audit')},
        'passive_wall_seconds': time.perf_counter()-started})
    return seal(out, {'schema': 'p3by-preview-passive-audit-v1', 'study': binding(main_path), 'calibration': binding(cal_path),
        'decision': stats['decision'], 'new_games': 0, 'new_optimizer_steps': 0, 'final_family_games': 0})
