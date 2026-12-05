"""Paired terminal continuations of an actor-visible Protect substitution."""
from collections import Counter, defaultdict
from dataclasses import replace
import math
from pathlib import Path
import time
import warnings

from config.regulation import REGULATION

from . import archival_contract as archive, rollout_storage
from .batched_pilot import gpu_memory
from .campaign_preparation import binding, fresh_output, seal
from .competence_assets import historical_assets
from .competence_learning import initialize
from .defensive_evidence import historical_proposal, original_history, turn_effect
from .defensive_pilot import InferenceTimer, store_games
from .defensive_pilot_plan import reviewed_host
from .defensive_tactics import actor_context, protect_choices
from .diverse_design import runtime_fingerprint
from .diverse_statistics import crossed_interval
from .experiment_storage import checked_index, read_batch
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import from_json
from .tactical_corrections import CorrectionSession, audit_corrections
from .tactical_learning import TacticalCollector
from .tactical_protocol import TacticalPool
from .tactical_supervision import episode_partition
from .three_team_pilot_audit import validate_stream

PILOT = ROOT / 'tmp/selfplay-p3bv-pilot-01'
PILOT_BASIS_SHA = '58792fce99d11b2d6cc8e6f07b6ab7a3c6a8221daf9fb3c914e8cf680937951b'
PILOT_RESULT_SHA = '289111408677b88fca3b60ee5cb9abb53239cd613d66f68ec244f675f6384abc'
CASE_CAPS = {'train': 48, 'validation': 24}
REPEATS = 2
CAPS = {'wall_seconds': 1200, 'cpu_seconds': 2400, 'rss_bytes': 8 * 2**30, 'output_bytes': 512 * 2**20}
GPU_CAP = 4 * 2**30
SIGNAL_FLOORS = {'train_per_sign': 16, 'validation_per_sign': 6}


def pinned(path, sha):
    return archive.checked({'path': str(path), 'sha256': sha})


def pilot_manifests():
    bp = pinned(PILOT / 'basis/run-manifest.json', PILOT_BASIS_SHA)
    rp = pinned(PILOT / 'results/run-manifest.json', PILOT_RESULT_SHA)
    basis, result = archive.envelope(bp), archive.envelope(rp)
    require(result['plan'] == binding(bp) and result['passed'] is True, 'P3BV evidence does not bind its basis')
    return basis, result


def bound_member(manifest, folder, path):
    path = Path(path)
    pin = manifest['artifacts'][path.relative_to(folder).as_posix()]
    require(Path(pin['path']) == path, 'Archived member path changed')
    return pin


def gather_cases(proposal, basis, pilot, dex_moves):
    teacher_path = archive.checked(proposal['dataset'])
    teacher_root = teacher_path.parent
    teacher = archive.envelope(teacher_path)
    teacher_schedule = archive.strict_json(archive.checked(teacher['schedule']))
    pilot_root = PILOT / 'results'
    pilot_schedule = archive.strict_json(archive.checked(basis['artifacts']['schedule.json']))
    ids = proposal['pool']['selected']['train']
    summaries, eligible_cases = {}, []
    for seed in proposal['design']['training_seeds']:
        seed_key = str(seed)
        sources = (
            ('teacher', teacher_root / seed_key, teacher_schedule[seed_key]['teacher-collection'], teacher, teacher_root),
            ('pilot', pilot_root / f'{seed}/continuation/round/games', pilot_schedule[seed_key]['train'], pilot, pilot_root),
        )
        counts = defaultdict(Counter)
        for name, folder, rows, manifest, parent in sources:
            archive.checked(bound_member(manifest, parent, folder / 'games.json'))
            index = checked_index(folder, rows)
            for row, record in zip(rows, index, strict=True):
                pin = bound_member(manifest, parent, folder / record['file'])
                require(pin['sha256'] == record['storage']['sha256'], 'Source game was not sealed')
                game = read_batch(folder, [row], [record])[0]
                learner = row['learner_side']
                episode = digest(['p3bt-training-state-episode-v1', seed, row['context_id']])
                partition = episode_partition(episode, proposal['design']['teacher_seed'],
                                               proposal['design']['teacher_validation_modulus'])
                # Branch fitting uses teacher training episodes. Pilot training
                # episodes form its untouched, disjoint terminal validation set.
                if name == 'teacher' and partition != 'train':
                    continue
                partition = 'train' if name == 'teacher' else 'validation'
                count = counts[partition]
                count['source_games'] += 1
                opposing = {t['boundary']: t for t in game['trajectories'][1-learner]}
                matches = []
                for t in game['trajectories'][learner]:
                    if t['phase'] != 'move':
                        continue
                    count['move_states'] += 1
                    if t.get('request_correction') or t['boundary'] not in opposing:
                        continue
                    actor = from_json(t['actor'])
                    alternative = protect_choices(actor, dex_moves).alternatives.get(t['candidate'])
                    if alternative is None:
                        continue
                    slot, guard = alternative
                    before = actor_context(actor)['public']
                    after = actor_context(from_json(t['next_actor']))['public']
                    key = before['active']['ally'][slot]
                    faint = after['creatures'][key]['hp']['fainted']
                    matches.append({'boundary': t['boundary'], 'attack': t['candidate'], 'guard': guard,
                                    'protected_slot': slot, 'archived_ally_fainted': faint,
                                    'actor_sha256': digest(t['actor']),
                                    'opposing_actor_sha256': digest(opposing[t['boundary']]['actor'])})
                if not matches:
                    continue
                count['eligible_games'] += 1
                count['eligible_states'] += len(matches)
                choice = min(matches, key=lambda t: digest(['p3bw-eligible-boundary', row['context_id'], t['boundary']]))
                count['eligible_source_faint' if choice['archived_ally_fainted'] else 'eligible_source_survival'] += 1
                eligible_cases.append(choice | {
                    'case_id': row['context_id'], 'seed': seed, 'partition': partition, 'source': name,
                    'game': pin, 'row': row,
                    'families': [proposal['pool']['teams'][ids[n]]['family_id'] for n in row['teams']],
                })
        summaries[seed_key] = {p: dict(counts[p]) for p in CASE_CAPS}
    return eligible_cases, summaries


def choose_cases(cases, seeds):
    chosen = []
    for seed in seeds:
        for part, cap in CASE_CAPS.items():
            group = sorted([r for r in cases if r['seed'] == seed and r['partition'] == part],
                           key=lambda r: digest(['p3bw-source-episode', r['case_id']]))
            strata = [[r for r in group if r['archived_ally_fainted'] == flag] for flag in (True, False)]
            require(len(group) >= cap and all(strata), 'Insufficient episode or trade-stratum coverage')
            selected = strata[0][:cap//2] + strata[1][:cap//2]
            remaining = {r['case_id'] for r in selected}
            selected += [r for r in group if r['case_id'] not in remaining][:cap-len(selected)]
            chosen.extend(selected)
    require(len({r['case_id'] for r in chosen}) == len(chosen), 'Episode leakage between branch cohorts')
    return chosen


def prepare(out, cli):
    out = fresh_output(Path(out))
    proposal = historical_proposal()
    basis, prior = pilot_manifests()
    source_guard(basis)
    require(proposal['format_id'] == REGULATION.doubles_format, 'Archived teams differ from current regulation')
    dex = archive.strict_json(archive.checked(proposal['dex']))
    eligible, prevalence = gather_cases(proposal, basis, prior, {m['id']: m for m in dex['moves']})
    cases = choose_cases(eligible, proposal['design']['training_seeds'])
    out.mkdir()
    plan = out / 'basis'
    plan.mkdir()
    write_json(plan / 'cases.json', cases)
    host, _ = reviewed_host()
    sources = basis['sources'] | {p.relative_to(ROOT).as_posix(): file_hash(p) for p in [cli, Path(__file__)]}
    return seal(plan, {
        'schema': 'p3bw-protect-terminal-branches-v1', 'out': str(out),
        'format': REGULATION.doubles_format, 'sources': sources, 'source_digest': digest(sources),
        'runtime': runtime_fingerprint(proposal['design']), 'host_package': host,
        'archived_pilot': binding(PILOT / 'results/run-manifest.json'), 'teacher_data': proposal['dataset'],
        'prevalence': prevalence, 'case_caps_per_ancestry': CASE_CAPS, 'cases': len(cases),
        'repeats_per_action': REPEATS, 'producer_games': len(cases)*2*REPEATS, 'raw_parity_games': 6,
        'caps': CAPS, 'gpu_reserved_bytes': GPU_CAP, 'signal_floors': SIGNAL_FLOORS,
        'training_credit': 0, 'development_games': 0, 'final_family_games': 0,
    })


def load_plan(path, sha):
    path = pinned(Path(path).resolve(), sha)
    plan = archive.manifest(path)
    root = Path(plan['out'])
    require(path == root / 'basis/run-manifest.json' and root.is_relative_to(ROOT / 'tmp')
            and plan['schema'] == 'p3bw-protect-terminal-branches-v1' and plan['format'] == REGULATION.doubles_format
            and plan['host_package'] == reviewed_host()[0] and plan['caps'] == CAPS
            and plan['gpu_reserved_bytes'] == GPU_CAP and plan['signal_floors'] == SIGNAL_FLOORS
            and plan['repeats_per_action'] == REPEATS and plan['case_caps_per_ancestry'] == CASE_CAPS,
            'Terminal branch plan drifted')
    source_guard(plan)
    return plan, root


def branch_rows(cases):
    rows = []
    for case in cases:
        for repeat in range(REPEATS):
            seeds = [int(digest(['p3bw-continuation', case['case_id'], repeat, side])[:8], 16) for side in (0, 1)]
            for action in ('attack', 'guard'):
                row = case['row'] | {'id': len(rows), 'policy_seeds': seeds, 'branch_case': case['case_id'],
                                     'repeat': repeat, 'first_action': action}
                rows.append(row)
    return rows


class BranchCollector(TacticalCollector):
    """Use the normal batched continuation once the pinned branch turn is submitted."""

    def __init__(self, pool, models, rows, cases, dex):
        self.cases = {r['case_id']: r for r in cases}
        self.branch_events = {}
        super().__init__(pool, pool.ids, models, rows, dex=dex)

    def _fill(self):
        for index in range(self.pool.width):
            while index not in self.sessions and self.cursor < len(self.rows):
                row = self.rows[self.cursor]
                case = self.cases[row['branch_case']]
                session, event = self._begin(index, row, case)
                self.branch_events[row['id']] = event
                if session.game is None:
                    self.sessions[index] = session
                else:
                    self.completed[row['id']] = session.game
                self.cursor += 1

    def _begin(self, index, row, case):
        game = rollout_storage.read(Path(case['game']['path']), case['game']['sha256'])
        boundary = case['boundary']
        history = original_history(game)
        side = row['learner_side']
        session = CorrectionSession(
            self.pool, index, row, [self.team_ids[i] for i in row['teams']],
            self.policy.versions(row), self.maximum_boundaries, training=False,
        )
        for decisions in history[:boundary]:
            session.advance(decisions)
        actor = session.views[side].actor
        public = actor_context(actor)['public']
        require(session.held == [None, None] and all(d is not None for d in history[boundary])
                and digest(actor.as_json()) == case['actor_sha256']
                and digest(session.views[1-side].actor.as_json()) == case['opposing_actor_sha256'],
                'Exact simultaneous archive fork diverged')
        decisions = history[boundary].copy()
        require(decisions[side].candidate == case['attack'], 'Archived selected attack changed')
        if row['first_action'] == 'guard':
            decisions[side] = replace(decisions[side], candidate=case['guard'], log_probability=0., value=0.)
        initial = session.advance(decisions)
        allies = public['active']['ally']
        foes = [key for key in public['active']['foe'] if key is not None]
        effect = turn_effect(session.views[side].actor, allies, foes)
        return session, {'event': initial, 'board_after': effect, 'prefix_boundaries': boundary}


def collect_block(path, pool, models, rows, cases, dex, deadline):
    start = time.perf_counter()
    path.mkdir()
    batch = BranchCollector(pool, models, rows, cases, dex)
    batch.policy = InferenceTimer(batch.policy)
    games = batch.finish(deadline, failure_path=path / 'failure')
    elapsed = time.perf_counter()-start
    records, export_time = store_games(path, batch, games)
    start = time.perf_counter()
    games = read_batch(path / 'games', rows, checked_index(path / 'games', rows))
    for game in games:
        for side, stream in enumerate(game['trajectories']):
            validate_stream(game, side, stream[0]['policy_version'])
    corrections = audit_corrections(pool.m, 'train', rows, games)
    receipts = [
        {'case': row['branch_case'], 'repeat': row['repeat'], 'first_action': row['first_action'],
         'reward': game['rewards'][row['learner_side']], 'boundaries': game['boundaries'],
         'semantic_sha256': record['semantic_sha256'], **batch.branch_events[row['id']]}
        for row, game, record in zip(rows, games, records, strict=True)
    ]
    timing = {'collection': elapsed, 'continuation_inference_within_collection': batch.policy.seconds,
              'serialization': export_time, 'artifact_and_correction_audit': time.perf_counter()-start}
    write_json(path / 'branches.json', receipts)
    return receipts, {'timing': timing, 'corrections': corrections}


def paired_results(cases, receipts):
    paired = []
    for case in cases:
        results = receipts[case['case_id']]
        deltas = []
        boards = {}
        for repeat in range(REPEATS):
            attack, protect = [results[repeat, a] for a in ('attack', 'guard')]
            s = case['row']['learner_side']
            ae, pe = attack['event'], protect['event']
            require(ae['before'] == pe['before'] and ae['decisions'][1-s] == pe['decisions'][1-s],
                    'Paired branch changed the opponent choice or pre-action actor state')
            deltas.append((protect['reward']-attack['reward'])/2)
            for name, row in [('attack', attack), ('guard', protect)]:
                actual = row['board_after']
                require(name not in boards or boards[name] == actual, 'Immediate fork outcome changed by continuation RNG')
                boards[name] = actual
        a, p = boards['attack'], boards['guard']
        allies = lambda board: sum(x['fainted'] for x in board['ally'])
        foes = lambda board: sum(x['fainted'] for x in board['foe'])
        if allies(p) > allies(a) or foes(p) < foes(a):
            local = 'worse trade'
        elif a['ally'][case['protected_slot']]['fainted'] and not p['ally'][case['protected_slot']]['fainted'] and allies(p) < allies(a):
            local = 'saved ally'
        else:
            local = 'other'
        paired.append(case | {'deltas': deltas, 'value': sum(deltas)/len(deltas),
                              'local_trade': local, 'learner_side': case['row']['learner_side']})
    return paired


def family_interval(rows, *, seed):
    # An unbalanced diagnostic sample can expose a family only as an opponent.
    # Keep its crossed bootstrap weight while omitting an undefined owned mean.
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', 'Mean of empty slice', RuntimeWarning)
        warnings.filterwarnings('ignore', 'invalid value encountered in scalar divide', RuntimeWarning)
        result = crossed_interval(rows, seed=seed, contrast=True)
    result['per_owned_family'] = {k: v for k, v in result['per_owned_family'].items() if math.isfinite(v)}
    return result


def summarize(paired):
    result = {}
    parts = {p: [r for r in paired if r['partition'] == p] for p in CASE_CAPS}
    for name, rows in {'pooled': paired, **parts}.items():
        result[name] = family_interval(rows, seed=2026111827)
        result[name]['terminal_signs'] = dict(Counter((r['value'] > 0)-(r['value'] < 0) for r in rows))
        result[name]['replicate_signs'] = dict(Counter(str(r['deltas']) for r in rows))
    for key, group in [('ancestry', lambda r: str(r['seed'])), ('opponent', lambda r: r['row']['opponent']),
                       ('trade', lambda r: r['local_trade'])]:
        cells = defaultdict(list)
        for row in paired:
            cells[group(row)].append(row)
        result[key] = {cell: {'cases': len(rows), 'effect': sum(r['value'] for r in rows)/len(rows),
                              'terminal_signs': dict(Counter((r['value'] > 0)-(r['value'] < 0) for r in rows))}
                       for cell, rows in sorted(cells.items())}
    result['case_support_gate'] = all(result[p]['terminal_signs'].get(i, 0) >= SIGNAL_FLOORS[p+'_per_sign']
                                      for p in parts for i in [-1, 1])
    return result


def execute(path, plan, root):
    started = time.perf_counter()
    deadline = started + plan['caps']['wall_seconds'] - 15
    proposal = historical_proposal()
    require(runtime_fingerprint(proposal['design']) == plan['runtime'], 'Branch replay runtime changed')
    parent, accepted, corpora = historical_assets()
    corpora = {'train': corpora['train']}
    m = proposal | {'sources': plan['sources'], 'source_digest': plan['source_digest']}
    dex = archive.strict_json(archive.checked(m['dex']))
    cases = archive.strict_json(archive.checked(plan['artifacts']['cases.json']))
    require(len(cases) == plan['cases'], 'Case count drift')
    pin = binding(path)
    folder = root / 'results'
    folder.mkdir()
    receipts = defaultdict(dict)
    measurements = []
    parity_games = 0
    for seed in proposal['design']['training_seeds']:
        models, _, _ = initialize(m, parent, accepted, seed)
        cohort = [r for r in cases if r['seed'] == seed]
        rows = branch_rows(cohort)
        with TacticalPool(m, pin, corpora) as pool:
            for i in range(0, len(rows), 32):
                group = rows[i:i+32]
                out, metrics = collect_block(folder / f'{seed}-{i}', pool, models, group, cohort, dex, deadline)
                for r in out:
                    receipts[r['case']][r['repeat'], r['first_action']] = r
                measurements.append(metrics)
        with TacticalPool(m, pin, corpora, optimized=False) as raw:
            verified, metrics = collect_block(folder / f'{seed}-raw-parity', raw, models, rows[:2], cohort, dex, deadline)
        require(all(r == receipts[r['case']][r['repeat'], r['first_action']] for r in verified),
                'Raw/cached full branch failed parity')
        measurements.append(metrics)
        parity_games += len(verified)
        require(gpu_memory('cuda')['reserved_bytes'] <= plan['gpu_reserved_bytes'], 'Branch GPU cap exceeded')
        print(f'ancestry={seed} complete={len(rows)} raw_parity={len(verified)}', flush=True)
    paired = paired_results(cases, receipts)
    write_json(folder / 'paired.json', paired)
    write_json(folder / 'measurements.json', measurements)
    write_json(folder / 'statistics.json', summarize(paired))
    source_guard(plan)
    return seal(folder, {'schema': 'p3bw-protect-terminal-results-v1', 'plan': pin,
        'cases': len(paired), 'producer_games': sum(len(v) for v in receipts.values()), 'raw_parity_games': parity_games,
        'training_credit': 0, 'development_games': 0, 'final_family_games': 0, 'optimizer_steps': 0,
        'gpu': gpu_memory('cuda'), 'elapsed_seconds': time.perf_counter()-started})
