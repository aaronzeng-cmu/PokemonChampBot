"""Matched label fits, inexpensive actor-only controls and fresh battle checks."""
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import copy
import math
import time

import numpy as np
import torch

from config.regulation import REGULATION

from . import archival_contract as archive, experiment_checkpoint as checkpoint, rollout_storage
from .actions import SemanticAction
from .batched_pilot import gpu_memory, optimizer_for
from .campaign_preparation import binding, fresh_output, seal
from .competence_assets import historical_assets
from .competence_learning import initialize
from .defensive_evidence import historical_proposal
from .defensive_pilot import evaluate
from .defensive_pilot_plan import reviewed_host
from .defensive_tactics import actor_context, protect_choices
from .diverse_design import contexts, runtime_fingerprint
from .experiment_storage import checked_index, read_batch
from .protect_branches import family_interval, pinned
from .protect_command_labels import FIT_AND_SCORE_WALL_CAP, FIT_DESIGN, GPU_CAP, MIN_AVAILABLE, P3BW, P3BW_SHA
from .protect_fitting import candidate_step, predictions, probe
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import from_json
from .smoke_ppo import state_hash
from .tactical_features import codec, for_model
from .tactical_model import TypedDexModel
from .tactical_protocol import opponent_rows
from .tactical_supervision import pack_labels
from .tactical_teacher import TacticalTeacher

CAPS = {'wall_seconds': FIT_AND_SCORE_WALL_CAP, 'cpu_seconds': 2400, 'rss_bytes': 7*2**29,
        'output_bytes': 512*2**20}
ARMS = tuple(FIT_DESIGN['matched_arms'])
SIGNED = ('favorable', 'costly')


@dataclass(frozen=True)
class Example:
    case: dict
    pair: object
    features: tuple[float, ...]


def public_features(actor, case, teacher):
    """Fixed inexpensive features from the acting player's observation only."""
    view = actor_context(actor)['public']
    slot = case['protected_slot']
    allies = [view['creatures'][key] for key in view['active']['ally']]
    foes = [view['creatures'][key] for key in view['active']['foe'] if key]
    a, b = allies[slot], allies[1-slot]
    protected_hp, partner_hp = [row['hp']['fraction'] for row in (a, b)]
    foe_hp = [row['hp']['fraction'] for row in foes]
    own = actor.observation['own']
    active = {int(row[9]): i for i, row in enumerate(own) if row[9] >= 0}
    stats = actor.observation['stats']
    speed_to_partner = (int(stats[active[slot], 5])-int(stats[active[1-slot], 5]))/100.
    actions = [SemanticAction.decode(int(code), i) for i, code in enumerate(actor.pairs[case['attack']])]
    targets = [action.target for action in actions]
    scores = teacher.scores(actor)
    return (protected_hp, partner_hp, min(foe_hp), sum(foe_hp), len(foes)/2,
            min(view['turn'], 20)/20, speed_to_partner, float(bool(a['status'])),
            float(targets[0] > 0 and targets[0] == targets[1]),
            float(scores[case['attack']]-scores[case['guard']])/500.)


def schedule(proposal):
    ids = proposal['pool']['selected']['development']
    counts = FIT_DESIGN['games_per_ancestry_condition_arm']
    # The same context/policy streams serve both arms and both preview laws.
    return {str(seed): opponent_rows(contexts(seed, 'p3bx-fresh-development-v1', ids, counts), 'heuristic')
            for seed in proposal['design']['training_seeds']}


def prepare(out, cli, labels_path):
    label_result = archive.manifest(labels_path)
    label_plan_path = archive.checked(label_result['plan'])
    label_plan = archive.manifest(label_plan_path)
    require(label_result['schema'] == 'p3bx-command-label-results-v1'
            and label_result['complete_games'] == label_plan['complete_games']
            and label_result['final_family_games'] == 0 and label_plan['fit_design'] == FIT_DESIGN,
            'Incomplete or incompatible command labels')
    source_guard(label_plan)
    proposal = historical_proposal()
    cap = label_plan['combined_owned_wall_caps_seconds']
    label_clock = archive.strict_json(label_plan_path.parents[1] / 'capture/command.json')
    require(label_clock['normal_completion'] is True and label_clock['seconds']+CAPS['wall_seconds'] < 7200
            and cap == label_plan['caps']['wall_seconds']+CAPS['wall_seconds'],
            'Fit would exceed or detach from the combined time envelope')
    sources = label_plan['sources'] | {Path(__file__).relative_to(ROOT).as_posix(): file_hash(Path(__file__))}
    require(sources[cli.relative_to(ROOT).as_posix()] == file_hash(cli), 'Study CLI changed')
    out = fresh_output(out)
    out.mkdir()
    basis = out / 'basis'
    basis.mkdir()
    write_json(basis / 'development-schedule.json', schedule(proposal))
    return seal(basis, {'schema': 'p3bx-command-fit-plan-v1', 'out': str(out), 'format_id': REGULATION.doubles_format,
        'label_result': binding(labels_path), 'label_plan': binding(label_plan_path),
        'label_capture': binding(label_plan_path.parents[1] / 'capture/command.json'),
        'teacher_data': proposal['dataset'], 'parent_checkpoints': proposal['parent_checkpoints'],
        'p3bw_closure': label_plan['p3bw_closure'], 'design': FIT_DESIGN,
        'runtime': runtime_fingerprint(proposal['design']), 'host_package': reviewed_host()[0],
        'sources': sources, 'source_digest': digest(sources), 'caps': CAPS, 'minimum_available_bytes': MIN_AVAILABLE,
        'gpu_cap': GPU_CAP, 'combined_owned_wall_caps_seconds': cap,
        'maximum_development_games': len(proposal['design']['training_seeds'])*len(ARMS)*2
            * FIT_DESIGN['games_per_ancestry_condition_arm'], 'final_family_games': 0})


def load_plan(path, sha):
    path = pinned(Path(path).resolve(), sha)
    plan = archive.manifest(path)
    root = Path(plan['out'])
    require(path == root/'basis/run-manifest.json' and root.is_relative_to(ROOT/'tmp')
            and plan['schema'] == 'p3bx-command-fit-plan-v1' and plan['format_id'] == REGULATION.doubles_format
            and plan['host_package'] == reviewed_host()[0] and plan['caps'] == CAPS
            and plan['minimum_available_bytes'] == MIN_AVAILABLE and plan['gpu_cap'] == GPU_CAP
            and plan['design'] == FIT_DESIGN and plan['combined_owned_wall_caps_seconds'] < 7200,
            'P3BX fit plan drifted')
    source_guard(plan)
    return plan, root


def load_examples(labels_path, dataset_pin, teacher, config):
    result = archive.envelope(labels_path)
    cases = archive.strict_json(archive.checked(result['artifacts']['labels.json']))
    teacher_data = archive.envelope(archive.checked(dataset_pin))
    raw = [r for p in teacher_data['chunks'] for r in rollout_storage.loads(archive.checked(p).read_bytes())]
    train = [r for r in raw if r['partition'] == 'train']
    require(len(train) == 1993 and all(r['source']['purpose'] == 'train' for r in train), 'Teacher source split changed')
    excluded_games = {r['source']['context_id'] for r in train}
    excluded_actors = {r['actor_sha256'] for r in train}
    source_train = [c for c in cases if c['partition'] == 'train']
    source_val = [c for c in cases if c['partition'] == 'validation']
    selected = {'train': [], 'validation': []}
    require(len({c['case_id'] for c in cases}) == 253
            and not ({c['actor_sha256'] for c in source_train} | excluded_actors)
                & {c['actor_sha256'] for c in source_val}
            and not ({c['case_id'] for c in source_train} | excluded_games)
                & {c['case_id'] for c in source_val}, 'Fitting episode or actor leakage')
    for c in cases:
        game = rollout_storage.read(Path(c['game']['path']), c['game']['sha256'])
        transition = next(t for t in game['trajectories'][c['learner_side']] if t['boundary'] == c['boundary'])
        actor = from_json(transition['actor'])
        choices = protect_choices(actor, teacher.moves)
        require(digest(transition['actor']) == c['actor_sha256'] and transition['candidate'] == c['attack']
                and choices.alternatives[c['attack']] == (c['protected_slot'], c['guard']), 'Legal pair did not reproduce')
        p = probe(actor, choices, c['attack'], config, c['case_id'])
        selected[c['partition']].append(Example(c, p, public_features(actor, c, teacher)))
    return selected, pack_labels(train, config)


def decision_metrics(examples, scores):
    ref = [r.case['labels']['reference'] for r in examples]
    choose = [s > 0 for s in scores]
    mean = sum(flag*y['delta'] for flag, y in zip(choose, ref, strict=True))/len(examples)
    groups = {group: np.asarray([score for y, score in zip(ref, scores, strict=True) if y['status'] == group])
              for group in SIGNED}
    p, n = groups['favorable'], groups['costly']
    p_correct = sum(p > 0)
    costly_errors = sum(n > 0)
    if len(p) and len(n):
        diff = p[:, None]-n
        balanced = (p_correct/len(p) + 1-costly_errors/len(n))/2
        auc = float(np.mean((diff > 0)+.5*(diff == 0)))
    else:
        balanced, auc = None, None
    return {'mean_reference_value': mean, 'choose_protect': sum(choose), 'auc': auc,
        'balanced_accuracy': None if balanced is None else float(balanced),
        'n_favorable': len(p), 'n_costly': len(n), 'picked_favorable': int(p_correct), 'picked_costly': int(costly_errors),
        'picked_ambiguous': sum(flag for flag,y in zip(choose, ref, strict=True) if y['status'] not in SIGNED)}


def ridge_scores(train, validation, label_kind):
    x = np.asarray([r.features for r in train], dtype=np.float64)
    v = np.asarray([r.features for r in validation], dtype=np.float64)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-8] = 1.
    def design(data):
        return np.column_stack((np.ones(len(data)), (data-mean)/scale))
    a = design(x)
    y = np.asarray([r.case['labels'][label_kind]['delta'] for r in train])
    penalty = np.diag([0.]+[FIT_DESIGN['ridge_penalty']]*x.shape[1])
    theta = np.linalg.solve(a.T @ a + penalty, a.T @ y)
    return (design(v) @ theta).tolist()


def cheap_controls(examples):
    train, valid = examples['train'], examples['validation']
    scores = {
        'always_attack': [-1.]*len(valid), 'always_protect': [1.]*len(valid),
        'public_hp': [FIT_DESIGN['hp_only_threshold']-r.features[0] for r in valid],
        'public_ridge_single': ridge_scores(train, valid, 'single'),
        'public_ridge_averaged': ridge_scores(train, valid, 'averaged'),
    }
    return scores, {key: decision_metrics(valid, p) for key, p in scores.items()}


def pair_groups(examples, estimator):
    return [[replace(e.pair, value=e.case['labels'][estimator]['delta']) for e in examples
             if e.case['labels'][estimator]['status'] == label] for label in SIGNED]


def fit_arm(model, samples, groups, proposal):
    optimizer = optimizer_for(model, proposal['learner'])
    rng = np.random.default_rng(proposal['design']['teacher_seed'])
    pairs_rng = np.random.default_rng(proposal['design']['teacher_seed']+142)
    k = FIT_DESIGN['pair_batch_per_sign']
    clocks = (1, FIT_DESIGN['steps_per_arm']//2, FIT_DESIGN['steps_per_arm'])
    curve = []
    for step in range(1, 1+FIT_DESIGN['steps_per_arm']):
        indices = rng.choice(len(samples), proposal['design']['teacher_batch'], replace=False)
        pairs = [g[i] for g in groups for i in pairs_rng.choice(len(g), k, replace=len(g)<k)]
        report = candidate_step(model, optimizer, [samples[i] for i in indices], proposal['design'], pairs)
        if step in clocks:
            curve.append(report | {'steps': step})
    return curve


def compare_policies(predictions_by_seed, cheap, examples):
    reference = examples['validation']
    c = [r.case['labels']['reference']['delta'] for r in reference]
    gain = {name: [] for name in ('vs_single', 'vs_ridge')}
    for i, e in enumerate(reference):
        main = [rec['averaged'][i] > 0 for rec in predictions_by_seed.values()]
        single = [rec['single'][i] > 0 for rec in predictions_by_seed.values()]
        baseline = cheap['public_ridge_averaged'][i] > 0
        gain['vs_single'].append(e.case | {'value': c[i]*(np.mean(main)-np.mean(single))})
        gain['vs_ridge'].append(e.case | {'value': c[i]*(np.mean(main)-baseline)})
    return {k: family_interval(rows, seed=2026111922) for k, rows in gain.items()}


class FixedPreviewPolicy(TypedDexModel):
    """Evaluation policy with an actual parent preview distribution and fitted turns."""

    def __init__(self, preview, turns):
        # Compose frozen networks rather than allocating a third typed model.
        torch.nn.Module.__init__(self)
        require(preview.config == turns.config and preview.vocabulary == turns.vocabulary,
                'Preview/turn encoder mismatch')
        self.config, self.vocabulary = turns.config, turns.vocabulary
        self.preview_model = preview
        self.turn_model = turns

    def forward(self, batch):
        preview = batch['preview']
        if not bool(preview.any()):
            return self.turn_model(batch)
        if bool(preview.all()):
            return self.preview_model(batch)
        start = self.preview_model({k: v[preview] for k, v in batch.items()})
        rest = self.turn_model({k: v[~preview] for k, v in batch.items()})
        result = []
        for a, b in zip(start, rest, strict=True):
            out = a.new_empty((len(preview), *a.shape[1:]))
            out[preview], out[~preview] = a, b
            result.append(out)
        return tuple(result)

    def check_static(self):
        self.preview_model.check_static()
        self.turn_model.check_static()


def audited_behavior(folder, proposal, pool_pin, corpora, models, snapshots, parent_preview,
                     rows, dex, teacher, seed, deadline, fixed_actors, *, fixed_preview):
    folder.mkdir()
    model = models['learner']
    logs = {}
    previews = {}
    for arm in ARMS:
        model.load_state_dict(snapshots[arm], strict=True)
        learner = FixedPreviewPolicy(parent_preview, model) if fixed_preview else model
        m = models | {'learner': learner}
        path = folder/arm
        outcomes, receipt, _ = evaluate(path, proposal, pool_pin, corpora, m, rows, dex, teacher.moves,
                                        seed, arm, deadline, fixed=fixed_actors)
        logs[arm] = {'score': outcomes, 'behavior': receipt}
        games = read_batch(path/'games', rows, checked_index(path/'games', rows))
        previews[arm] = [[t['actor']['preview_orders'][t['candidate']] for t in (stream[0] for stream in game['trajectories'])]
                         for game in games]
    changes = sum(a != b for a, b in zip(previews['single'], previews['averaged'], strict=True))
    require(not fixed_preview or changes == 0, 'Fixed-preview evaluator changed the sampled lead order')
    return logs | {'preview_changes': changes}


def score_summary(fits, condition):
    rows = []
    counts = {arm: Counter() for arm in ARMS}
    for seed, record in fits.items():
        log = record[condition]
        base, averaged = [log[key]['score'] for key in ARMS]
        for arm in ARMS:
            counts[arm].update(log[arm]['behavior']['actual_choices'])
        for a,b in zip(base, averaged, strict=True):
            require(all(a[k] == b[k] for k in ('context_id','teams','mode','learner_side','families','seed','law')),
                    'Battle evaluation identity drift')
            rows.append(b | {'value': (b['reward']-a['reward'])/2})
    interval = family_interval(rows, seed=2026111923)
    paired = Counter((r['value'] > 0)-(r['value'] < 0) for r in rows)
    return {'score_delta': interval, 'paired_outcomes': dict(paired),
            'actual_choices': {k: dict(v) for k,v in counts.items()},
            'preview_changes': sum(r[condition]['preview_changes'] for r in fits.values())}


def execute(path, plan, root):
    started = time.perf_counter()
    deadline = started+plan['caps']['wall_seconds']-25
    proposal = historical_proposal() | {'sources': plan['sources'], 'source_digest': plan['source_digest']}
    require(runtime_fingerprint(proposal['design']) == plan['runtime']
            and proposal['parent_checkpoints'] == plan['parent_checkpoints'], 'P3BX model/runtime drift')
    parent, accepted, all_corpora = historical_assets()
    corpora = {'development': all_corpora['development']}
    label_path = archive.checked(plan['label_result'])
    labels = archive.envelope(label_path)
    label_stats = archive.strict_json(archive.checked(labels['artifacts']['statistics.json']))
    p3bw = archive.envelope(pinned(P3BW, P3BW_SHA))
    old_fit = archive.envelope(archive.checked(p3bw['fit_result']))
    old_manifest = archive.envelope(archive.checked(p3bw['branch_result']))
    old_cases = {r['case_id'] for r in archive.strict_json(archive.checked(old_manifest['artifacts']['paired.json']))}
    dex = archive.strict_json(archive.checked(proposal['dex']))
    teacher = TacticalTeacher(dex)
    config = proposal['learner']['model'] | {'public_dex_codec': codec(dex)}
    examples, standard = load_examples(label_path, plan['teacher_data'], teacher, config)
    valid = examples['validation']
    holdout = [e.pair for e in valid]
    fresh = [i for i,e in enumerate(valid) if e.case['case_id'] not in old_cases]
    groups = {arm: pair_groups(examples['train'], arm) for arm in ARMS}
    cheap, controls = cheap_controls(examples)
    scheduled = archive.strict_json(archive.checked(plan['artifacts']['development-schedule.json']))
    require(scheduled == schedule(proposal), 'Fresh evaluation schedule drift')
    can_fit = all(len(g) >= FIT_DESIGN['minimum_training_per_sign_for_diagnostic']
                  for arm in ARMS for g in groups[arm])
    out = root / 'results'
    out.mkdir()
    write_json(out/'public-baselines.json', {'metrics': controls,
        'case_scores': dict(zip([p.actor_id for p in holdout], zip(*cheap.values()), strict=True)), 'score_order': list(cheap)})
    fitted, scores_by_seed = {}, {}
    setup = time.perf_counter()-started
    fixed = []
    for e in valid:
        game = rollout_storage.read(Path(e.case['game']['path']), e.case['game']['sha256'])
        transition = next(t for t in game['trajectories'][e.case['learner_side']] if t['boundary'] == e.case['boundary'])
        actor = from_json(transition['actor'])
        guards = sorted({p for _,p in protect_choices(actor, teacher.moves).alternatives.values()})
        fixed.append((actor, guards))
    if can_fit:
        typed = None
        snapshots_by_seed = {}
        for seed in proposal['design']['training_seeds']:
            begin = time.perf_counter()
            folder = out/str(seed)
            folder.mkdir()
            models, continuing, steps = initialize(proposal, parent, accepted, seed)
            model = models['learner']
            initial = copy.deepcopy(model.state_dict())
            optimizer_hash = state_hash(continuing.state_dict())
            if typed is None:
                typed = for_model(standard, model)
            by_arm, snapshots, arm_scores = {}, {}, {}
            for arm in ARMS:
                model.load_state_dict(initial, strict=True)
                curve = fit_arm(model, typed, groups[arm], proposal)
                require(state_hash(continuing.state_dict()) == optimizer_hash, 'Fit changed inherited PPO history')
                guessed = predictions(model, holdout)
                margins = [r['margin'] for r in guessed]
                metrics = decision_metrics(valid, margins)
                metrics['new_since_p3bw_subset'] = decision_metrics([valid[i] for i in fresh], [margins[i] for i in fresh])
                metrics['mean_eligible_protect_mass'] = float(np.mean([p['protect_mass'] for p in guessed]))
                pair_switch = [1/(1+math.exp(-max(-60., min(60., x)))) for x in margins]
                metrics['pair_normalized_stochastic_value'] = float(np.mean([
                    p*e.case['labels']['reference']['delta'] for p,e in zip(pair_switch, valid, strict=True)]))
                contract = {'schema': 'p3bx-fit-endpoint-v1', 'plan': binding(path), 'seed': seed, 'arm': arm,
                            'sources': proposal['sources'], 'source_digest': proposal['source_digest']}
                saved = checkpoint.save(folder/arm, models, continuing, None, contract, {'games': 0, 'steps': steps})
                snapshots[arm] = {k: x.detach().cpu().clone() for k,x in model.state_dict().items()}
                arm_scores[arm] = margins
                by_arm[arm] = {'checkpoint': binding(saved), 'curve': curve, 'metrics': metrics, 'predictions': guessed}
            pin = old_fit['artifacts'][f'{seed}/branch-rank/run-manifest.json']
            old = archive.manifest(archive.checked(pin))
            old_state = torch.load(archive.checked(old['artifacts']['state.pt']), map_location='cpu', weights_only=True)
            require(state_hash(old_state) == old['state_sha256'], 'P3BW comparator state drift')
            model.load_state_dict(old_state['models']['learner'], strict=True)
            old_margins = [p['margin'] for p in predictions(model, holdout)]
            by_arm['p3bw_archived_fit'] = decision_metrics(valid, old_margins)
            by_arm['p3bw_archived_fit']['new_since_p3bw_subset'] = decision_metrics(
                [valid[i] for i in fresh], [old_margins[i] for i in fresh])
            write_json(folder/'fits.json', by_arm)
            snapshots_by_seed[seed] = snapshots
            scores_by_seed[seed] = arm_scores
            fitted[str(seed)] = {'wall_seconds': time.perf_counter()-begin, 'heldout': {arm: by_arm[arm]['metrics'] for arm in ARMS},
                                  'p3bw_archived_fit': by_arm['p3bw_archived_fit']}
            require(gpu_memory('cuda')['reserved_bytes'] <= plan['gpu_cap'], 'Fit exceeded GPU reservation cap')
            print(f'fit_ancestry={seed} single={by_arm["single"]["metrics"]} averaged={by_arm["averaged"]["metrics"]}', flush=True)
            del models, continuing, model
        transfers = compare_policies(scores_by_seed, cheap, examples)
        policy_pass = all(
            r['heldout']['averaged']['auc'] is not None
            and r['heldout']['averaged']['auc'] >= FIT_DESIGN['minimum_auc_each_ancestry']
            and r['heldout']['averaged']['balanced_accuracy'] >= FIT_DESIGN['minimum_balanced_accuracy_each_ancestry']
            and r['heldout']['averaged']['picked_costly']/r['heldout']['averaged']['n_costly']
                <= FIT_DESIGN['maximum_costly_preference_each_ancestry']
            for r in fitted.values()
        ) and all(transfers[name]['mean'] > 0 and transfers[name]['mean'] >= FIT_DESIGN[threshold]
                  and transfers[name]['lower95'] >= FIT_DESIGN['value_gain_lower95_floor']
                  for name, threshold in (('vs_single','minimum_value_gain_vs_single'),
                                          ('vs_ridge','minimum_value_gain_vs_public_ridge')))
        conditions = ['fixed-preview']
        if label_stats['label_gate_pass'] and policy_pass:
            conditions.append('free-preview')
        for seed in proposal['design']['training_seeds']:
            models, _, _ = initialize(proposal, parent, accepted, seed)
            preview = copy.deepcopy(models['learner'])
            for condition in conditions:
                begin = time.perf_counter()
                logs = audited_behavior(out/str(seed)/condition, proposal, binding(path), corpora, models,
                    snapshots_by_seed[seed], preview, scheduled[str(seed)], dex, teacher, seed, deadline, fixed,
                    fixed_preview=condition == 'fixed-preview')
                fitted[str(seed)][condition] = logs | {'wall_seconds': time.perf_counter()-begin}
            require(gpu_memory('cuda')['reserved_bytes'] <= plan['gpu_cap'], 'Battle check exceeded GPU cap')
            print(f'fresh_games_ancestry={seed} conditions={conditions}', flush=True)
        live = {condition: score_summary(fitted, condition) for condition in conditions}
        count = live['fixed-preview']['actual_choices']['averaged'].get('eligible_protect_chosen', 0)
        d = live['fixed-preview']['score_delta']
        battle_pass = (count >= FIT_DESIGN['minimum_fresh_eligible_protect_choices']
                       and d['mean'] >= FIT_DESIGN['minimum_fixed_preview_score_gain']
                       and d['lower95'] >= FIT_DESIGN['minimum_fixed_preview_score_lower95'])
    else:
        transfers, live, conditions, policy_pass, battle_pass = {}, {}, [], False, False
    output = {'fits': fitted, 'cheap_baselines': controls, 'transfers': transfers, 'online': live,
        'fit_executed': can_fit, 'sign_counts': {arm: [len(g) for g in groups[arm]] for arm in ARMS},
        'label_pass': label_stats['label_gate_pass'], 'policy_pass': policy_pass, 'battle_pass': battle_pass,
        'decision': 'advance' if label_stats['label_gate_pass'] and policy_pass and battle_pass else 'stop',
        'validation_episodes': len(valid), 'new_since_p3bw': len(fresh), 'setup_seconds': setup}
    write_json(out/'summary.json', output)
    source_guard(plan)
    return seal(out, {'schema': 'p3bx-command-fit-result-v1', 'plan': binding(path), 'decision': output['decision'],
        'supervised_optimizer_steps': len(fitted)*len(ARMS)*FIT_DESIGN['steps_per_arm'],
        'development_games': len(conditions)*len(fitted)*len(ARMS)*FIT_DESIGN['games_per_ancestry_condition_arm'],
        'final_family_games': 0, 'ppo_steps': 0, 'gpu': gpu_memory('cuda'), 'elapsed_seconds': time.perf_counter()-started})
