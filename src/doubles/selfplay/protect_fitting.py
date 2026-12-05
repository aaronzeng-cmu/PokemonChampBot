"""Trace the P3BV teacher signal and test one terminal-pair auxiliary objective."""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import copy
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from config.regulation import REGULATION

from . import archival_contract as archive, experiment_checkpoint as checkpoint, rollout_storage
from .batched_pilot import gpu_memory, optimizer_for
from .campaign_preparation import binding, fresh_output, seal
from .competence_assets import historical_assets
from .competence_learning import initialize
from .coordinate_policy import CoordinateModel
from .defensive_evidence import historical_proposal
from .defensive_pilot_plan import reviewed_host
from .defensive_tactics import DefensiveTeacher, protect_choices
from .diverse_coordinates import canonical
from .diverse_design import runtime_fingerprint
from .protect_branches import PILOT, bound_member, family_interval, pilot_manifests, pinned
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .smoke_model import collate, from_json, parameter_hash
from .smoke_ppo import state_hash
from .tactical_features import encode, for_model
from .tactical_supervision import pack_labels, supervised_step
from .tactical_teacher import label
from .three_team_pilot_audit import finite_tree

FIT_CAPS = {'wall_seconds': 1500, 'cpu_seconds': 3000, 'rss_bytes': 8 * 2**30, 'output_bytes': 384 * 2**20}
FIT_GATES = {'small_set_mean_protect_mass': .10, 'small_set_min_rows_at_5pp': 8,
             'heldout_mass_lift_per_ancestry': .02, 'heldout_minimum_auc': .60,
             'heldout_minimum_balanced_accuracy': .60, 'heldout_maximum_costly_protect_preference': .30,
             'heldout_minimum_paired_accuracy_lower95': -.10}
OVERFIT_STEPS = (0, 1, 16, 64, 128, 256)
MATCHED_STEPS = (0, 1, 32, 96, 192)
RANK_WEIGHT = 1.
RANK_BATCH_PER_SIGN = 6


@dataclass(frozen=True)
class PairProbe:
    actor_id: str
    attack: int
    protect: int
    protect_support: tuple[int, ...]
    encoded: object
    value: float = 0.


def probe(actor, choices, attack, model_config, actor_id, value=0.):
    chart = canonical(actor)
    _, guard = choices.alternatives[attack]
    attacks = chart.to_canonical[attack]
    protects = chart.to_canonical[guard]
    require(chart.to_original[attacks] == attack and chart.to_original[protects] == guard,
            'Canonical action pair does not round-trip')
    return PairProbe(actor_id, attacks, protects,
                     tuple(sorted({chart.to_canonical[p] for _, p in choices.alternatives.values()})),
                     encode(chart.actor, model_config), value)


def prepare(out, cli, branch_path):
    diagnosis = archive.manifest(branch_path)
    require(diagnosis['schema'] in ('p3bw-protect-terminal-results-v1', 'p3bw-protect-terminal-reconciled-v1')
            and diagnosis['final_family_games'] == diagnosis['optimizer_steps'] == 0
            and diagnosis['cases'] == 216 and diagnosis['producer_games'] == 864,
            'Complete bounded terminal branch evidence required')
    stats = archive.strict_json(archive.checked(diagnosis['artifacts']['statistics.json']))
    match_diagnostic_possible = all(stats[part]['terminal_signs'].get(sign, 0) >= RANK_BATCH_PER_SIGN
                                    for part in ('train', 'validation') for sign in ('-1', '1'))
    pilot, _ = pilot_manifests()
    proposal = historical_proposal()
    host, _ = reviewed_host()
    extras = [cli, Path(__file__), Path(__file__).with_name('protect_branches.py')]
    sources = pilot['sources'] | {p.relative_to(ROOT).as_posix(): file_hash(p) for p in extras}
    out = fresh_output(out)
    out.mkdir()
    root = out / 'basis'
    root.mkdir()
    return seal(root, {'schema': 'p3bw-protect-fit-probe-v1', 'out': str(out), 'format': REGULATION.doubles_format,
        'branches': binding(branch_path), 'branch_case_support': stats['case_support_gate'],
        'exploratory_matched_fit_has_samples': match_diagnostic_possible,
        'teacher_data': proposal['dataset'], 'parent_checkpoints': proposal['parent_checkpoints'],
        'runtime': runtime_fingerprint(proposal['design']), 'host_package': host,
        'sources': sources, 'source_digest': digest(sources), 'caps': FIT_CAPS,
        'gpu_cap': 4*2**30, 'gates': FIT_GATES, 'rank_weight': RANK_WEIGHT,
        'overfit_step_boundaries': list(OVERFIT_STEPS), 'matched_step_boundaries': list(MATCHED_STEPS),
        'branch_batch_per_sign': RANK_BATCH_PER_SIGN, 'development_games': 0, 'final_family_games': 0})


def load_plan(path, sha):
    path = pinned(Path(path).resolve(), sha)
    plan = archive.manifest(path)
    root = Path(plan['out'])
    require(path == root / 'basis/run-manifest.json' and root.is_relative_to(ROOT / 'tmp')
            and plan['schema'] == 'p3bw-protect-fit-probe-v1' and plan['format'] == REGULATION.doubles_format
            and plan['host_package'] == reviewed_host()[0] and plan['caps'] == FIT_CAPS
            and plan['gates'] == FIT_GATES and plan['rank_weight'] == RANK_WEIGHT
            and plan['overfit_step_boundaries'] == list(OVERFIT_STEPS)
            and plan['matched_step_boundaries'] == list(MATCHED_STEPS) and plan['branch_batch_per_sign'] == RANK_BATCH_PER_SIGN,
            'Fit diagnostic basis changed')
    source_guard(plan)
    return plan, root


def teacher_data(pin, teacher, config, spec):
    saved = archive.manifest(archive.checked(pin))
    original = [row for x in saved['chunks'] for row in rollout_storage.loads(archive.checked(x).read_bytes())]
    require(len(original) == saved['samples'] and all(r['source']['purpose'] == 'train' for r in original),
            'Fitting used foreign data or omitted a label')
    adjusted, probes = [], {}
    for i, row in enumerate(original):
        actor = from_json(row['actor'])
        choices = protect_choices(actor, teacher.moves)
        if choices.alternatives:
            updated = label(actor, teacher)
            require(updated['actor_sha256'] == row['actor_sha256'] and updated['to_canonical'] == row['to_canonical'],
                    'Protect fit relabeled the actor or legal actions')
            attack = max(choices.alternatives, key=lambda a: row['target_original'][a])
            probes[i] = probe(actor, choices, attack, config, row['actor_sha256'])
            row = row | updated
        adjusted.append(row)
    standard = pack_labels(original, spec)
    changed = pack_labels(adjusted, spec)
    train_ids = [i for i, r in enumerate(original) if r['partition'] == 'train']
    val_ids = [i for i in probes if original[i]['partition'] == 'validation']
    require(len(train_ids) == 1993 and Counter(original[i]['partition'] for i in probes) ==
            {'train': 229, 'validation': 56}, 'Teacher target audit counts drifted')
    return original, standard, changed, probes, train_ids, val_ids


def branch_data(plan, teacher, config, teacher_rows):
    result = archive.envelope(archive.checked(plan['branches']))
    rows = archive.strict_json(archive.checked(result['artifacts']['paired.json']))
    populations = {'train': [], 'validation': []}
    trained_contexts = {r['source']['context_id'] for r in teacher_rows if r['partition'] == 'train'}
    trained_actors = {r['actor_sha256'] for r in teacher_rows if r['partition'] == 'train'}
    fitted_episodes = {r['case_id'] for r in rows if r['partition'] == 'train'}
    for row in rows:
        part = row['partition']
        if part == 'validation':
            require(row['case_id'] not in trained_contexts | fitted_episodes
                    and row['actor_sha256'] not in trained_actors, 'Terminal validation actor leakage')
        game = rollout_storage.read(Path(row['game']['path']), row['game']['sha256'])
        learner = row['row']['learner_side']
        transition = next(t for t in game['trajectories'][learner] if t['boundary'] == row['boundary'])
        actor = from_json(transition['actor'])
        choices = protect_choices(actor, teacher.moves)
        require(digest(transition['actor']) == row['actor_sha256']
                and transition['candidate'] == row['attack']
                and choices.alternatives[row['attack']] == (row['protected_slot'], row['guard']),
                'Terminal training pair no longer references the exact legal moves')
        populations[part].append(probe(actor, choices, row['attack'], config, row['case_id'], row['value']))
    return populations, [r for r in rows if r['partition'] == 'validation']


def predictions(model, pairs, *, decompose=False):
    """Track the exact pair and its eligible Protect support in logit space."""
    device = next(model.parameters()).device
    output = []
    with torch.no_grad():
        for start in range(0, len(pairs), 16):
            probes = pairs[start:start+16]
            batch = collate([p.encoded for p in probes], device)
            lp, _, _ = model(batch)
            if decompose:
                numeric = batch['numeric'].clone()
                for kind, first, stop in ((1, 7, 16), (2, 10, 18), (7, 8, 29)):
                    numeric[:, :, first:stop] = numeric[:, :, first:stop].masked_fill(
                        (batch['kind'] == kind).unsqueeze(-1), 0)
                base = CoordinateModel.forward(model, dict(batch, numeric=numeric))[0]
            for i, p in enumerate(probes):
                margin = float(lp[i, p.protect]-lp[i, p.attack])
                item = {'id': p.actor_id, 'margin': margin,
                        'protect_mass': float(lp[i, list(p.protect_support)].exp().sum()),
                        'attack_probability': float(lp[i, p.attack].exp()),
                        'pair_protect_probability': float(lp[i, p.protect].exp())}
                if decompose:
                    item['legacy_margin'] = float(base[i, p.protect]-base[i, p.attack])
                    item['typed_residual_margin'] = margin-item['legacy_margin']
                output.append(item)
    return output


def overview(rows):
    return {'actors': len(rows), 'mean_protect_mass': float(np.mean([r['protect_mass'] for r in rows])),
            'median_protect_minus_attack_logit': float(np.median([r['margin'] for r in rows])),
            'protect_mass_at_least_5pp': sum(r['protect_mass'] >= .05 for r in rows)}


def parameter_family(name):
    for family in ('base.action', 'base.queries', 'typed_action'):
        if name.startswith(family+'.'):
            return family
    return 'other'


def trace_step(model, optimizer, batch, step, config):
    device = next(model.parameters()).device
    saved = {name: p.detach().clone() for name, p in model.named_parameters()}
    clips = {}

    def capture(_optimizer, _args, _kwargs):
        sums = Counter()
        for name, param in model.named_parameters():
            if param.grad is not None:
                sums[parameter_family(name)] += float(param.grad.detach().square().sum())
        clips.update({group: math.sqrt(x) for group, x in sums.items()})

    hook = optimizer.register_step_pre_hook(capture)
    try:
        receipt = step(model, optimizer, batch, config)
    finally:
        hook.remove()
    movement = Counter()
    for name, param in model.named_parameters():
        movement[parameter_family(name)] += float((param.detach()-saved[name]).square().sum())
    require(device.type == 'cuda' and clips, 'Missing CUDA update or clipping trace')
    return receipt | {'post_clip_norm_by_parameter_group': clips,
                      'post_clip_norm': math.sqrt(sum(x*x for x in clips.values())),
                      'parameter_delta_l2_by_group': {group: math.sqrt(x) for group, x in movement.items()}}


def load_pilot_fit(model, manifest, seed, arm):
    root = PILOT / 'results'
    case = root / str(seed) / arm
    historical = archive.strict_json(archive.checked(bound_member(manifest, root, case/'teacher-fit.json')))
    path = archive.checked(bound_member(manifest, root, case/'initial/run-manifest.json'))
    saved = archive.manifest(path)
    state = torch.load(archive.checked(saved['artifacts']['state.pt']), map_location='cpu', weights_only=True)
    require(state_hash(state) == saved['state_sha256'] and saved['cursor'] == {'steps': 304, 'games': 0}
            and saved['versions']['learner'] == historical['after'], 'Archived fit checkpoint lineage changed')
    model.load_state_dict(state['models']['learner'], strict=True)
    model.check_static()
    require(parameter_hash(model) == historical['after'], 'Archived fit weights changed')
    return historical


def replay_pilot_updates(model, initial, result, seed, standard, adjusted, probes, train, val, m):
    evidence = {}
    valid = [probes[i] for i in val]
    parent_results = predictions(model, valid, decompose=True)
    for arm, samples in [('standard', standard), ('protect', adjusted)]:
        historical = load_pilot_fit(model, result, seed, arm)
        final = predictions(model, valid, decompose=True)
        model.load_state_dict(initial, strict=True)
        opt = optimizer_for(model, m['learner'])
        indices = [train[i] for i in historical['steps'][0]['indices']]
        chosen = [i for i in indices if i in probes]
        exact_pairs = [probes[i] for i in chosen]
        before = predictions(model, exact_pairs, decompose=True)
        receipt = trace_step(model, opt, [samples[i] for i in indices], supervised_step, m['design'])
        expected = historical['steps'][0]
        require(abs(receipt['cross_entropy']-expected['cross_entropy']) < 5e-5
                and abs(receipt['gradient_norm']-expected['gradient_norm']) < 5e-5,
                'Archived first supervised step did not reproduce')
        after = predictions(model, exact_pairs, decompose=True)
        changes = []
        for j, pre, post in zip(chosen, before, after, strict=True):
            p = probes[j]
            q = samples[j].target
            changes.append({'actor': p.actor_id, 'canonical_attack': p.attack, 'canonical_protect': p.protect,
                'target_eligible_mass': sum(q[i] for i in p.protect_support),
                'target_pair_protect': q[p.protect], 'target_attack': q[p.attack],
                'attack_logit_gradient': pre['attack_probability']-q[p.attack],
                'protect_logit_gradient': pre['pair_protect_probability']-q[p.protect],
                'before': pre, 'after': post, 'margin_delta': post['margin']-pre['margin']})
        evidence[arm] = {'batch_examples': len(indices), 'eligible_examples': len(chosen), 'first_update': receipt,
            'first_update_pairs': changes, 'archived_fit_validation': overview(final),
            'archived_fit_validation_pairs': final}
    model.load_state_dict(initial, strict=True)
    return {'parent_validation': overview(parent_results), 'parent_validation_pairs': parent_results, 'arms': evidence}


def small_overfit(model, initial, adjusted, probes, train_idx, val_idx, original, proposal):
    picked = []
    for seed in proposal['design']['training_seeds']:
        group = [i for i in train_idx if i in probes and original[i]['source']['seed'] == seed]
        unique = set()
        for i in sorted(group, key=lambda i: digest(['p3bw-small-set', original[i]['actor_sha256']])):
            episode = original[i]['episode_id']
            if episode in unique:
                continue
            unique.add(episode)
            picked.append(i)
            if len(unique) == 4:
                break
        require(len(unique) == 4, 'Small-set training needs four distinct episodes per source ancestry')
    require(len(picked) == 12, 'Small-set size drifted')
    opt = optimizer_for(model, proposal['learner'])
    fit_rows = [adjusted[i] for i in picked]
    train_pairs, val_pairs = ([probes[i] for i in q] for q in (picked, val_idx))
    curve = []
    for n in range(OVERFIT_STEPS[-1]+1):
        if n in OVERFIT_STEPS:
            curve.append({'steps': n, 'train': overview(predictions(model, train_pairs)),
                          'episode_disjoint': overview(predictions(model, val_pairs))})
        if n < OVERFIT_STEPS[-1]:
            supervised_step(model, opt, fit_rows, proposal['design'])
    last = curve[-1]['train']
    passed = (last['mean_protect_mass'] >= FIT_GATES['small_set_mean_protect_mass']
              and last['protect_mass_at_least_5pp'] >= FIT_GATES['small_set_min_rows_at_5pp'])
    model.load_state_dict(initial, strict=True)
    return {'pass': passed, 'training_actor_ids': [p.actor_id for p in train_pairs],
            'steps': OVERFIT_STEPS[-1], 'curve': curve}


def paired_rank_loss(logs, attacks, protects, values):
    """Opposing signed preferences on exact legal pairs, weighted by terminal difference."""
    rows = torch.arange(len(values), device=logs.device)
    margins = logs[rows, protects]-logs[rows, attacks]
    weights = values.abs()
    return (F.softplus(1 - values.sign()*margins)*weights).sum()/weights.sum()


def candidate_step(model, optimizer, main, config, pairs):
    require(main and all(x.partition == 'train' for x in main) and pairs, 'Training-only rank fit required')
    device = next(model.parameters()).device
    optimizer.zero_grad(set_to_none=True)
    total = 0.
    for start in range(0, len(main), config['teacher_microbatch']):
        group = main[start:start+config['teacher_microbatch']]
        logs, _, _ = model(collate([s.encoded for s in group], device))
        loss = sum(-(torch.tensor(s.target, device=device, dtype=logs.dtype)*logs[i, :len(s.target)]).sum()
                   for i, s in enumerate(group))/len(main)
        require(bool(torch.isfinite(loss)), 'Nonfinite pair fit cross entropy')
        loss.backward()
        total += float(loss.detach())
    logs, _, _ = model(collate([p.encoded for p in pairs], device))
    tensor = lambda name: torch.tensor([getattr(p, name) for p in pairs], device=device)
    pair_loss = paired_rank_loss(logs, tensor('attack'), tensor('protect'), tensor('value'))
    require(bool(torch.isfinite(pair_loss)), 'Nonfinite terminal-pair loss')
    (RANK_WEIGHT*pair_loss).backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    require(float(norm) > 0 and finite_tree(model.state_dict()), 'Unusable terminal fit step')
    return {'cross_entropy': total, 'paired_rank_loss': float(pair_loss.detach()), 'gradient_norm': float(norm)}


def rank_metrics(pairs, prediction):
    positive, costly = [], []
    for pair, row in zip(pairs, prediction, strict=True):
        if pair.value > 0:
            positive.append(row['margin'])
        elif pair.value < 0:
            costly.append(row['margin'])
    require(positive and costly, 'Cannot measure discrimination from a single terminal sign')
    pos, neg = np.asarray(positive), np.asarray(costly)
    tpr = float(np.mean(pos > 0))
    fpr = float(np.mean(neg > 0))
    gaps = pos[:, None]-neg
    return overview(prediction) | {'favorable': len(pos), 'costly': len(neg),
        'favorable_preferred': tpr, 'costly_preferred': fpr,
        'balanced_accuracy': (1+tpr-fpr)/2, 'auc': float(np.mean((gaps > 0) + .5*(gaps == 0))),
        'mean_favorable_margin': float(np.mean(pos)), 'mean_costly_margin': float(np.mean(neg))}


def paired_accuracy(matched, validation):
    rows = []
    for seed, arms in matched.items():
        standard, ranked = [
            {p['id']: p['margin'] for p in arms[a]['heldout_predictions']} for a in ('standard', 'branch-rank')]
        for r in validation:
            if r['value'] == 0:
                continue
            sign = r['value'] > 0
            key = r['case_id']
            delta = int((ranked[key] > 0) == sign)-int((standard[key] > 0) == sign)
            rows.append({'value': delta, 'seed': int(seed), 'families': r['families'], 'learner_side': r['learner_side']})
    return family_interval(rows, seed=2026111828)


def matched_fits(model, models, ppo, inherited_steps, initial, standard, train_idx, branch, m, plan_path, seed, folder):
    pools = [[p for p in branch['train'] if p.value*sign > 0] for sign in (1, -1)]
    results = {}
    ppo_hash = state_hash(ppo.state_dict())
    for arm in ('standard', 'branch-rank'):
        model.load_state_dict(initial, strict=True)
        opt = optimizer_for(model, m['learner'])
        rng = np.random.default_rng(m['design']['teacher_seed'])
        pair_rng = np.random.default_rng(m['design']['teacher_seed']+1)
        curve = []
        for i in range(MATCHED_STEPS[-1]+1):
            if i in MATCHED_STEPS:
                train_prediction = predictions(model, branch['train'])
                curve.append({'steps': i, 'train': rank_metrics(branch['train'], train_prediction)})
            if i == MATCHED_STEPS[-1]:
                break
            ids = rng.choice(train_idx, m['design']['teacher_batch'], replace=False).tolist()
            samples = [standard[j] for j in ids]
            if arm == 'standard':
                receipt = supervised_step(model, opt, samples, m['design'])
            else:
                chosen = [group[j] for group in pools for j in pair_rng.choice(
                    len(group), RANK_BATCH_PER_SIGN, replace=False)]
                receipt = candidate_step(model, opt, samples, m['design'], chosen)
            if i == 0:
                first_step = receipt
        require(ppo_hash == state_hash(ppo.state_dict()), 'Supervision mutated continuing AdamW')
        heldout = predictions(model, branch['validation'])
        ct = {'schema': 'p3bw-diagnostic-fit-checkpoint-v1', 'plan': binding(plan_path), 'seed': seed,
              'arm': arm, 'sources': m['sources'], 'source_digest': m['source_digest']}
        path = checkpoint.save(folder/arm, models, ppo, None, ct, {'games': 0, 'steps': inherited_steps})
        results[arm] = {'checkpoint': binding(path), 'first_step': first_step, 'curve': curve,
                        'heldout': rank_metrics(branch['validation'], heldout), 'heldout_predictions': heldout,
                        'fit_steps': MATCHED_STEPS[-1]}
        print(f'ancestry={seed} fit={arm} heldout={results[arm]["heldout"]}', flush=True)
    return results


def execute(path, plan, root):
    begin = time.perf_counter()
    m = historical_proposal() | {'sources': plan['sources'], 'source_digest': plan['source_digest']}
    require(runtime_fingerprint(m['design']) == plan['runtime'] and m['parent_checkpoints'] == plan['parent_checkpoints'],
            'Fit runtime or ancestry changed')
    parent, accepted, _ = historical_assets()
    _, result = pilot_manifests()
    dex = archive.strict_json(archive.checked(m['dex']))
    teacher = DefensiveTeacher(dex)
    model_config = m['learner']['model']
    from .tactical_features import codec
    typed = model_config | {'public_dex_codec': codec(dex)}
    original, standard, adjusted, probes, train, val = teacher_data(plan['teacher_data'], teacher, typed, model_config)
    branch, validation_source = branch_data(plan, teacher, typed, original)
    setup = time.perf_counter()-begin
    output = root/'results'
    output.mkdir()
    detailed = {}
    for seed in m['design']['training_seeds']:
        folder = output/str(seed)
        folder.mkdir()
        models, ppo, steps = initialize(m, parent, accepted, seed)
        model = models['learner']
        initial = copy.deepcopy(model.state_dict())
        standard_typed, adjusted_typed = for_model(standard, model), for_model(adjusted, model)
        start = time.perf_counter()
        trace = replay_pilot_updates(model, initial, result, seed, standard_typed, adjusted_typed, probes, train, val, m)
        trace_time = time.perf_counter()-start
        start = time.perf_counter()
        small = small_overfit(model, initial, adjusted_typed, probes, train, val, original, m)
        small_time = time.perf_counter()-start
        write_json(folder/'trace.json', trace)
        write_json(folder/'small-fit.json', small)
        detailed[str(seed)] = {'trace_seconds': trace_time, 'small_fit_seconds': small_time,
            'small_fit_pass': small['pass'], 'parent_validation': trace['parent_validation']}
        require(gpu_memory('cuda')['reserved_bytes'] <= plan['gpu_cap'], 'Fitting GPU cap exceeded')
        print(f'ancestry={seed} small_set_pass={small["pass"]} final={small["curve"][-1]}', flush=True)
    proceed = plan['exploratory_matched_fit_has_samples'] and all(a['small_fit_pass'] for a in detailed.values())
    accuracy = None
    if proceed:
        matched = {}
        for seed, summary in detailed.items():
            start = time.perf_counter()
            models, ppo, steps = initialize(m, parent, accepted, int(seed))
            model = models['learner']
            initial = copy.deepcopy(model.state_dict())
            result = matched_fits(model, models, ppo, steps, initial, for_model(standard, model), train, branch,
                                  m, path, int(seed), output/seed)
            matched[seed] = result
            write_json(output/seed/'matched-fits.json', result)
            normal, candidate = (result[arm]['heldout'] for arm in ('standard', 'branch-rank'))
            lift = candidate['mean_protect_mass']-normal['mean_protect_mass']
            summary.update({'matched_fit_seconds': time.perf_counter()-start, 'heldout_lift': lift,
                'fit_gate_pass': lift >= FIT_GATES['heldout_mass_lift_per_ancestry']
                    and candidate['auc'] >= FIT_GATES['heldout_minimum_auc']
                    and candidate['balanced_accuracy'] >= FIT_GATES['heldout_minimum_balanced_accuracy']
                    and candidate['costly_preferred'] <= FIT_GATES['heldout_maximum_costly_protect_preference'],
                'heldout_standard': normal, 'heldout_candidate': candidate})
            require(gpu_memory('cuda')['reserved_bytes'] <= plan['gpu_cap'], 'Fitting GPU cap exceeded')
        accuracy = paired_accuracy(matched, validation_source)
        write_json(output/'heldout-paired-accuracy.json', accuracy)
    write_json(output/'summary.json', detailed)
    source_guard(plan)
    return seal(output, {'schema': 'p3bw-protect-fit-result-v1', 'plan': binding(path), 'branch_case_support': plan['branch_case_support'],
        'fit_gate_pass': plan['branch_case_support'] and proceed and all(a['fit_gate_pass'] for a in detailed.values())
            and accuracy['lower95'] >= FIT_GATES['heldout_minimum_paired_accuracy_lower95'],
        'fit_control_executed': proceed, 'small_set_steps': 3*OVERFIT_STEPS[-1],
        'archived_step_reproductions': 6, 'matched_supervised_steps': 6*MATCHED_STEPS[-1] if proceed else 0,
        'new_battles': 0, 'ppo_steps': 0, 'development_games': 0, 'final_family_games': 0,
        'gpu': gpu_memory('cuda'), 'setup_seconds': setup, 'elapsed_seconds': time.perf_counter()-begin})
