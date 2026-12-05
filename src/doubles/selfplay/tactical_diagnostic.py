"""One bounded whole-contract diagnostic; no confirmatory final scores or credit."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import time
from collections import Counter
import numpy as np
import torch
from . import archival_contract as archive, experiment_checkpoint as checkpoint
from .campaign_preparation import binding, fresh_output, seal
from .diverse_design import contexts
from .diverse_diagnostic import information_controls
from .diverse_coordinates import canonical
from .experiment_storage import GameWriter, checked_index, read_batch
from .provenance import write_json, digest, canonical_bytes
from .restricted_capability import require
from .restricted_collector import UniformPolicy, collect_game
from .session_checkpoint import source_guard
from .smoke_model import parameter_hash, from_json, collate, encode
from .tactical_protocol import load, TacticalPool, opponent_rows, diagnostic_counts, runtime_fingerprint,supervised
from .tactical_learning import initialize, warm, rollout, audit_round, TacticalCollector, TacticalPopulation, pack_and_audit
from .tactical_supervision import checked_labels, pack_labels
from .tactical_teacher import TacticalTeacher
from .tactical_features import encode
from .tactical_migration import migration_controls
from .tactical_control_scope import control_rows
from .tactical_campaign import evaluation, audit_evaluation, recover_child, check_recovery, session_contract, audit_warm
from .three_team_pilot_audit import exact_manifest, normal_exit
from .tactical_preflight import uniform_game, corrected_learner_controls
from .tactical_corrections import audit_corrections, CONTRACT as CORRECTION_CONTRACT


def learned_control(folder, m, proposal, corpora, models, seed, arm, deadline, *, count):
    require(count in (8, 64, 128), 'Explicit bounded adapter control')
    folder.mkdir(); rows = control_rows(seed,arm,m['pool']['selected']['train'],count)
    indices = []; timings = []; dex = archive.strict_json(archive.checked(m['dex']))
    for name, optimized in (('original', False), ('cached', True)):
        begin = time.perf_counter(); components = Counter(); boundaries = 0
        writer = GameWriter(folder/name, rows, parameter_hash(models['learner']))
        with TacticalPool(m, binding(Path(proposal)), corpora, optimized=optimized) as pool:
            for start in range(0, count, 32):
                part = rows[start:start+32]; t = time.perf_counter(); batch = TacticalCollector(pool, pool.ids, models, part, dex=dex)
                games = batch.finish(deadline, failure_path=folder/f'{name}-failure-{start}')
                boundaries += sum(g['boundaries'] for g in games); components['collection'] += time.perf_counter()-t; t = time.perf_counter()
                pack_and_audit(models, batch.policy, games, part, m['learner'], for_ppo=False)
                audit_corrections(m, 'train', part, games)
                components['behavior_audit'] += time.perf_counter()-t; t = time.perf_counter(); writer.append(part, games)
                components['serialization'] += time.perf_counter()-t
                del games, batch
        indices.append(writer.finish()); timings.append({'adapter': name, 'games': count, 'boundaries': boundaries,
            'execution_and_local_audit_seconds': time.perf_counter()-begin, 'components': dict(components)})
    require([r['semantic_sha256'] for r in indices[0]] == [r['semantic_sha256'] for r in indices[1]], 'Tactical cached reference adapter drift')
    write_json(folder/'timings.json', timings)
    write_json(folder/'control.json', {'passed': True, 'executions': 2*count,
        'scope': 'Same pinned reference engine;original/cached adapter only,no native mechanics expansion'})


def audit_learned_control(folder, m, models, seed, arm, *, count):
    rows = control_rows(seed,arm,m['pool']['selected']['train'],count)
    indices = []; dex = archive.strict_json(archive.checked(m['dex']))
    for name in ('original', 'cached'):
        index = checked_index(folder/name, rows); indices.append(index)
        for start in range(0, count, 32):
            part = rows[start:start+32]; games = read_batch(folder/name, part, index[start:start+32])
            pop = TacticalPopulation(models, part, m['design']['maximum_inference_batch'], dex)
            pack_and_audit(models, pop, games, part, m['learner'], for_ppo=False)
            audit_corrections(m, 'train', part, games)
            del games, pop
    require([r['semantic_sha256'] for r in indices[0]] == [r['semantic_sha256'] for r in indices[1]], 'Archived tactical adapter drift')
    require(archive.strict_json(folder/'control.json')['passed'] is True, 'Missing reference control verdict')
    return 2*count


def deterministic_ablation(folder, m, proposal, corpora, deadline):
    """Fixed development contexts;law is never chosen on final-family results."""
    folder.mkdir(); local = copy.deepcopy(m); local['design']['evaluation_opponents'] = ['heuristic']; outcomes = []
    ids = m['pool']['selected']['development']
    for seed in m['design']['training_seeds']:
        models, _, _ = initialize(m, seed); rows = contexts(seed, 'tactical-argmax-ablation', ids, 32)
        for name, deterministic in (('stochastic', False), ('argmax', True)):
            with TacticalPool(m, binding(Path(proposal)), corpora, purpose='development') as pool:
                outcomes += evaluation(folder/f'{seed}-{name}', pool, models, rows, local, seed, name, 'development', deadline,
                    deterministic=deterministic)
    write_json(folder/'outcomes.json', outcomes)
    write_json(folder/'summary.json', {name: {'games': sum(r['arm'] == name for r in outcomes),
        'score': np.mean([(r['reward']+1)/2 for r in outcomes if r['arm'] == name]).item()}
        for name in ('stochastic', 'argmax')})
    return len(outcomes)


def audit_ablation(folder, m):
    local = copy.deepcopy(m); local['design']['evaluation_opponents'] = ['heuristic']; outcomes = []
    for seed in m['design']['training_seeds']:
        models, _, _ = initialize(m, seed)
        rows = contexts(seed, 'tactical-argmax-ablation', m['pool']['selected']['development'], 32)
        for name, deterministic in (('stochastic', False), ('argmax', True)):
            outcomes += audit_evaluation(folder/f'{seed}-{name}', local, models, rows, m['pool']['selected']['development'],
                seed, name, 'development', deterministic=deterministic)
    require(outcomes == archive.strict_json(folder/'outcomes.json'), 'Evaluation-law ablation drift')
    summary = {name: {'games': sum(r['arm'] == name for r in outcomes),
        'score': float(np.mean([(r['reward']+1)/2 for r in outcomes if r['arm'] == name]))} for name in ('stochastic', 'argmax')}
    require(summary == archive.strict_json(folder/'summary.json'), 'Ablation summary drift'); return len(outcomes)


def action_diagnosis(actor, candidate, teacher):
    from .actions import SemanticAction
    c = json.loads(actor.observation['context'].tobytes()); menu = c['own_menu']; counts = Counter()
    if actor.phase == 'preview': return {'preview': 1}
    for slot, code in enumerate(actor.pairs[candidate]):
        a = SemanticAction.decode(int(code), slot)
        if a.kind == 'switch':
            kinds = {SemanticAction.decode(int(p[slot]), slot).kind for p in actor.pairs}
            counts['optional-switch' if 'move' in kinds else 'forced-switch'] += 1
        elif a.kind == 'move':
            move_id = menu[slot]['moves'][a.move_slot-1]['id']
            if move_id == 'recharge': counts['forced-recharge'] += 1; continue
            move = teacher.moves[move_id]
            if move['category'] == 'Status':
                counts['status-support'] += 1
                if a.target < 0: counts['legal-ally-support'] += 1
                if move_id in ('tailwind', 'trickroom'): counts['speed-control'] += 1
                if move_id in ('protect', 'detect', 'spikyshield'): counts['protection'] += 1
            else:
                counts['damage'] += 1
                if a.target < 0: counts['ally-targeted-damage-not-automatically-an-error'] += 1
    return dict(counts)


def diagnosis(folder, m, base, labels, *, verify=False):
    """Only training teacher sources and saved development episodes are inspected."""
    if not verify: folder.mkdir()
    root = Path(m['base_result']['path']).parent; old_schedule = archive.strict_json(archive.checked(base['schedule']))
    teacher = TacticalTeacher(archive.strict_json(archive.checked(m['dex']))); totals = Counter(); examples = []
    for seed in m['design']['parent_seeds']:
        path = root/str(seed)/'development-evaluation/final-heuristic'
        rows = __import__('src.doubles.selfplay.diverse_design', fromlist=['opponent_rows']).opponent_rows(
            old_schedule[str(seed)]['development-evaluation'], 'heuristic')
        index = checked_index(path, rows)
        for spec, record in zip(rows, index, strict=True):
            game = read_batch(path, [spec], [record])[0]
            for side, stream in enumerate(game['trajectories']):
                role = 'learner' if side == spec['learner_side'] else 'heuristic'
                for t in stream:
                    actor = from_json(t['actor']); categories = action_diagnosis(actor, t['candidate'], teacher)
                    totals.update({f'{role}:{actor.phase}:{k}': v for k, v in categories.items()})
                    if role == 'learner' and len(examples) < 24 and actor.phase != 'preview':
                        scores = teacher.scores(actor); top = sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:3]
                        if t['candidate'] not in top:
                            examples.append({'source': binding(path/record['file']), 'side': side,
                                'boundary': t['boundary'], 'phase': actor.phase, 'selected': t['candidate'],
                                'actual_behavior_log_probability': t['old_log_probability'],
                                'teacher_preference_alternatives': [{'candidate': i, 'score': float(scores[i])} for i in top],
                                'interpretation': 'Preference disagreement,not a proven error or action-value estimate'})
    scope = {'training_labels': len(labels), 'development_games': 192,
        'final_trajectories_inspected': 0, 'ambiguous_best_action_masks': ['unknown-opposing-speed/spread',
            'unknown-ability/item', 'unrevealed-move', 'exact-knockout-estimate'],
        'scope': 'Forced/optional switches separated by legal alternatives;support/ally damage descriptive,not oracle errors'}
    for name, value in (('action-counts.json', dict(totals)), ('examples.json', examples), ('scope.json', scope)):
        if verify: require(archive.strict_json(folder/name) == value, 'Training/development tactical diagnosis drift:'+name)
        else: write_json(folder/name, value)


def tactical_suite(labels, teacher):
    """Actor-space local dominance fixtures;no engine win-rate or KO oracle.

    Real request menus/legal candidates are retained. Opposing current types and
    ability/item disclosure are explicit counterfactual PUBLIC knowledge. All
    best-action questions requiring hidden speed/defense are masked instead.
    """
    from .actions import SemanticAction
    result = []; seen = set(); inverse_immunity = {'Normal': 'Ghost', 'Fighting': 'Ghost', 'Ground': 'Flying',
        'Electric': 'Ground', 'Poison': 'Steel', 'Ghost': 'Normal', 'Psychic': 'Dark', 'Dragon': 'Fairy'}
    for row in labels:
        actor = from_json(row['actor'])
        if actor.phase != 'move': continue
        context = json.loads(actor.observation['context'].tobytes()); menu = context['own_menu']
        if not context['public']['active']['foe'][0]: continue
        for slot in (0, 1):
            if not menu or not menu[slot]: continue
            for k, entry in enumerate(menu[slot].get('moves', []), 1):
                if entry['id'] not in teacher.moves: continue
                move = teacher.moves[entry['id']]
                if move['type'] not in inverse_immunity or move['category'] == 'Status' or move['accuracy'] is not True and move['accuracy'] != 100:
                    continue
                immune = inverse_immunity[move['type']]; raw = actor.as_json()
                cx = json.loads(actor.observation['context'].tobytes()); key = cx['public']['active']['foe'][0]
                cx['public']['creatures'][key]['types'] = [immune]
                cx['public']['creatures'][key]['ability'] = {'known': True, 'value': 'pressure'}
                cx['public']['creatures'][key]['item'] = {'known': True, 'value': None}
                raw['observation']['context'] = list(canonical_bytes(cx)); fixture = from_json(raw)
                bad = []
                for i, pair in enumerate(actor.pairs):
                    a = SemanticAction.decode(int(pair[slot]), slot)
                    if a.kind != 'move' or a.move_slot != k or a.target != 1 or a.mechanic != 'none': continue
                    for j, other in enumerate(actor.pairs):
                        b = SemanticAction.decode(int(other[slot]), slot)
                        if other[1-slot] != pair[1-slot] or b.kind != 'move' or b.target != 1 or b.mechanic != 'none': continue
                        e = menu[slot]['moves'][b.move_slot-1]['id']
                        if e not in teacher.moves: continue
                        alt = teacher.moves[e]
                        if (alt['category'] != 'Status' and alt['priority'] == move['priority']
                            and (alt['accuracy'] is True or alt['accuracy'] == 100)
                            and teacher.effectiveness(alt['type'], (immune,)) > 0):
                            bad.append(i); break
                if not bad or len(set(bad)) == len(actor.pairs): continue
                # The tests are intentionally local dominance diagnostics. Mask
                # type-converting attacking abilities rather than inventing a
                # complete mechanics damage model for labels.
                own = next((r for r in actor.observation['own'] if int(r[9]) == slot), None)
                ability = teacher.abilities.get(int(own[2]), '') if own is not None else ''
                if ability in ('scrappy', 'mindseye', 'aerilate', 'pixilate', 'refrigerate', 'galvanize', 'normalize', 'liquidvoice', 'dragonize'): continue
                identity = digest([row['state_sha256'], slot, k])
                if identity in seen or sum(r['partition'] == row['partition'] for r in result) >= 12: continue
                seen.add(identity)
                result.append({'id': identity, 'actor': fixture.as_json(),
                    'forbidden_local_dominance_candidates': sorted(set(bad)),
                    'partition': row['partition'], 'source_episode': row['episode_id'],
                    'mask': 'Same-priority100%-accuracy local damage alternative;known public neutral ability/no Ring Target;not a battle-optimal or KO label'})
                break
            if len(result) >= 24: break
        if len(result) >= 24: break
    require(all(sum(r['partition'] == p for r in result) >= 2 for p in ('train', 'validation')),
        'Unambiguous tactical fixtures require held-out episode variations')
    return result


def suite_metrics(models, suite, model_config):
    result = {'train': [], 'validation': []}; device = next(models['learner'].parameters()).device
    for row in suite:
        actor = from_json(row['actor']); chart = canonical(actor)
        with torch.no_grad(): lp, _, _ = models['learner'](collate([encode(chart.actor, models['learner'].config)], device))
        probabilities = lp[0, :len(chart.to_original)].exp().cpu().numpy()
        bad = [chart.to_canonical[i] for i in row['forbidden_local_dominance_candidates']]
        result[row['partition']].append({'id': row['id'], 'forbidden_probability_mass': float(probabilities[bad].sum()),
            'argmax_locally_dominated': int(probabilities.argmax()) in bad})
    return {p: {'states': len(rows), 'mean_forbidden_mass': float(np.mean([r['forbidden_probability_mass'] for r in rows])) if rows else None,
        'argmax_locally_dominated': sum(r['argmax_locally_dominated'] for r in rows), 'rows': rows} for p, rows in result.items()}



def audit_information(folder):
    rows = archive.strict_json(folder/'information-controls.json')
    expected = {(side, mode, mutation) for side in (0, 1) for mode in ('cts', 'ots')
        for mutation in ('original', 'points', 'nature')}
    require(len(rows) == 12 and {(r['side'], r['mode'], r['mutation']) for r in rows} == expected
        and all(r['passed'] is True for r in rows), 'Complete tactical privacy controls required')
    for side in (0, 1):
        for mode in ('cts', 'ots'):
            group = {r['mutation']: (r['preview_sha256'], r['move_sha256']) for r in rows
                if r['side'] == side and r['mode'] == mode}
            require(group['original'] == group['points'], 'Hidden spreads leaked into tactical actor')
            require((group['original'] == group['nature']) == (mode == 'cts'), 'CTS/OTS nature disclosure drift')
    return len(rows)


def execute(proposal, sha, out):
    m, base, corpora = load(proposal, sha); require(runtime_fingerprint(m['design']) == m['runtime'], 'Tactical diagnostic runtime changed')
    out = fresh_output(Path(out)); out.mkdir(); c = m['design']; deadline = time.perf_counter()+c['diagnostic_wall_seconds']
    labels = checked_labels(Path(m['dataset']['path']), m, base, Path(m['base_result']['path']).parent)
    packed = pack_labels(labels, m['learner']['model']); dex = archive.strict_json(archive.checked(m['dex']))
    # Exercise the exact full-dataset warm objective before requesting
    # a long campaign;disposable PPO collection remains limited to two rollouts.
    diagnostic_samples = packed
    teacher = TacticalTeacher(dex); suite = tactical_suite(labels, teacher)
    write_json(out/'tactical-suite.json', suite)
    migration=migration_controls(m,labels);write_json(out/'migration-controls.json',migration)
    diagnosis(out/'diagnosis', m, base, labels)
    information_controls(out/'information', m, proposal, corpora)
    counts = {k: 0 for k in diagnostic_counts()}; outcomes = []; summaries = []
    models, _, _ = initialize(m, c['training_seeds'][0])
    learned_control(out/'initial-control', m, proposal, corpora, models, c['training_seeds'][0], 'initial', deadline, count=128)
    counts['initial_reference_controls'] = 256
    ids = m['pool']['selected']['final']; rows = contexts(c['training_seeds'][0]+6, 'fresh-final-legality', ids, 64)
    writer = GameWriter(out/'fresh-final-legality', rows, 'uniform-diagnostic-v1')
    with TacticalPool(m, binding(Path(proposal)), corpora, purpose='final') as pool:
        for row in rows:
            g = uniform_game(pool, row, ids, deadline)
            audit_corrections(m, 'final', [row], [g])
            writer.append([row], [g]); counts['fresh_final_legality_games'] += 1
        writer.finish()
    schedule = archive.strict_json(archive.checked(m['schedule']))
    for seed in c['training_seeds']:
        folder = out/str(seed); folder.mkdir(); models, _, _ = initialize(m, seed); models['learner'] = models['predecessor']
        ev = schedule[str(seed)]['development']
        with TacticalPool(m, binding(Path(proposal)), corpora, purpose='development') as pool:
            result = evaluation(folder/'parent-evaluation', pool, models, ev, m, seed, 'parent', 'development', deadline)
            outcomes += result; counts['evaluation_games'] += len(result)
        for arm in c['arms']:
            case = folder/arm; case.mkdir(); models, optimizer, steps = initialize(m, seed,arm)
            pre_suite = suite_metrics(models, suite, m['learner']['model'])
            if supervised(arm): warm(case/'warm', m, proposal, seed, models, optimizer, diagnostic_samples, diagnostic=True,arm=arm)
            post_suite = suite_metrics(models, suite, m['learner']['model']); write_json(case/'suite-metrics.json', {'before': pre_suite, 'after': post_suite})
            write_json(case/'corrected-learner-gae.json', corrected_learner_controls(m, labels, models))
            ct = session_contract(m, proposal, seed, arm, case, True); cursor = {'games': 0, 'steps': steps}
            checkpoint.save(case/'initial', models, optimizer, None, ct, cursor)
            with TacticalPool(m, binding(Path(proposal)), corpora) as pool:
                for i in range(2):
                    part = schedule[str(seed)][arm][64*i:64*(i+1)]
                    r = rollout(case/f'round-{i}', pool, models, optimizer, part, m, ct, cursor, deadline, pause=i == 1)
                    cursor = r['cursor']; counts['validation_training_games'] += 64
                    if i == 1:
                        check_recovery(recover_child(proposal, sha, None, None, out, case/'round-1/live', diagnostic=True), r)
                        counts['recovery_replays'] += 64
            with TacticalPool(m, binding(Path(proposal)), corpora, purpose='development') as pool:
                result = evaluation(case/'evaluation', pool, models, ev, m, seed, arm, 'development', deadline)
                outcomes += result; counts['evaluation_games'] += len(result)
            learned_control(case/'learned-control', m, proposal, corpora, models, seed, arm, deadline, count=8)
            counts['learned_reference_controls'] += 16
            summaries.append({'seed': seed, 'arm': arm, 'validation_games': 128, 'ppo_steps': cursor['steps']-256,
                'supervised_steps': c['teacher_steps'] if supervised(arm) else 0})
            write_json(out/'progress.json', {'cases': summaries, 'counts': counts})
    counts['deterministic_ablation_games'] = deterministic_ablation(out/'deterministic-ablation', m, proposal, corpora, deadline)
    require(counts == diagnostic_counts(), 'Whole tactical diagnostic floors')
    write_json(out/'outcomes.json', outcomes); source_guard(m)
    return seal(out, {'schema': 'tactical-learning-integration-diagnostic-v1', 'passed': True,
        'proposal': binding(Path(proposal)), 'counts': counts, 'cases': summaries,
        'primary_training_credit': 0, 'fresh_final_learned_scores_inspected': False,
        'new_admissions': 0, 'long_run_launched': False,'typed_migrations':len(migration),'migration_actor_contexts':sum(r['actor_contexts'] for r in migration),
        'corrected_learner_gae_controls':48,'request_correction_contract_sha256':digest(CORRECTION_CONTRACT)})


def audit(proposal, sha, result, out):
    m, base, _ = load(proposal, sha); d = exact_manifest(result); root = Path(result).parent
    require(d['schema'] == 'tactical-learning-integration-diagnostic-v1' and d['passed'] is True
        and d['proposal'] == binding(Path(proposal)) and d['primary_training_credit'] == 0, 'Wrong tactical diagnostic')
    labels = checked_labels(Path(m['dataset']['path']), m, base, Path(m['base_result']['path']).parent)
    samples = pack_labels(labels, m['learner']['model'])
    schedule = archive.strict_json(archive.checked(m['schedule'])); dex = archive.strict_json(archive.checked(m['dex']))
    migration=migration_controls(m,labels)
    require(migration==archive.strict_json(root/'migration-controls.json'),'Typed migration/control drift')
    suite = tactical_suite(labels, TacticalTeacher(dex))
    require(suite == archive.strict_json(root/'tactical-suite.json'), 'Tactical fixture/held-out partition drift')
    diagnosis(root/'diagnosis', m, base, labels, verify=True); information_count = audit_information(root/'information')
    counts = {k: 0 for k in diagnostic_counts()}; models, _, _ = initialize(m, m['design']['training_seeds'][0])
    counts['initial_reference_controls'] = audit_learned_control(root/'initial-control', m, models, m['design']['training_seeds'][0], 'initial', count=128)
    rows = contexts(m['design']['training_seeds'][0]+6, 'fresh-final-legality', m['pool']['selected']['final'], 64)
    index = checked_index(root/'fresh-final-legality', rows)
    for row, record in zip(rows, index, strict=True):
        games = read_batch(root/'fresh-final-legality', [row], [record])
        from .three_team_pilot_audit import validate_stream
        for side in (0, 1): validate_stream(games[0], side, 'uniform-diagnostic-v1')
        audit_corrections(m, 'final', [row], games)
        counts['fresh_final_legality_games'] += 1
    outcomes = []; updates = []; warm_audits = []
    for seed in m['design']['training_seeds']:
        models, _, _ = initialize(m, seed); models['learner'] = models['predecessor']; ev = schedule[str(seed)]['development']
        part = audit_evaluation(root/str(seed)/'parent-evaluation', m, models, ev, m['pool']['selected']['development'], seed, 'parent', 'development')
        outcomes += part; counts['evaluation_games'] += len(part)
        for arm in m['design']['arms']:
            folder = root/str(seed)/arm
            models, optimizer, steps = initialize(m, seed,arm)
            expected_suite = {'before': suite_metrics(models, suite, m['learner']['model'])}
            if supervised(arm):
                warm_audit = audit_warm(folder/'warm', m, proposal, seed, samples, diagnostic=True, suite=suite,arm=arm,
                                       objective_labels=labels)
                expected_suite['after'] = warm_audit.pop('replayed_suite_metrics'); warm_audits.append(warm_audit)
                objective_controls = warm_audit.pop('replayed_corrected_learner_controls')
            else:
                expected_suite['after'] = expected_suite['before']
                objective_controls = corrected_learner_controls(m, labels, models)
            require(expected_suite == archive.strict_json(folder/'suite-metrics.json'), 'Tactical fit/held-out metrics drift')
            require(objective_controls == archive.strict_json(folder/'corrected-learner-gae.json'),
                    'Corrected learner packing/GAE/RNG receipt drift')
            ct = session_contract(m, proposal, seed, arm, folder, True)
            for i in range(2):
                before = folder/('initial' if i == 0 else f'round-{i-1}/after')/'run-manifest.json'
                r, cursor = audit_round(folder/f'round-{i}', m, models, optimizer, ct,
                    schedule[str(seed)][arm][i*64:(i+1)*64], before, steps, dex)
                steps = cursor['steps']; updates.append({'seed': seed, 'arm': arm, 'round': i, 'audit': r})
                counts['validation_training_games'] += 64
            normal_exit(archive.strict_json(folder/'round-1/recovery-command/command.json'), outer=True)
            check_recovery(exact_manifest(folder/'round-1/live/replay/run-manifest.json'), archive.strict_json(folder/'round-1/rollout.json'))
            counts['recovery_replays'] += 64
            part = audit_evaluation(folder/'evaluation', m, models, ev, m['pool']['selected']['development'], seed, arm, 'development')
            outcomes += part; counts['evaluation_games'] += len(part)
            counts['learned_reference_controls'] += audit_learned_control(folder/'learned-control', m, models, seed, arm, count=8)
    counts['deterministic_ablation_games'] = audit_ablation(root/'deterministic-ablation', m)
    require(counts == d['counts'] == diagnostic_counts() and outcomes == archive.strict_json(root/'outcomes.json'), 'Tactical diagnostic receipt/outcome drift')
    out = fresh_output(Path(out)); out.mkdir(); write_json(out/'ppo-audits.json', updates); write_json(out/'supervised-audits.json', warm_audits)
    return seal(out, {'schema': 'tactical-learning-integration-audit-v1', 'passed': True,
        'proposal': binding(Path(proposal)), 'diagnostic': binding(Path(result)), 'counts': counts,
        'verified_ppo_updates': len(updates), 'verified_supervised_replays': len(warm_audits),
        'verified_information_controls': information_count,'verified_typed_migrations':len(migration),
        'verified_migration_actor_contexts':sum(r['actor_contexts'] for r in migration), 'verified_tactical_fixtures': len(suite),
        'diagnosis_recomputed': True, 'primary_training_credit': 0,
        'verified_corrected_learner_gae_controls':48,'request_correction_contract_sha256':digest(CORRECTION_CONTRACT)})
