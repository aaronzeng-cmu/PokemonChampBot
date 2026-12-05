"""Read-only endpoint comparison and bounded simultaneous-action replay."""
from collections import Counter
import math
from pathlib import Path
import time

import numpy as np
import torch

from . import archival_contract as archive, rollout_storage
from .campaign_preparation import binding, seal
from .competence_assets import historical_assets, stage_models
from .defensive_tactics import actor_context, protect_choices
from .experiment_storage import checked_index, read_batch
from .provenance import digest, write_json
from .restricted_capability import ROOT, require
from .restricted_collector import PolicyDecision
from .session_checkpoint import source_guard
from .smoke_model import collate, from_json, parameter_hash
from .smoke_ppo import state_hash
from .tactical_corrections import CorrectionSession
from .tactical_features import encode
from .tactical_protocol import TacticalPool, opponent_rows
from .tactical_teacher import TacticalTeacher
from .diverse_coordinates import canonical

HISTORICAL_PROPOSAL = 'tmp/selfplay-p3bt-proposal-01/run-manifest.json'
HISTORICAL_PROPOSAL_SHA = 'fc9e0794b6bc50965e60777eb09a44a18508e01ba3132106750eba378cd3f81f'
HISTORICAL_RESULT = 'tmp/selfplay-competence-runs/ecad41a969954b18950750e34cb4fd4f/run-manifest.json'
HISTORICAL_RESULT_SHA = '3f305e6ced8fe0ca7d1e9f3eadafa19375d8a9ce2bb0822e41a0481ea4cd97fa'
STAGES = {
    'parent': 'parent-development',
    'warm-only': 'warm-only-development',
    'continuation': 'continuation/development-evaluation',
    'post-PPO': 'candidate/development-evaluation',
}


def historical_proposal():
    path = archive.checked({'path': str(ROOT / HISTORICAL_PROPOSAL), 'sha256': HISTORICAL_PROPOSAL_SHA})
    proposal = archive.envelope(path)
    source_guard(proposal)
    return proposal


def member(manifest, path):
    path = Path(path)
    pin = manifest['artifacts'][path.relative_to(Path(manifest['canonical_output'])).as_posix()]
    require(Path(pin['path']) == path, 'Historical artifact path drift')
    return archive.checked(pin)


def fixed_actors(model, actors, *, batch_size=16):
    """Batched inference on common actor DTOs, with original-coordinate results."""
    device = next(model.parameters()).device
    charts = [canonical(actor) for actor in actors]
    output = []
    with torch.inference_mode():
        for start in range(0, len(charts), batch_size):
            batch = charts[start:start+batch_size]
            logs, values, _ = model(collate([encode(chart.actor, model.config) for chart in batch], device))
            for chart, log, value in zip(batch, logs.cpu().numpy(), values.cpu().tolist(), strict=True):
                logs_original = log[:len(chart.to_original)][list(chart.to_canonical)]
                require(np.isfinite(logs_original).all() and math.isfinite(value), 'Nonfinite fixed-actor prediction')
                output.append((logs_original, value))
    return output


def historical_stages(model, result, seed):
    yield 'parent', parameter_hash(model)
    for stage, folder in (
        ('warm-only', 'candidate/warm/after'),
        ('continuation', 'continuation/round-47/after'),
        ('post-PPO', 'candidate/round-47/after'),
    ):
        case = Path(result['canonical_output']) / str(seed) / folder
        checkpoint = archive.envelope(member(result, case / 'run-manifest.json'))
        state_path = member(result, case / 'state.pt')
        require(checkpoint['artifacts']['state.pt'] == binding(state_path)
                and checkpoint['contract']['seed'] == seed,
                'Unexpected historical endpoint contract')
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        require(state_hash(state) == checkpoint['state_sha256']
                and state['contract'] == checkpoint['contract'] and state['cursor'] == checkpoint['cursor']
                and state['collector'] is None, 'Historical endpoint tensor/checkpoint binding drift')
        model.load_state_dict(state['models']['learner'], strict=True)
        model.check_static()
        version = parameter_hash(model)
        require(version == checkpoint['versions']['learner'], 'Historical endpoint weights changed')
        yield stage, version


def load_games(result, seed, rows):
    root = Path(result['canonical_output'])
    games = {}
    for stage, folder in STAGES.items():
        folder = root / str(seed) / folder
        outcomes = [r for r in archive.strict_json(member(result, folder / 'outcomes.json'))
                    if r['opponent'] == 'heuristic']
        require([r['context_id'] for r in outcomes] == [r['context_id'] for r in rows]
                and all(all(r[k] == row[k] for k in ('mode', 'learner_side', 'teams'))
                        and r['seed'] == seed and r['law'] == 'stochastic-v1'
                        for r, row in zip(outcomes, rows, strict=True)), 'Historical context/law mismatch')
        path = folder / 'heuristic'
        member(result, path / 'games.json')
        index = checked_index(path, rows)
        for row, record, game, outcome in zip(rows, index, read_batch(path, rows, index), outcomes, strict=True):
            pin = result['artifacts'][(path / record['file']).relative_to(root).as_posix()]
            require(pin['sha256'] == record['storage']['sha256'] and Path(pin['path']) == path / record['file']
                    and game['rewards'][row['learner_side']] == outcome['reward'], 'Unbound development game')
            games[stage, row['context_id']] = (pin, game)
    return games


def original_history(game):
    if 'reference_corrections' in game:
        return [[None if d is None else PolicyDecision(**d) for d in event['decisions']]
                for event in game['reference_corrections']['history']]
    history = [[None, None] for _ in range(game['boundaries'])]
    for side, stream in enumerate(game['trajectories']):
        for t in stream:
            history[t['boundary']][side] = PolicyDecision(
                t['candidate'], t['old_log_probability'], t['old_value'], t['policy_version'])
    return history


def turn_effect(actor, allies, foes):
    creatures = actor_context(actor)['public']['creatures']
    return {group: [
        {'species': creatures[key]['species'], 'hp': creatures[key]['hp']['fraction'],
         'fainted': creatures[key]['hp']['fainted']} for key in keys
    ] for group, keys in (('ally', allies), ('foe', foes))}


def replay_turn(pool, row, game, t, guard, slot):
    """Keep the exact opposing command and partner action in the alternate turn."""
    ids = [pool.ids[i] for i in row['teams']]
    versions = [stream[0]['policy_version'] for stream in game['trajectories']]
    side = row['learner_side']
    history = original_history(game)
    boundary = t['boundary']
    actor = from_json(t['actor'])
    public = actor_context(actor)['public']
    allies = public['active']['ally']
    foes = [key for key in public['active']['foe'] if key is not None]
    states = []
    for changed in (False, True):
        session = CorrectionSession(pool, 0, row, ids, versions, pool.m['design']['maximum_boundaries'], training=False)
        for decisions in history[:boundary]:
            session.advance(decisions)
        require(session.views[side].actor.as_json() == t['actor'], 'Archived actor/prefix replay diverged')
        decisions = history[boundary].copy()
        if changed:
            decisions[side] = PolicyDecision(guard, 0., 0., versions[side])
        event = session.advance(decisions)
        after = session.views[side].actor
        states.append((turn_effect(after, allies, foes), event.get('correction_side')))
        if not changed:
            for decisions in history[boundary+1:]:
                session.advance(decisions)
            require(session.game == game, 'Original battle replay changed')
    (original, original_correction), (alternate, alternate_correction) = states
    require(original_correction is None, 'Recorded move reached an information boundary')
    if alternate_correction is not None:
        result = 'request-correction'
    else:
        ally_losses = lambda state: sum(x['fainted'] for x in state['ally'])
        foe_losses = lambda state: sum(x['fainted'] for x in state['foe'])
        if ally_losses(alternate) > ally_losses(original) or foe_losses(alternate) < foe_losses(original):
            result = 'regression'
        elif original['ally'][slot]['fainted'] and not alternate['ally'][slot]['fainted'] \
                and ally_losses(alternate) < ally_losses(original):
            result = 'gain'
        else:
            result = 'other'
    return {
        'result': result, 'before': turn_effect(actor, allies, foes),
        'original': original, 'alternate': alternate,
        'slot': slot, 'turn': public['turn'], 'boundary': boundary,
        'original_pair': actor.pairs[t['candidate']].tolist(), 'protect_pair': actor.pairs[guard].tolist(),
        'full_reference_replays': 1, 'branch_prefix_starts': 1,
        'reference_steps': len(history) + boundary + 1,
    }


def learning_history(proposal, result, seed, schedule):
    root = Path(result['canonical_output']) / str(seed)
    warm = archive.strict_json(member(result, root / 'candidate/warm/metrics.json'))
    output = {'teacher_fit': {key: warm[key] for key in ('pre', 'post', 'optimizer_steps', 'seconds')}}
    for arm in ('continuation', 'candidate'):
        rows = [archive.strict_json(member(result, root / arm / f'round-{i}/rollout.json'))['learning']
                for i in range(proposal['design']['games_per_seed_arm'] // 64)]
        kls = [row['epochs'][-1]['post_update_approximate_kl'] for row in rows]
        output[arm] = {
            'games_by_opponent': dict(Counter(r['opponent'] for r in schedule[arm])),
            'optimization_boundaries': len(rows), 'optimizer_steps': sum(row['optimizer_steps'] for row in rows),
            'samples': sum(row['samples'] for row in rows), 'kl_stop_count': sum(r['stopped_for_kl'] for r in rows),
            'mean_final_kl': float(np.mean(kls)), 'max_final_kl': max(kls),
            'mean_initial_entropy': float(np.mean([r['initial_entropy'] for r in rows])),
            'mean_advantage_std': float(np.mean([r['advantage_std'] for r in rows])),
            'mean_initial_value_mse': float(np.mean([r['initial_value_mse'] for r in rows])),
            'mean_final_value_mse': float(np.mean([r['epochs'][-1]['post_update_value_mse'] for r in rows])),
        }
    return output


def diagnose(out):
    from .actions import SemanticAction

    out = Path(out).resolve()
    require(out.is_relative_to(ROOT / 'tmp'), 'Diagnosis output must be under workspace tmp')
    out.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    proposal = historical_proposal()
    pin = binding(ROOT / HISTORICAL_PROPOSAL)
    parent, accepted, corpora = historical_assets()
    result = archive.envelope(archive.checked({'path': str(ROOT / HISTORICAL_RESULT), 'sha256': HISTORICAL_RESULT_SHA}))
    require(result['proposal'] == pin and result['execution_complete'] is True, 'Historical result binding drift')
    result['canonical_output'] = proposal['canonical_output']
    schedule = archive.strict_json(archive.checked(proposal['schedule']))
    teacher = TacticalTeacher(archive.strict_json(archive.checked(proposal['dex'])))
    summaries = []
    with TacticalPool(proposal, pin, {'development': corpora['development']}, purpose='development') as pool:
        for seed, ancestor in zip(proposal['design']['training_seeds'], proposal['design']['parent_seeds'], strict=True):
            rows = opponent_rows(schedule[str(seed)]['development'], 'heuristic')
            games = load_games(result, seed, rows)
            reports, fixed, branches, outcomes = [], {}, [], []
            defenses = Counter()
            for row in rows:
                context_id = row['context_id']
                side = row['learner_side']
                by_stage = {stage: games[stage, context_id] for stage in STAGES}
                rewards = {stage: game['rewards'][side] for stage, (_, game) in by_stage.items()}
                delta = rewards['post-PPO'] - rewards['warm-only']
                discordance = 'improved' if delta > 0 else 'worsened' if delta < 0 else 'tied'
                outcomes.append({'context_id': context_id, 'mode': row['mode'], 'learner_side': side,
                                 'rewards': rewards, 'discordance': discordance})
                branch_candidates = {}
                for stage, (game_pin, game) in by_stage.items():
                    for j, t in enumerate(game['trajectories'][side]):
                        a = t['actor']
                        key = digest(a)
                        if key not in fixed:
                            actor = from_json(a)
                            scores = teacher.scores(actor)
                            q = teacher.targets(actor)
                            choices = protect_choices(actor, teacher.moves)
                            guards = sorted({guard for _, guard in choices.alternatives.values()})
                            fixed[key] = (actor, scores, q, choices, guards)
                        actor, scores, _, choices, _ = fixed[key]
                        if a['phase'] == 'move':
                            defenses['move_states'] += 1
                            defenses['protect_legal_slot_opportunities'] += len(choices.available_slots)
                            defenses['low_hp_protect_slot_opportunities'] += len(choices.low_hp_slots)
                            defenses['eligible_move_states'] += bool(choices.alternatives)
                            menu = actor_context(actor)['own_menu']
                            for slot in choices.available_slots:
                                action = SemanticAction.decode(int(actor.pairs[t['candidate'], slot]), slot)
                                defenses['protect_selected'] += (action.kind == 'move'
                                    and menu[slot]['moves'][action.move_slot-1]['id'] == 'protect')
                        if t['candidate'] in choices.alternatives and not t.get('request_correction'):
                            defenses['attack_with_matched_protect'] += 1
                            branch_candidates.setdefault(stage, (game_pin, game, t, choices.alternatives[t['candidate']]))
                        reports.append({'actor': key, 'source_policy': stage, 'game': game_pin,
                            'context_id': context_id, 'mode': row['mode'], 'side': side,
                            'discordance': discordance, 'decision': j, 'phase': t['phase'],
                            'chosen': t['candidate'], 'stored_log_probability': t['old_log_probability'],
                            'stored_value': t['old_value'], 'reward': rewards[stage],
                            'discounted_episode_return': rewards[stage]*proposal['learner']['gamma']**
                                (len(game['trajectories'][side])-j-1)})
                if branch_candidates:
                    stages = [stage for stage in ('warm-only', 'post-PPO') if stage in branch_candidates]
                    if stages:
                        stage = min(stages, key=lambda s: digest(['defensive-branch-v1', context_id, s]))
                        game_pin, game, t, (slot, guard) = branch_candidates[stage]
                        branches.append(replay_turn(pool, row, game, t, guard, slot) | {
                            'seed': seed, 'context_id': context_id, 'source_policy': stage, 'game': game_pin,
                            'discordance': discordance})
            actor_keys = list(fixed)
            metrics = {}
            models, _, _ = stage_models(parent, accepted, ancestor, 'final')
            model = models['learner']
            predictions = {key: {} for key in actor_keys}
            for stage, version in historical_stages(model, result, seed):
                scores = fixed_actors(model, [row[0] for row in fixed.values()])
                for key, (lp, value) in zip(actor_keys, scores, strict=True):
                    predictions[key][stage] = (lp, value)
                errors = [max(abs(float(predictions[t['actor']][stage][0][t['chosen']])-t['stored_log_probability']),
                              abs(predictions[t['actor']][stage][1]-t['stored_value']))
                          for t in reports if t['source_policy'] == stage]
                require(max(errors) <= 5e-4, 'Recorded behavior differs from historical endpoint')
                metrics[stage] = {'checkpoint_parameters': version, 'max_behavior_error': max(errors)}
                for phase in sorted({t['phase'] for t in reports}):
                    selected = [t for t in reports if t['phase'] == phase]
                    ce, agree, mse, guard_mass, kl = [], [], [], [], []
                    for t in selected:
                        _, _, q, _, guards = fixed[t['actor']]
                        lp, value = predictions[t['actor']][stage]
                        ce.append(float(-np.dot(q, lp)))
                        agree.append(bool(q[int(lp.argmax())] >= q.max()-1e-8))
                        mse.append((value-t['discounted_episode_return'])**2)
                        if guards:
                            guard_mass.append(float(np.exp(lp[guards]).sum()))
                        parent_lp = predictions[t['actor']]['parent'][0]
                        kl.append(float(np.dot(np.exp(parent_lp), parent_lp-lp)))
                    metrics[stage][phase] = {
                        'actors': len(selected), 'teacher_cross_entropy': float(np.mean(ce)),
                        'teacher_top_set_agreement': float(np.mean(agree)),
                        'mse_vs_recorded_return': float(np.mean(mse)), 'kl_from_parent': float(np.mean(kl)),
                        'eligible_protect_states': len(guard_mass),
                        'mean_eligible_protect_mass': float(np.mean(guard_mass)) if guard_mass else None,
                    }
            details = {key: {
                'legal_candidates': (actor.preview_orders if actor.phase == 'preview' else actor.pairs).tolist(),
                'teacher_scores': score.tolist(), 'teacher_mass': q.tolist(), 'eligible_protect': guards,
                'predictions': {stage: {'legal_log_probabilities': lp.tolist(), 'value': value}
                                for stage, (lp, value) in predictions[key].items()},
            } for key, (actor, score, q, _, guards) in fixed.items()}
            (out / f'{seed}-actors.json.gz').write_bytes(rollout_storage.dumps({'records': reports, 'actors': details}))
            write_json(out / f'{seed}-branches.json', branches)
            summaries.append({'seed': seed, 'ancestor': ancestor, 'outcomes': outcomes, 'decisions': len(reports),
                'unique_actor_dtos': len(fixed), 'defense_counts': dict(defenses), 'common_state_metrics': metrics,
                'branch_counts': dict(Counter(b['result'] for b in branches)),
                'branch_steps': sum(b['reference_steps'] for b in branches),
                'learning_history': learning_history(proposal, result, seed, schedule[str(seed)])})
            write_json(out / 'summary.json', summaries)
            print(f'ancestry={seed} decisions={len(reports)} defense={dict(defenses)} branches={summaries[-1]["branch_counts"]}',
                  flush=True)
            del model, models
    return seal(out, {
        'schema': 'defensive-tactics-diagnosis-v1', 'source': binding(Path(__file__)),
        'signal_source': binding(Path(__file__).with_name('defensive_tactics.py')),
        'proposal': pin, 'historical_result': binding(ROOT / HISTORICAL_RESULT),
        'recorded_games': 384, 'matched_contexts': 96, 'ancestries': [s['seed'] for s in summaries],
        'full_reference_replays': sum(sum(s['branch_counts'].values()) for s in summaries),
        'partial_branch_starts': sum(sum(s['branch_counts'].values()) for s in summaries),
        'branch_reference_steps': sum(s['branch_steps'] for s in summaries),
        'campaign_training_credit': 0, 'new_optimizer_steps': 0, 'final_family_games': 0,
        'elapsed_seconds': time.perf_counter()-begin,
    })
