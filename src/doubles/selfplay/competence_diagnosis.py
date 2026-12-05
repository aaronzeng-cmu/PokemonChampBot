"""Bounded, matched pre-fit/post-fit/PPO diagnosis on train/development only."""
from pathlib import Path
import copy
import time
import math
import torch

from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .competence_assets import historical_assets, stage_models, STAGES, PROPOSAL, FINAL, REVIEW
from .diverse_design import contexts
from .diverse_statistics import crossed_interval
from .provenance import digest, file_hash, write_json
from .restricted_capability import ROOT, require
from .session_checkpoint import source_guard
from .tactical_protocol import TacticalPool
from .tactical_campaign import evaluation, audit_evaluation
from .experiment_storage import checked_index, read_batch
from .smoke_model import from_json, collate, parameter_hash
from .smoke_ppo import state_hash, rng_state
from .tactical_teacher import TacticalTeacher, label
from .diverse_coordinates import canonical
from .tactical_features import encode

DIAGNOSIS_SEEDS = (2026110101, 2026110102, 2026110103)
OPPONENTS = ('heuristic', 'variant', 'ensemble')


def schedule(m):
    # Eight metadata-selected training representatives and all eight development
    # families. Each contributes CTS/OTS x learner side0/1. No final actors.
    return {str(seed): {split: contexts(new_seed, 'p3bt-attribution-'+split,
                m['pool']['selected'][split][:8], 32)
            for split in ('train', 'development')}
            for seed, new_seed in zip(m['design']['training_seeds'], DIAGNOSIS_SEEDS, strict=True)}


def diagnosis_design(m):
    work = copy.deepcopy(m)
    work['design']['evaluation_opponents'] = list(OPPONENTS)
    names = ('src/doubles/selfplay/competence_assets.py', 'src/doubles/selfplay/competence_diagnosis.py',
             'scripts/selfplay_competence.py')
    work['sources'].update({n: file_hash(ROOT/n) for n in names})
    work['source_digest'] = digest(work['sources'])
    return work


def summarize(outcomes):
    require(len(outcomes) == 1728 and len({(r['seed'], r['arm'], r['phase'], r['opponent'],
            r['context_id']) for r in outcomes}) == 1728, 'Duplicate/missing attribution outcomes')
    report = {}
    for split in ('train', 'development'):
        for opponent in OPPONENTS:
            for stage in STAGES:
                part = [r for r in outcomes if (r['phase'], r['opponent'], r['arm']) == (split, opponent, stage)]
                report[f'{split}:{opponent}:{stage}'] = crossed_interval(part, seed=2026110104, draws=10000)
            for a, b in (('post-fit', 'pre-fit'), ('final', 'post-fit')):
                left = {(r['seed'], r['context_id']): r for r in outcomes
                        if (r['phase'], r['opponent'], r['arm']) == (split, opponent, a)}
                right = {(r['seed'], r['context_id']): r for r in outcomes
                         if (r['phase'], r['opponent'], r['arm']) == (split, opponent, b)}
                require(left.keys() == right.keys(), 'Unmatched attribution contexts')
                pairs = [dict(r, value=(r['reward']-right[k]['reward'])/2) for k, r in left.items()]
                report[f'{split}:{opponent}:{a}-vs-{b}'] = crossed_interval(
                    pairs, seed=2026110104, draws=10000, contrast=True)
    return report


def actor_metrics(folder, models, rows, m):
    """Descriptive teacher preferences and terminal-return value errors.

    Two deterministic learner decisions per heuristic episode, including preview
    when selected. These are neither value-supervision labels nor PPO samples.
    Development actors are never exported as a future teacher dataset.
    """
    from .tactical_protocol import opponent_rows
    selected = opponent_rows(rows, 'heuristic'); path = folder/'heuristic'
    index = checked_index(path, selected); model = models['learner']
    before = parameter_hash(model); rng = state_hash(rng_state())
    teacher = TacticalTeacher(archive.strict_json(archive.checked(m['dex'])))
    total = {'actors': 0, 'cross_entropy': 0., 'top_teacher_agreement': 0.,
             'chosen_teacher_mass': 0., 'discounted_terminal_value_squared_error': 0.}
    for row, record in zip(selected, index, strict=True):
        game = read_batch(path, [row], [record])[0]; stream = game['trajectories'][row['learner_side']]
        chosen = sorted(range(len(stream)), key=lambda j: digest([row['context_id'], 'diagnostic-actor', j]))[:2]
        for j in chosen:
            actor = from_json(stream[j]['actor']); item = label(actor, teacher)
            encoded = encode(canonical(actor).actor, model.config)
            with torch.no_grad():
                lp, value, _ = model(collate([encoded], next(model.parameters()).device))
            q = torch.tensor(item['target_canonical'], device=lp.device, dtype=lp.dtype)
            logs = lp[0, :len(q)]; picked = int(logs.argmax())
            target = m['learner']['gamma']**(len(stream)-1-j)*game['rewards'][row['learner_side']]
            total['actors'] += 1; total['cross_entropy'] += float(-(q*logs).sum())
            total['top_teacher_agreement'] += float(q[picked] >= q.max()-1e-8)
            total['chosen_teacher_mass'] += float(q[item['to_canonical'][stream[j]['candidate']]])
            total['discounted_terminal_value_squared_error'] += (float(value[0])-target)**2
    require(total['actors'] > 0 and all(math.isfinite(x) for x in total.values()), 'Finite actor diagnosis required')
    require(before == parameter_hash(model) and rng == state_hash(rng_state()), 'Actor diagnosis changed model/RNG')
    return {'actors': total['actors'], **{k: v/total['actors'] for k, v in total.items() if k != 'actors'},
            'scope': 'Descriptive actor-only approximate teacher preferences and discounted terminal errors;no fitting/primary credit',
            'teacher_version': teacher.version, 'parameters': before}


def execute(out):
    m, result, corpora = historical_assets(); work = diagnosis_design(m)
    out = fresh_output(Path(out)); out.mkdir()
    schedules = schedule(m); write_json(out/'schedule.json', schedules)
    write_json(out/'contract.json', {'historical_proposal': binding(PROPOSAL), 'historical_final': binding(FINAL),
        'outcome_review': binding(REVIEW), 'sources': work['sources'], 'source_digest': work['source_digest'],
        'stages': STAGES, 'opponents': OPPONENTS, 'diagnosis_seeds': DIAGNOSIS_SEEDS,
        'expected_complete_games': 1728, 'maximum_wall_seconds': 3600,
        'training_credit': 0, 'final_family_access': False, 'new_optimizer_steps': 0})
    deadline = time.perf_counter()+3600; outcomes = []
    for seed in m['design']['training_seeds']:
        for stage in STAGES:
            models, _, _ = stage_models(m, result, seed, stage)
            for split in ('train', 'development'):
                folder = out/str(seed)/stage/split; folder.parent.mkdir(parents=True, exist_ok=True)
                with TacticalPool(work, binding(PROPOSAL), corpora, purpose=split) as pool:
                    outcomes += evaluation(folder, pool, models, schedules[str(seed)][split], work,
                                           seed, stage, split, deadline)
                write_json(folder/'actor-metrics.json', actor_metrics(folder, models, schedules[str(seed)][split], work))
                write_json(out/'progress.json', {'seed': seed, 'stage': stage, 'split': split,
                                               'complete_outcomes': len(outcomes), 'target': 1728})
    require(len(outcomes) == 1728, 'Complete attribution diagnosis required')
    write_json(out/'outcomes.json', outcomes); statistics = summarize(outcomes)
    write_json(out/'statistics.json', statistics); source_guard(work)
    return seal(out, {'schema': 'competence-attribution-diagnosis-v1', 'passed': True,
        'parent_proposal': binding(PROPOSAL), 'parent_final': binding(FINAL), 'outcome_review': binding(REVIEW),
        'complete_games': len(outcomes), 'new_optimizer_steps': 0, 'primary_training_credit': 0,
        'final_family_access': False, 'statistics': statistics})


def audit(result_path, out):
    d = archive.manifest(result_path); root = Path(result_path).parent
    require(d['schema'] == 'competence-attribution-diagnosis-v1' and d['passed'] is True
            and d['complete_games'] == 1728 and d['new_optimizer_steps'] == d['primary_training_credit'] == 0
            and d['final_family_access'] is False, 'Wrong attribution diagnosis')
    m, result, _ = historical_assets(); work = diagnosis_design(m)
    require(archive.strict_json(root/'contract.json')['sources'] == work['sources'], 'Diagnosis source drift')
    schedules = schedule(m); require(archive.strict_json(root/'schedule.json') == schedules, 'Attribution schedule drift')
    outcomes = []
    for seed in m['design']['training_seeds']:
        for stage in STAGES:
            models, _, _ = stage_models(m, result, seed, stage)
            for split in ('train', 'development'):
                outcomes += audit_evaluation(root/str(seed)/stage/split, work, models,
                    schedules[str(seed)][split], m['pool']['selected'][split], seed, stage, split)
                folder = root/str(seed)/stage/split
                require(actor_metrics(folder, models, schedules[str(seed)][split], work)
                        == archive.strict_json(folder/'actor-metrics.json'), 'Actor diagnosis drift')
    stats = summarize(outcomes)
    require(outcomes == archive.strict_json(root/'outcomes.json') and stats == d['statistics']
            == archive.strict_json(root/'statistics.json'), 'Attribution outcomes/statistics drift')
    out = fresh_output(Path(out)); out.mkdir()
    return seal(out, {'schema': 'competence-attribution-audit-v1', 'passed': True,
        'diagnosis': binding(Path(result_path)), 'verified_games': len(outcomes), 'statistics': stats,
        'final_family_access': False, 'new_optimizer_steps': 0})
