"""Fixed saved train/development actors across the three historical stages.

This supplements on-policy actor summaries, whose state distributions differ.
Return errors here are descriptive errors against the frozen final-policy
episodes, not counterfactual returns for the pre-fit or post-fit policies.
"""
from pathlib import Path
import math
import torch
from . import archival_contract as archive
from .campaign_preparation import binding, fresh_output, seal
from .competence_assets import historical_assets, stage_models, STAGES
from .competence_diagnosis import DIAGNOSIS_SEEDS, schedule, actor_metrics
from .experiment_storage import checked_index, read_batch
from .provenance import digest, write_json
from .smoke_model import from_json, collate, parameter_hash
from .smoke_ppo import state_hash, rng_state
from .tactical_protocol import opponent_rows
from .tactical_teacher import TacticalTeacher, label
from .diverse_coordinates import canonical
from .tactical_features import encode
from .restricted_capability import require


def execute(diagnosis_path, out):
    d = archive.manifest(diagnosis_path); root = Path(diagnosis_path).parent
    require(d['passed'] is True and d['complete_games'] == 1728 and d['final_family_access'] is False,
            'Completed bounded training/development diagnosis required')
    m, result, _ = historical_assets(); schedules = schedule(m); teacher = TacticalTeacher(archive.strict_json(archive.checked(m['dex'])))
    rows = []; corpus = []
    for seed in m['design']['training_seeds']:
        fixed = []
        for split in ('train', 'development'):
            selected = opponent_rows(schedules[str(seed)][split], 'heuristic')
            path = root/str(seed)/'final'/split/'heuristic'; index = checked_index(path, selected)
            for row, record in zip(selected, index, strict=True):
                game = read_batch(path, [row], [record])[0]; stream = game['trajectories'][row['learner_side']]
                chosen = sorted(range(len(stream)), key=lambda j: digest([row['context_id'], 'fixed-actor', j]))[:2]
                for j in chosen:
                    item = label(from_json(stream[j]['actor']), teacher)
                    target = m['learner']['gamma']**(len(stream)-1-j)*game['rewards'][row['learner_side']]
                    spec = {'seed': seed, 'split': split, 'context_id': row['context_id'], 'decision': j,
                            'game': binding(path/record['file']), 'actor_sha256': item['actor_sha256'],
                            'discounted_final_policy_terminal_return': target}
                    fixed.append((spec, item)); corpus.append(spec)
        for stage in STAGES:
            models, _, _ = stage_models(m, result, seed, stage); model = models['learner']
            before = parameter_hash(model); rng = state_hash(rng_state())
            for split in ('train', 'development'):
                ce = 0.; agree = 0.; mse = 0.; n = 0
                for spec, item in fixed:
                    if spec['split'] != split: continue
                    encoded = encode(canonical(from_json(item['actor'])).actor, model.config)
                    with torch.no_grad(): lp, value, _ = model(collate([encoded], next(model.parameters()).device))
                    q = torch.tensor(item['target_canonical'], dtype=lp.dtype, device=lp.device); logs = lp[0, :len(q)]
                    ce += float(-(q*logs).sum()); agree += float(q[int(logs.argmax())] >= q.max()-1e-8)
                    mse += (float(value[0])-spec['discounted_final_policy_terminal_return'])**2; n += 1
                rows.append({'seed': seed, 'stage': stage, 'split': split, 'actors': n,
                             'cross_entropy': ce/n, 'teacher_top_set_agreement': agree/n,
                             'value_mse_against_frozen_final_episode': mse/n, 'parameters': before})
            require(before == parameter_hash(model) and rng == state_hash(rng_state()), 'Fixed actor comparison changed weights/RNG')
    out = fresh_output(Path(out)); out.mkdir(); write_json(out/'fixed-actors.json', corpus); write_json(out/'metrics.json', rows)
    return seal(out, {'schema': 'competence-fixed-actor-comparison-v1', 'passed': True,
        'diagnosis': binding(Path(diagnosis_path)), 'source': binding(Path(__file__)),
        'fixed_actor_count': len(corpus), 'metrics': rows, 'new_battles': 0, 'new_optimizer_steps': 0,
        'final_family_access': False,
        'limitation': 'Approximate teacher preferences;value errors use frozen final-policy returns,not counterfactual policy returns'})
