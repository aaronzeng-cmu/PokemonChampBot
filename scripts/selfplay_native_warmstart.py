"""Match native terminal PPO with and without a heuristic imitation stage."""

import argparse
from collections import Counter
from pathlib import Path
import os
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools, selfplay_m4_long_ppo as long_ppo  # noqa: E402
from scripts import selfplay_native_evaluate as native_eval, selfplay_native_profile as native  # noqa: E402
from scripts import selfplay_native_teacher as teacher  # noqa: E402
from scripts.selfplay_native_study import _interval  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.batched_pilot import optimizer_for  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.provenance import digest, file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402
from src.doubles.selfplay.smoke_model import parameter_hash, seed_runtime  # noqa: E402

DESIGN = {
    'train_games': 3072, 'validation_games': 384, 'validation_families': 8,
    'sample_seed': 2026112744, 'fit_seed': 2026112745, 'fit_steps': 3200, 'fit_batch': 256,
    'min_absolute': .45, 'min_paired_gain': .10, 'helper_lower': -.05, 'ppo_drop_floor': -.03,
    'wall_seconds': 7200,
}


def _split(teams):
    ordered = sorted(teams, key=lambda team: digest(['native-warm-imitation-family', DESIGN['sample_seed'], team]))
    size = DESIGN['validation_families']
    return {'train': ordered[size:], 'validation': ordered[:size]}


def _dataset(out, scope, ids, source, dex, corpora, work, pin, deadline):
    out.mkdir()
    families = {team: corpora['train'].team(team)['family_id'] for team in ids}
    work = pools.pool_with(work, 'train', ids, families)
    total = DESIGN[f'{scope}_games']
    sample_rows = []
    receipts, decisions = {}, Counter()
    for opponent in ('heuristic', 'variant'):
        schedule = pools.balanced(contexts(DESIGN['sample_seed'], f'native-warm-{scope}-{opponent}', ids, total//2))
        write_json(out/f'{opponent}-rows.json', schedule)
        result = teacher.play(out/opponent, schedule, work, pin, corpora, dex, source,
                              native_eval._opponent(opponent, dex), samples=sample_rows, deadline=deadline)
        receipts[opponent] = result
        decisions.update(result['choices'])
    episodes, phases, obs, mask, labels = zip(*sample_rows, strict=True)
    arrays = {'obs': np.stack(obs), 'mask': np.stack(mask), 'label': np.asarray(labels, dtype=np.int64),
              'episodes': np.asarray(episodes), 'phases': np.asarray(phases)}
    require(len(set(episodes)) == total and arrays['mask'][np.arange(len(labels)), arrays['label']].all(),
            'Incomplete or illegal native teacher labels')
    path = out/'native-labels.npz'
    np.savez_compressed(path, **arrays)
    with np.load(path, allow_pickle=False) as reader:
        saved = {key: reader[key] for key in arrays}
    require(all(np.array_equal(value, saved[key]) for key, value in arrays.items()), 'Native label storage drift')
    report = {'teacher': source, 'games': total, 'observations': len(labels), 'decisions': decisions,
              'partition': scope, 'source_team_ids': ids, 'data': binding(path), 'opponents': receipts}
    write_json(out/'summary.json', report)
    print(f'{scope}: {total} games, {len(labels)} native labels', flush=True)
    return saved


def _batches(data, device, count):
    for i in range(0, len(data['label']), count):
        s = slice(i, i+count)
        yield tuple(torch.as_tensor(data[k][s], device=device) for k in ('obs', 'mask', 'label'))


def _metrics(model, data, device):
    total_loss = count = correct = 0
    with torch.no_grad():
        for obs, mask, expected in _batches(data, device, DESIGN['fit_batch']):
            lp, _ = model(obs, mask)
            total_loss += float(-lp.gather(1, expected[:, None]).sum())
            correct += int((lp.argmax(dim=1) == expected).sum())
            count += len(expected)
    return {'agreement': correct/count, 'cross_entropy': total_loss/count, 'labels': count}


def _fit(model, state, cfg, data, device, out, deadline):
    require(not set(data['train']['episodes']) & set(data['validation']['episodes']), 'Teacher split leaked an episode')
    model.load_state_dict(state['model'])
    start = parameter_hash(model)
    optimizer = optimizer_for(model, cfg)
    before = {stage: _metrics(model, d, device) for stage, d in data.items()}
    rng = np.random.default_rng(DESIGN['fit_seed'])
    train = data['train']
    started = time.perf_counter()
    for step in range(DESIGN['fit_steps']):
        require(time.perf_counter() < deadline, 'Native imitation exhausted its time budget')
        idx = rng.choice(len(train['label']), size=DESIGN['fit_batch'], replace=False)
        obs, mask, labels = [torch.as_tensor(train[k][idx], device=device) for k in ('obs', 'mask', 'label')]
        optimizer.zero_grad(set_to_none=True)
        p, _ = model(obs, mask)
        loss = -p.gather(1, labels[:, None]).mean()
        require(bool(torch.isfinite(loss)), 'Nonfinite native teacher objective')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['max_gradient_norm'], error_if_nonfinite=True)
        optimizer.step()
        if (step+1) % 800 == 0:
            print(f'imitation {step+1}/{DESIGN["fit_steps"]} steps', flush=True)
    after = {stage: _metrics(model, d, device) for stage, d in data.items()}
    require(parameter_hash(model) != start, 'Native imitation left the model unchanged')
    # Keep PPO's cursor, moments and RNG from the frozen terminal-only control.
    torch.save(state | {'model': model.state_dict()}, out/'warm.pt')
    receipt = {'before': before, 'after': after, 'checkpoint': binding(out/'warm.pt'),
               'ppo_cursor': state['cursor'], 'optimizer_steps': DESIGN['fit_steps'],
               'seconds': time.perf_counter()-started}
    write_json(out/'fit.json', receipt)
    return receipt


def _prior_fit(folder, plan):
    previous = archive.strict_json(folder/'plan.json')
    for field in ('design', 'teacher', 'teacher_preflight', 'matched_control', 'train_plan', 'split',
                  'training_basis', 'initial', 'final_family_games'):
        require(previous[field] == plan[field], f'Completed fit changed {field}')
    for name in ('selfplay_native_teacher.py', 'selfplay_native_profile.py'):
        require(previous['sources'][name] == plan['sources'][name], f'Completed fit changed {name}')
    fit_path = folder/'fit.json'
    fit = archive.strict_json(fit_path)
    require(fit['optimizer_steps'] == DESIGN['fit_steps'], 'Imitation stage is incomplete')
    archive.checked(fit['checkpoint'])
    profile_path = folder/'ppo'/'profile.json'
    profile = archive.strict_json(profile_path)
    require(profile['control_schedule'] == plan['train_plan'] and profile['starting_from'] == fit['checkpoint']
            and profile['source_sha256'] == previous['sources']['selfplay_native_profile.py']
            and profile['checkpoint_reload_equal'], 'Trained warm checkpoint provenance changed')
    datasets = {}
    for stage, teams in plan['split'].items():
        summary_path = folder/stage/'summary.json'
        summary = archive.strict_json(summary_path)
        require(summary['source_team_ids'] == teams and summary['games'] == DESIGN[f'{stage}_games']
                and summary['teacher'] == plan['teacher'], 'Completed imitation dataset changed')
        archive.checked(summary['data'])
        datasets[stage] = binding(summary_path)
    archive.checked(profile['rounds'][-1]['checkpoint'])
    return fit, fit_path, profile_path, datasets


def run(out, teacher_report, baseline, *, reevaluate_from=None, previous_power_receipt=None):
    start = time.perf_counter()
    deadline = start + DESIGN['wall_seconds']
    require((reevaluate_from is None) == (previous_power_receipt is None),
            'Reevaluation requires the prior output and power receipt')
    prior_seconds = 0.
    if reevaluate_from is not None:
        receipt = archive.strict_json(previous_power_receipt)
        args = receipt['args']
        require(Path(args[args.index('--out')+1]).resolve() == reevaluate_from.resolve()
                and receipt['power_released'] and 0 < receipt['seconds'] < DESIGN['wall_seconds'],
                'Prior timing receipt does not match this study')
        prior_seconds = receipt['seconds']
        deadline -= prior_seconds
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    out = fresh_output(out)
    out.mkdir(parents=True)
    native.load_pikapro()
    fast_path.enable()
    preflight = archive.strict_json(teacher_report)
    require(preflight['qualified'] and len(preflight['teachers'][preflight['qualified'][0]]['rewards']) == 384,
            'A complete native teacher preflight must pass before training')
    source = max(preflight['qualified'], key=lambda name: preflight['teachers'][name]['interval']['score'])
    control = archive.strict_json(baseline)
    old_plan = archive.strict_json(archive.checked(control['plan']))
    profile = archive.strict_json(archive.checked(control['profile']))
    train_plan = archive.checked(old_plan['training'])
    historical = archive.strict_json(train_plan)['pool']
    split = _split(historical)
    panel = old_plan['evaluation_teams']
    evaluation = old_plan['evaluation']
    aliases, reserved = long_ppo.reserved()
    require(not (reserved & (set(historical) | set(panel['ids']))) and not aliases & set(panel['families'].values())
            and set(historical).isdisjoint(panel['ids']), 'Frozen native teacher scopes overlap')
    parent, dex, corpora, work, pin = teacher.settings()
    family = lambda teams: {corpora['train'].team(t)['family_id'] for t in teams}
    require(family(split['train']).isdisjoint(family(split['validation']))
            and family(historical).isdisjoint(panel['families'].values()), 'Native teacher families are not disjoint')
    plan_path = out/'plan.json'
    plan = {'design': DESIGN, 'teacher': source, 'teacher_preflight': binding(teacher_report),
            'matched_control': binding(baseline), 'train_plan': binding(train_plan), 'split': split,
            'training_basis': pin, 'initial': profile['initial_checkpoint'],
            'evaluation_law': native_eval.SELECTION_LAW,
            'sources': {name:file_hash(ROOT/'scripts'/name) for name in (
                'selfplay_native_warmstart.py', 'selfplay_native_teacher.py',
                'selfplay_native_profile.py', 'selfplay_native_evaluate.py')}, 'final_family_games': 0}
    if reevaluate_from is not None:
        plan.update(prior_plan=binding(reevaluate_from/'plan.json'), previous_power=binding(previous_power_receipt),
                    prior_seconds=prior_seconds)
    write_json(plan_path, plan)
    seed_runtime(DESIGN['fit_seed'])
    device = parent['design']['device']
    model = native.Policy(profile['observation'], profile['actions']).to(device).eval()
    if reevaluate_from is None:
        data = {scope: _dataset(out/scope, scope, ids, source, dex, corpora, work, pin, deadline)
                for scope, ids in split.items()}
        initial = torch.load(archive.checked(profile['initial_checkpoint']), map_location='cpu', weights_only=True)
        fit = _fit(model, initial, parent['learner'], data, device, out, deadline)
        del data, initial
        fit_path = out/'fit.json'
        datasets = {scope: binding(out/scope/'summary.json') for scope in split}
        rounds = len(profile['rounds'])
        candidate = native.run(out/'ppo', train_plan, profile['options']['threads'], seed=profile['seeds_start'],
                               milestones={0, rounds//2, rounds}, initial_checkpoint=fit['checkpoint'], deadline=deadline)
    else:
        fit, fit_path, candidate, datasets = _prior_fit(reevaluate_from, plan)
    trained = archive.strict_json(candidate)
    require(sum(row['games'] for row in profile['rounds']) == sum(row['games'] for row in trained['rounds']),
            'Matched native PPO game budget changed')

    work = pools.pool_with(work, 'train', panel['ids'], panel['families'])
    families = {f: i for i, f in enumerate(sorted(set(panel['families'].values())))}
    ownership = np.array([[families[panel['families'][panel['ids'][i]]] for i in row['teams']] for row in evaluation])
    scores = {}
    for name, saved in (('terminal-only', profile['rounds'][-1]['checkpoint']),
                        ('warm', fit['checkpoint']), ('post-ppo', trained['rounds'][-1]['checkpoint'])):
        state = torch.load(archive.checked(saved), map_location='cpu', weights_only=True)
        model.load_state_dict(state['model'])
        stage = out/name
        stage.mkdir()
        scores[name] = {}
        for opponent in native_eval.OPPONENTS:
            result = native_eval.play(stage/opponent, model, evaluation, work, pin, corpora, dex, opponent, deadline=deadline)
            values = np.asarray(result['outcomes'])
            result['interval'] = _interval((values+1)/2, ownership)
            if name != 'terminal-only':
                control = np.asarray(scores['terminal-only'][opponent]['outcomes'])
                result['paired_vs_terminal_only'] = _interval((values-control)/2, ownership)
            scores[name][opponent] = result
            print(f'{name} vs {opponent}: {100*result["score"]:.1f}%', flush=True)
        write_json(stage/'scores.json', scores[name])
    latest = scores['post-ppo']
    primary = latest['heuristic']['paired_vs_terminal_only']
    checks = {
        'absolute': latest['heuristic']['score'] >= DESIGN['min_absolute'],
        'paired_gain': primary['score'] >= DESIGN['min_paired_gain'] and primary['lower95'] > 0,
        'helper_floor': latest['helper']['paired_vs_terminal_only']['lower95'] >= DESIGN['helper_lower'],
        'ppo_retains_warm': latest['heuristic']['score'] - scores['warm']['heuristic']['score'] >= DESIGN['ppo_drop_floor'],
    }
    summary = {stage: {opp: {key: data[key] for key in ('interval', 'paired_vs_terminal_only') if key in data}
                       for opp, data in result.items()} for stage, result in scores.items()}
    path = out/'report.json'
    write_json(path, {'plan': binding(plan_path), 'training': binding(candidate), 'fit': binding(fit_path),
                      'datasets': datasets, 'score_receipts': {name: binding(out/name/'scores.json') for name in scores},
                      'scores': summary, 'screens': checks,
                      'advance_to_replication': all(checks.values()), 'final_family_games': 0,
                      'wall_seconds': prior_seconds+time.perf_counter()-start})
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--teacher-report', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--reevaluate-from', type=Path)
    parser.add_argument('--previous-power-receipt', type=Path)
    args = parser.parse_args()
    print(run(args.out, args.teacher_report, args.baseline, reevaluate_from=args.reevaluate_from,
              previous_power_receipt=args.previous_power_receipt))
