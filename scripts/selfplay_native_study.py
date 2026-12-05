"""Test whether substantially more terminal PPO improves a native policy on spent teams."""

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import selfplay_m3_pools as pools, selfplay_m4_long_ppo as long_ppo  # noqa: E402
from scripts import selfplay_native_evaluate as native_eval, selfplay_native_profile as native  # noqa: E402
from src.doubles.selfplay import archival_contract as archive, fast_path  # noqa: E402
from src.doubles.selfplay.campaign_preparation import binding, fresh_output  # noqa: E402
from src.doubles.selfplay.diverse_design import contexts  # noqa: E402
from src.doubles.selfplay.preview_study import assets  # noqa: E402
from src.doubles.selfplay.provenance import file_hash, write_json  # noqa: E402
from src.doubles.selfplay.restricted_capability import require  # noqa: E402

DESIGN = {
    'batch': 256, 'completed_games': (0, 8192, 32768, 65536), 'train_seed': 2026112707,
    'schedule_seed': 2026112731, 'evaluation_rows': 384, 'bootstrap_seed': 2026112732,
    'bootstrap_draws': 10000, 'threads': 4, 'opponents': native_eval.OPPONENTS, 'wall_seconds': 7200,
    'gate': {'absolute_original': .45, 'paired_gain_original': .10, 'paired_lower': 0.,
             'minimum_change_after_middle': 0.},
}


def _interval(values, families):
    """Cross both appearances of each family, conditional on this one learner."""
    rng = np.random.default_rng(DESIGN['bootstrap_seed'])
    n = int(families.max()) + 1
    weights = rng.multinomial(n, np.full(n, 1/n), DESIGN['bootstrap_draws'])
    weights = weights[:, families[:, 0]] * weights[:, families[:, 1]]
    totals = weights.sum(axis=1)
    kept = totals > 0
    require(kept.sum() > DESIGN['bootstrap_draws']*.95, 'Native interval lost bootstrap support')
    draws = weights[kept] @ values / totals[kept]
    lower, upper = np.quantile(draws, (.025, .975)).tolist()
    return {'score': float(np.mean(values)), 'lower95': lower, 'upper95': upper}


def run(out, control_plan):
    started = time.perf_counter()
    deadline = started + DESIGN['wall_seconds']
    out = fresh_output(out)
    out.mkdir(parents=True)
    original = archive.strict_json(control_plan)
    _, eval_teams, _ = long_ppo.load(ROOT/'tmp/selfplay-m4-longppo-01/basis')
    aliases, reserved = long_ppo.reserved()
    historical = original['pool']
    require(not reserved & (set(historical) | set(eval_teams['ids']))
            and not aliases & set(eval_teams['families'].values()), 'Native study crossed the development reservation')
    seed = DESIGN['schedule_seed']
    training = pools.balanced(contexts(seed, 'm4-native-ppo-v1', historical, DESIGN['completed_games'][-1]))
    evaluation = contexts(seed, 'm4-native-spent-battles-v1', eval_teams['ids'], DESIGN['evaluation_rows'])
    rounds = len(training)//DESIGN['batch']
    train_plan = out / 'train-plan.json'
    write_json(train_plan, {'config': {'rounds': rounds, 'games_per_round': DESIGN['batch'], 'microbatch': 64},
                            'round_rows': training, 'pool': historical})
    work_plan = out / 'plan.json'
    write_json(work_plan, {'design': DESIGN, 'origin': binding(control_plan), 'training': binding(train_plan),
               'evaluation': evaluation, 'evaluation_teams': eval_teams, 'final_family_games': 0,
               'sources': {name: file_hash(ROOT / 'scripts' / name) for name in
                           ('selfplay_native_study.py', 'selfplay_native_profile.py', 'selfplay_native_evaluate.py')}})
    marks = {n//DESIGN['batch'] for n in DESIGN['completed_games']}
    profile_path = native.run(out/'training', train_plan, DESIGN['threads'],
                              seed=DESIGN['train_seed'], milestones=marks, deadline=deadline)
    profile = archive.strict_json(profile_path)
    native.load_pikapro()
    fast_path.enable()
    parent, _, proposal, corpora = assets(open_corpora=True)
    dex = archive.strict_json(archive.checked(proposal['dex']))
    pin = binding(pools.PLAN)
    frozen = archive.manifest(pools.PLAN)
    work = proposal | {'sources': frozen['sources'], 'source_digest': frozen['source_digest']}
    work = pools.pool_with(work, 'train', eval_teams['ids'], eval_teams['families'])
    work['design'] = work['design'] | {'pool_width': 64}
    model = native.Policy(profile['observation'], profile['actions']).to(parent['design']['device']).eval()
    families = sorted(set(eval_teams['families'].values()))
    family_index = {f: i for i, f in enumerate(families)}
    ownership = np.array([[family_index[eval_teams['families'][eval_teams['ids'][i]]] for i in r['teams']]
                          for r in evaluation])
    endpoints = {}
    last = DESIGN['completed_games'][-1]
    for games in DESIGN['completed_games']:
        ref = profile['initial_checkpoint'] if games == 0 else profile['rounds'][games//DESIGN['batch']-1]['checkpoint']
        saved = torch.load(archive.checked(ref), weights_only=True, map_location='cpu')
        require(saved['cursor']['games'] == games, 'Native evaluation checkpoint cursor drift')
        model.load_state_dict(saved['model'])
        folder = out / f'after-{games:06}'
        folder.mkdir()
        results = {}
        for opponent in DESIGN['opponents'] if games in (0, last) else ('heuristic',):
            play = native_eval.play(folder/opponent, model, evaluation, work, pin, corpora, dex, opponent, deadline=deadline)
            play['interval'] = _interval((np.asarray(play['outcomes'])+1)/2, ownership)
            results[opponent] = play
            print(f'{games} games trained vs {opponent}: {100*play["score"]:.1f}%', flush=True)
        endpoints[str(games)] = results
        write_json(folder/'scores.json', results)
    pairs = {}
    for opponent in DESIGN['opponents']:
        at_zero = np.asarray(endpoints['0'][opponent]['outcomes'])
        at_end = np.asarray(endpoints[str(last)][opponent]['outcomes'])
        pairs[opponent] = _interval((at_end-at_zero)/2, ownership)
    gate = DESIGN['gate']
    primary = endpoints[str(last)]['heuristic']['score']
    middle = endpoints[str(DESIGN['completed_games'][-2])]['heuristic']['score']
    contrast = pairs['heuristic']
    checks = {
        'absolute_original': primary >= gate['absolute_original'],
        'paired_gain_original': contrast['score'] >= gate['paired_gain_original'] and contrast['lower95'] > gate['paired_lower'],
        'sustained_after_middle': primary-middle >= gate['minimum_change_after_middle'],
    }
    report = out / 'report.json'
    write_json(report, {'plan': binding(work_plan), 'profile': binding(profile_path), 'absolute': {
        mark: {opponent: p['interval'] for opponent, p in values.items()} for mark, values in endpoints.items()},
        'paired_vs_initial': pairs, 'screens': checks, 'advance_to_replicated_study': all(checks.values()),
        'scope': 'One native learner with crossed family uncertainty conditional on its seed',
        'wall_seconds': time.perf_counter()-started, 'final_family_games': 0})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--control-plan', type=Path, required=True)
    args = parser.parse_args()
    print(run(args.out, args.control_plan))
